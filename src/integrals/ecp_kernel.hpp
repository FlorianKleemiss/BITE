// Semi-local ECP integrals over cartesian primitives (internal; method in bite/ecp.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "bite/basis.hpp"
#include "bite/ecp.hpp"
#include "core/isa.hpp"
#include "integrals/workspace.hpp"

namespace bite::ecpk {

inline constexpr int kMaxLmax = 5;   ///< EcpPotential::lmax limit (projectors l <= 4)
inline constexpr int kMaxShellL = 11;  ///< cartesian l the kernel accepts (basis l <= 10, plus one for derivatives)

BITE_ISA_BEGIN  // AVX2 copies in the inline namespace avx2 (core/isa.hpp)
/// Real orthonormal spherical harmonics at the unit vector (x, y, z): out[l*l + l + m], l <= L <= 22, m = -l..l.
/// (Phases differ from the library's solid harmonics; only used where the phase cancels.)
void real_ylm(int L, double x, double y, double z, double* out);
BITE_ISA_END

/// Key of a cached angular table: frame axis (bit pattern of n = (P - C)/|P - C|), channel l, degree D, number of
/// Gauss-Legendre points in w.
struct AngKey {
  std::uint64_t n[3];
  int l, D, nw;
  bool operator==(const AngKey&) const = default;
};
struct AngKeyHash {
  std::size_t operator()(const AngKey& k) const noexcept {
    std::uint64_t h = 1469598103934665603ull;
    for (std::uint64_t v : {k.n[0], k.n[1], k.n[2], static_cast<std::uint64_t>(k.l * 4096 + k.D * 64 + k.nw)})
      h = (h ^ v) * 1099511628211ull;
    return static_cast<std::size_t>(h ^ (h >> 29));
  }
};

#ifdef BITE_ISA_AVX2_TU
}  // namespace bite::ecpk (an explicit instantiation of a std template is made at global scope)
// The AVX2 copy of ecp_kernel.cpp (core/isa.hpp) must not emit the weak std::unordered_map<AngKey, ...> functions: the
// linker could keep them for the baseline too. extern template: no implicit instantiation is emitted; the one
// instantiation (baseline code) is in ecp_kernel.cpp. Checked by tests/isa_dispatch_objs.sh.
extern template class std::unordered_map<bite::ecpk::AngKey, const double*, bite::ecpk::AngKeyHash>;
namespace bite::ecpk {
#endif

/// Per-thread work space. ang caches the angular tables of the semi-local projections (points and Y_lm values,
/// a pure function of the key, so results do not depend on what is cached); it lives across kernel calls, i.e. is
/// shared between the shell pairs of a row, the shells of one atom and the l+1 / l-1 calls of the gradient.
/// The tables lie one after another in ang_buf, one uninitialised block of ang_cap doubles allocated at the first
/// table: only the pages in use cost memory, and freeing the block returns them to the system (glibc maps every
/// request above 32 MiB separately; thousands of small tables stayed in the heaps of the threads after free(), W53
/// Q54). A full block is emptied and filled again.
/// ang_fast: the tables of the last few (frame, l, D) keys by number of w points (pointers into ang_buf; reset
/// whenever ang is cleared), so that the radial nodes of one projection skip the hash lookup.
struct Scratch {
  /// Doubles of ang_buf: 64 MiB, or 16 or 4 MiB if the system refuses more (commit limit of Windows, ulimit -v). The
  /// smallest holds every possible table (static_assert in ecp_kernel.cpp).
  static constexpr std::size_t kAngSizes[3] = {std::size_t{1} << 23, std::size_t{1} << 21, std::size_t{1} << 19};
  static constexpr int kAngFastSlots = 4, kAngFastN = 65;  // kAngFastN > the most w points (ecp_kernel.cpp kNw)
  struct AngFast {
    AngKey key{};  // nw = 0
    bool used = false;
    const double* t[kAngFastN] = {};
  };
  std::vector<double> v[16];
  std::vector<double> hv[10];  ///< projections of the l+2 .. l-2 groups of both shells (cart_block_hess)
  kernel::Workspace local;
  std::unordered_map<AngKey, const double*, AngKeyHash> ang;
  std::unique_ptr<double[]> ang_buf;
  std::size_t ang_cap = 0;      ///< doubles of ang_buf (one of kAngSizes; 0: not allocated)
  std::size_t ang_doubles = 0;  ///< doubles of ang_buf in use
  /// The kernel copy (core/isa.hpp: 1 baseline, 2 AVX2 + FMA) that built the tables in ang: their layout (rows padded
  /// to the SIMD width) and rounding belong to it, so the other copy clears them first (only isa::set_mode switches
  /// copies within a process).
  int ang_copy = 0;
  AngFast ang_fast[kAngFastSlots];
  unsigned ang_fast_next = 0;
  Scratch() = default;
  Scratch(const Scratch&) = delete;  // ang_fast points into ang_buf
  Scratch& operator=(const Scratch&) = delete;
};

/// The first 64-byte boundary at or after p (an allocation with 8 doubles to spare). operator new aligns to 16 bytes only;
/// with the summation buffer and the tables at 16 mod 64 the ECP Hessian was 11 to 17 % slower, by chance of the heap.
inline double* align64(double* p) noexcept {
  return p + ((64 - reinterpret_cast<std::uintptr_t>(p) % 64) % 64) / sizeof(double);
}

/// Room for a table of n doubles in ang_buf (allocated here at the first call, std::bad_alloc if every size is refused; nullptr: full), s.ang.emplace(key, t) and
/// s.ang.find(key) (nullptr: absent), compiled once as baseline code (ecp_kernel.cpp): emplace is a member
/// template that extern template does not cover, and its weak instantiation in the AVX2 copy would be a symbol the
/// linker may keep for the baseline (SIGILL if a compiler ever vectorises it).
double* ang_alloc(Scratch& s, std::size_t n);
void ang_insert(Scratch& s, const AngKey& key, const double* t);
const double* ang_find(const Scratch& s, const AngKey& key);

// The kernels below have AVX2 + FMA copies in portable builds (core/isa.hpp). The types above stay outside the avx2
// namespace (shared by both copies); the wrapper cmake/isa_avx2_tu.cpp.in includes this header before its target
// region, so their inline members (AngKeyHash, AngKey::operator==, the implicit Scratch members) are baseline code.
BITE_ISA_BEGIN
/// Adds <a|U|b> over the UNNORMALISED cartesian primitives times the internal coefficients of a and b
/// (ShellView fields used: l, nprim, ncontr, center, exps, coefs) to
///     out[(ka*ncart(la) + ca) * (ncontr_b*ncart(lb)) + kb*ncart(lb) + cb].
/// The potential is that of one centre at C (validated by the caller).
void cart_block(const ShellView& a, const ShellView& b, const EcpPotential& pot, const double* C, double* out,
                Scratch& s);

/// Also accumulate the block obtained by replacing a (side = 0) or b (side = 1) with lower.
/// The two views of that shell share primitive exponents and centres, and their degrees differ by two.
void cart_block_shifted(const ShellView& a, const ShellView& b, const ShellView& lower, int side, const EcpPotential& pot,
                        const double* C, double* out, double* out_lower, Scratch& s);

/// Both sides of a gradient term at once: out[0] += <a_plus|U|b>, out[1] += <a_minus|U|b> (if a.l > 0),
/// out[2] += <a|U|b_plus>, out[3] += <a|U|b_minus> (if b.l > 0), with a_plus / a_minus the degrees l+1 / l-1 of a
/// (same exponents and centre; likewise for b). Both functions off the ECP centre and a local part that is empty or
/// Gaussian go through one pass per primitive pair and channel (shared radial nodes, one projection pass per shell
/// for its three degrees); otherwise the same as cart_block_shifted / cart_block per side.
void cart_block_deriv(const ShellView& a, const ShellView& b, const ShellView& a_plus, const ShellView& a_minus,
                      const ShellView& b_plus, const ShellView& b_minus, const EcpPotential& pot, const double* C,
                      double* const* out, Scratch& s);

/// Second derivatives (ecp_hessian): the blocks of one shell pair whose combinations give d2/dA dA, d2/dA dB and
/// d2/dB dB of <a|U|b> (centre derivatives; combined by the caller). va[k] / vb[k] (k = 0..4) are the shells of degree
/// l + 2 - k of a / b with the same exponents and centre and the coefficients 4 alpha^2 c, 2 alpha c, 2 alpha c, c, c
/// (a view with l < 0 is absent). Accumulates (out[o] +=) for the bits of mask:
///   1 (AA): out[0] <va0|U|b>, out[1] <va2|U|b>, out[2] <va4|U|b>
///   2 (AB): out[3] <va1|U|vb1>, out[4] <va1|U|vb3>, out[5] <va3|U|vb1>, out[6] <va3|U|vb3>
///   4 (BB): out[7] <a|U|vb0>, out[8] <a|U|vb2>, out[9] <a|U|vb4>
/// (layout of cart_block for the shells named; absent shells are skipped). mask = 7 with both functions off the ECP
/// centre and a local part that is empty or Gaussian: one pass per primitive pair and channel (shared radial nodes,
/// one projection pass per shell for its five degrees, nine value blocks each converged on its own); otherwise
/// cart_block_shifted / cart_block per pair of degrees two apart. Shells l + 2 <= kMaxShellL.
void cart_block_hess(const ShellView& a, const ShellView& b, const ShellView* va, const ShellView* vb, int mask,
                     const EcpPotential& pot, const double* C, double* const* out, Scratch& s);
BITE_ISA_END

}  // namespace bite::ecpk
