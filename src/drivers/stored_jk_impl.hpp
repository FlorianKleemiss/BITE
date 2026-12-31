// StoredJK's state (bite/stored_jk.hpp, drivers/stored_jk.cpp; internal header). Shared by the baseline object of
// stored_jk.cpp and its AVX2 + FMA copy (core/isa.hpp): the copy's wrapper includes this header before its target
// region, so the inline members below are baseline code in both objects (the larger ones are defined
// in the baseline object only: a weak symbol in the copy fails tests/isa_dispatch_objs.sh).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "bite/stored_jk.hpp"
#include "core/isa.hpp"
#include "drivers/contracted_detail.hpp"

namespace bite {

struct StoredJK::Impl {
  Basis basis;
  double omega = 0.0, tau_b = 0.0;
  std::vector<std::uint32_t> image;     // symmetry: ShellSymmetry::image (order * nshell), empty without
  std::vector<drv::ctr::PairIJ> pairs;  // kept shell pairs, decreasing Q
  std::vector<std::uint32_t> ofirst;    // symmetry: first kept pair of the orbit of p (orbits are contiguous), empty without
  std::vector<double> q;                // their Schwarz factors
  std::vector<std::uint64_t> nq;        // stored kets of bra row p: 0 .. nq[p]-1
  // StoredPrecision::Mixed: the kets 0 .. nd[p]-1 of row p are stored as double, nd[p] .. nq[p]-1 as float; empty: all
  // double (also if floats would save no more than this index takes: Mixed is never larger than Full). Derived from
  // q, tau_b and nq (finish), so the file does not hold it.
  std::vector<std::uint64_t> nd;
  std::vector<std::uint64_t> rowoff;  // np + 1, offset of row p in val (8-byte words)
  std::vector<std::uint64_t> cum;     // np + 1, prefix sums of f_p
  // nword 8-byte words (null when streaming): per row its double blocks, then its float blocks without gaps, then
  // zeros (at least kFloatPad floats, if the row has float blocks) up to a whole word. Bytes, because doubles and
  // floats live side by side.
  std::unique_ptr<std::byte[]> val;
  std::uint64_t nword = 0;
  bool mixed = false;  // StoredPrecision::Mixed asked for
  /// Zero floats behind the float blocks of a row. The kernels load whole vectors of four and multiply the lanes past
  /// a block by 0: those may hold any finite value, but the bits of the next row's doubles read as float can be NaN.
  static constexpr std::uint64_t kFloatPad = 3;
  // streaming: values at byte val_off of `file`, at most buffer_bytes of them in memory per contract
  std::filesystem::path file;
  std::uint64_t val_off = 0;
  std::size_t buffer_bytes = 0;
  mutable std::atomic<std::size_t> held{0}, peak{0};  // stored-value bytes in memory during contract

  explicit Impl(const Basis& b) : basis(b) {}

  /// Symmetry: pairs in the orbit of p, the last pair of its orbit = the largest orbit weight in row p. 1 without.
  double row_weight(std::size_t p) const { return ofirst.empty() ? 1.0 : static_cast<double>(p - ofirst[p] + 1); }
  /// Values of block (p, q)
  std::size_t block(std::size_t p, std::size_t q) const { return (cum[p + 1] - cum[p]) * (cum[q + 1] - cum[q]); }
  /// Kets of row p stored as double (the rest, up to nq[p], as float)
  std::uint64_t ndouble(std::size_t p) const { return nd.empty() ? nq[p] : nd[p]; }
  /// Byte offset of the end of block (p, q - 1) = start of block (p, q) from the start of the values
  std::uint64_t byte_off(std::size_t p, std::size_t q) const {
    const std::uint64_t f = cum[p + 1] - cum[p], n = ndouble(p);
    return 8 * rowoff[p] + (q <= n ? 8 * f * cum[q] : 8 * f * cum[n] + 4 * f * (cum[q] - cum[n]));
  }
  /// The 8-byte words lo .. hi-1 of the values that hold block (p, q) (neighbouring float blocks may share one)
  struct Words {
    std::uint64_t lo = 0, hi = 0;
  };
  /// The last float block of a row counts the zeros behind it.
  Words words(std::size_t p, std::size_t q) const {
    const std::uint64_t lo = byte_off(p, q) / 8;
    if (q + 1 == nq[p]) return {lo, rowoff[p + 1]};
    return {lo, (byte_off(p, q + 1) + 7) / 8};
  }
  /// Upper bound of the words of any block (float: f values, up to one float before them in the first word, padding)
  std::size_t max_block() const;
  /// Whole blocks from (p, q) on in file order, before row pe, together in at most cap words; advances
  /// (p, q) past them and returns the words that hold them. `out` (if given) receives the blocks.
  Words take_blocks(std::size_t& p, std::size_t& q, std::size_t pe, std::uint64_t cap,
                    std::vector<std::pair<std::size_t, std::size_t>>* out = nullptr) const;

  /// A block is stored as float if its Schwarz bound Q_p Q_q <= single_limit(tau_b): the rounding error of a value v is
  /// at most 2^-24 |v| <= 2^-24 Q_p Q_q <= tau_b, the bound of a value that is not stored at all. (The cap keeps
  /// 8 |v|, the largest orbit factor included, far inside the range of float for absurd thresholds; below 2^-120 the
  /// error of a subnormal float, 2^-150, could matter: no float at all.) With a symmetry the bound includes row_weight(p),
  /// so the rounding of a stored value, which stands for that many quartets, is held to tau_b as well.
  static double single_limit(double tau) { return tau < 0x1p-120 ? 0.0 : std::min(tau * 0x1p24, 0x1p100); }

  /// cum, nd, rowoff and nword from pairs, q, nq, tau_b and mixed
  void finish(const drv::ctr::Shells& O) {
    const std::size_t np = pairs.size();
    cum.assign(np + 1, 0);
    rowoff.assign(np + 1, 0);
    nd.clear();
    for (std::size_t p = 0; p < np; ++p) cum[p + 1] = cum[p] + O.dim[pairs[p].i] * O.dim[pairs[p].j];
    if (mixed) {
      const double lim = single_limit(tau_b);
      nd.resize(np);
      // q[p] * q[k] decreases with k: the double kets are a prefix (a NaN product stays double)
      for (std::size_t p = 0; p < np; ++p)
        nd[p] = static_cast<std::uint64_t>(
            std::partition_point(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(nq[p]),
                                 [&](double x) { return lim <= 0.0 || !(row_weight(p) * this->q[p] * x <= lim); }) -
            q.begin());
    }
    auto layout = [&] {
      std::uint64_t full = 0;  // words with doubles only
      for (std::size_t p = 0; p < np; ++p) {
        const std::uint64_t f = cum[p + 1] - cum[p], n = ndouble(p);
        const std::uint64_t nf = f * (cum[nq[p]] - cum[n]);  // floats
        rowoff[p + 1] = rowoff[p] + f * cum[n] + (nf > 0 ? (nf + kFloatPad + 1) / 2 : 0);
        full += f * cum[nq[p]];
      }
      nword = rowoff[np];
      return full;
    };
    if (layout() <= nword + nd.size() && !nd.empty()) {
      nd.clear();
      layout();
    }
  }
  std::size_t index_bytes() const {
    const std::size_t np = pairs.size();
    return np * (sizeof(drv::ctr::PairIJ) + sizeof(double) + sizeof(std::uint64_t)) +
           (2 * (np + 1) + nd.size()) * sizeof(std::uint64_t) + ofirst.size() * sizeof(std::uint32_t);
  }
  /// Bytes of the object with its values in memory
  std::size_t memory_bytes() const { return index_bytes() + static_cast<std::size_t>(nword) * 8; }
  std::size_t bytes() const { return file.empty() ? memory_bytes() : index_bytes(); }
};

namespace drv::sjk {
BITE_ISA_BEGIN  // AVX2 + FMA copy in the inline namespace avx2 (core/isa.hpp)
/// StoredJK::contract after its option check: J / K of ndens densities from the stored integrals of m.
void contract(const StoredJK::Impl& m, std::size_t ndens, const double* D, double* J, double* K,
              const ExecOptions& opt);
BITE_ISA_END

/// One write to a file descriptor, repeated while a signal interrupts it (EINTR). Returns the bytes written, possibly
/// fewer than len, or -1 with errno set.
std::ptrdiff_t write_some(int fd, const void* data, std::size_t len);
/// Test hook (stored_jk.cpp): called on the writing thread before every write of a StoredJK file with the file offset and
/// the length; returns how many bytes the disk takes (fewer than len: a short write, which is continued; 0: a full disk)
/// and may sleep, which counts as writing time. nullptr: off. GLOBAL, test-only.
using WriteHook = std::size_t (*)(std::uint64_t offset, std::size_t len);
void set_write_hook(WriteHook hook);
/// Test hook: task number `task` of the next create_streaming (counted over its windows) throws std::runtime_error
/// (once); < 0: off. GLOBAL, test-only.
void set_streaming_fault(long task);
}  // namespace drv::sjk

}  // namespace bite
