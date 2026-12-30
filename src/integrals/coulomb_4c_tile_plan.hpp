// Structural non-zeros of the Hermite expansion of small spherical shell pairs (internal header of the ket-batched
// four-centre kernels coulomb_4c_tile.cpp and coulomb_4c_tile_grad.cpp).
//
// The function pair r = (fa, fb) of a pair (la, lb) is a sum of cartesian products x^i y^j z^k (a) x^i' y^j' z^k' (b),
// and the Hermite expansion of such a product has only the components (t, u, v) <= (i + i', j + j', k + k'). nz(r) is
// the union over the monomials of the two harmonics: 3.7 of 10 components on average for a pp pair. The derivative of
// the expansion coefficients with respect to A - B at fixed P has the same support (the 1-D tables stay polynomials of
// degree <= i + i' in the Hermite order).
// Included inside the target region of an AVX2 copy (cmake/isa_avx2_tu.cpp.in): everything defined here is constexpr.
#pragma once
#include <cstddef>

#include "core/cpu_features.h"  // BITE_ISA_INTERNAL
#include "core/isa.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite.hpp"

namespace bite::kernel {

namespace {

// monomials (x, y, z powers) of the real solid harmonics in the library's order (math/cart2sph.hpp), l <= 3
struct Mono {
  int n;
  int e[3][3];
};
constexpr Mono sph_mono(int l, int f) noexcept {
  if (l == 0) return {1, {{0, 0, 0}, {}, {}}};
  if (l == 1) return f == 0 ? Mono{1, {{0, 1, 0}, {}, {}}} : f == 1 ? Mono{1, {{0, 0, 1}, {}, {}}} : Mono{1, {{1, 0, 0}, {}, {}}};
  if (l == 3) switch (f) {
      case 0: return {2, {{2, 1, 0}, {0, 3, 0}, {}}};
      case 1: return {1, {{1, 1, 1}, {}, {}}};
      case 2: return {3, {{0, 1, 2}, {2, 1, 0}, {0, 3, 0}}};
      case 3: return {3, {{0, 0, 3}, {2, 0, 1}, {0, 2, 1}}};
      case 4: return {3, {{1, 0, 2}, {3, 0, 0}, {1, 2, 0}}};
      case 5: return {2, {{2, 0, 1}, {0, 2, 1}, {}}};
      default: return {2, {{3, 0, 0}, {1, 2, 0}, {}}};
    }
  switch (f) {
    case 0: return {1, {{1, 1, 0}, {}, {}}};
    case 1: return {1, {{0, 1, 1}, {}, {}}};
    case 2: return {3, {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}};
    case 3: return {1, {{1, 0, 1}, {}, {}}};
    default: return {2, {{2, 0, 0}, {0, 2, 0}, {}}};
  }
}
/// is Hermite component (t, u, v) in the support of the function pair (fa, fb)?
constexpr bool pair_support(int la, int fa, int lb, int fb, int t, int u, int v) noexcept {
  const Mono a = sph_mono(la, fa), b = sph_mono(lb, fb);
  for (int i = 0; i < a.n; ++i)
    for (int j = 0; j < b.n; ++j)
      if (t <= a.e[i][0] + b.e[j][0] && u <= a.e[i][1] + b.e[j][1] && v <= a.e[i][2] + b.e[j][2]) return true;
  return false;
}

/// the elements (r, h in nz(r)) of a pair in row order
template <int kMaxNNZ, int kMaxRows>
struct PairSupport {
  int nr = 0, nnz = 0;
  int row[kMaxNNZ] = {}, box[kMaxNNZ] = {};               // function pair, box(L) index
  int t[kMaxNNZ] = {}, u[kMaxNNZ] = {}, v[kMaxNNZ] = {};  // Hermite component
  int beg[kMaxRows + 1] = {};
  constexpr PairSupport(int la, int lb) {
    nr = (2 * la + 1) * (2 * lb + 1);
    const int L = la + lb;
    for (int r = 0; r < nr; ++r) {
      beg[r] = nnz;
      int h = 0;
      for (int t1 = 0; t1 <= L; ++t1)
        for (int u1 = 0; u1 <= L - t1; ++u1)
          for (int v1 = 0; v1 <= L - t1 - u1; ++v1, ++h)
            if (pair_support(la, r / (2 * lb + 1), lb, r % (2 * lb + 1), t1, u1, v1)) {
              row[nnz] = r;
              box[nnz] = h;
              t[nnz] = t1;
              u[nnz] = u1;
              v[nnz] = v1;
              ++nnz;
            }
    }
    beg[nr] = nnz;
  }
};

}  // namespace

/// row stride of the lane arrays; not a power of two: rows off one L1 set
inline constexpr std::size_t kTileLdr = kTileLanes + 8;

// Steps of coulomb_4c_tile for classes with a pair of L = 3 (coulomb_4c_tile_l3.cpp); arguments as in coulomb_4c_tile.cpp.
BITE_ISA_BEGIN  // AVX2 copies in the inline namespace avx2 (core/isa.hpp)
/// one bra primitive: W[r][h'][s] += sum_{h in nz(r)} E[h][r] R[h + h'][s], s < nw; R rows kTileLdr apart
BITE_ISA_INTERNAL void tile_bra_l3(int la, int lb, int lk, std::size_t nw, const double* Rk, const double* Ek,
                                   std::size_t nrp, double* Wb, std::size_t ldw) noexcept;
/// one ket of np primitives: out[r][c] = sum_{l,h'} sg[h'] W[r][h'][l] E[l][h'][c]
BITE_ISA_INTERNAL void tile_ket_l3(int nr, int np, int nhk, const double* sg, const double* Wj, std::size_t ldw,
                                   const double* E, int nrp, std::size_t nc, double* out) noexcept;
BITE_ISA_END
}  // namespace bite::kernel
