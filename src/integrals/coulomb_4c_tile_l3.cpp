// Steps 2 and 3 of coulomb_4c_tile (coulomb_4c_tile.cpp) for the classes with a pair of L = 3, with run-time Hermite
// counts. A translation unit of its own for the build time only.
#include <algorithm>
#include <cstddef>

#include "core/isa.hpp"
#include "integrals/coulomb_4c_small.hpp"  // the 4-wide register tiles
#include "integrals/coulomb_4c_tile_plan.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"

namespace bite::kernel {

namespace {

using simd::vd;
constexpr int W = simd::width;

// One instantiation per tile shape instead of one per class: the classes are many and
// their loops long, so the fixed counts of coulomb_4c_tile.cpp would buy little for their compile time.
using Support3 = PairSupport<144, 15>;
template <int LA, int LB>
inline constexpr Support3 kSup3{LA, LB};
/// [i][h']: kTileLdr herm_index(h_i + h') (the row of the R table) of the elements i of the support, h' in box(LK)
template <int LA, int LB, int LK>
struct Index3 {
  unsigned short idx[kSup3<LA, LB>.nnz * md::nherm(LK)] = {};
  constexpr Index3() {
    static_assert(md::nherm(6) * static_cast<int>(kTileLdr) <= 65535);
    int o = 0;
    for (int i = 0; i < kSup3<LA, LB>.nnz; ++i)
      for (int t = 0; t <= LK; ++t)
        for (int u = 0; u <= LK - t; ++u)
          for (int v = 0; v <= LK - t - u; ++v)
            idx[o++] = static_cast<unsigned short>(static_cast<int>(kTileLdr) * md::herm_index(kSup3<LA, LB>.t[i] + t, kSup3<LA, LB>.u[i] + u, kSup3<LA, LB>.v[i] + v));
  }
};
template <int LA, int LB, int LK>
inline constexpr Index3<LA, LB, LK> kIndex3{};
struct Bra3 {
  const Support3* sup = nullptr;
  const unsigned short* idx = nullptr;
};
template <int LA, int LB>
constexpr Bra3 bra3_of(int lk) noexcept {
  constexpr const unsigned short* t[4] = {kIndex3<LA, LB, 0>.idx, kIndex3<LA, LB, 1>.idx, kIndex3<LA, LB, 2>.idx, kIndex3<LA, LB, 3>.idx};
  return {&kSup3<LA, LB>, t[lk]};
}
Bra3 bra3(int la, int lb, int lk) noexcept {
  switch (4 * la + lb) {
    case 0: return bra3_of<0, 0>(lk);
    case 1: return bra3_of<0, 1>(lk);
    case 2: return bra3_of<0, 2>(lk);
    case 3: return bra3_of<0, 3>(lk);
    case 4: return bra3_of<1, 0>(lk);
    case 5: return bra3_of<1, 1>(lk);
    case 6: return bra3_of<1, 2>(lk);
    case 8: return bra3_of<2, 0>(lk);
    case 9: return bra3_of<2, 1>(lk);
    default: return bra3_of<3, 0>(lk);
  }
}
/// W[h'][s] += sum_{i < n} e[i] R[idx[i][h']][s] for H rows h' and V vectors of lanes
template <int H, int V>
BITE_SIMD_INLINE void bra_tile3(int n, int nhk, const double* __restrict R, const double* __restrict e, const unsigned short* __restrict id,
                                double* __restrict w, std::size_t ldw) noexcept {
  vd a[H][V];
  BITE_UNROLL_FULL for (int h = 0; h < H; ++h)
    BITE_UNROLL_FULL for (int v = 0; v < V; ++v) a[h][v] = simd::load(w + sz(h) * ldw + v * W);
  for (int i = 0; i < n; ++i, id += nhk) {
    const vd ei = simd::set1(e[i]);
    BITE_UNROLL_FULL for (int h = 0; h < H; ++h) {
      const double* __restrict r = R + id[h];
      BITE_UNROLL_FULL for (int v = 0; v < V; ++v) a[h][v] = simd::fmadd(ei, simd::load(r + v * W), a[h][v]);
    }
  }
  BITE_UNROLL_FULL for (int h = 0; h < H; ++h)
    BITE_UNROLL_FULL for (int v = 0; v < V; ++v) simd::store(w + sz(h) * ldw + v * W, a[h][v]);
}
template <int V>
void bra_cols3(const Support3& S, int nhk, const double* R, const double* e, const unsigned short* idx, double* w,
               std::size_t ldw) noexcept {
  for (int r = 0; r < S.nr; ++r, w += sz(nhk) * ldw) {
    const int i0 = S.beg[r], n = S.beg[r + 1] - i0;
    const unsigned short* id = idx + i0 * nhk;
    int h = 0;
    for (; h + 2 <= nhk; h += 2) bra_tile3<2, V>(n, nhk, R, e + i0, id + h, w + sz(h) * ldw, ldw);
    if (h < nhk) bra_tile3<1, V>(n, nhk, R, e + i0, id + h, w + sz(h) * ldw, ldw);
  }
}
void bra_step3(const Bra3& b, std::size_t nw, int nhk, const double* Rk, const double* Ek, std::size_t nrp, double* Wb,
               std::size_t ldw) noexcept {
  const Support3& S = *b.sup;
  double e[144];
  for (int i = 0; i < S.nnz; ++i) e[i] = Ek[sz(S.box[i]) * nrp + sz(S.row[i])];
  std::size_t s = 0;
  for (; s + 4 * sz(W) <= nw; s += 4 * sz(W)) bra_cols3<4>(S, nhk, Rk + s, e, b.idx, Wb + s, ldw);
  switch ((nw - s) / sz(W)) {
    case 1: bra_cols3<1>(S, nhk, Rk + s, e, b.idx, Wb + s, ldw); break;
    case 2: bra_cols3<2>(S, nhk, Rk + s, e, b.idx, Wb + s, ldw); break;
    case 3: bra_cols3<3>(S, nhk, Rk + s, e, b.idx, Wb + s, ldw); break;
    default: break;
  }
}

/// CW rows of one ket, 4 RW columns
template <int CW, int RW>
void ket_tile3(int c, int nhk, const double* __restrict sg, const double* __restrict Wr, std::size_t ldw, const double* __restrict E,
               std::size_t ncol, double* __restrict out) noexcept {
  T4 a[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) a[x][q] = t4_zero();
  for (int l = 0; l < c; ++l)
    for (int h = 0; h < nhk; ++h, E += 4 * RW) {
      T4 b[RW];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(E + 4 * q);
      BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
        const double w = sg[h] * Wr[(sz(x) * sz(nhk) + sz(h)) * ldw + sz(l)];
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(w, b[q], a[x][q]);
      }
    }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(out + sz(x) * ncol + 4 * sz(q), a[x][q]);
}
/// all rows, ascending (padding columns: as ket_rows)
template <int RW>
void ket_rows3(int nr, int c, int nhk, const double* sg, const double* Wb, std::size_t ldw, const double* E, std::size_t ncol,
               double* out) noexcept {
  constexpr int cap = RW == 1 ? 8 : RW == 2 ? 5 : RW == 3 ? 3 : 2;
  for (int r = 0; r < nr;) {
    const double* w = Wb + sz(r) * sz(nhk) * ldw;
    double* o = out + sz(r) * ncol;
    const int n = std::min(cap, nr - r);
    switch (n) {
      case 1: ket_tile3<1, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 2: ket_tile3<2, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 3: if constexpr (cap >= 3) ket_tile3<3, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 4: if constexpr (cap >= 4) ket_tile3<4, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 5: if constexpr (cap >= 5) ket_tile3<5, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 6: if constexpr (cap >= 6) ket_tile3<6, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      case 7: if constexpr (cap >= 7) ket_tile3<7, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
      default: if constexpr (cap >= 8) ket_tile3<8, RW>(c, nhk, sg, w, ldw, E, ncol, o); break;
    }
    r += n;
  }
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies of the functions below (core/isa.hpp)
BITE_ISA_INTERNAL void tile_bra_l3(int la, int lb, int lk, std::size_t nw, const double* Rk, const double* Ek,
                                   std::size_t nrp, double* Wb, std::size_t ldw) noexcept;
BITE_ISA_INTERNAL void tile_ket_l3(int nr, int np, int nhk, const double* sg, const double* Wj, std::size_t ldw,
                                   const double* E, int nrp, std::size_t nc, double* out) noexcept;
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void tile_bra_l3(int la, int lb, int lk, std::size_t nw, const double* Rk, const double* Ek, std::size_t nrp, double* Wb,
                 std::size_t ldw) noexcept {
  bra_step3(bra3(la, lb, lk), nw, md::nherm(lk), Rk, Ek, nrp, Wb, ldw);
}
void tile_ket_l3(int nr, int np, int nhk, const double* sg, const double* Wj, std::size_t ldw, const double* E, int nrp,
                 std::size_t nc, double* out) noexcept {
  switch (nrp) {
    case 4: ket_rows3<1>(nr, np, nhk, sg, Wj, ldw, E, nc, out); break;
    case 8: ket_rows3<2>(nr, np, nhk, sg, Wj, ldw, E, nc, out); break;
    case 12: ket_rows3<3>(nr, np, nhk, sg, Wj, ldw, E, nc, out); break;
    default: ket_rows3<4>(nr, np, nhk, sg, Wj, ldw, E, nc, out); break;
  }
}
BITE_ISA_END
}  // namespace bite::kernel
