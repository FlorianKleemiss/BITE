// Internal header of the four-centre ERI kernel (integrals/coulomb_4c.cpp): the 4-wide register tiles and the fused
// compile-time steps of the small-class path (both pairs with L <= kSmallL).
// Build time: the 64 + 8 step instantiations (each fully unrolled for its Hermite counts) are most of the work of
// compiling the kernel, so coulomb_4c.cpp does not instantiate them: it sees only the declarations below and takes
// their addresses for its dispatch table. The definitions (with BITE_C4_SMALL_DEFINE) are explicitly instantiated in
// four groups by integrals/coulomb_4c_small_x<LX>.cpp, which compile in parallel with the kernel (each has its own
// AVX2 copy: BITE_AVX2_DISPATCH_SOURCES in CMakeLists.txt). Grouped by the outer pair's L: all instantiations that
// share a tile helper (small_c_cols / small_d_rows depend on LX only) are in one translation unit, and then the
// machine code of every step is the same as when all of them were instantiated in coulomb_4c.cpp (compared
// instruction by instruction). A split by the inner pair's L gave the same arithmetic with other register
// assignments: clang's optimisation of a function depends on the other users of shared code in its module (so does
// any split of the LX = 3 group, the largest, which therefore bounds the compile time of these objects).
// Included inside the target region of an AVX2 copy (cmake/isa_avx2_tu.cpp.in): the helpers are internal, the step
// templates are declared and defined between BITE_ISA_BEGIN / BITE_ISA_END (namespace avx2 in a copy).
#pragma once
#include <cstddef>
#include <cstring>

#include "core/isa.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// ---- 4-wide tiles on top of math/simd.hpp ---------------------------------------------------------
#if BITE_SIMD_WIDTH <= 4
constexpr int kNV = 4 / simd::width;
struct T4 {
  simd::vd v[kNV];
};
BITE_SIMD_INLINE T4 t4_load(const double* p) noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::load(p + i * simd::width);
  return r;
}
BITE_SIMD_INLINE void t4_store(double* p, const T4& x) noexcept {
  for (int i = 0; i < kNV; ++i) simd::store(p + i * simd::width, x.v[i]);
}
BITE_SIMD_INLINE T4 t4_zero() noexcept {
  T4 r;
  for (int i = 0; i < kNV; ++i) r.v[i] = simd::set1(0.0);
  return r;
}
BITE_SIMD_INLINE void t4_fma(double a, const T4& b, T4& c) noexcept {
  const simd::vd va = simd::set1(a);
  for (int i = 0; i < kNV; ++i) c.v[i] = simd::fmadd(va, b.v[i], c.v[i]);
}
#else  // forced width 8: plain 4-wide arrays
struct T4 {
  double v[4];
};
inline T4 t4_load(const double* p) noexcept {
  T4 r;
  std::memcpy(r.v, p, sizeof r.v);
  return r;
}
inline void t4_store(double* p, const T4& x) noexcept { std::memcpy(p, x.v, sizeof x.v); }
inline T4 t4_zero() noexcept { return T4{{0.0, 0.0, 0.0, 0.0}}; }
inline void t4_fma(double a, const T4& b, T4& c) noexcept {
  for (int i = 0; i < 4; ++i) c.v[i] += a * b.v[i];
}
#endif

// row-block cap of the register tiles (see row_blocks in coulomb_4c.cpp)
template <int RW>
constexpr int kRowCap = RW == 1 ? 10 : 5;

// small classes: both pairs with L <= kSmallL (s, p, d, f pairs); the path is described with its definitions below
constexpr int kSmallL = 3;

using SmallStepFn = void (*)(int, const double*, std::size_t, const int*, const double*, std::size_t, int, int,
                             const double*, int, int, double*, double*);
using SmallStepS1Fn = void (*)(int, const double*, std::size_t, const double*, int, double*);

}  // namespace

// One outer primitive of a small class (DT: transposed accumulator) / of an s-type single-row inner pair (ys1); the
// instantiations for LX, LY <= kSmallL are in integrals/coulomb_4c_small_*.cpp.
BITE_ISA_BEGIN
template <int LX, int LY, bool Box, bool DT>
void small_step(int nl, const double* R, std::size_t ldr, const int* ls, const double* EY, std::size_t estride,
                int nrYp, int nrY, const double* EXk, int nrXp, int nrX, double* W, double* C) noexcept;
template <int LX, bool Box>
void small_step_s1(int nl, const double* R, std::size_t ldr, const double* __restrict EXk, int nrXp,
                   double* __restrict D) noexcept;
BITE_ISA_END

#ifdef BITE_C4_SMALL_DEFINE

namespace {

// ---- small classes: both pairs with L <= kSmallL (s, p, d, f pairs), compile-time Hermite sizes -----------
// Most quartets of def2-SVP / TZVP molecules have s / p / d pairs and a few primitive quartets each; for them the
// generic steps 3 and 4 were dominated by their bookkeeping (runtime index plans, row-block dispatch, segment
// lists), not by the FMAs. This path keeps the lanes, the screening, the batches and the R tables of the generic
// path and replaces steps 3 + 4 per outer primitive k by one fused step with compile-time Hermite counts:
//   W[h][j] = (-1)^{|h|} sum_{h' (outer), s (inner)} R[idx(h, h')][s] E_Y[l_s][h'][j]      (gemm1's order)
//   C[i][j] += sum_h E_X[k][h][i] W[h][j]                                                    (k, then h)
// Every element is accumulated in the same sequence of FMAs as gemm1 / gemm_seg (fma(a, b, c) == fma(b, a, c), and
// zero-initialised C equals the first non-accumulating GEMM), so the results are bit-identical to the generic path.
// s-type single-row inner pairs (ys1): W[h] = sgn[h] sum_s R[idx(h)][s], D[i] += sum_h W[h] E_X[k][h][i] as before.

template <int LX, int LY>
struct SmallPlan {
  static constexpr int NHX = md::nherm(LX), NHY = md::nherm(LY);
  int idx[NHX][NHY] = {};   // herm_index layout (SIMD batch R)
  int idxb[NHX][NHY] = {};  // box(LX + LY) layout (scalar R path)
  bool neg[NHX] = {};       // (-1)^{|h|} == -1
  constexpr SmallPlan() {
    int h = 0;
    for (int t = 0; t <= LX; ++t)
      for (int u = 0; u <= LX - t; ++u)
        for (int v = 0; v <= LX - t - u; ++v, ++h) {
          neg[h] = ((t + u + v) & 1) != 0;
          int h2 = 0;
          for (int t2 = 0; t2 <= LY; ++t2)
            for (int u2 = 0; u2 <= LY - t2; ++u2)
              for (int v2 = 0; v2 <= LY - t2 - u2; ++v2, ++h2) {
                idx[h][h2] = md::herm_index(t + t2, u + u2, v + v2);
                idxb[h][h2] = md::box_index(LX + LY, t + t2, u + u2, v + v2);
              }
        }
  }
};
template <int LX, int LY>
inline constexpr SmallPlan<LX, LY> kSmallPlan{};

// W rows [H0, H0 + CW), columns [j0, j0 + 4 RW): the arithmetic of gemm1_tile with compile-time counts and indices
template <int LX, int LY, bool Box, int H0, int CW, int RW>
BITE_SIMD_INLINE void small_w_tile(int nl, const double* __restrict R, std::size_t ldr, const int* __restrict ls,
                                   const double* __restrict EY, std::size_t estride, std::size_t nrp, std::size_t j0,
                                   double* __restrict W) noexcept {
  constexpr const SmallPlan<LX, LY>& P = kSmallPlan<LX, LY>;
  constexpr int NHY = md::nherm(LY);
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) c[x][q] = t4_zero();
  BITE_UNROLL_FULL for (int h2 = 0; h2 < NHY; ++h2) {
    const double* __restrict rx[CW];
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
      rx[x] = R + sz(Box ? P.idxb[H0 + x][h2] : P.idx[H0 + x][h2]) * ldr;
    const double* __restrict Bh = EY + sz(h2) * nrp + j0;
    for (int s = 0; s < nl; ++s) {
      const double* __restrict B = Bh + sz(ls[s]) * estride;
      T4 b[RW];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(B + 4 * sz(q));
      BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
        const double a = rx[x][s];
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, b[q], c[x][q]);
      }
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
    if constexpr (true) {
      if (P.neg[H0 + x]) {
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) {
          T4 z = t4_zero();
          t4_fma(-1.0, c[x][q], z);
          c[x][q] = z;
        }
      }
    }
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(W + sz(H0 + x) * nrp + j0 + 4 * sz(q), c[x][q]);
  }
}

// all W rows for one column block: near-equal row blocks of at most kRowCap<RW> (compile time; any blocking gives
// the same bits)
template <int LX, int LY, bool Box, int RW, int B = 0, int H0 = 0>
BITE_SIMD_INLINE void small_w_cols(int nl, const double* R, std::size_t ldr, const int* ls, const double* EY,
                                   std::size_t estride, std::size_t nrp, std::size_t j0, double* W) noexcept {
  constexpr int M = md::nherm(LX), cap = kRowCap<RW>, nb = (M + cap - 1) / cap;
  if constexpr (B < nb) {
    constexpr int h = (M - H0 + (nb - B) - 1) / (nb - B);
    small_w_tile<LX, LY, Box, H0, h, RW>(nl, R, ldr, ls, EY, estride, nrp, j0, W);
    small_w_cols<LX, LY, Box, RW, B + 1, H0 + h>(nl, R, ldr, ls, EY, estride, nrp, j0, W);
  }
}

// C rows [i0, i0 + CW), columns [j0, j0 + 4 RW) += sum_h E_X[k][h][i] W[h][j]
template <int NHX, int CW, int RW>
BITE_SIMD_INLINE void small_c_tile(const double* __restrict EXk, std::size_t nrXp, std::size_t i0,
                                   const double* __restrict W, std::size_t nrp, std::size_t j0,
                                   double* __restrict C) noexcept {
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) c[x][q] = t4_load(C + (i0 + sz(x)) * nrp + j0 + 4 * sz(q));
  BITE_UNROLL_FULL for (int h = 0; h < NHX; ++h) {
    T4 b[RW];
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(W + sz(h) * nrp + j0 + 4 * sz(q));
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
      const double a = EXk[sz(h) * nrXp + i0 + sz(x)];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, b[q], c[x][q]);
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(C + (i0 + sz(x)) * nrp + j0 + 4 * sz(q), c[x][q]);
}

template <int NHX, int RW>
BITE_SIMD_INLINE void small_c_cols(const double* EXk, std::size_t nrXp, int nrX, const double* W, std::size_t nrp,
                                   std::size_t j0, double* C) noexcept {
  constexpr int cap = RW == 1 ? 8 : 4;
  int i0 = 0;
  for (; i0 + cap <= nrX; i0 += cap) small_c_tile<NHX, cap, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C);
  switch (nrX - i0) {
    case 1: small_c_tile<NHX, 1, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 2: small_c_tile<NHX, 2, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 3: small_c_tile<NHX, 3, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 4: small_c_tile<NHX, 4, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 5: if constexpr (cap > 5) small_c_tile<NHX, 5, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 6: if constexpr (cap > 6) small_c_tile<NHX, 6, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    case 7: if constexpr (cap > 7) small_c_tile<NHX, 7, RW>(EXk, nrXp, sz(i0), W, nrp, j0, C); break;
    default: break;
  }
}

// transposed accumulation D[j][i] (rows j of the inner pair, stride nrXp): rows [j0, j0 + CW), columns
// [i0, i0 + 4 RW) += sum_h W[h][j] E_X[k][h][i]  (the same FMA chain per element as C, operands swapped)
template <int NHX, int CW, int RW>
BITE_SIMD_INLINE void small_d_tile(const double* __restrict EXk, std::size_t nrXp, std::size_t i0,
                                   const double* __restrict W, std::size_t nrp, std::size_t j0,
                                   double* __restrict D) noexcept {
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) c[x][q] = t4_load(D + (j0 + sz(x)) * nrXp + i0 + 4 * sz(q));
  BITE_UNROLL_FULL for (int h = 0; h < NHX; ++h) {
    T4 b[RW];
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(EXk + sz(h) * nrXp + i0 + 4 * sz(q));
    BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
      const double a = W[sz(h) * nrp + j0 + sz(x)];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, b[q], c[x][q]);
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(D + (j0 + sz(x)) * nrXp + i0 + 4 * sz(q), c[x][q]);
}

template <int NHX, int RW>
BITE_SIMD_INLINE void small_d_rows(const double* EXk, std::size_t nrXp, std::size_t i0, const double* W,
                                   std::size_t nrp, int nrY, double* D) noexcept {
  constexpr int cap = RW == 1 ? 8 : 4;
  int j0 = 0;
  for (; j0 + cap <= nrY; j0 += cap) small_d_tile<NHX, cap, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D);
  switch (nrY - j0) {
    case 1: small_d_tile<NHX, 1, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 2: small_d_tile<NHX, 2, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 3: small_d_tile<NHX, 3, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 4: small_d_tile<NHX, 4, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 5: if constexpr (cap > 5) small_d_tile<NHX, 5, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 6: if constexpr (cap > 6) small_d_tile<NHX, 6, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    case 7: if constexpr (cap > 7) small_d_tile<NHX, 7, RW>(EXk, nrXp, i0, W, nrp, sz(j0), D); break;
    default: break;
  }
}
}  // namespace

BITE_ISA_BEGIN
// One outer primitive (lanes R[.][0..nl), inner primitives ls): W, then C += E_X[k]^T W (C: [nrX][nrYp]) or, DT,
// D += W^T E_X[k] (D: [nrY][nrXp], the output layout when the outer pair is the ket).
template <int LX, int LY, bool Box, bool DT>
void small_step(int nl, const double* R, std::size_t ldr, const int* ls, const double* EY, std::size_t estride,
                int nrYp, int nrY, const double* EXk, int nrXp, int nrX, double* W, double* C) noexcept {
  constexpr int NHX = md::nherm(LX);
  const std::size_t nrp = sz(nrYp);
  const int n8 = nrYp & ~7;
  for (int j0 = 0; j0 < n8; j0 += 8) small_w_cols<LX, LY, Box, 2>(nl, R, ldr, ls, EY, estride, nrp, sz(j0), W);
  if (n8 < nrYp) small_w_cols<LX, LY, Box, 1>(nl, R, ldr, ls, EY, estride, nrp, sz(n8), W);
  if constexpr (DT) {
    const int m8 = nrXp & ~7;
    for (int i0 = 0; i0 < m8; i0 += 8) small_d_rows<NHX, 2>(EXk, sz(nrXp), sz(i0), W, nrp, nrY, C);
    if (m8 < nrXp) small_d_rows<NHX, 1>(EXk, sz(nrXp), sz(m8), W, nrp, nrY, C);
  } else {
    (void)nrY;
    for (int j0 = 0; j0 < n8; j0 += 8) small_c_cols<NHX, 2>(EXk, sz(nrXp), nrX, W, nrp, sz(j0), C);
    if (n8 < nrYp) small_c_cols<NHX, 1>(EXk, sz(nrXp), nrX, W, nrp, sz(n8), C);
  }
}

// ys1 (inner pair s-type, one row; E_Y folded into the lane scale): D[i] += sum_h W[h] E_X[k][h][i], i < nrXp
template <int LX, bool Box>
void small_step_s1(int nl, const double* R, std::size_t ldr, const double* __restrict EXk, int nrXp,
                   double* __restrict D) noexcept {
  constexpr const SmallPlan<LX, 0>& P = kSmallPlan<LX, 0>;
  constexpr int NHX = md::nherm(LX);
  double w[NHX];
  BITE_UNROLL_FULL for (int h = 0; h < NHX; ++h) {
    const double* __restrict r = R + sz(Box ? P.idxb[h][0] : P.idx[h][0]) * ldr;
    double acc = 0.0;
    for (int s = 0; s < nl; ++s) acc += r[s];
    w[h] = (P.neg[h] ? -1.0 : 1.0) * acc;
  }
  int i0 = 0;
  for (; i0 + 8 <= nrXp; i0 += 8) {
    T4 d0 = t4_load(D + i0), d1 = t4_load(D + i0 + 4);
    BITE_UNROLL_FULL for (int h = 0; h < NHX; ++h) {
      t4_fma(w[h], t4_load(EXk + sz(h) * sz(nrXp) + sz(i0)), d0);
      t4_fma(w[h], t4_load(EXk + sz(h) * sz(nrXp) + sz(i0) + 4), d1);
    }
    t4_store(D + i0, d0);
    t4_store(D + i0 + 4, d1);
  }
  for (; i0 < nrXp; i0 += 4) {
    T4 d0 = t4_load(D + i0);
    BITE_UNROLL_FULL for (int h = 0; h < NHX; ++h) t4_fma(w[h], t4_load(EXk + sz(h) * sz(nrXp) + sz(i0)), d0);
    t4_store(D + i0, d0);
  }
}
BITE_ISA_END

// explicit instantiations (inside BITE_ISA_BEGIN / BITE_ISA_END of namespace bite::kernel): both orientations (DT)
#define BITE_C4_SMALL_STEP_ARGS                                                                                   \
  int, const double*, std::size_t, const int*, const double*, std::size_t, int, int, const double*, int, int, double*, \
      double*
#define BITE_C4_SMALL_INSTANTIATE(LX, LY, BOX)                                    \
  template void small_step<LX, LY, BOX, false>(BITE_C4_SMALL_STEP_ARGS) noexcept; \
  template void small_step<LX, LY, BOX, true>(BITE_C4_SMALL_STEP_ARGS) noexcept;
#define BITE_C4_SMALL_INSTANTIATE_S1(LX)                                                                          \
  template void small_step_s1<LX, false>(int, const double*, std::size_t, const double*, int, double*) noexcept; \
  template void small_step_s1<LX, true>(int, const double*, std::size_t, const double*, int, double*) noexcept;

#endif  // BITE_C4_SMALL_DEFINE

}  // namespace bite::kernel
