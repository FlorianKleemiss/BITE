// Four-centre ERI blocks of one bra pair against the ket pairs of a tile (kernels.hpp, coulomb_4c_tile).
//
// Same integrals as coulomb_4c.cpp (McMurchie-Davidson on shell-pair data), other loop order: the SIMD lanes are the
// primitive pairs l of ALL kets j of the call, so Boys functions, R recursion, lane set-up and the first contraction
// run on full vectors, whatever the contraction of a single ket is.
//   1. lanes s = (j, l) of a block of kets; per bra primitive k: alpha = p q / (p + q), PC = P_k - Q_s,
//      scale = 2 pi^(5/2) / (p q sqrt(p + q)) * (scale of ket j); R~[n][k, s] = scale R_n(alpha, PC)
//      (md::hermite_r_batch_scaled; several k share a batch when the block has few lanes);
//   2. bra contraction, vectorised over s:  W[r][h'][s] = sum_k sum_{h in nz(r)} E_ab[k][h][r] R~[h + h'][k, s].
//      nz(r): the Hermite components that the output function pair r can have (a compile-time table: 3.7 of 10 for a
//      (pp| row), the other entries of E_ab are structural zeros);
//   3. per ket: out_j[r][c] = sum_{l, h'} (-1)^{|h'|} W[r][h'][(j, l)] E_cd[l][h'][c], vectorised over c.
// No primitive-quartet screening: the kernel of coulomb_4c drops contributions below 1e-18 of the largest one, which
// saves nothing here (a lane would only be masked).
// Every lane's arithmetic is independent of the other lanes, and step 3 sees the lanes of its own ket only: a block does
// not depend on which other kets are in the list, on their order or on the splitting into lane blocks.
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

#include "core/isa.hpp"
#include "integrals/coulomb_4c_small.hpp"  // the 4-wide register tiles
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"
#include "math/simd.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"
#include "md/hermite_scaled_batch.hpp"

namespace bite::kernel {

namespace {

using simd::vd;

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
constexpr int W = simd::width;

inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

// ---- structural non-zeros of E: spherical function pairs (fa, fb) of shells with l <= 2 ----------------------------
// monomials (x, y, z powers) of the real solid harmonics in the library's order (math/cart2sph.hpp)
struct Mono {
  int n;
  int e[3][3];
};
constexpr Mono sph_mono(int l, int f) noexcept {
  if (l == 0) return {1, {{0, 0, 0}, {}, {}}};
  if (l == 1) return f == 0 ? Mono{1, {{0, 1, 0}, {}, {}}} : f == 1 ? Mono{1, {{0, 0, 1}, {}, {}}} : Mono{1, {{1, 0, 0}, {}, {}}};
  switch (f) {
    case 0: return {1, {{1, 1, 0}, {}, {}}};
    case 1: return {1, {{0, 1, 1}, {}, {}}};
    case 2: return {3, {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}};
    case 3: return {1, {{1, 0, 1}, {}, {}}};
    default: return {2, {{2, 0, 0}, {0, 2, 0}, {}}};
  }
}

constexpr int kMaxNZ = 20;
template <int LA, int LB, int LK>
struct TilePlan {
  static constexpr int NR = (2 * LA + 1) * (2 * LB + 1), NHK = md::nherm(LK);
  int nz[NR] = {};
  int hb[NR][kMaxNZ] = {};        // box(LA + LB) index of the non-zero components of row r
  int idx[NR][NHK][kMaxNZ] = {};  // herm_index(h + h')
  constexpr TilePlan() {
    for (int fa = 0; fa <= 2 * LA; ++fa)
      for (int fb = 0; fb <= 2 * LB; ++fb) {
        const int r = fa * (2 * LB + 1) + fb;
        const Mono a = sph_mono(LA, fa), b = sph_mono(LB, fb);
        int n = 0, h = 0;
        for (int t = 0; t <= LA + LB; ++t)
          for (int u = 0; u <= LA + LB - t; ++u)
            for (int v = 0; v <= LA + LB - t - u; ++v, ++h) {
              bool on = false;
              for (int i = 0; i < a.n; ++i)
                for (int j = 0; j < b.n; ++j)
                  on = on || (t <= a.e[i][0] + b.e[j][0] && u <= a.e[i][1] + b.e[j][1] && v <= a.e[i][2] + b.e[j][2]);
              if (!on) continue;
              hb[r][n] = h;
              int h2 = 0;
              for (int t2 = 0; t2 <= LK; ++t2)
                for (int u2 = 0; u2 <= LK - t2; ++u2)
                  for (int v2 = 0; v2 <= LK - t2 - u2; ++v2, ++h2) idx[r][h2][n] = md::herm_index(t + t2, u + u2, v + v2);
              ++n;
            }
        nz[r] = n;
      }
  }
};
template <int LA, int LB, int LK>
inline constexpr TilePlan<LA, LB, LK> kPlan{};

// sign (-1)^{|h'|} of the box(LK) components
template <int LK>
struct KetSign {
  bool neg[md::nherm(LK)] = {};
  constexpr KetSign() {
    int h = 0;
    for (int t = 0; t <= LK; ++t)
      for (int u = 0; u <= LK - t; ++u)
        for (int v = 0; v <= LK - t - u; ++v, ++h) neg[h] = ((t + u + v) & 1) != 0;
  }
};
template <int LK>
inline constexpr KetSign<LK> kKetSign{};

// ---- step 2: one bra primitive, row r: W[h'][s] += sum_i E[hb_i][r] R[idx_i][s], s < nw (multiple of W) -----------
template <int LA, int LB, int LK, int R>
BITE_SIMD_INLINE void bra_row(std::size_t nw, const double* __restrict Rk, std::size_t ldr, const double* __restrict Ek,
                              std::size_t nrp, double* __restrict Wr, std::size_t ldw) noexcept {
  constexpr const TilePlan<LA, LB, LK>& P = kPlan<LA, LB, LK>;
  constexpr int NZ = P.nz[R], NHK = md::nherm(LK);
  vd e[NZ];
  BITE_UNROLL_FULL for (int i = 0; i < NZ; ++i) e[i] = simd::set1(Ek[sz(P.hb[R][i]) * nrp + sz(R)]);
  BITE_UNROLL_FULL for (int h2 = 0; h2 < NHK; ++h2) {
    const double* __restrict rp[NZ];
    BITE_UNROLL_FULL for (int i = 0; i < NZ; ++i) rp[i] = Rk + sz(P.idx[R][h2][i]) * ldr;
    double* __restrict w = Wr + sz(h2) * ldw;
    for (std::size_t s = 0; s < nw; s += sz(W)) {
      vd acc = simd::load(w + s);
      BITE_UNROLL_FULL for (int i = 0; i < NZ; ++i) acc = simd::fmadd(e[i], simd::load(rp[i] + s), acc);
      simd::store(w + s, acc);
    }
  }
}

template <int LA, int LB, int LK>
void bra_step(std::size_t nw, const double* Rk, std::size_t ldr, const double* Ek, std::size_t nrp, double* Wb,
              std::size_t ldw) noexcept {
  [&]<int... R>(std::integer_sequence<int, R...>) {
    (bra_row<LA, LB, LK, R>(nw, Rk, ldr, Ek, nrp, Wb + sz(R) * sz(md::nherm(LK)) * ldw, ldw), ...);
  }(std::make_integer_sequence<int, (2 * LA + 1) * (2 * LB + 1)>{});
}

// ---- step 3: rows [r0, r0 + CW) of one ket (lanes 0..c), 4 RW columns -------------------------------------------
template <int LK, int CW, int RW>
BITE_SIMD_INLINE void ket_tile(int c, const double* __restrict Wr, std::size_t ldw, const double* __restrict E,
                               std::size_t ncol, double* __restrict out) noexcept {
  constexpr int NHK = md::nherm(LK);
  constexpr const KetSign<LK>& S = kKetSign<LK>;
  T4 a[CW][RW];
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) a[x][q] = t4_zero();
  for (int l = 0; l < c; ++l) {
    BITE_UNROLL_FULL for (int h = 0; h < NHK; ++h) {
      T4 b[RW];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(E + ((sz(l) * sz(NHK) + sz(h)) * sz(RW) + sz(q)) * 4);
      BITE_UNROLL_FULL for (int x = 0; x < CW; ++x) {
        const double w = Wr[(sz(x) * sz(NHK) + sz(h)) * ldw + sz(l)];
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(S.neg[h] ? -w : w, b[q], a[x][q]);
      }
    }
  }
  BITE_UNROLL_FULL for (int x = 0; x < CW; ++x)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(out + sz(x) * ncol + 4 * sz(q), a[x][q]);
}

// all rows; ascending rows: the padding columns a row writes beyond ncol belong to later rows (or the block's slack)
template <int NR, int LK, int RW, int R0 = 0>
BITE_SIMD_INLINE void ket_rows(int c, const double* Wb, std::size_t ldw, const double* E, std::size_t ncol,
                               double* out) noexcept {
  if constexpr (R0 < NR) {
    constexpr int cap = RW == 1 ? 9 : RW == 2 ? 5 : 3;
    constexpr int nb = (NR + cap - 1) / cap, left = NR - R0;
    constexpr int cw = left < (NR + nb - 1) / nb ? left : (NR + nb - 1) / nb;
    ket_tile<LK, cw, RW>(c, Wb + sz(R0) * sz(md::nherm(LK)) * ldw, ldw, E, ncol, out + sz(R0) * ncol);
    ket_rows<NR, LK, RW, R0 + cw>(c, Wb, ldw, E, ncol, out);
  }
}
template <int NR, int LK>
void ket_step(int c, const double* Wb, std::size_t ldw, const double* E, int nrp, std::size_t ncol, double* out) noexcept {
  switch (nrp) {
    case 4: ket_rows<NR, LK, 1>(c, Wb, ldw, E, ncol, out); break;
    case 8: ket_rows<NR, LK, 2>(c, Wb, ldw, E, ncol, out); break;
    default: ket_rows<NR, LK, 3>(c, Wb, ldw, E, ncol, out); break;
  }
}

using BraFn = void (*)(std::size_t, const double*, std::size_t, const double*, std::size_t, double*, std::size_t) noexcept;
using KetFn = void (*)(int, const double*, std::size_t, const double*, int, std::size_t, double*) noexcept;

BraFn bra_fn(int la, int lb, int lk) noexcept {
  static constexpr BraFn t[3][3][3] = {
      {{&bra_step<0, 0, 0>, &bra_step<0, 0, 1>, &bra_step<0, 0, 2>},
       {&bra_step<0, 1, 0>, &bra_step<0, 1, 1>, &bra_step<0, 1, 2>},
       {&bra_step<0, 2, 0>, &bra_step<0, 2, 1>, &bra_step<0, 2, 2>}},
      {{&bra_step<1, 0, 0>, &bra_step<1, 0, 1>, &bra_step<1, 0, 2>},
       {&bra_step<1, 1, 0>, &bra_step<1, 1, 1>, &bra_step<1, 1, 2>},
       {}},
      {{&bra_step<2, 0, 0>, &bra_step<2, 0, 1>, &bra_step<2, 0, 2>}, {}, {}}};
  return t[la][lb][lk];
}
KetFn ket_fn(int nr, int lk) noexcept {
  static constexpr KetFn t[4][3] = {{&ket_step<1, 0>, &ket_step<1, 1>, &ket_step<1, 2>},
                                    {&ket_step<3, 0>, &ket_step<3, 1>, &ket_step<3, 2>},
                                    {&ket_step<5, 0>, &ket_step<5, 1>, &ket_step<5, 2>},
                                    {&ket_step<9, 0>, &ket_step<9, 1>, &ket_step<9, 2>}};
  return t[nr == 1 ? 0 : nr == 3 ? 1 : nr == 5 ? 2 : 3][lk];
}

void tile_core(const ShellPairData& ab, std::span<const TileKet> kets, double omega, Workspace& ws) {
  if (kets.empty()) return;
  const int LK = kets[0].cd->L, L = ab.L + LK, nP = ab.nprim, nr = ab.nrows;
  if (!coulomb_4c_tile_takes(ab)) throw std::invalid_argument("bite::kernel::coulomb_4c_tile: bra class not supported");
  for (const TileKet& t : kets)
    if (!coulomb_4c_tile_takes(*t.cd) || t.cd->L != LK)
      throw std::invalid_argument("bite::kernel::coulomb_4c_tile: ket class not supported");
  const int nR = md::nherm(L), nhk = md::nherm(LK);
  constexpr std::size_t kLanes = kTileLanes;
  constexpr std::size_t ldw = kLanes + 8, ldr = kLanes + 8;  // not a power of two: rows off one L1 set
  const std::size_t n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L), md::hermite_r_batch_scaled_scratch(L, kLanes)));
  Workspace::Scope scope(ws);
  double* base = ws.alloc(coulomb_4c_tile_workspace(ab.la, ab.lb, LK));
  double* q = base;  // per ket primitive: exponent, 1/(2q), centre, scale of the ket
  double* i2q = q + kLanes;
  double* Qx = i2q + kLanes;
  double* Qy = Qx + kLanes;
  double* Qz = Qy + kLanes;
  double* al = Qz + kLanes;  // lanes of an R batch
  double* px = al + kLanes;
  double* py = px + kLanes;
  double* pz = py + kLanes;
  double* sc = pz + kLanes;
  double* Rb = sc + kLanes;
  double* scratch = Rb + sz(nR) * ldr;
  double* Wb = scratch + n_scr;
  const BraFn fb = bra_fn(ab.la, ab.lb, LK);
  const KetFn fk = ket_fn(nr, LK);
  const std::size_t xstride = sz(ab.nherm) * sz(ab.nrows_pad);

  std::size_t j0 = 0;
  while (j0 < kets.size()) {
    // ---- a block of whole kets with at most kLanes primitives ----
    std::size_t j1 = j0, nl = 0;
    while (j1 < kets.size() && nl + sz(kets[j1].cd->nprim) <= kLanes) {
      const ShellPairData& Y = *kets[j1].cd;
      const double ks = kets[j1].scale * (4.0 * kTwoPi52);
      for (int l = 0; l < Y.nprim; ++l) {
        q[nl + sz(l)] = Y.p[l];
        i2q[nl + sz(l)] = Y.inv_2p[l] * ks;
        Qx[nl + sz(l)] = Y.Px[l];
        Qy[nl + sz(l)] = Y.Py[l];
        Qz[nl + sz(l)] = Y.Pz[l];
      }
      nl += sz(Y.nprim);
      ++j1;
    }
    const std::size_t nw = (nl + sz(W) - 1) / sz(W) * sz(W);
    for (std::size_t s = nl; s < nw; ++s) {  // padding lanes
      q[s] = 1.0;
      i2q[s] = Qx[s] = Qy[s] = Qz[s] = 0.0;
    }
    for (int r = 0; r < nr * nhk; ++r) std::fill_n(Wb + sz(r) * ldw, nw, 0.0);
    // ---- bra primitives, as many per R batch as fit ----
    const int kb = nw == 0 ? nP : static_cast<int>(std::max<std::size_t>(1, kLanes / nw));
    for (int k0 = 0; k0 < nP && nw > 0; k0 += kb) {
      const int k1 = std::min(nP, k0 + kb);
      std::size_t n = 0;
      for (int k = k0; k < k1; ++k, n += nw) {
        const vd p = simd::set1(ab.p[k]), ip = simd::set1(ab.inv_2p[k]);
        const vd x = simd::set1(ab.Px[k]), y = simd::set1(ab.Py[k]), z = simd::set1(ab.Pz[k]);
        for (std::size_t s = 0; s < nw; s += sz(W)) {
          const vd qv = simd::load(q + s);
          const vd t = simd::set1(1.0) / (p + qv);
          simd::store(al + n + s, p * qv * t);
          simd::store(sc + n + s, ip * simd::load(i2q + s) * simd::sqrt(t));
          simd::store(px + n + s, x - simd::load(Qx + s));
          simd::store(py + n + s, y - simd::load(Qy + s));
          simd::store(pz + n + s, z - simd::load(Qz + s));
        }
      }
      for (std::size_t s = n; s < r8(n); ++s) {
        al[s] = 1.0;
        px[s] = py[s] = pz[s] = sc[s] = 0.0;
      }
      if (omega == 0.0) {
        md::hermite_r_batch_scaled(L, n, al, px, py, pz, sc, Rb, ldr, scratch);
      } else {
        md::hermite_r_batch(L, n, al, px, py, pz, omega, Rb, ldr, scratch);
        for (int m = 0; m < nR; ++m) {
          double* __restrict r = Rb + sz(m) * ldr;
          for (std::size_t s = 0; s < n; ++s) r[s] *= sc[s];
        }
      }
      for (int k = k0; k < k1; ++k) fb(nw, Rb + sz(k - k0) * nw, ldr, ab.E + sz(k) * xstride, sz(ab.nrows_pad), Wb, ldw);
    }
    // ---- kets ----
    std::size_t s0 = 0;
    for (std::size_t j = j0; j < j1; ++j) {
      const ShellPairData& Y = *kets[j].cd;
      fk(Y.nprim, Wb + s0, ldw, Y.E, Y.nrows_pad, sz(Y.nrows), kets[j].out);
      s0 += sz(Y.nprim);
    }
    j0 = j1;
  }
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copy of the function below (core/isa.hpp)
void coulomb_4c_tile(const ShellPairData& ab, std::span<const TileKet> kets, double omega, Workspace& ws);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void coulomb_4c_tile(const ShellPairData& ab, std::span<const TileKet> kets, double omega, Workspace& ws) {
  BITE_ISA_TRY_AVX2(coulomb_4c_tile(ab, kets, omega, ws));
  tile_core(ab, kets, omega, ws);
}
BITE_ISA_END
}  // namespace bite::kernel
