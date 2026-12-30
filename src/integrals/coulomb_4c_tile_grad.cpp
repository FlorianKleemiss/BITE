// Nuclear gradient of weighted four-centre quartets, one bra pair against the ket pairs of a tile (deriv_kernels.hpp,
// coulomb_4c_tile_grad). Gradient counterpart of coulomb_4c_tile.cpp: the SIMD lanes are the primitive pairs of all kets.
//
// For ket j with weights w_j[r][c] (r, c: function pairs of ab and cd_j) the scalar
//   S_j = s_j sum_{k,l} sum_{r,h,h'} E_ab[k][h][r] R~_{h+h'}(k, l) G[r][h'][l],
//   G[r][h'][l] = (-1)^{|h'|} sum_c w_j[r][c] E_cd[l][h'][c],   R~ = 2 pi^(5/2) / (p q sqrt(p + q)) R(alpha, P_k - Q_l)
// is trilinear in E_ab, R~ and G, and its derivatives need no AO block at all. With a / p the exponent share of A,
//   dE_ab := dE_ab / d(A - B) at fixed P,    F_kl := dS / dP = sum_n Z_kl[n] R~_{n + 1_x},  Z_kl[h + h'] = sum_r E_ab G
//   dS/dA = sum_{k,l} [ (a_k / p_k) F_kl + sum_{r,h} dE_ab[k][h][r] V[r][h] ],   V[r][h] = sum_h' R~_{h+h'} G[r][h'][l]
//   dS/dA + dS/dB = sum_{k,l} F_kl
//   dS/dC = sum_l [ -(c_l / q_l) sum_k F_kl + sum_{r,h'} (-1)^{|h'|} I[r][h'][l] sum_c w[r][c] dE_cd[l][h'][c] ],
//   I[r][h'][l] = sum_k sum_h E_ab[k][h][r] R~_{h+h'}(k, l)      (the bra contraction of coulomb_4c_tile)
// and D by translational invariance. Z, V and I are the three partial contractions of one product, formed together in
// one pass over (r, h', h) per vector of lanes with the structural zeros of E left out (coulomb_4c_tile_plan.hpp).
// Every lane's arithmetic is independent of the other lanes and the sums over l run over one ket's lanes: the result of a
// ket does not depend on the other kets of the list. No primitive-quartet screening (as coulomb_4c_tile).
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

#include "core/isa.hpp"
#include "integrals/coulomb_4c_small.hpp"  // sz, the 4-wide register tiles
#include "integrals/coulomb_4c_tile_plan.hpp"
#include "integrals/deriv_kernels.hpp"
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
constexpr std::size_t kLanes = kTileLanes;
constexpr std::size_t kLd = kLanes + 8;  // row stride of all lane arrays (not a power of two: rows off one L1 set)

inline bool takes(const ShellPairData& d) noexcept { return coulomb_4c_tile_takes(d) && d.L <= kTileGradMaxL; }
inline std::size_t r8(std::size_t n) noexcept { return (n + 7) & ~std::size_t{7}; }

// ---- compact expansion: the elements (r, h in nz(r)) of a pair in row order -------------------------------------------
constexpr int kMaxNNZ = 36;    // of a pair (pp: 33), rounded up to a multiple of 4
using Support = PairSupport<kMaxNNZ, 9>;
template <int LA, int LB>
inline constexpr Support kSup{LA, LB};
constexpr const Support* kSupport[3][3] = {{&kSup<0, 0>, &kSup<0, 1>, &kSup<0, 2>}, {&kSup<1, 0>, &kSup<1, 1>, nullptr}, {&kSup<2, 0>, nullptr, nullptr}};
constexpr int pad4(int n) noexcept { return (n + 3) & ~3; }

// ---- the pass over one bra primitive -------------------------------------------------------------------------------
template <int LA, int LB, int LK>
struct GradPlan {
  static constexpr int NHK = md::nherm(LK), NZ = md::nherm(LA + LB + LK);
  int idx[NHK * kMaxNNZ] = {};  // [h'][i]: herm_index(h_i + h')
  int up[3][NZ] = {};          // herm_index(n + 1_x)
  constexpr GradPlan() {
    int h2 = 0;
    for (int t = 0; t <= LK; ++t)
      for (int u = 0; u <= LK - t; ++u)
        for (int v = 0; v <= LK - t - u; ++v, ++h2)
          for (int i = 0; i < kSup<LA, LB>.nnz; ++i)
            idx[h2 * kMaxNNZ + i] = md::herm_index(kSup<LA, LB>.t[i] + t, kSup<LA, LB>.u[i] + u, kSup<LA, LB>.v[i] + v);
    for (int t = 0; t <= LA + LB + LK; ++t)
      for (int u = 0; u <= LA + LB + LK - t; ++u)
        for (int v = 0; v <= LA + LB + LK - t - u; ++v) {
          const int n = md::herm_index(t, u, v);
          up[0][n] = md::herm_index(t + 1, u, v);
          up[1][n] = md::herm_index(t, u + 1, v);
          up[2][n] = md::herm_index(t, u, v + 1);
        }
  }
};
template <int LA, int LB, int LK>
inline constexpr GradPlan<LA, LB, LK> kGradPlan{};

/// one row with N non-zeros at lanes s..s+W: I += E R~, V = R~ G, Z += E G, g += dE V (id[h' * kMaxNNZ + i] =
/// herm_index(h' + h_i); one instantiation per count of non-zeros, so the code stays small)
template <int N, int NHK>
void grad_row(const double* __restrict Rk, const double* __restrict G, const double* __restrict E, std::size_t ne,
              const int* __restrict id, double* __restrict I, double* __restrict Z, vd* __restrict g) noexcept {
  vd e[N], v[N];
  BITE_UNROLL_FULL for (int i = 0; i < N; ++i) {
    e[i] = simd::set1(E[i]);
    v[i] = simd::set1(0.0);
  }
  for (int h = 0; h < NHK; ++h, id += kMaxNNZ) {
    const vd gh = simd::load(G + sz(h) * kLd);
    vd acc = simd::load(I + sz(h) * kLd);
    BITE_UNROLL_FULL for (int i = 0; i < N; ++i) {
      const std::size_t n = sz(id[i]);
      const vd rn = simd::load(Rk + n * kLd);
      acc = simd::fmadd(e[i], rn, acc);
      v[i] = simd::fmadd(rn, gh, v[i]);
      simd::store(Z + n * sz(W), simd::fmadd(e[i], gh, simd::load(Z + n * sz(W))));
    }
    simd::store(I + sz(h) * kLd, acc);
  }
  BITE_UNROLL_FULL for (int x = 0; x < 3; ++x)
    BITE_UNROLL_FULL for (int i = 0; i < N; ++i) g[x] = simd::fmadd(simd::set1(E[sz(x + 1) * ne + sz(i)]), v[i], g[x]);
}

/// one bra primitive, all lanes; gP[x][s] += F, gA[x][s] += share F + dE V
template <int LA, int LB, int LK>
void grad_step(std::size_t nw, const double* __restrict Rk, const double* __restrict G, const double* __restrict Ek,
               double share, double* __restrict I, double* __restrict gP, double* __restrict gA) noexcept {
  constexpr const GradPlan<LA, LB, LK>& P = kGradPlan<LA, LB, LK>;
  constexpr const Support& S = kSup<LA, LB>;
  constexpr int NZ = GradPlan<LA, LB, LK>::NZ, NHK = GradPlan<LA, LB, LK>::NHK;
  const vd sh = simd::set1(share);
  for (std::size_t s = 0; s < nw; s += sz(W)) {
    alignas(64) double Z[NZ * W];
    vd g[3];
    std::fill_n(Z, NZ * W, 0.0);
    BITE_UNROLL_FULL for (int x = 0; x < 3; ++x) g[x] = simd::set1(0.0);
    [&]<int... R>(std::integer_sequence<int, R...>) {
      (grad_row<S.beg[R + 1] - S.beg[R], NHK>(Rk + s, G + sz(R * NHK) * kLd + s, Ek + S.beg[R], sz(pad4(S.nnz)), P.idx + S.beg[R],
                                              I + sz(R * NHK) * kLd + s, Z, g),
       ...);
    }(std::make_integer_sequence<int, (2 * LA + 1) * (2 * LB + 1)>{});
    for (int x = 0; x < 3; ++x) {
      vd f = simd::set1(0.0);
      for (int n = 0; n < NZ; ++n) f = simd::fmadd(simd::load(Z + sz(n * W)), simd::load(Rk + sz(P.up[x][n]) * kLd + s), f);
      simd::store(gP + sz(x) * kLd + s, simd::load(gP + sz(x) * kLd + s) + f);
      simd::store(gA + sz(x) * kLd + s, simd::load(gA + sz(x) * kLd + s) + simd::fmadd(sh, f, g[x]));
    }
  }
}
using StepFn = void (*)(std::size_t, const double*, const double*, const double*, double, double*, double*, double*) noexcept;
template <int LA, int LB>
constexpr StepFn step_of(int lk) noexcept {
  return lk == 0 ? &grad_step<LA, LB, 0> : lk == 1 ? &grad_step<LA, LB, 1> : &grad_step<LA, LB, 2>;
}
StepFn step_fn(int la, int lb, int lk) noexcept {
  switch (3 * la + lb) {
    case 0: return step_of<0, 0>(lk);
    case 1: return step_of<0, 1>(lk);
    case 2: return step_of<0, 2>(lk);
    case 3: return step_of<1, 0>(lk);
    case 4: return step_of<1, 1>(lk);
    default: return step_of<2, 0>(lk);
  }
}

// ---- ket side ----------------------------------------------------------------------------------------------------------
/// G of one ket primitive as rows [h'][r]: sum_c w[c][r] E[c, h'], sign (-1)^{|h'|} folded into E by the caller
template <int RW>
void ket_density(const Support& S, const double* __restrict e, const double* __restrict sg, const double* __restrict w,
                 double* __restrict g, int nhk) noexcept {
  std::fill_n(g, sz(nhk) * 4 * sz(RW), 0.0);
  for (int c = 0; c < S.nr; ++c) {
    T4 wc[RW];
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) wc[q] = t4_load(w + sz(c * RW + q) * 4);
    for (int i = S.beg[c]; i < S.beg[c + 1]; ++i) {
      double* __restrict gh = g + sz(S.box[i] * RW) * 4;
      const double ei = sg[i] * e[i];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) {
        T4 t = t4_load(gh + 4 * q);
        t4_fma(ei, wc[q], t);
        t4_store(gh + 4 * q, t);
      }
    }
  }
}
/// out[x] += sum_{c, h', r} dE[x][c, h'] sign w[c][r] I[h'][r]
template <int RW>
void ket_force(const Support& S, const double* __restrict de, int ne, const double* __restrict sg, const double* __restrict w,
               const double* __restrict I, double* __restrict out) noexcept {
  double t[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < S.nr; ++c)
    for (int i = S.beg[c]; i < S.beg[c + 1]; ++i) {
      const double* __restrict wc = w + sz(c * RW) * 4;
      const double* __restrict ih = I + sz(S.box[i] * RW) * 4;
      double p = 0.0;
      if constexpr (W <= 4) {
        vd a = simd::load(wc) * simd::load(ih);
        BITE_UNROLL_FULL for (int y = 1; y < RW * 4 / W; ++y) a = simd::fmadd(simd::load(wc + y * W), simd::load(ih + y * W), a);
        p = sg[i] * simd::hsum(a);
      } else {
        for (int y = 0; y < 4 * RW; ++y) p += wc[y] * ih[y];
        p *= sg[i];
      }
      t[0] += de[i] * p;
      t[1] += de[ne + i] * p;
      t[2] += de[2 * ne + i] * p;
    }
  for (int x = 0; x < 3; ++x) out[x] += t[x];
}

/// lanes s..s+W of the rows [r][h'][s] <-> [lane][h'][r] (nrp values per h', the padding zero on the way back)
void to_lanes(int nr, int nhk, int nrp, const double* __restrict t, std::size_t ts, double* __restrict G) noexcept {
  for (int r0 = 0; r0 < nr; r0 += 4)
    for (int h = 0; h < nhk; ++h) {
      const double* rows[W];
      for (int l = 0; l < W; ++l) rows[l] = t + sz(l) * ts + sz(h * nrp + r0);
      vd o[4];
      simd::load4_transpose(rows, o);
      for (int c = 0; c < std::min(4, nr - r0); ++c) simd::store(G + sz((r0 + c) * nhk + h) * kLd, o[c]);
    }
}
void from_lanes(int nr, int nhk, int nrp, const double* __restrict I, double* __restrict t, std::size_t ts) noexcept {
  if constexpr (W == 4) {
    static constexpr double zero[4] = {0.0, 0.0, 0.0, 0.0};
    for (int r0 = 0; r0 < nr; r0 += 4)
      for (int h = 0; h < nhk; ++h) {
        const double* rows[4];
        for (int c = 0; c < 4; ++c) rows[c] = r0 + c < nr ? I + sz((r0 + c) * nhk + h) * kLd : zero;
        vd o[4];
        simd::load4_transpose(rows, o);
        for (int l = 0; l < 4; ++l) simd::store(t + sz(l) * ts + sz(h * nrp + r0), o[l]);
      }
  } else {
    for (int l = 0; l < W; ++l)
      for (int h = 0; h < nhk; ++h)
        for (int r = 0; r < nrp; ++r) t[sz(l) * ts + sz(h * nrp + r)] = r < nr ? I[sz(r * nhk + h) * kLd + sz(l)] : 0.0;
  }
}

void grad_core(const TileGradPair& ab, std::span<const TileGradKet> kets, double omega, Workspace& ws) {
  if (kets.empty()) return;
  const ShellPairData& X = *ab.base;
  const int LK = kets[0].cd->base->L, L = X.L + LK + 1, nP = X.nprim, nr = X.nrows, nrp = pad4(nr), rw = nrp / 4;
  if (!takes(X)) throw std::invalid_argument("bite::kernel::coulomb_4c_tile_grad: bra class not supported");
  for (const TileGradKet& t : kets)
    if (!takes(*t.cd->base) || t.cd->base->L != LK)
      throw std::invalid_argument("bite::kernel::coulomb_4c_tile_grad: ket class not supported");
  const int nR = md::nherm(L), nhk = md::nherm(LK), ng = nr * nhk;
  const std::size_t n_scr = r8(std::max(md::hermite_r_batch_scratch_size(L), md::hermite_r_batch_scaled_scratch(L, kLanes)));
  Workspace::Scope scope(ws);
  double* base = ws.alloc(10 * kLanes + sz(nR) * kLd + n_scr + (2 * sz(ng) + 6) * kLd + sz(W) * r8(sz(nhk * nrp)));
  double* q = base;  // per ket primitive: exponent, scale / (2q), centre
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
  double* scratch = Rb + sz(nR) * kLd;
  double* G = scratch + n_scr;  // [r][h'][s]
  double* I = G + sz(ng) * kLd;
  double* gP = I + sz(ng) * kLd;  // [3][s]
  double* gA = gP + 3 * kLd;
  double* t = gA + 3 * kLd;  // [lane][h'][nrp] of one vector of lanes
  const std::size_t ts = r8(sz(nhk * nrp));
  const StepFn step = step_fn(X.la, X.lb, LK);
  const std::size_t xne = sz(ab.ne);

  std::size_t j0 = 0;
  while (j0 < kets.size()) {
    // ---- a block of whole kets with at most kLanes primitives ----
    std::size_t j1 = j0, nl = 0;
    while (j1 < kets.size() && nl + sz(kets[j1].cd->base->nprim) <= kLanes) {
      const TileGradPair& K = *kets[j1].cd;
      const ShellPairData& Y = *K.base;
      const Support& S = *kSupport[Y.la][Y.lb];
      double sg[kMaxNNZ];
      for (int i = 0; i < S.nnz; ++i) sg[i] = ((S.t[i] + S.u[i] + S.v[i]) & 1) ? -1.0 : 1.0;
      const double ks = kets[j1].scale * (4.0 * kTwoPi52);
      for (int l = 0; l < Y.nprim; ++l, ++nl) {
        q[nl] = Y.p[l];
        i2q[nl] = Y.inv_2p[l] * ks;
        Qx[nl] = Y.Px[l];
        Qy[nl] = Y.Py[l];
        Qz[nl] = Y.Pz[l];
        const double* e = K.E + sz(l) * 4 * sz(K.ne);
        double* tl = t + (nl & sz(W - 1)) * ts;
        switch (rw) {
          case 1: ket_density<1>(S, e, sg, kets[j1].w, tl, nhk); break;
          case 2: ket_density<2>(S, e, sg, kets[j1].w, tl, nhk); break;
          default: ket_density<3>(S, e, sg, kets[j1].w, tl, nhk); break;
        }
        if (((nl + 1) & sz(W - 1)) == 0) to_lanes(nr, nhk, nrp, t, ts, G + (nl + 1 - sz(W)));
      }
      ++j1;
    }
    const std::size_t nw = (nl + sz(W) - 1) / sz(W) * sz(W);
    for (std::size_t s = nl; s < nw; ++s) {  // padding lanes
      q[s] = 1.0;
      i2q[s] = Qx[s] = Qy[s] = Qz[s] = 0.0;
      std::fill_n(t + (s & sz(W - 1)) * ts, ts, 0.0);
    }
    if (nw > nl) to_lanes(nr, nhk, nrp, t, ts, G + (nw - sz(W)));
    for (int r = 0; r < ng; ++r) std::fill_n(I + sz(r) * kLd, nw, 0.0);
    for (int x = 0; x < 6; ++x) std::fill_n(gP + sz(x) * kLd, nw, 0.0);
    // ---- bra primitives, as many per R batch as fit ----
    const int kb = nw == 0 ? nP : static_cast<int>(std::max<std::size_t>(1, kLanes / nw));
    for (int k0 = 0; k0 < nP && nw > 0; k0 += kb) {
      const int k1 = std::min(nP, k0 + kb);
      std::size_t n = 0;
      for (int k = k0; k < k1; ++k, n += nw) {
        const vd p = simd::set1(X.p[k]), ip = simd::set1(X.inv_2p[k]);
        const vd x = simd::set1(X.Px[k]), y = simd::set1(X.Py[k]), z = simd::set1(X.Pz[k]);
        for (std::size_t s = 0; s < nw; s += sz(W)) {
          const vd qv = simd::load(q + s);
          const vd u = simd::set1(1.0) / (p + qv);
          simd::store(al + n + s, p * qv * u);
          simd::store(sc + n + s, ip * simd::load(i2q + s) * simd::sqrt(u));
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
        md::hermite_r_batch_scaled(L, n, al, px, py, pz, sc, Rb, kLd, scratch);
      } else {
        md::hermite_r_batch(L, n, al, px, py, pz, omega, Rb, kLd, scratch);
        for (int m = 0; m < nR; ++m) {
          double* __restrict r = Rb + sz(m) * kLd;
          for (std::size_t s = 0; s < n; ++s) r[s] *= sc[s];
        }
      }
      for (int k = k0; k < k1; ++k) step(nw, Rb + sz(k - k0) * nw, G, ab.E + sz(k) * 4 * xne, ab.share[k], I, gP, gA);
    }
    // ---- sums over the lanes of each ket ----
    std::size_t s = 0;
    for (std::size_t j = j0; j < j1; ++j) {
      const TileGradPair& K = *kets[j].cd;
      const ShellPairData& Y = *K.base;
      const Support& S = *kSupport[Y.la][Y.lb];
      double sg[kMaxNNZ];
      for (int i = 0; i < S.nnz; ++i) sg[i] = ((S.t[i] + S.u[i] + S.v[i]) & 1) ? -1.0 : 1.0;
      double a[3] = {0.0, 0.0, 0.0}, p[3] = {0.0, 0.0, 0.0}, c[3] = {0.0, 0.0, 0.0};
      for (int l = 0; l < Y.nprim; ++l, ++s) {
        for (int x = 0; x < 3; ++x) {
          const double f = gP[sz(x) * kLd + s];
          a[x] += gA[sz(x) * kLd + s];
          p[x] += f;
          c[x] -= K.share[l] * f;
        }
        if ((s & sz(W - 1)) == 0) from_lanes(nr, nhk, nrp, I + s, t, ts);
        if (!kets[j].ket_force) continue;
        const double* tl = t + (s & sz(W - 1)) * ts;
        const double* de = K.E + (sz(l) * 4 + 1) * sz(K.ne);
        switch (rw) {
          case 1: ket_force<1>(S, de, K.ne, sg, kets[j].w, tl, c); break;
          case 2: ket_force<2>(S, de, K.ne, sg, kets[j].w, tl, c); break;
          default: ket_force<3>(S, de, K.ne, sg, kets[j].w, tl, c); break;
        }
      }
      double* o = kets[j].out;
      for (int x = 0; x < 3; ++x) {
        o[x] = a[x];
        o[3 + x] = p[x] - a[x];
        o[6 + x] = kets[j].ket_force ? c[x] : -p[x];
        o[9 + x] = kets[j].ket_force ? -(p[x] + c[x]) : 0.0;
      }
    }
    j0 = j1;
  }
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copy of the function below (core/isa.hpp)
void coulomb_4c_tile_grad(const TileGradPair& ab, std::span<const TileGradKet> kets, double omega, Workspace& ws);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void coulomb_4c_tile_grad(const TileGradPair& ab, std::span<const TileGradKet> kets, double omega, Workspace& ws) {
  BITE_ISA_TRY_AVX2(coulomb_4c_tile_grad(ab, kets, omega, ws));
  grad_core(ab, kets, omega, ws);
}
BITE_ISA_END

#if !defined(BITE_ISA_AVX2_TU)
TileGradPair make_tile_grad_pair(const DerivPair& d, Workspace& ws) {
  const ShellPairData& B = d.base;
  TileGradPair r;
  if (!takes(B)) return r;
  if (B.nprim > 0 && (!B.E || !d.da.E)) throw std::invalid_argument("bite::kernel::make_tile_grad_pair: pair lacks base or dA");
  const Support& S = *kSupport[B.la][B.lb];
  const int L = B.L, ne = pad4(S.nnz);
  double* E = ws.alloc(sz(B.nprim) * 4 * sz(ne) + 1);
  double* share = ws.alloc(sz(B.nprim) + 1);
  for (int k = 0; k < B.nprim; ++k) {
    const double f = d.a.exps[B.prim_a[k]] / B.p[k];
    share[k] = f;
    const double* e0 = B.E + sz(k) * sz(B.nherm) * sz(B.nrows_pad);
    const double* e1 = d.da.E + sz(k) * sz(d.da.nherm) * sz(d.da.nrows_pad);
    double* o = E + sz(k) * 4 * sz(ne);
    std::fill_n(o, 4 * ne, 0.0);
    for (int i = 0; i < S.nnz; ++i) {
      const int c[3] = {S.t[i], S.u[i], S.v[i]};
      const double* a = e1 + sz(md::box_index(L + 1, c[0], c[1], c[2])) * sz(d.da.nrows_pad);
      o[i] = e0[sz(S.box[i]) * sz(B.nrows_pad) + sz(S.row[i])];
      for (int x = 0; x < 3; ++x) {
        // dE/dA = (a / p) (shift of E by 1_x) + dE/d(A - B) at fixed P
        double v = a[x * S.nr + S.row[i]];
        if (c[x] > 0) {
          const double* m = e0 + sz(md::box_index(L, c[0] - (x == 0), c[1] - (x == 1), c[2] - (x == 2))) * sz(B.nrows_pad);
          v -= f * m[S.row[i]];
        }
        o[(x + 1) * ne + i] = v;
      }
    }
  }
  r.base = &B;
  r.share = share;
  r.E = E;
  r.ne = ne;
  return r;
}
#endif
}  // namespace bite::kernel
