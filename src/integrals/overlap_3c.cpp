// Three-centre overlap  int a(r) b(r) c(r) dr  by Gauss-Hermite quadrature about the combined centre.
//
// Formulation (per primitive triple (a, A), (b, B), (c, C); 1-D, the 3-D integral is the product of
// the x, y and z factors):
//   * The product of the three Gaussians is one Gaussian:
//         exp(-a x_A^2 - b x_B^2 - c x_C^2) = exp(-alpha X_PC^2) exp(-mu X_AB^2) exp(-s (x - W)^2),
//     s = a + b + c, p = a + b, P = (aA + bB)/p, alpha = p c / s, W = (p P + c C)/s,
//     W - A = (p (P-A) + c (C-A))/s,  W - B = (p (P-B) + c (C-B))/s,  W - C = p (P-C)/s
//     (centre DIFFERENCES only; P - A, P - B from the pair data, P - C = (P-A) + (A-C)).
//   * The polynomial factor q(x) = (x-A)^i (x-B)^j (x-C)^k has degree i+j+k <= L = la+lb+lc, so the
//     N = L/2 + 1 point Gauss-Hermite rule is EXACT:
//         S_{ijk} = sqrt(pi/s) sum_n w_n (dA + u_n)^i (dB + u_n)^j (dC + u_n)^k,   u_n = r_n / sqrt(s),
//     dA = W - A etc. Every term is a product of directly evaluated factors: there is no recursion
//     and no expansion about another centre, so the only cancellation is the integrand's own sign
//     change (the result is accurate relative to int |q| exp(..), the natural scale).
//   * int a b c = K_ab exp(-alpha |PC|^2) (pi/s)^(3/2) prod_d S^d; the scalar prefactor and (segmented
//     shells) the contraction coefficients are folded into the x table.
// Why not McMurchie-Davidson: the earlier formulation  sum_t E_t^{ij} sum_t' F_t'^k f_{t+t'}(X_PC)  (pair
// Hermite expansion at P times Hermite derivatives f_n of the overlap Gaussian) has terms that grow
// like |X_PB|^j (2 alpha X)^n and cancel; on random diffuse / tight high-l triples it lost up to
// 2.6e-10 relative to the block maximum ((7,7,0)), 6e-12 on a (0,0,10) triple with an exponent ratio
// of 1e5. tests/unit/test_overlap_3c_accuracy.cpp holds these cases with exact reference values.
//
// Implementation:
//   * pass 1 (SIMD over the primitive pairs of the pair data): geometry dA, dB, dC, sigma = s^-1/2,
//     the prefactor and a size estimate of every primitive triple, stored as SoA records;
//   * screening: triples whose estimate is below 1e-20 of the largest one of the block are skipped
//     (estimate: wmax |coef_c| K exp(-alpha|PC|^2) (pi/s)^(3/2) times a bound of the polynomial
//     factor). No absolute cut: tiny but non-zero blocks keep full relative accuracy;
//   * pass 2 (SIMD over the surviving triples, W per batch): the three 1-D tables of W triples at
//     once (lanes = triples), the cartesian products accumulated per lane, one horizontal sum per
//     block element at the end (fixed lane order: deterministic);
//   * spherical output: the l = 0 / l = 1 cart->sph maps are a factor and a permutation, folded into
//     the prefactor and the component order; only indices with l >= 2 are transformed (once per
//     contracted block).
#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
#include <utility>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "core/isa.hpp"
#include "integrals/kernels.hpp"
#include "integrals/overlap_pair.hpp"
#include "integrals/simd_exp.hpp"
#include "math/cart2sph.hpp"
#include "math/simd.hpp"

namespace bite::kernel {

namespace {

using simd::vd;
constexpr int W = simd::width;
constexpr int kMaxL = 10;
constexpr double kPi = 3.14159265358979323846;
constexpr double kTripleThreshold = 1e-20;
// per-lane accumulators are used while Kall * nblk * W stays below this many doubles
constexpr std::size_t kLaneAccMax = std::size_t{1} << 17;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("bite::kernel: shell angular momentum outside [0, 10]");
}

inline vd vipow(vd a, int n) noexcept {
  vd r = simd::set1(1.0);
  for (int i = 0; i < n; ++i) r = r * a;
  return r;
}

// Paired nodes (as one_body_gh.cpp): the rule is symmetric, every factor (d + u)^k = E + Ou (Ou = u O, the odd
// part) and a node pair +-u contributes 2 w * (even part of the product), formed from the parts; the odd powers of
// dA, dB, dC are then carried explicitly instead of cancelling between the nodes +u and -u (for an odd total
// power and sqrt(s) |dA|, |dB|, |dC| << 1 the plain node sum lost accuracy like 1e-16 / (sqrt(s) d): W52 Q33
// audit F1). E[k], Ou[k] of w (X + u)^k, k < M; Z: the node r = 0 (Ou = 0, neither formed nor read).
template <bool Z>
inline void eo_powers(vd X, vd u, vd w, int M, vd* E, vd* Ou) noexcept {
  E[0] = w;
  if constexpr (Z) {
    for (int k = 1; k < M; ++k) E[k] = E[k - 1] * X;
  } else {
    Ou[0] = simd::set1(0.0);
    for (int k = 1; k < M; ++k) {
      E[k] = X * E[k - 1] + u * Ou[k - 1];
      Ou[k] = X * Ou[k - 1] + u * E[k - 1];
    }
  }
}

// Calls f(std::true_type / std::false_type, n) for the non-negative nodes n of the N-point rule (true: r_n = 0).
template <class F>
inline void for_node_pairs(int N, F&& f) {
  for (int n = N / 2; n < N; ++n) {
    if ((N & 1) && n == N / 2)
      f(std::true_type{}, n);
    else
      f(std::false_type{}, n);
  }
}

int* alloc_int(Workspace& ws, int n) { return reinterpret_cast<int*>(ws.alloc(sz((n + 1) / 2 + 1))); }

// Output order of one shell index: component powers and the folded spherical factor.
struct IndexMap {
  const gh::CartPowers* pw;
  double fold;     // factor folded into the prefactor (l <= 1 spherical), else 1
  bool transform;  // cart->sph still to be applied (spherical, l >= 2)
};
const gh::CartPowers kP1Sph = {3, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}};  // l = 1 in spherical order y, z, x

IndexMap index_map(int l, bool sph) noexcept {
  constexpr double f0 = 0.28209479177387814347;  // sqrt(1/(4 pi)), the l = 0 entry of math::cart2sph
  constexpr double f1 = 0.48860251190291992159;  // sqrt(3/(4 pi)), the l = 1 entries
  if (!sph) return {&gh::cart_powers(l), 1.0, false};
  if (l == 0) return {&gh::cart_powers(0), f0, false};
  if (l == 1) return {&kP1Sph, f1, false};
  return {&gh::cart_powers(l), 1.0, true};
}

// ---- pass 2 with compile-time angular momenta (la, lb <= 2, lc <= 4: the common classes) --------
struct Pass2 {
  const double* R;  // record field f of triple t at R[f * ntp + t]
  std::size_t ntp;
  const int* live;  // vectors (of W triples) to evaluate
  int nlive;
  const gh::CartPowers *pa, *pb, *pc;
  double* accv;  // [Kall][nblk][W] lane accumulators
  // general contraction (seg == false)
  bool seg;
  int Ka, Kb, Kc, npad, cnprim;
  const double* abw;    // pair coefficient products [npad][Ka*Kb]
  const double* ccoef;  // third shell coefficients [Kc][cnprim]
  double* wv;           // scratch [Kall][W]
};

inline void lane_weights(const Pass2& x, std::size_t t0) noexcept {
  const int Kab = x.Ka * x.Kb;
  for (int l = 0; l < W; ++l) {
    const int t = static_cast<int>(t0) + l;
    const int m = t / x.npad, k = t % x.npad;
    const double* wk = x.abw + sz(k) * sz(Kab);
    for (int kab = 0; kab < Kab; ++kab)
      for (int kc = 0; kc < x.Kc; ++kc)
        x.wv[sz(kab * x.Kc + kc) * W + sz(l)] = wk[kab] * x.ccoef[kc * x.cnprim + m];
  }
}

template <int LA, int LB, int LC>
void pass2_fixed(const Pass2& x) noexcept {
  constexpr int NA = LA + 1, NB = LB + 1, NC = LC + 1, NT = NA * NB * NC;
  constexpr int N = (LA + LB + LC) / 2 + 1;
  constexpr int nca = (LA + 1) * (LA + 2) / 2, ncb = (LB + 1) * (LB + 2) / 2, ncc = (LC + 1) * (LC + 2) / 2;
  constexpr int nblk = nca * ncb * ncc;
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  int ix[nblk], iy[nblk], iz[nblk];
  {
    int e = 0;
    for (int ca = 0; ca < nca; ++ca)
      for (int cb = 0; cb < ncb; ++cb)
        for (int cc = 0; cc < ncc; ++cc, ++e) {
          ix[e] = (x.pa->i[ca] * NB + x.pb->i[cb]) * NC + x.pc->i[cc];
          iy[e] = (x.pa->j[ca] * NB + x.pb->j[cb]) * NC + x.pc->j[cc];
          iz[e] = (x.pa->k[ca] * NB + x.pb->k[cb]) * NC + x.pc->k[cc];
        }
  }
  const int Kall = x.Ka * x.Kb * x.Kc;
  for (int iv = 0; iv < x.nlive; ++iv) {
    const std::size_t t0 = sz(x.live[iv]) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R);
    const vd sig = simd::load(R + x.ntp);
    vd T[3][NT];
    for (int d = 0; d < 3; ++d) {
      const vd dA = simd::load(R + (2 + d) * x.ntp);
      const vd dB = simd::load(R + (5 + d) * x.ntp);
      const vd dC = simd::load(R + (8 + d) * x.ntp);
      vd tt[NT] = {};
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        const vd u = sig * simd::set1(r[n]);
        const vd wn = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        vd ea[NA], oa[NA], eb[NB], ob[NB], ec[NC], oc[NC];
        eo_powers<Z>(dA, u, d == 0 ? wn * scale : wn, NA, ea, oa);
        eo_powers<Z>(dB, u, simd::set1(1.0), NB, eb, ob);
        eo_powers<Z>(dC, u, simd::set1(1.0), NC, ec, oc);
        for (int i = 0; i < NA; ++i)
          for (int j = 0; j < NB; ++j) {
            if constexpr (Z) {
              const vd abv = ea[i] * eb[j];
              for (int k = 0; k < NC; ++k) tt[(i * NB + j) * NC + k] = tt[(i * NB + j) * NC + k] + abv * ec[k];
            } else {
              const vd abe = ea[i] * eb[j] + oa[i] * ob[j], abo = ea[i] * ob[j] + oa[i] * eb[j];
              for (int k = 0; k < NC; ++k)
                tt[(i * NB + j) * NC + k] = tt[(i * NB + j) * NC + k] + (abe * ec[k] + abo * oc[k]);
            }
          }
      });
      for (int q = 0; q < NT; ++q) T[d][q] = tt[q];
    }
    if (x.seg) {
      for (int e = 0; e < nblk; ++e) {
        double* a = x.accv + sz(e) * W;
        simd::store(a, simd::load(a) + T[0][ix[e]] * T[1][iy[e]] * T[2][iz[e]]);
      }
    } else {
      lane_weights(x, t0);
      for (int e = 0; e < nblk; ++e) {
        const vd v = T[0][ix[e]] * T[1][iy[e]] * T[2][iz[e]];
        for (int kk = 0; kk < Kall; ++kk) {
          double* a = x.accv + (sz(kk) * nblk + sz(e)) * W;
          simd::store(a, simd::load(a) + simd::load(x.wv + sz(kk) * W) * v);
        }
      }
    }
  }
}

using Pass2Fn = void (*)(const Pass2&) noexcept;
template <int... I>
constexpr std::array<Pass2Fn, sizeof...(I)> pass2_table(std::integer_sequence<int, I...>) {
  return {&pass2_fixed<I / 15, (I / 5) % 3, I % 5>...};
}
constexpr std::array<Pass2Fn, 45> kPass2 = pass2_table(std::make_integer_sequence<int, 45>{});

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies (core/isa.hpp)
void overlap_3c(const OverlapPairData& ab, const ShellView& c, Workspace& ws, double* out);
void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, Workspace& ws, double* out);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void overlap_3c(const OverlapPairData& ab, const ShellView& c, Workspace& ws, double* out) {
  BITE_ISA_TRY_AVX2(overlap_3c(ab, c, ws, out));
  check_l(c);
  const int la = ab.la, lb = ab.lb, lc = c.l;
  const bool sph = ab.ang == Angular::Spherical;
  const int nca = ncart(la), ncb = ncart(lb), ncc = ncart(lc);
  const int Ka = ab.ncontr_a, Kb = ab.ncontr_b, Kc = c.ncontr;
  const int Kab = Ka * Kb, Kall = Kab * Kc;
  const bool seg = Kall == 1;
  const IndexMap im[3] = {index_map(la, sph), index_map(lb, sph), index_map(lc, sph)};
  const gh::CartPowers& pa = *im[0].pw;
  const gh::CartPowers& pb = *im[1].pw;
  const gh::CartPowers& pc = *im[2].pw;
  const double fold = im[0].fold * im[1].fold * im[2].fold;
  const bool any_tr = im[0].transform || im[1].transform || im[2].transform;
  const std::size_t nblk = sz(nca) * sz(ncb) * sz(ncc);
  const std::size_t ncontr_blk = nblk * sz(Kall);

  Workspace::Scope scope(ws);
  double* acc = any_tr ? ws.alloc(ncontr_blk) : out;  // contracted block, output component order

  const int L = la + lb + lc;
  const int N = gh::nodes_for_degree(L);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  const double* C = c.center;
  const double CA[3] = {C[0] - ab.A[0], C[1] - ab.A[1], C[2] - ab.A[2]};
  const double CB[3] = {C[0] - ab.B[0], C[1] - ab.B[1], C[2] - ab.B[2]};
  const int npad = (ab.nprim + W - 1) / W * W;  // <= ab.nprim_pad (multiple of 8)
  const std::size_t st = sz(ab.stride);
  const int ntp = npad * c.nprim;

  // ---- pass 1: SoA records of every candidate triple t = m * npad + k -----------------------
  // fields: 0 scale, 1 sigma, 2-4 dA, 5-7 dB, 8-10 dC, 11 estimate
  constexpr int kF = 12;
  double* R = ws.alloc(sz(kF) * sz(ntp > 0 ? ntp : 1));
  auto field = [&](int f) { return R + sz(f) * sz(ntp); };
  const bool screen = ab.nprim * c.nprim > 1;
  const double pi15 = kPi * std::sqrt(kPi);
  vd vmax = simd::set1(0.0);
  for (int m = 0; m < c.nprim; ++m) {
    double cmax = 0.0;
    for (int kc = 0; kc < Kc; ++kc) cmax = std::max(cmax, std::abs(c.coefs[kc * c.nprim + m]));
    const double ce = c.exps[m];
    const vd vce = simd::set1(ce);
    const vd vcm = simd::set1((seg ? c.coefs[m] : 1.0) * fold);
    const vd vcmax = simd::set1(cmax);
    const vd vCA[3] = {simd::set1(CA[0]), simd::set1(CA[1]), simd::set1(CA[2])};
    const vd vCB[3] = {simd::set1(CB[0]), simd::set1(CB[1]), simd::set1(CB[2])};
    for (int k0 = 0; k0 < npad; k0 += W) {
      const std::size_t t = sz(m) * sz(npad) + sz(k0);
      const vd p = simd::load(ab.p + k0);
      const vd s = p + vce;
      const vd is = simd::set1(1.0) / s;
      const vd sig = simd::sqrt(s) * is;  // s^-1/2 (sqrt and division in parallel)
      const vd tp = p * is, tc = vce * is;
      vd pc2 = simd::set1(0.0), da2 = pc2, db2 = pc2;
      for (int d = 0; d < 3; ++d) {
        const vd pa_ = simd::load(ab.PA + sz(d) * st + sz(k0));
        const vd pcd = pa_ - vCA[d];  // P - C = (P - A) + (A - C)
        const vd dA = tp * pa_ + tc * vCA[d];
        const vd dB = tp * simd::load(ab.PB + sz(d) * st + sz(k0)) + tc * vCB[d];
        simd::store(field(2 + d) + t, dA);
        simd::store(field(5 + d) + t, dB);
        simd::store(field(8 + d) + t, tp * pcd);
        pc2 = pc2 + pcd * pcd;
        da2 = da2 + dA * dA;
        db2 = db2 + dB * dB;
      }
      const vd e0 = simd::load(ab.K + k0) * exp_neg((p * vce * is) * pc2) * simd::set1(pi15) * (is * sig);
      const vd scale = seg ? e0 * simd::load(ab.w + k0) * vcm : e0 * vcm;
      const auto live = simd::gt(e0, simd::set1(0.0));
      vd e;
      if (screen) {
        e = simd::load(ab.wmax + k0) * vcmax * e0;
        if (L > 0) {
          // polynomial factor bound (|W-A| + h)^la (|W-B| + h)^lb (|W-C| + h)^lc, h^2 = (L+1)/(2s),
          // via (x + h)^2 <= 2 (x^2 + h^2); never lose a live triple to underflow
          const vd h2 = simd::set1((L + 1) * 0.5) * is;
          const vd two = simd::set1(2.0);
          e = e * simd::sqrt(vipow(two * (da2 + h2), la) * vipow(two * (db2 + h2), lb) *
                             vipow(two * (tp * tp * pc2 + h2), lc));
          e = simd::max(e, simd::set1(std::numeric_limits<double>::min()));
        }
      } else {
        e = simd::set1(1.0);
      }
      e = simd::select(live, e, simd::set1(0.0));
      if (cmax == 0.0) e = simd::set1(0.0);
      simd::store(field(0) + t, scale);
      simd::store(field(1) + t, sig);
      simd::store(field(11) + t, e);
      vmax = simd::max(vmax, e);
    }
  }
  double est_max = 0.0;
  for (int l = 0; l < W; ++l) est_max = std::max(est_max, simd::lane(vmax, l));
  // (never 0 while a live triple exists: e >= cut then also means e > 0)
  const double cut = std::max(kTripleThreshold * est_max, std::numeric_limits<double>::denorm_min());

  // ---- screening: dead lanes get scale 0, all-dead vectors are skipped -------------------------
  const int nvec = ntp / W;
  int* live_vec = alloc_int(ws, nvec);
  int nlive = 0;
  {
    const vd vcut = simd::set1(cut), zero = simd::set1(0.0);
    for (int v = 0; v < (est_max > 0.0 ? nvec : 0); ++v) {
      const std::size_t t = sz(v) * W;
      const vd e = simd::load(field(11) + t);
      const auto ok = simd::mask_not(simd::lt(e, vcut));  // e >= cut > 0
      if (!simd::any(ok)) continue;
      simd::store(field(0) + t, simd::select(ok, simd::load(field(0) + t), zero));
      live_vec[nlive++] = v;
    }
  }

  // ---- pass 2: vectors of W triples ------------------------------------------------------------
  const int nt = (la + 1) * (lb + 1) * (lc + 1);
  const bool lane_acc = sz(Kall) * nblk * sz(W) <= kLaneAccMax;
  const std::size_t nacc = sz(Kall) * nblk;
  double* accv = lane_acc ? ws.alloc(nacc * sz(W)) : nullptr;
  if (lane_acc)
    std::memset(accv, 0, nacc * sz(W) * sizeof(double));
  else
    std::memset(acc, 0, ncontr_blk * sizeof(double));
  const bool fixed = lane_acc && la <= 2 && lb <= 2 && lc <= 4;
  const int rowlen = L + 3;
  double* T = fixed ? nullptr : ws.alloc(sz(3 * nt) * sz(W));
  // node parts [h][even a | b | c, odd a | b | c][W] and pair parts [h][even, odd][W] (h: non-negative nodes)
  double* Pw = fixed ? nullptr : ws.alloc(sz(N) * sz(2 * rowlen) * sz(W));
  double* ABw = fixed ? nullptr : ws.alloc(sz(2 * N) * sz(W));
  double* wv = seg ? nullptr : ws.alloc(sz(Kall) * sz(W));
  if (fixed) {
    const Pass2 x{R, sz(ntp), live_vec, nlive, &pa, &pb, &pc, accv, seg, Ka, Kb, Kc, npad, c.nprim, ab.w, c.coefs, wv};
    kPass2[sz((la * 3 + lb) * 5 + lc)](x);
  }
  for (int iv = 0; iv < (fixed ? 0 : nlive); ++iv) {
    const std::size_t t0 = sz(live_vec[iv]) * W;
    const vd scale = simd::load(field(0) + t0);
    const vd sig = simd::load(field(1) + t0);
    for (int d = 0; d < 3; ++d) {
      const vd dA = simd::load(field(2 + d) + t0);
      const vd dB = simd::load(field(5 + d) + t0);
      const vd dC = simd::load(field(8 + d) + t0);
      // parts at the non-negative nodes h = 0 .. H-1 (node N/2 + h): [h][Ea | Eb | Ec | Oa | Ob | Oc][W]
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        double* pn = Pw + sz(n - N / 2) * sz(2 * rowlen) * W;
        const vd u = sig * simd::set1(r[n]);
        vd v = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        if (d == 0) v = v * scale;
        vd E[kMaxL + 1], O[kMaxL + 1];
        const int lo[3] = {0, la + 1, la + lb + 2}, ll[3] = {la, lb, lc};
        const vd dd[3] = {dA, dB, dC};
        for (int f = 0; f < 3; ++f) {
          eo_powers<Z>(dd[f], u, f == 0 ? v : simd::set1(1.0), ll[f] + 1, E, O);
          for (int k = 0; k <= ll[f]; ++k) {
            simd::store(pn + sz(lo[f] + k) * W, E[k]);
            simd::store(pn + sz(rowlen + lo[f] + k) * W, Z ? simd::set1(0.0) : O[k]);
          }
        }
      });
      // T[i][j][k] = sum_h (even part of pa_i pb_j pc_k) (node order fixed)
      double* Td = T + sz(d) * sz(nt) * W;
      const int H = N - N / 2;
      for (int i = 0; i <= la; ++i)
        for (int j = 0; j <= lb; ++j) {
          for (int h = 0; h < H; ++h) {  // parts of pa_i pb_j
            const double* pn = Pw + sz(h) * sz(2 * rowlen) * W;
            const vd ae = simd::load(pn + sz(i) * W), ao = simd::load(pn + sz(rowlen + i) * W);
            const vd be = simd::load(pn + sz(la + 1 + j) * W), bo = simd::load(pn + sz(rowlen + la + 1 + j) * W);
            simd::store(ABw + sz(2 * h) * W, ae * be + ao * bo);
            simd::store(ABw + sz(2 * h + 1) * W, ae * bo + ao * be);
          }
          double* trow = Td + sz((i * (lb + 1) + j) * (lc + 1)) * W;
          for (int k = 0; k <= lc; ++k) {
            vd s = simd::set1(0.0);
            for (int h = 0; h < H; ++h) {
              const double* pn = Pw + sz(h) * sz(2 * rowlen) * W;
              s = s + (simd::load(ABw + sz(2 * h) * W) * simd::load(pn + sz(la + lb + 2 + k) * W) +
                       simd::load(ABw + sz(2 * h + 1) * W) * simd::load(pn + sz(rowlen + la + lb + 2 + k) * W));
            }
            simd::store(trow + sz(k) * W, s);
          }
        }
    }
    if (!seg) {
      // per-lane contraction weights of this vector (t = m * npad + k)
      for (int l = 0; l < W; ++l) {
        const int t = static_cast<int>(t0) + l;
        const int m = t / npad, k = t % npad;
        const double* wk = ab.w + sz(k) * sz(Kab);
        for (int ka = 0; ka < Ka; ++ka)
          for (int kb = 0; kb < Kb; ++kb)
            for (int kc = 0; kc < Kc; ++kc)
              wv[sz((ka * Kb + kb) * Kc + kc) * W + sz(l)] = wk[ka * Kb + kb] * c.coefs[kc * c.nprim + m];
      }
    }
    const double* Tx = T;
    const double* Ty = T + sz(nt) * W;
    const double* Tz = T + 2 * sz(nt) * W;
    std::size_t e = 0;
    for (int ca = 0; ca < nca; ++ca)
      for (int cb = 0; cb < ncb; ++cb) {
        const double* rx = Tx + sz((pa.i[ca] * (lb + 1) + pb.i[cb]) * (lc + 1)) * W;
        const double* ry = Ty + sz((pa.j[ca] * (lb + 1) + pb.j[cb]) * (lc + 1)) * W;
        const double* rz = Tz + sz((pa.k[ca] * (lb + 1) + pb.k[cb]) * (lc + 1)) * W;
        for (int cc = 0; cc < ncc; ++cc, ++e) {
          const vd v = simd::load(rx + sz(pc.i[cc]) * W) * simd::load(ry + sz(pc.j[cc]) * W) *
                       simd::load(rz + sz(pc.k[cc]) * W);
          if (seg) {
            if (lane_acc) {
              double* a = accv + e * W;
              simd::store(a, simd::load(a) + v);
            } else {
              acc[e] += simd::hsum(v);
            }
            continue;
          }
          for (int kk = 0; kk < Kall; ++kk) {
            const vd x = simd::load(wv + sz(kk) * W) * v;
            if (lane_acc) {
              double* a = accv + (sz(kk) * nblk + e) * W;
              simd::store(a, simd::load(a) + x);
            } else {
              const int ka = kk / (Kb * Kc), kb = (kk / Kc) % Kb, kc = kk % Kc;
              acc[((sz(ka) * sz(nca) + sz(ca)) * sz(Kb * ncb) + sz(kb) * sz(ncb) + sz(cb)) * sz(Kc * ncc) +
                  sz(kc) * sz(ncc) + sz(cc)] += simd::hsum(x);
            }
          }
        }
      }
  }

  // ---- reduction of the lanes (fused with the cart->sph map of the c index) --------------------
  const int l3[3] = {la, lb, lc}, K3[3] = {Ka, Kb, Kc};
  int dim[3] = {nca, ncb, ncc};
  bool todo[3] = {im[0].transform, im[1].transform, im[2].transform};
  const double* src = acc;
  if (lane_acc) {
    // acc is `out` when no index needs a transform, a scratch block otherwise
    if (seg) {
      for (std::size_t e = 0; e < nblk; ++e) acc[e] = simd::hsum(simd::load(accv + e * W));
    } else {
      for (int ka = 0; ka < Ka; ++ka)
        for (int kb = 0; kb < Kb; ++kb)
          for (int kc = 0; kc < Kc; ++kc) {
            const std::size_t kk = sz((ka * Kb + kb) * Kc + kc);
            std::size_t e = 0;
            for (int ca = 0; ca < nca; ++ca)
              for (int cb = 0; cb < ncb; ++cb, e += sz(ncc)) {
                double* o = acc + ((sz(ka) * sz(nca) + sz(ca)) * sz(Kb * ncb) + sz(kb) * sz(ncb) + sz(cb)) *
                                      sz(Kc * ncc) +
                            sz(kc) * sz(ncc);
                const double* a = accv + (kk * nblk + e) * W;
                for (int cc = 0; cc < ncc; ++cc) o[cc] = simd::hsum(simd::load(a + sz(cc) * W));
              }
          }
    }
  }
  if (todo[2] && !todo[0] && !todo[1]) {
    // only the last index: one call over all rows
    math::cart2sph_transform_last(lc, sz(Ka * nca) * sz(Kb * ncb) * sz(Kc), acc, out);
    return;
  }

  // ---- remaining cart -> sph maps (a, then b, then c), one index at a time ----------------------
  int last = 2;
  while (last >= 0 && !todo[last]) --last;
  for (int d = 0; d <= last; ++d) {
    if (!todo[d]) continue;
    std::size_t outer = sz(K3[d]), inner = 1;
    for (int x = 0; x < d; ++x) outer *= sz(K3[x]) * sz(dim[x]);
    for (int x = d + 1; x < 3; ++x) inner *= sz(K3[x]) * sz(dim[x]);
    dim[d] = nsph(l3[d]);
    double* dst = (d == last) ? out : ws.alloc(outer * sz(dim[d]) * inner);
    math::cart2sph_transform(l3[d], outer, inner, src, dst);
    src = dst;
  }
}

void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, Workspace& ws, double* out) {
  BITE_ISA_TRY_AVX2(overlap_3c(ab, cs, ws, out));
  const bool sph = ab.ang == Angular::Spherical;
  const std::size_t dab = sz(ab.ncontr_a * (sph ? nsph(ab.la) : ncart(ab.la))) *
                          sz(ab.ncontr_b * (sph ? nsph(ab.lb) : ncart(ab.lb)));
  for (const ShellView& c : cs) {
    overlap_3c(ab, c, ws, out);
    out += dab * sz(block_dim(c, ab.ang));
  }
}

BITE_ISA_END
namespace {

bool small_ket(const ShellView& c) noexcept { return c.l >= 0 && c.l <= 1 && c.nprim == 1 && c.ncontr == 1; }

// Each lane is the only primitive triple of a different ket shell. Reuse the single-shell
// quadrature with the same multiplication order, then scatter lanes directly into the output columns.
void overlap_small_batch(const OverlapPairData& ab, std::span<const ShellView> cs, int lc, std::size_t ld,
                         double* out) {
  const bool sph = ab.ang == Angular::Spherical;
  const auto a = index_map(ab.la, sph), b = index_map(ab.lb, sph), c = index_map(lc, sph);
  const double fold = a.fold * b.fold * c.fold;
  double exponent[W], coef[W], ca[3][W], cb[3][W];
  for (int l = 0; l < W; ++l) {
    const auto& shell = cs[sz(l) < cs.size() ? sz(l) : 0];
    exponent[l] = shell.exps[0];
    coef[l] = sz(l) < cs.size() ? shell.coefs[0] * fold : 0.0;
    for (int d = 0; d < 3; ++d) {
      ca[d][l] = shell.center[d] - ab.A[d];
      cb[d][l] = shell.center[d] - ab.B[d];
    }
  }
  const vd p = simd::set1(ab.p[0]), ce = simd::load(exponent);
  const vd s = p + ce, is = simd::set1(1.0) / s, sig = simd::sqrt(s) * is;
  const vd tp = p * is, tc = ce * is;
  double fields[11 * W];
  vd pc2 = simd::set1(0.0);
  for (int d = 0; d < 3; ++d) {
    const vd pa = simd::set1(ab.PA[sz(d) * sz(ab.stride)]), pb = simd::set1(ab.PB[sz(d) * sz(ab.stride)]);
    const vd C_A = simd::load(ca[d]), C_B = simd::load(cb[d]), pc = pa - C_A;
    simd::store(fields + (2 + d) * W, tp * pa + tc * C_A);
    simd::store(fields + (5 + d) * W, tp * pb + tc * C_B);
    simd::store(fields + (8 + d) * W, tp * pc);
    pc2 = pc2 + pc * pc;
  }
  const vd e0 = simd::set1(ab.K[0]) * exp_neg((p * ce * is) * pc2) *
                simd::set1(kPi * std::sqrt(kPi)) * (is * sig);
  const vd scale = e0 * simd::set1(ab.w[0]) * simd::load(coef);
  double prefactors[W];
  simd::store(prefactors, e0);
  simd::store(fields, scale);
  simd::store(fields + W, sig);
  double acc[27 * W] = {};
  const int live = 0;
  const Pass2 args{fields, W, &live, 1, a.pw, b.pw, c.pw, acc, true, 1, 1, 1, W, 1, ab.w, nullptr, nullptr};
  kPass2[sz((ab.la * 3 + ab.lb) * 5 + lc)](args);
  for (int row = 0; row < a.pw->n * b.pw->n; ++row)
    for (int f = 0; f < c.pw->n; ++f)
      for (std::size_t l = 0; l < cs.size(); ++l) {
        const auto src = sz(row * c.pw->n + f) * W + l;
        out[sz(row) * ld + l * sz(c.pw->n) + sz(f)] =
            prefactors[l] > 0.0 && cs[l].coefs[0] != 0.0 ? acc[src] : 0.0;
      }
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies of the functions below (core/isa.hpp)
void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, std::size_t ld, Workspace& ws, double* out);
void overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, Workspace& ws,
                double* out);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void overlap_3c(const OverlapPairData& ab, std::span<const ShellView> cs, std::size_t ld, Workspace& ws, double* out) {
  BITE_ISA_TRY_AVX2(overlap_3c(ab, cs, ld, ws, out));
  const bool sph = ab.ang == Angular::Spherical;
  const auto rows = sz(ab.ncontr_a * (sph ? nsph(ab.la) : ncart(ab.la))) *
                    sz(ab.ncontr_b * (sph ? nsph(ab.lb) : ncart(ab.lb)));
  const bool batch = W > 1 && ab.la <= 1 && ab.lb <= 1 && ab.nprim == 1 && ab.ncontr_a == 1 && ab.ncontr_b == 1;
  Workspace::Scope scope(ws);
  double* block = nullptr;
  std::size_t capacity = 0;
  for (std::size_t i = 0, col = 0; i < cs.size();) {
    const auto& c = cs[i];
    const auto dim = sz(block_dim(c, ab.ang));
    std::size_t count = 1;
    if (batch && small_ket(c)) {
      while (count < sz(W) && i + count < cs.size() && cs[i + count].l == c.l && small_ket(cs[i + count]))
        ++count;
    }
    if (count > 1) {
      overlap_small_batch(ab, cs.subspan(i, count), c.l, ld, out + col);
    } else if (rows == 1 || dim == ld) {
      overlap_3c(ab, c, ws, out + col);
    } else {
      if (rows * dim > capacity) {
        capacity = rows * dim;
        block = ws.alloc(capacity);
      }
      overlap_3c(ab, c, ws, block);
      for (std::size_t row = 0; row < rows; ++row)
        std::memcpy(out + row * ld + col, block + row * dim, dim * sizeof(double));
    }
    i += count;
    col += count * dim;
  }
}

void overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c, Angular ang, Workspace& ws,
                double* out) {
  BITE_ISA_TRY_AVX2(overlap_3c(a, b, c, ang, ws, out));
  check_l(c);
  Workspace::Scope scope(ws);
  const OverlapPairData ab = make_overlap_pair_data(a, b, ang, ws);
  overlap_3c(ab, c, ws, out);
}

BITE_ISA_END
}  // namespace bite::kernel
