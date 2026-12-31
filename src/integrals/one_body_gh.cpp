// Overlap, kinetic energy and multipole integrals <a| op |b> by Gauss-Hermite quadrature, SIMD over
// primitive pairs (used by kernel::overlap / kinetic / multipole, one_electron.cpp).
//
// Formulation (1-D; every operator here is a sum of products of x, y and z factors):
//   * exp(-a x_A^2 - b x_B^2) = exp(-mu X_AB^2) exp(-p (x - P)^2), p = a + b, mu = ab/p, with
//     X_PA = -(b/p) X_AB, X_PB = (a/p) X_AB, X_PO = X_PA + (A - O)  (centre differences only).
//   * D^e_{ij} = int x_A^i x_B^j x_O^e exp(..) dx = exp(-mu X_AB^2) sqrt(pi/p)
//                  sum_n w_n (X_PA + u_n)^i (X_PB + u_n)^j (X_PO + u_n)^e,   u_n = r_n / sqrt(p),
//     with the N = (i + j + e)/2 + 1 point Gauss-Hermite rule: exact, no recursion, no shift between
//     centres (cf. overlap_3c.cpp). Overlap: S = D^0; multipole x_O^ex y_O^ey z_O^ez: D^ex D^ey D^ez.
//   * Kinetic: T = T^x S^y S^z + S^x T^y S^z + S^x S^y T^z with the 1-D factor T^x_ij = -1/2 int f_i g_j''
//     taken with the second derivative on the MORE DIFFUSE function of each primitive pair (lane select):
//         a >= b:  T^x_ij = b(2j+1) S_ij - 2b^2 S_{i,j+2} - j(j-1)/2 S_{i,j-2}     (ket form)
//         a <  b:  T^x_ij = a(2i+1) S_ij - 2a^2 S_{i+2,j} - i(i-1)/2 S_{i-2,j}     (bra form)
//     from one extended overlap table (S_ij for i <= la + 2, j <= lb or i <= la, j <= lb + 2: degree
//     <= la + lb + 2, exact with the overlap nodes). The terms are of size min(a, b) S and the result
//     ~ (ab/p) S >= min(a, b) S / 2: no cancellation. Differentiating the tight function instead cancels by
//     ~ max(a, b) / min(a, b): the ket form for a tight ket (log10(p/a) digits), and also the symmetric
//     gradient form 1/2 int g_i^A g_j^B used before W52 Q34 (1/2 int (1 - 2b x^2) e^{-p x^2} ~ a/p for a
//     tight b: 5e-10 of the block for p/a = 1e7, audit Q33 cases 742 / 751).
//   * The prefactor exp(-mu X_AB^2) (pi/p)^(3/2), and for segmented shells the coefficient product,
//     are folded into the x tables; general contractions are accumulated with per-lane weights.
//   * Paired nodes (even / odd parts). The rule is symmetric (r_{N-1-n} = -r_n, equal weights), and
//     every factor is a polynomial q(u) = E(u^2) + u O(u^2), so a node pair contributes
//     w q1(u) q2(u) + w q1(-u) q2(-u) = 2 w (E1 E2 + Ou1 Ou2),  Ou = u O,
//     summed over the non-negative nodes only (weight 2w; w for the node r = 0 of an odd rule, where
//     Ou = 0). The parts of (X + u)^k follow from  E' = X E + u Ou,  Ou' = X Ou + u E, whose two
//     terms always have the same sign, and derived factors (kinetic / derivative forms) are the same
//     linear combinations of the parts. Summing the plain products q1(u) q2(u) over all nodes instead
//     cancels the odd-u terms numerically: for an odd total power and sqrt(p) |X_PA|, sqrt(p) |X_PB|
//     << 1 (near-coincident centres, or a tight / diffuse pair with X_PA = -(b/p) X_AB) the exact
//     value is ~ sqrt(p) X times the terms, and the error relative to the block grew like
//     1e-16 / (sqrt(p) X) (W52 Q33 audit F1: 1e-6 at X = 1e-10, 3e-6 for a kinetic l = 6 block).
//     The paired form carries the odd powers of X explicitly (each part is a sum of same-sign terms).
// Implementation: pass 1 computes the primitive-pair geometry in SoA arrays (SIMD over pairs, SIMD
// exp); pass 2 builds the 1-D tables of W pairs at once (lanes = pairs) and accumulates the products
// per lane; one horizontal sum per block element at the end (fixed order: deterministic). Classes
// with la, lb <= 3 (and multipole order <= 2) use compile-time specialised pass-2 code.
// Spherical output: overlap / kinetic fold the l = 0 / l = 1 cart->sph factor and permutation into
// the prefactor and the component order and transform only l >= 2 indices; multipoles produce the
// contracted cartesian block and apply exactly the transformation sequence of kernel::cart_to_sph
// (so the spherical block equals cart_to_sph_2 of the cartesian one, bit for bit).
// Centre derivatives: d/dA of the overlap (kind 3), the kinetic energy (kind 7), d/dA and d/dB of the multipoles
// (kind 8), d2/dA_u dA_v of the overlap and the kinetic energy (kinds 4, 5), AA, BB, AB of the multipoles (kind 6).
// Every derivative is taken on the MORE DIFFUSE function of each primitive pair, by translational invariance
// (d/dA = -d/dB, with the origin d/dA = -d/dB - d/dO): pass2_side, and der_factor for kind 3 with l <= 3.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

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
constexpr int kOverlap = 0, kKinetic = 1, kMultipole = 2, kOverlapDeriv = 3, kOverlapHess = 4, kKineticHess = 5,
              kMultipoleHess = 6, kKineticDeriv = 7, kMultipoleDeriv = 8;

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

void check_l(const ShellView& s) {
  if (s.l < 0 || s.l > kMaxL) throw std::invalid_argument("bite::kernel: shell angular momentum outside [0, 10]");
}

const gh::CartPowers kP1Sph = {3, {0, 0, 1}, {1, 0, 0}, {0, 1, 0}};  // l = 1 in spherical order y, z, x
constexpr double kF0 = 0.28209479177387814347;  // sqrt(1/(4 pi)): l = 0 cart->sph factor
constexpr double kF1 = 0.48860251190291992159;  // sqrt(3/(4 pi)): l = 1 cart->sph factors

// SoA pass-1 records, field f of pair t at R[f * stride + t]
enum Field { fScale = 0, fSig, fPA, fPB = fPA + 3, fPO = fPB + 3, fB = fPO + 3, fA, kFields };

struct Ctx {
  const double* R;
  std::size_t stride;  // record stride (multiple of W)
  int nvec;            // vectors of W pairs
  int la, lb, order;
  const gh::CartPowers *pa, *pb, *pm;  // component orders (pm: multipole monomials)
  double* accv;                        // [Kab][ncomp][nca][ncb][W]
  bool seg;
  int Kab;
  const double* wpair;  // [stride][Kab] contraction weights (general contraction)
  double* wv;           // scratch [Kab][W]
};

inline void lane_weights(const Ctx& x, std::size_t t0) noexcept {
  for (int l = 0; l < W; ++l)
    for (int k = 0; k < x.Kab; ++k) x.wv[sz(k) * W + sz(l)] = x.wpair[(t0 + sz(l)) * sz(x.Kab) + sz(k)];
}

inline void accumulate(const Ctx& x, std::size_t e, std::size_t nel, vd v) noexcept {
  if (x.seg) {
    double* a = x.accv + e * W;
    simd::store(a, simd::load(a) + v);
    return;
  }
  for (int k = 0; k < x.Kab; ++k) {
    double* a = x.accv + (sz(k) * nel + e) * W;
    simd::store(a, simd::load(a) + simd::load(x.wv + sz(k) * W) * v);
  }
}

// Even part E[k] and odd part Ou[k] (= u O) of w (X + u)^k, k = 0 .. M-1, at the node pair +-u (header,
// "Paired nodes"). Z: the node r = 0 of an odd rule (Ou = 0, neither formed nor read; E[k] = w X^k).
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

// 1-D kinetic factor T_ij = -1/2 int f_i (d2/dx2 g_j) dx with the second derivative on the more diffuse function of
// the pair (header, "Kinetic"), from the extended overlap table X(i, j) (i < NA + 2 with j < NB, or i < NA with
// j < NB + 2):  ket form (a >= b)  b (2j+1) S_ij - 2 b^2 S_i,j+2 - j (j-1)/2 S_i,j-2,  bra form (a < b) likewise in i.
// side: 1 all lanes bra form, 2 all ket form, 0 per lane (bra); the table entries of an unused form may be absent.
template <class XF>
inline vd kin_factor(XF X, int i, int j, vd a, vd b, simd::vmask bra, int side = 0) noexcept {
  auto ket = [&] {
    vd k = simd::set1(2.0 * j + 1.0) * b * X(i, j) - simd::set1(2.0) * (b * b) * X(i, j + 2);
    if (j > 1) k = k - simd::set1(0.5 * j * (j - 1)) * X(i, j - 2);
    return k;
  };
  auto bra_ = [&] {
    vd t = simd::set1(2.0 * i + 1.0) * a * X(i, j) - simd::set1(2.0) * (a * a) * X(i + 2, j);
    if (i > 1) t = t - simd::set1(0.5 * i * (i - 1)) * X(i - 2, j);
    return t;
  };
  if (side == 1) return bra_();
  if (side == 2) return ket();
  return simd::select(bra, bra_(), ket());
}

// 1-D overlap derivative d/dA S_ij on the more diffuse side (header, "Centre derivatives"): bra (a < b)
// 2a S_i+1,j - i S_i-1,j (d/dA of f_i), else -(d/dB) = j S_i,j-1 - 2b S_i,j+1; X as for kin_factor with one extra power.
template <class XF>
inline vd der_factor(XF X, int i, int j, vd a, vd b, simd::vmask bra, int side = 0) noexcept {
  auto ket = [&] {
    vd k = -(simd::set1(2.0) * b * X(i, j + 1));
    if (j > 0) k = simd::set1(1.0 * j) * X(i, j - 1) + k;
    return k;
  };
  auto bra_ = [&] {
    vd t = simd::set1(2.0) * a * X(i + 1, j);
    if (i > 0) t = t - simd::set1(1.0 * i) * X(i - 1, j);
    return t;
  };
  if (side == 1) return bra_();
  if (side == 2) return ket();
  return simd::select(bra, bra_(), ket());
}

// 1-D d3S/dA3 on the more diffuse side (kinetic first derivative: T1 = -1/2 d3S/dA3; header, "Centre derivatives"):
// bra (a < b) -sum_m c3_im(a) S_mj, else +sum_m c3_jm(b) S_im, with d3/dx3 (x^n e^{-e x^2}) =
// [n(n-1)(n-2) x^(n-3) - 6e n^2 x^(n-1) + 12e^2 (n+1) x^(n+1) - 8e^3 x^(n+3)] e^{-e x^2}.
template <class XF>
inline vd d3_factor(XF X, int i, int j, vd a, vd b, simd::vmask bra, int side) noexcept {
  auto f3 = [](int n, vd e, auto&& g) {
    const vd e2 = e * e;
    vd v = simd::set1(12.0 * (n + 1)) * e2 * g(n + 1) - simd::set1(8.0) * (e2 * e) * g(n + 3);
    if (n >= 1) v = v - simd::set1(6.0 * n * n) * e * g(n - 1);
    if (n >= 3) v = v + simd::set1(1.0 * n * (n - 1) * (n - 2)) * g(n - 3);
    return v;
  };
  if (side == 1) return -f3(i, a, [&](int m) { return X(m, j); });
  if (side == 2) return f3(j, b, [&](int m) { return X(i, m); });
  return simd::select(bra, -f3(i, a, [&](int m) { return X(m, j); }), f3(j, b, [&](int m) { return X(i, m); }));
}

// ---- pass 2, compile-time sizes ---------------------------------------------------------------
template <int LA, int LB, int KIND, int ORD>
void pass2_fixed(const Ctx& x) noexcept {
  constexpr int KIN = KIND == kKinetic ? 1 : 0;
  constexpr int DER = KIND == kOverlapDeriv ? 1 : 0;  // d/dA of the overlap: G^x S^y S^z, S^x G^y S^z, S^x S^y G^z
  constexpr int KD = KIND == kKineticDeriv ? 1 : 0;   // d/dA of the kinetic energy
  constexpr int SD = KIN | DER | KD;                  // factors from the extended table, side chosen per pair
  constexpr int NA = LA + 1, NB = LB + 1;  // table extents
  constexpr int KX = KIN ? 2 : DER ? 1 : KD ? 3 : 0;  // extra powers on either side
  constexpr int MA = NA + KX, MB = NB + KX;
  constexpr int XB = NB + KX;  // row length of the extended overlap table
  constexpr int NE = KIND == kMultipole ? ORD + 1 : 1;
  constexpr int N = (LA + LB + KX + NE - 1) / 2 + 1;
  constexpr int NT = NE * NA * NB;
  constexpr int NG = SD ? NA * NB : 1;
  constexpr int nca = (LA + 1) * (LA + 2) / 2, ncb = (LB + 1) * (LB + 2) / 2;
  constexpr int ncomp = KIND == kMultipole ? (ORD + 1) * (ORD + 2) / 2 : (DER | KD) ? 3 : 1;
  constexpr std::size_t nel = static_cast<std::size_t>(ncomp * nca * ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    vd S[3][NT];
    vd Tk[3][NG];                // kinetic: T; overlap derivative: S1; kinetic derivative: S1
    vd T2[KD ? 3 : 1][NG];       // kinetic derivative: T
    vd T3[KD ? 3 : 1][NG];       // kinetic derivative: T1 = dT/dA
    vd a1 = simd::set1(0.0), b1 = a1;
    simd::vmask bra{};
    int side = 0;  // 0: both sides in this vector, 1: all pairs A side (a < b), 2: all B side
    if constexpr (SD) {
      a1 = simd::load(R + fA * x.stride);
      b1 = simd::load(R + fB * x.stride);
      bra = simd::lt(a1, b1);
      side = simd::all(bra) ? 1 : simd::any(bra) ? 0 : 2;  // pass 1 orders the pairs by side: mostly 1 or 2
    }
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      vd tt[NT] = {};
      vd tx[SD ? (NA + KX) * XB : 1] = {};  // extended overlap table [i][j], i < NA + KX or j < NB + KX
      // node pairs +-u: even parts e*, odd parts o* (= u O) of every factor, see the header
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        const vd u = sig * simd::set1(r[n]);
        const vd wn = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        vd ea[MA], oa[MA], eb[MB], ob[MB], eo[NE], oo[NE];
        if constexpr (SD) {
          // only the powers and table entries the side(s) of this vector read (compile-time extents per side)
          auto acc = [&](auto stag) {
            constexpr int SV = decltype(stag)::value;
            constexpr int ma = SV == 2 ? NA : MA, mb = SV == 1 ? NB : MB;
            eo_powers<Z>(xpa, u, d == 0 ? wn * scale : wn, ma, ea, oa);
            eo_powers<Z>(xpb, u, simd::set1(1.0), mb, eb, ob);
            for (int i = 0; i < ma; ++i)
              for (int j = 0; j < (i < NA ? mb : NB); ++j) {
                vd& t = tx[i * XB + j];
                if constexpr (Z)
                  t = t + ea[i] * eb[j];
                else
                  t = t + (ea[i] * eb[j] + oa[i] * ob[j]);
              }
          };
          if (side == 1)
            acc(std::integral_constant<int, 1>{});
          else if (side == 2)
            acc(std::integral_constant<int, 2>{});
          else
            acc(std::integral_constant<int, 0>{});
          return;
        }
        eo_powers<Z>(xpa, u, d == 0 ? wn * scale : wn, MA, ea, oa);
        eo_powers<Z>(xpb, u, simd::set1(1.0), MB, eb, ob);
        if constexpr (NE > 1) eo_powers<Z>(simd::load(R + (fPO + d) * x.stride), u, simd::set1(1.0), NE, eo, oo);
        for (int e = 0; e < NE; ++e)
          for (int i = 0; i < NA; ++i) {
            vd fe = ea[i], fo = fe;  // parts of x_O^e x_A^i
            if constexpr (!Z) fo = oa[i];
            if (e > 0) {
              fe = eo[e] * ea[i];
              if constexpr (!Z) {
                fe = fe + oo[e] * oa[i];
                fo = eo[e] * oa[i] + oo[e] * ea[i];
              }
            }
            for (int j = 0; j < NB; ++j) {
              vd& t = tt[(e * NA + i) * NB + j];
              if constexpr (Z)
                t = t + fe * eb[j];
              else
                t = t + (fe * eb[j] + fo * ob[j]);
            }
          }
      });
      if constexpr (SD) {
        auto X = [&](int i, int j) { return tx[i * XB + j]; };
        auto fill = [&](auto stag) {
          constexpr int SV = decltype(stag)::value;
          for (int i = 0; i < NA; ++i)
            for (int j = 0; j < NB; ++j) {
              tt[i * NB + j] = tx[i * XB + j];
              if constexpr (KIN) Tk[d][i * NB + j] = kin_factor(X, i, j, a1, b1, bra, SV);
              if constexpr (DER | KD) Tk[d][i * NB + j] = der_factor(X, i, j, a1, b1, bra, SV);
              if constexpr (KD) {
                T2[d][i * NB + j] = kin_factor(X, i, j, a1, b1, bra, SV);
                T3[d][i * NB + j] = simd::set1(-0.5) * d3_factor(X, i, j, a1, b1, bra, SV);
              }
            }
        };
        if (side == 1)
          fill(std::integral_constant<int, 1>{});
        else if (side == 2)
          fill(std::integral_constant<int, 2>{});
        else
          fill(std::integral_constant<int, 0>{});
      }
      for (int q = 0; q < NT; ++q) S[d][q] = tt[q];
    }
    if (!x.seg) lane_weights(x, t0);
    std::size_t e = 0;
    for (int c = 0; c < ncomp; ++c) {
      const int ex = KIND == kMultipole ? x.pm->i[c] : 0;
      const int ey = KIND == kMultipole ? x.pm->j[c] : 0;
      const int ez = KIND == kMultipole ? x.pm->k[c] : 0;
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++e) {
          const int ia = x.pa->i[ca], ja = x.pa->j[ca], ka = x.pa->k[ca];
          const int ib = x.pb->i[cb], jb = x.pb->j[cb], kb = x.pb->k[cb];
          const int q[3] = {ia * NB + ib, ja * NB + jb, ka * NB + kb};
          const vd sx = S[0][(ex * NA + ia) * NB + ib];
          const vd sy = S[1][(ey * NA + ja) * NB + jb];
          const vd sz_ = S[2][(ez * NA + ka) * NB + kb];
          vd v;
          if constexpr (KIN) {
            v = Tk[0][q[0]] * sy * sz_ + sx * Tk[1][q[1]] * sz_ + sx * sy * Tk[2][q[2]];
          } else if constexpr (DER) {
            if (c == 0)
              v = Tk[0][q[0]] * sy * sz_;
            else if (c == 1)
              v = sx * Tk[1][q[1]] * sz_;
            else
              v = sx * sy * Tk[2][q[2]];
          } else if constexpr (KD) {
            const vd s[3] = {sx, sy, sz_};
            const int u = c, v1 = (c + 1) % 3, w = (c + 2) % 3;
            v = T3[u][q[u]] * s[v1] * s[w] + Tk[u][q[u]] * (T2[v1][q[v1]] * s[w] + s[v1] * T2[w][q[w]]);
          } else {
            v = sx * sy * sz_;
          }
          accumulate(x, e, nel, v);
        }
    }
  }
}

using Pass2Fn = void (*)(const Ctx&) noexcept;
// [kind/order slot][la][lb], la, lb <= 3; slots: 0 overlap, 1 kinetic, 2 dipole, 3 second moment,
// 4 overlap derivative, 5 kinetic derivative
constexpr int slot_kind(int s) {
  return s == 0 ? kOverlap : s == 1 ? kKinetic : s == 4 ? kOverlapDeriv : s == 5 ? kKineticDeriv : kMultipole;
}
template <int... I>
constexpr std::array<Pass2Fn, sizeof...(I)> pass2_table(std::integer_sequence<int, I...>) {
  return {&pass2_fixed<(I / 4) % 4, I % 4, slot_kind(I / 16), (I / 16 == 2 || I / 16 == 3 ? I / 16 - 1 : 0)>...};
}
constexpr std::array<Pass2Fn, 96> kPass2 = pass2_table(std::make_integer_sequence<int, 96>{});

// ---- pass 2, runtime sizes (overlap, kinetic, multipoles: any l <= 10, multipole order <= 4) -----------------
void pass2_generic(const Ctx& x, int kind, Workspace& ws) {
  const int la = x.la, lb = x.lb;
  const int KIN = kind == kKinetic ? 1 : 0;
  const int NA = la + 1, NB = lb + 1, NE = kind == kMultipole ? x.order + 1 : 1;
  const int MA = NA + 2 * KIN, MB = NB + 2 * KIN;
  const int N = (la + lb + 2 * KIN + NE - 1) / 2 + 1;
  const int NT = NE * NA * NB, NK = NA * NB;
  const int XB = NB + 2;  // row length of the extended overlap table of the kinetic factor
  const int nca = ncart(la), ncb = ncart(lb);
  const int ncomp = kind == kMultipole ? multipole_ncomp(x.order) : 1;
  const std::size_t nel = sz(ncomp) * sz(nca) * sz(ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  Workspace::Scope scope(ws);
  double* S = ws.alloc(sz(3 * NT) * W);
  double* Tk = ws.alloc(sz(3 * NK) * W);
  double* Xt = KIN ? ws.alloc(sz((NA + 2) * XB) * W) : nullptr;  // kinetic: extended overlap table [i][j]
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    const vd a1 = KIN ? simd::load(R + fA * x.stride) : simd::set1(0.0);
    const vd b1 = KIN ? simd::load(R + fB * x.stride) : simd::set1(0.0);
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      const vd xpo = NE > 1 ? simd::load(R + (fPO + d) * x.stride) : simd::set1(0.0);  // (PO rows: multipoles only)
      double* Sd = S + sz(d * NT) * W;
      double* Td = Tk + sz(d * NK) * W;
      std::memset(Sd, 0, sz(NT) * W * sizeof(double));
      if (KIN) std::memset(Td, 0, sz(NK) * W * sizeof(double));
      if (KIN) std::memset(Xt, 0, sz((NA + 2) * XB) * W * sizeof(double));
      // node pairs +-u: even parts e*, odd parts o* (= u O) of every factor, see the header
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        const vd u = sig * simd::set1(r[n]);
        const vd wn = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        vd ea[kMaxL + 3], oa[kMaxL + 3], eb[kMaxL + 3], ob[kMaxL + 3], eo[5], oo[5];
        eo_powers<Z>(xpa, u, d == 0 ? wn * scale : wn, MA, ea, oa);
        eo_powers<Z>(xpb, u, simd::set1(1.0), MB, eb, ob);
        eo_powers<Z>(xpo, u, simd::set1(1.0), NE, eo, oo);
        if (KIN) {
          for (int i = 0; i < NA + 2; ++i) {
            double* xrow = Xt + sz(i * XB) * W;
            for (int j = 0; j < (i < NA ? NB + 2 : NB); ++j) {
              if constexpr (Z)
                simd::store(xrow + sz(j) * W, simd::load(xrow + sz(j) * W) + ea[i] * eb[j]);
              else
                simd::store(xrow + sz(j) * W, simd::load(xrow + sz(j) * W) + (ea[i] * eb[j] + oa[i] * ob[j]));
            }
          }
          return;
        }
        for (int e = 0; e < NE; ++e)
          for (int i = 0; i < NA; ++i) {
            vd fe = ea[i], fo = fe;  // parts of x_O^e x_A^i
            if constexpr (!Z) fo = oa[i];
            if (e > 0) {
              fe = eo[e] * ea[i];
              if constexpr (!Z) {
                fe = fe + oo[e] * oa[i];
                fo = eo[e] * oa[i] + oo[e] * ea[i];
              }
            }
            double* srow = Sd + sz((e * NA + i) * NB) * W;
            for (int j = 0; j < NB; ++j) {
              if constexpr (Z)
                simd::store(srow + sz(j) * W, simd::load(srow + sz(j) * W) + fe * eb[j]);
              else
                simd::store(srow + sz(j) * W, simd::load(srow + sz(j) * W) + (fe * eb[j] + fo * ob[j]));
            }
          }
      });
      if (KIN) {
        const simd::vmask bra = simd::lt(a1, b1);
        auto X = [&](int i, int j) { return simd::load(Xt + sz(i * XB + j) * W); };
        for (int i = 0; i < NA; ++i)
          for (int j = 0; j < NB; ++j) {
            simd::store(Sd + sz(i * NB + j) * W, X(i, j));
            simd::store(Td + sz(i * NB + j) * W, kin_factor(X, i, j, a1, b1, bra));
          }
      }
    }
    if (!x.seg) lane_weights(x, t0);
    std::size_t e = 0;
    for (int c = 0; c < ncomp; ++c) {
      const int ex = kind == kMultipole ? x.pm->i[c] : 0;
      const int ey = kind == kMultipole ? x.pm->j[c] : 0;
      const int ez = kind == kMultipole ? x.pm->k[c] : 0;
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb, ++e) {
          const int ia = x.pa->i[ca], ja = x.pa->j[ca], ka = x.pa->k[ca];
          const int ib = x.pb->i[cb], jb = x.pb->j[cb], kb = x.pb->k[cb];
          const vd sx = simd::load(S + sz((ex * NA + ia) * NB + ib) * W);
          const vd sy = simd::load(S + sz(NT + (ey * NA + ja) * NB + jb) * W);
          const vd sz_ = simd::load(S + sz(2 * NT + (ez * NA + ka) * NB + kb) * W);
          vd v;
          if (kind == kKinetic) {
            const vd tx = simd::load(Tk + sz(ia * NB + ib) * W);
            const vd ty = simd::load(Tk + sz(NK + ja * NB + jb) * W);
            const vd tz = simd::load(Tk + sz(2 * NK + ka * NB + kb) * W);
            v = tx * sy * sz_ + sx * ty * sz_ + sx * sy * tz;
          } else {
            v = sx * sy * sz_;
          }
          accumulate(x, e, nel, v);
        }
    }
  }
}

// ---- pass 2, centre derivatives (kinds 3 for l > 3, 4 .. 8), runtime sizes --------------------------------------
// Every needed 1-D factor is a mixed centre derivative Q^(p,q)_ij^e = d^p/dA^p d^q/dB^q int f_i g_j x_O^e of the
// 1-D integral (f_i = x_A^i e^{-a x_A^2}, g_j likewise with b, B). It is formed per primitive pair with ALL
// derivatives on the more diffuse function (header, "Centre derivatives"): with dA + dB + dO = 0 (dO only for
// multipoles; the overlap depends on A - B) and dO x_O^e = -e x_O^(e-1),
//   a < b (A side):   Q^(p,q) = (-1)^p sum_r C(q,r) e!/(e-r)! FA^(p+q-r)_ij^(e-r),  FA^(s) = sum_m c^(s)_im(a) D^e_mj,
//   a >= b (B side):  Q^(p,q) = (-1)^q sum_r C(p,r) e!/(e-r)! FB^(p+q-r)_ij^(e-r),  FB^(s) = sum_m c^(s)_jm(b) D^e_im,
// where d^s/dx^s (x^i e^{-a x^2}) = sum_m c^(s)_im x^m e^{-a x^2}, and D^e_ij is the extended table of int f_i g_j
// x_O^e (i < la + 1 + K with j <= lb, or j < lb + 1 + K with i <= la; K the highest derivative order of the kind).
// Differentiating the tight function instead (the balanced forms -int f1 g1 etc. used before W52 Q34, the
// auxiliary-shell kinetic / multipole first derivatives) cancels by ~ (max / min exponent)^(1/2 .. 1) (W52 Q35
// audit G1: 3e-9 of the block for kinetic_deriv, 2.8e-10 for kinetic_hess). The 1-D kinetic factor is
// T = -1/2 d2S/dA2, so the kinetic kinds need only Q^(p,0) of the overlap table.
// Components (u, v; w the third direction):
//   kind 3, out[3]:   d/dA_u S = Q1_u Q0_v Q0_w                       (Qk = Q^(k,0))
//   kind 7, out[3]:   d/dA_u T = T1_u S_v S_w + S1_u (T_v S_w + S_v T_w),  S = Q0, S1 = Q1, T = -Q2/2, T1 = -Q3/2
//   kind 4, out[6]:   uu: Q2_u Q0_v Q0_w                              uv: Q1_u Q1_v Q0_w
//   kind 5, out[6]:   uu: T2_u S_v S_w + Q2_u (T_v S_w + S_v T_w)     uv: (T1_u Q1_v + Q1_u T1_v) S_w + Q1_u Q1_v T_w,
//                     T2 = -Q4/2
//   kind 8, out[2][3][ncomp]: A: Q^(1,0)_u Q^(0,0)_v Q^(0,0)_w, B: Q^(0,1)_u ..., per monomial (exponents e_u)
//   kind 6, out[21][ncomp]: AA (6) Q^(2,0) / Q^(1,0) Q^(1,0), BB (6) Q^(0,2) / Q^(0,1) Q^(0,1), AB (9, 3 u + v)
//                     Q^(1,1) / Q^(1,0)_u Q^(0,1)_v (diagonal / off-diagonal components, times Q^(0,0) of the rest)
// Integrand degree la + lb + K + order: exact with N = degree/2 + 1 nodes.
struct PQ {
  int p, q;
};
void pass2_side(const Ctx& x, int kind, Workspace& ws) {
  static constexpr PQ kOD[] = {{0, 0}, {1, 0}}, kKD[] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}},
                      kOH[] = {{0, 0}, {1, 0}, {2, 0}}, kKH[] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}},
                      kMD[] = {{0, 0}, {1, 0}, {0, 1}}, kMH[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {0, 2}};
  const PQ* qs = kOD;
  int nq = 2, ng = 3;  // derived 1-D tables, output groups
  switch (kind) {
    case kKineticDeriv: qs = kKD, nq = 4, ng = 3; break;
    case kOverlapHess: qs = kOH, nq = 3, ng = 6; break;
    case kKineticHess: qs = kKH, nq = 5, ng = 6; break;
    case kMultipoleDeriv: qs = kMD, nq = 3, ng = 6; break;
    case kMultipoleHess: qs = kMH, nq = 6, ng = 21; break;
    default: break;
  }
  const bool mp = kind == kMultipoleDeriv || kind == kMultipoleHess;
  int K = 0;
  for (int k = 0; k < nq; ++k) K = std::max(K, qs[k].p + qs[k].q);
  const int la = x.la, lb = x.lb, NE = mp ? x.order + 1 : 1;
  const int NA = la + 1, NB = lb + 1, XA = NA + K, XB = NB + K, NT = NE * NA * NB;
  const int N = (la + lb + K + NE - 1) / 2 + 1;
  const int nca = ncart(la), ncb = ncart(lb), nmp = mp ? multipole_ncomp(x.order) : 1;
  const std::size_t nel = sz(ng) * sz(nmp) * sz(nca) * sz(ncb);
  const double* r = gh::nodes(N);
  const double* wq = gh::weights(N);
  static constexpr int cu[6] = {0, 0, 0, 1, 1, 2}, cv[6] = {0, 1, 2, 1, 2, 2};
  constexpr int kC = 5;  // coefficient slots per (index, order): orders s <= 4, s + 1 terms
  Workspace::Scope scope(ws);
  const std::size_t xe = sz(XA * XB) * W;  // one e slice of the extended table
  double* X = ws.alloc(sz(NE) * xe);       // [e][i][j][lane], one direction
  const std::size_t qt = sz(NT) * W;
  double* Q = ws.alloc(3 * sz(nq) * qt);   // [d][q][e][i][j][lane]
  double* cA = ws.alloc(sz(NA * (K + 1) * kC) * W);  // c^(s)_i,t (power i - s + 2t), [i][s][t][lane]
  double* cB = ws.alloc(sz(NB * (K + 1) * kC) * W);
  // derivative polynomials: c^(s+1)_t = (i - s + 2t) c^(s)_t - 2a c^(s)_(t-1)
  auto dpoly = [&](double* c, int n, vd ex) {
    const vd m2 = simd::set1(-2.0) * ex;
    for (int i = 0; i < n; ++i) {
      double* ci = c + sz(i * (K + 1) * kC) * W;
      simd::store(ci, simd::set1(1.0));
      for (int s = 0; s < K; ++s) {
        const double* o = ci + sz(s * kC) * W;
        double* nw = ci + sz((s + 1) * kC) * W;
        for (int t = 0; t <= s + 1; ++t) {
          vd v = simd::set1(0.0);
          if (t <= s) v = simd::set1(1.0 * (i - s + 2 * t)) * simd::load(o + sz(t) * W);
          if (t >= 1) v = v + m2 * simd::load(o + sz(t - 1) * W);
          simd::store(nw + sz(t) * W, v);
        }
      }
    }
  };
  static constexpr double kBin[5][5] = {{1, 0, 0, 0, 0}, {1, 1, 0, 0, 0}, {1, 2, 1, 0, 0}, {1, 3, 3, 1, 0}, {1, 4, 6, 4, 1}};
  for (int iv = 0; iv < x.nvec; ++iv) {
    const std::size_t t0 = sz(iv) * W;
    const double* R = x.R + t0;
    const vd scale = simd::load(R + fScale * x.stride);
    const vd sig = simd::load(R + fSig * x.stride);
    const vd av = simd::load(R + fA * x.stride);
    const vd bv = simd::load(R + fB * x.stride);
    const simd::vmask sideA = simd::lt(av, bv);  // A the more diffuse function: derivatives on A
    dpoly(cA, NA, av);
    dpoly(cB, NB, bv);
    for (int d = 0; d < 3; ++d) {
      const vd xpa = simd::load(R + (fPA + d) * x.stride);
      const vd xpb = simd::load(R + (fPB + d) * x.stride);
      const vd xpo = mp ? simd::load(R + (fPO + d) * x.stride) : simd::set1(0.0);
      std::memset(X, 0, sz(NE) * xe * sizeof(double));
      // node pairs +-u: even parts e*, odd parts o* (= u O) of every factor, see the header
      for_node_pairs(N, [&](auto ztag, int n) {
        constexpr bool Z = decltype(ztag)::value;
        const vd u = sig * simd::set1(r[n]);
        const vd wn = simd::set1(Z ? wq[n] : 2.0 * wq[n]);
        vd ea[kMaxL + 3], oa[kMaxL + 3], eb[kMaxL + 3], ob[kMaxL + 3], eo[5], oo[5];
        eo_powers<Z>(xpa, u, d == 0 ? wn * scale : wn, XA, ea, oa);
        eo_powers<Z>(xpb, u, simd::set1(1.0), XB, eb, ob);
        eo_powers<Z>(xpo, u, simd::set1(1.0), NE, eo, oo);
        for (int e = 0; e < NE; ++e)
          for (int i = 0; i < XA; ++i) {
            vd fe = ea[i], fo = fe;  // parts of x_O^e x_A^i
            if constexpr (!Z) fo = oa[i];
            if (e > 0) {
              fe = eo[e] * ea[i];
              if constexpr (!Z) {
                fe = fe + oo[e] * oa[i];
                fo = eo[e] * oa[i] + oo[e] * ea[i];
              }
            }
            double* row = X + sz(e) * xe + sz(i * XB) * W;
            for (int j = 0; j < (i < NA ? XB : NB); ++j) {
              if constexpr (Z)
                simd::store(row + sz(j) * W, simd::load(row + sz(j) * W) + fe * eb[j]);
              else
                simd::store(row + sz(j) * W, simd::load(row + sz(j) * W) + (fe * eb[j] + fo * ob[j]));
            }
          }
      });
      auto D = [&](int e, int i, int j) { return simd::load(X + sz(e) * xe + sz(i * XB + j) * W); };
      for (int e = 0; e < NE; ++e)
        for (int i = 0; i < NA; ++i)
          for (int j = 0; j < NB; ++j) {
            auto FA = [&](int s, int e1) {
              const double* c = cA + sz((i * (K + 1) + s) * kC) * W;
              vd v = simd::set1(0.0);
              for (int t = 0; t <= s; ++t)
                if (i - s + 2 * t >= 0) v = v + simd::load(c + sz(t) * W) * D(e1, i - s + 2 * t, j);
              return v;
            };
            auto FB = [&](int s, int e1) {
              const double* c = cB + sz((j * (K + 1) + s) * kC) * W;
              vd v = simd::set1(0.0);
              for (int t = 0; t <= s; ++t)
                if (j - s + 2 * t >= 0) v = v + simd::load(c + sz(t) * W) * D(e1, i, j - s + 2 * t);
              return v;
            };
            for (int k = 0; k < nq; ++k) {
              const int p = qs[k].p, q = qs[k].q;
              vd va = simd::set1(0.0), vb = va;
              double ff = 1.0;  // e! / (e - r)!
              for (int rr = 0; rr <= std::max(p, q) && rr <= e; ++rr) {
                if (rr <= q) va = va + simd::set1(kBin[q][rr] * ff) * FA(p + q - rr, e - rr);
                if (rr <= p) vb = vb + simd::set1(kBin[p][rr] * ff) * FB(p + q - rr, e - rr);
                ff *= e - rr;
              }
              if (p & 1) va = -va;
              if (q & 1) vb = -vb;
              simd::store(Q + ((sz(d) * sz(nq) + sz(k)) * sz(NT) + sz((e * NA + i) * NB + j)) * W,
                          simd::select(sideA, va, vb));
            }
          }
    }
    if (!x.seg) lane_weights(x, t0);
    for (int c = 0; c < nmp; ++c) {
      const int pe[3] = {mp ? x.pm->i[c] : 0, mp ? x.pm->j[c] : 0, mp ? x.pm->k[c] : 0};
      for (int ca = 0; ca < nca; ++ca)
        for (int cb = 0; cb < ncb; ++cb) {
          const int pa[3] = {x.pa->i[ca], x.pa->j[ca], x.pa->k[ca]};
          const int pb[3] = {x.pb->i[cb], x.pb->j[cb], x.pb->k[cb]};
          vd f[6][3];  // [table][direction]
          for (int d = 0; d < 3; ++d)
            for (int k = 0; k < nq; ++k)
              f[k][d] = simd::load(Q + ((sz(d) * sz(nq) + sz(k)) * sz(NT) + sz((pe[d] * NA + pa[d]) * NB + pb[d])) * W);
          auto put = [&](int g, vd v) {
            accumulate(x, ((sz(g) * sz(nmp) + sz(c)) * sz(nca) + sz(ca)) * sz(ncb) + sz(cb), nel, v);
          };
          const vd* s0 = f[0];
          const vd* s1 = f[1];
          if (kind == kOverlapDeriv) {
            for (int u = 0; u < 3; ++u) put(u, s1[u] * s0[(u + 1) % 3] * s0[(u + 2) % 3]);
          } else if (kind == kKineticDeriv) {
            const vd h = simd::set1(-0.5);
            for (int u = 0; u < 3; ++u) {
              const int v = (u + 1) % 3, w = (u + 2) % 3;
              put(u, h * f[3][u] * s0[v] * s0[w] + s1[u] * (h * f[2][v] * s0[w] + s0[v] * (h * f[2][w])));
            }
          } else if (kind == kOverlapHess || kind == kKineticHess) {
            const bool kin = kind == kKineticHess;
            const vd h = simd::set1(-0.5);
            for (int g = 0; g < 6; ++g) {
              const int u = cu[g], v = cv[g];
              vd val;
              if (u == v) {
                const int w1 = (u + 1) % 3, w2 = (u + 2) % 3;
                val = kin ? h * f[4][u] * s0[w1] * s0[w2] + f[2][u] * (h * f[2][w1] * s0[w2] + s0[w1] * (h * f[2][w2]))
                          : f[2][u] * s0[w1] * s0[w2];
              } else {
                const int w = 3 - u - v;
                val = kin ? (h * f[3][u] * s1[v] + s1[u] * (h * f[3][v])) * s0[w] + s1[u] * s1[v] * (h * f[2][w])
                          : s1[u] * s1[v] * s0[w];
              }
              put(g, val);
            }
          } else if (kind == kMultipoleDeriv) {
            for (int u = 0; u < 3; ++u) {
              const vd o2 = s0[(u + 1) % 3] * s0[(u + 2) % 3];
              put(u, s1[u] * o2);
              put(3 + u, f[2][u] * o2);
            }
          } else {  // kMultipoleHess: tables D, SA, SB, P, AA, BB
            const vd* sb = f[2];
            for (int g = 0; g < 6; ++g) {
              const int u = cu[g], v = cv[g];
              if (u == v) {
                const vd o2 = s0[(u + 1) % 3] * s0[(u + 2) % 3];
                put(g, f[4][u] * o2);
                put(6 + g, f[5][u] * o2);
              } else {
                const vd o1 = s0[3 - u - v];
                put(g, s1[u] * s1[v] * o1);
                put(6 + g, sb[u] * sb[v] * o1);
              }
            }
            for (int u = 0; u < 3; ++u)
              for (int v = 0; v < 3; ++v)
                put(12 + 3 * u + v,
                    u == v ? f[3][u] * (s0[(u + 1) % 3] * s0[(u + 2) % 3]) : s1[u] * sb[v] * s0[3 - u - v]);
          }
        }
    }
  }
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies of the functions below (core/isa.hpp)
void one_body_gh(int kind, const ShellView& a, const ShellView& b, const double* origin, int order, Angular ang,
                 Workspace& ws, double* out);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
namespace {
void one_body_gh_block(int kind, const ShellView& a, const ShellView& b, const double* origin, int order,
                       Angular ang, Workspace& ws, double* out) {
  const bool mp = kind == kMultipole || kind == kMultipoleHess || kind == kMultipoleDeriv;  // origin, monomials
  if (!mp) order = 0;
  const int la = a.l, lb = b.l;
  const int Ka = a.ncontr, Kb = b.ncontr, Kab = Ka * Kb;
  const bool seg = Kab == 1;
  const bool sph = ang == Angular::Spherical;
  const int nca = ncart(la), ncb = ncart(lb);
  const bool hess = kind == kOverlapHess || kind == kKineticHess;
  const int ncomp = kind == kMultipole        ? multipole_ncomp(order)
                    : kind == kMultipoleHess  ? 21 * multipole_ncomp(order)
                    : kind == kMultipoleDeriv ? 6 * multipole_ncomp(order)
                    : kind == kOverlapDeriv || kind == kKineticDeriv ? 3
                    : hess                    ? 6
                                              : 1;
  // spherical folding of l <= 1 indices (not for multipoles: see header)
  const bool fold_ok = sph && !mp;
  const gh::CartPowers* pa = (fold_ok && la == 1) ? &kP1Sph : &gh::cart_powers(la);
  const gh::CartPowers* pb = (fold_ok && lb == 1) ? &kP1Sph : &gh::cart_powers(lb);
  double fold = 1.0;
  if (fold_ok) {
    if (la <= 1) fold *= la == 0 ? kF0 : kF1;
    if (lb <= 1) fold *= lb == 0 ? kF0 : kF1;
  }
  const bool tra = sph && (mp || la >= 2);
  const bool trb = sph && (mp || lb >= 2);
  const std::size_t nel = sz(ncomp) * sz(nca) * sz(ncb);

  Workspace::Scope scope(ws);
  const int npair = a.nprim * b.nprim;
  const int stride = (npair + W - 1) / W * W;
  double* R = ws.alloc(sz(kFields) * sz(stride > 0 ? stride : W) + sz(stride) * sz(Kab) + sz(Kab) * W +
                       nel * sz(Kab) * W);
  double* wpair = R + sz(kFields) * sz(stride > 0 ? stride : W);
  double* wv = wpair + sz(stride) * sz(Kab);
  double* accv = wv + sz(Kab) * W;
  std::memset(accv, 0, nel * sz(Kab) * W * sizeof(double));

  // ---- pass 1: primitive pairs t = ia * nb + ib (SIMD over t) ---------------------------------
  const double AB[3] = {a.center[0] - b.center[0], a.center[1] - b.center[1], a.center[2] - b.center[2]};
  const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
  double AO[3] = {0.0, 0.0, 0.0};
  if (mp)
    for (int d = 0; d < 3; ++d) AO[d] = a.center[d] - origin[d];
  double* ea_t = R + fA * sz(stride);  // exponents (kept for the kinetic gradients)
  double* eb_t = R + fB * sz(stride);
  double* w_t = R + fScale * sz(stride);
  // Kinds that choose the diffuse side per pair (kinetic energy, centre derivatives) group the primitive pairs by
  // side, so that nearly every vector of W pairs is on one side (pass2_fixed then builds only that side's table
  // entries). The order is role-independent, so (a, b) and (b, a) put the same primitive pairs into the same lanes
  // (T(a, b) = T(b, a)^T to round-off as before): first the pairs whose more diffuse function belongs to the "first"
  // shell (smaller (l, nprim, exps[0], centre)), then the others; in each group the first shell's primitive is the
  // outer index. Other kinds keep the natural order t = ia * nb + ib.
  const bool by_side = kind != kOverlap && kind != kMultipole;
  auto fill = [&](int t, int ia, int ib) {
    ea_t[t] = a.exps[ia];
    eb_t[t] = b.exps[ib];
    if (seg) {
      w_t[t] = a.coefs[ia] * b.coefs[ib] * fold;
    } else {
      w_t[t] = fold;
      for (int ka = 0; ka < Ka; ++ka)
        for (int kb = 0; kb < Kb; ++kb)
          wpair[sz(t) * sz(Kab) + sz(ka * Kb + kb)] = a.coefs[ka * a.nprim + ia] * b.coefs[kb * b.nprim + ib];
    }
  };
  bool last_aside = false;  // side (pass 2: A side iff a < b) of the last pair, for the padding lanes
  if (!by_side) {
    for (int t = 0; t < npair; ++t) fill(t, t / b.nprim, t % b.nprim);
  } else {
    auto key = [](const ShellView& s) {
      return std::make_tuple(s.l, s.nprim, s.exps[0], s.center[0], s.center[1], s.center[2]);
    };
    const bool a_first = !(key(b) < key(a));
    int t = 0;
    for (int g = 0; g < 2; ++g) {
      // group 0: the diffuse function in the first shell (a first: A side, a < b; b first: B side)
      auto take = [&](int ia, int ib) {
        const bool aside = a.exps[ia] < b.exps[ib];
        if ((aside == a_first) != (g == 0)) return;
        last_aside = aside;
        fill(t++, ia, ib);
      };
      if (a_first) {
        for (int ia = 0; ia < a.nprim; ++ia)
          for (int ib = 0; ib < b.nprim; ++ib) take(ia, ib);
      } else {
        for (int ib = 0; ib < b.nprim; ++ib)
          for (int ia = 0; ia < a.nprim; ++ia) take(ia, ib);
      }
    }
  }
  for (int t = npair; t < stride; ++t) {  // padding lanes: weight 0, harmless exponents on the side of the last pair
    ea_t[t] = 1.0;
    eb_t[t] = by_side && last_aside ? 2.0 : 1.0;
    w_t[t] = 0.0;
    for (int k = 0; k < Kab; ++k) wpair[sz(t) * sz(Kab) + sz(k)] = 0.0;
  }
  const double pi15 = kPi * std::sqrt(kPi);
  for (int t = 0; t < stride; t += W) {
    const vd ea = simd::load(ea_t + t), eb = simd::load(eb_t + t);
    const vd p = ea + eb;
    const vd is = simd::set1(1.0) / p;
    const vd sig = simd::sqrt(p) * is;  // p^-1/2
    const vd K = exp_neg(ea * eb * is * simd::set1(AB2));
    simd::store(R + fScale * sz(stride) + sz(t), simd::load(w_t + t) * K * simd::set1(pi15) * (is * sig));
    simd::store(R + fSig * sz(stride) + sz(t), sig);
    for (int d = 0; d < 3; ++d) {
      const vd pa_ = simd::set1(-AB[d]) * eb * is;  // P - A = -(b/p)(A - B)
      simd::store(R + (fPA + d) * sz(stride) + sz(t), pa_);
      simd::store(R + (fPB + d) * sz(stride) + sz(t), simd::set1(AB[d]) * ea * is);
      if (mp) simd::store(R + (fPO + d) * sz(stride) + sz(t), pa_ + simd::set1(AO[d]));
    }
  }

  // ---- pass 2 ------------------------------------------------------------------------------------
  const Ctx x{R, sz(stride), stride / W, la, lb, order, pa, pb, &gh::cart_powers(order), accv, seg, Kab, wpair, wv};
  const bool fixed = la <= 3 && lb <= 3 && order <= 2;
  if (kind == kOverlapHess || kind == kKineticHess || kind == kMultipoleHess || kind == kMultipoleDeriv ||
      ((kind == kOverlapDeriv || kind == kKineticDeriv) && !fixed)) {
    pass2_side(x, kind, ws);
  } else if (fixed) {
    const int slot = kind == kOverlap         ? 0
                     : kind == kKinetic       ? 1
                     : kind == kOverlapDeriv  ? 4
                     : kind == kKineticDeriv  ? 5
                                              : 1 + order;
    kPass2[sz(slot * 16 + la * 4 + lb)](x);
  } else {
    pass2_generic(x, kind, ws);
  }

  // ---- multipoles, spherical, la <= 1: the l <= 1 steps of the cart_to_sph sequence are a factor
  // and a permutation per element; they are fused into the lane reduction with exactly the products
  // the sequence performs (index a: t = c_a * x; index b, lb <= 1: c_b * t), so the result stays
  // bit-identical to cart_to_sph of the cartesian block.
  struct Map1 {
    int f[3];
    double v[3];
    bool ok;
  };
  static const Map1 kMap[2] = {
      {{0, 0, 0}, {kF0, 0.0, 0.0}, true},  // l = 0: math::cart2sph_transform multiplies by sqrt(1/(4 pi))
      [] {
        Map1 m{{0, 0, 0}, {0.0, 0.0, 0.0}, true};
        const math::Cart2SphRow* rows = math::cart2sph_sparse(1);
        for (int s = 0; s < 3; ++s) {
          if (rows[s].count != 1) m.ok = false;
          m.f[rows[s].idx[0]] = s;
          m.v[rows[s].idx[0]] = rows[s].val[0];
        }
        return m;
      }()};
  if (kind == kMultipole && sph && la <= 1 && kMap[1].ok) {
    const Map1& ma = kMap[la];
    const int nsa = nca, nsb = nsph(lb);
    double* t1 = lb <= 1 ? nullptr : ws.alloc(sz(ncomp) * sz(Ka * nsa) * sz(Kb * ncb));
    for (int c = 0; c < ncomp; ++c)
      for (int ka = 0; ka < Ka; ++ka)
        for (int kb = 0; kb < Kb; ++kb) {
          const std::size_t kk = sz(ka * Kb + kb);
          for (int ca = 0; ca < nca; ++ca) {
            const double* s = accv + ((kk * sz(ncomp) + sz(c)) * sz(nca) + sz(ca)) * sz(ncb) * W;
            const std::size_t row = (sz(c) * sz(Ka) + sz(ka)) * sz(nsa) + sz(ma.f[ca]);
            if (lb <= 1) {
              const Map1& mb = kMap[lb];
              double* o = out + row * sz(Kb * nsb) + sz(kb) * sz(nsb);
              for (int cb = 0; cb < ncb; ++cb) {
                const double t = ma.v[ca] * simd::hsum(simd::load(s + sz(cb) * W));
                o[mb.f[cb]] = mb.v[cb] * t;
              }
            } else {
              double* o = t1 + row * sz(Kb * ncb) + sz(kb) * sz(ncb);
              for (int cb = 0; cb < ncb; ++cb) o[cb] = ma.v[ca] * simd::hsum(simd::load(s + sz(cb) * W));
            }
          }
        }
    if (lb >= 2) math::cart2sph_transform(lb, sz(ncomp) * sz(Ka * nsa) * sz(Kb), 1, t1, out);
    return;
  }

  // ---- lane reduction into the contracted block [comp][ka][ca][kb][cb] ------------------------
  double* blk = (tra || trb) ? ws.alloc(nel * sz(Kab)) : out;
  for (int c = 0; c < ncomp; ++c)
    for (int ka = 0; ka < Ka; ++ka)
      for (int kb = 0; kb < Kb; ++kb) {
        const std::size_t kk = sz(ka * Kb + kb);
        for (int ca = 0; ca < nca; ++ca) {
          double* o = blk + ((sz(c) * sz(Ka) + sz(ka)) * sz(nca) + sz(ca)) * sz(Kb * ncb) + sz(kb) * sz(ncb);
          const double* s = accv + ((kk * sz(ncomp) + sz(c)) * sz(nca) + sz(ca)) * sz(ncb) * W;
          for (int cb = 0; cb < ncb; ++cb) o[cb] = simd::hsum(simd::load(s + sz(cb) * W));
        }
      }
  if (!tra && !trb) return;
  // cart -> sph in the order of kernel::cart_to_sph (index a, then index b)
  const int nsa = tra ? nsph(la) : nca;
  if (tra && trb) {
    double* t1 = ws.alloc(sz(ncomp) * sz(Ka * nsa) * sz(Kb * ncb));
    math::cart2sph_transform(la, sz(ncomp) * sz(Ka), sz(Kb * ncb), blk, t1);
    math::cart2sph_transform(lb, sz(ncomp) * sz(Ka * nsa) * sz(Kb), 1, t1, out);
  } else if (tra) {
    math::cart2sph_transform(la, sz(ncomp) * sz(Ka), sz(Kb * ncb), blk, out);
  } else {
    math::cart2sph_transform_last(lb, sz(ncomp) * sz(Ka * nca) * sz(Kb), blk, out);
  }
}

// Fixed order of two shells that does not depend on which is the bra: -1 / 1 if a comes before / after b, 0 if
// they are the same shell (equal data).
int shell_order(const ShellView& a, const ShellView& b) {
  auto cmp = [](auto x, auto y) { return x < y ? -1 : y < x ? 1 : 0; };
  int c = cmp(a.l, b.l);
  if (c == 0) c = cmp(a.nprim, b.nprim);
  if (c == 0) c = cmp(a.ncontr, b.ncontr);
  for (int d = 0; d < 3 && c == 0; ++d) c = cmp(a.center[d], b.center[d]);
  for (int i = 0; i < a.nprim && c == 0; ++i) c = cmp(a.exps[i], b.exps[i]);
  for (int i = 0; i < a.nprim * a.ncontr && c == 0; ++i) c = cmp(a.coefs[i], b.coefs[i]);
  return c;
}
}  // namespace

void one_body_gh(int kind, const ShellView& a, const ShellView& b, const double* origin, int order, Angular ang,
                 Workspace& ws, double* out) {
  BITE_ISA_TRY_AVX2(one_body_gh(kind, a, b, origin, order, ang, ws, out));
  check_l(a);
  check_l(b);
  // Kinetic energy: the Laplacian acts on the more diffuse function of each primitive pair, so the rounding of
  // <a|T|b> and <b|T|a> (and of T_ij, T_ji in the block of a shell with itself) differs. The block is therefore
  // computed for one fixed order of the two shells and transposed for the other, and the block of a shell with
  // itself is symmetrised: the assembled matrix is exactly symmetric. (Overlap and multipoles have no side choice.)
  if (kind != kKinetic) {
    one_body_gh_block(kind, a, b, origin, order, ang, ws, out);
    return;
  }
  const int ord = shell_order(a, b);
  const bool sph = ang == Angular::Spherical;
  const std::size_t da = sz(a.ncontr) * sz(sph ? nsph(a.l) : ncart(a.l));
  const std::size_t db = sz(b.ncontr) * sz(sph ? nsph(b.l) : ncart(b.l));
  const std::size_t ncomp = 1;
  if (ord <= 0) {
    one_body_gh_block(kind, a, b, origin, order, ang, ws, out);
    if (ord == 0)
      for (std::size_t c = 0; c < ncomp; ++c) {
        double* o = out + c * da * da;
        for (std::size_t i = 0; i < da; ++i)
          for (std::size_t j = 0; j < i; ++j) o[i * da + j] = o[j * da + i] = 0.5 * (o[i * da + j] + o[j * da + i]);
      }
    return;
  }
  Workspace::Scope scope(ws);
  double* t = ws.alloc(ncomp * da * db);
  one_body_gh_block(kind, b, a, origin, order, ang, ws, t);
  for (std::size_t c = 0; c < ncomp; ++c)
    for (std::size_t i = 0; i < da; ++i)
      for (std::size_t j = 0; j < db; ++j) out[(c * da + i) * db + j] = t[(c * db + j) * da + i];
}

BITE_ISA_END
}  // namespace bite::kernel
