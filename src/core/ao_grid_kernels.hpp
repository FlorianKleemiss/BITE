// Internal: the kernels of ao_values (bite/grid.hpp), shared by src/core/ao_grid.cpp (deriv 0..2, the dispatcher,
// ao_shell_radii), src/core/ao_grid_d3.cpp (deriv 3) and src/core/ao_grid_d4.cpp (deriv 4). See ao_grid.cpp for the
// formulas and the design.
// Everything here is internal to each translation unit (anonymous namespace) except the ao_detail declarations.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>

#include "bite/grid.hpp"
#include "core/portability.hpp"
#include "drivers/parallel.hpp"
#include "integrals/simd_exp.hpp"
#include "math/cart2sph.hpp"
#include "math/simd.hpp"

namespace bite {

namespace ao_detail {
/// ao_values for deriv > 2 (src/core/ao_grid_d3.cpp): deriv 3, deriv 4 through eval_d4, std::invalid_argument for any
/// other. Same arguments as the internal dispatcher eval of ao_grid.cpp.
void eval_d3(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
             const double* pts, int deriv, double* out);
/// ao_values at deriv 4 (src/core/ao_grid_d4.cpp), same arguments.
void eval_d4(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out, std::size_t npts,
             const double* pts, double* out);

/// The per-thread buffers of ao_grid.cpp (radial sums, batch buffer, exponential reuse plan and cache) for one call,
/// sized for ncomp components and nr radial sums per contraction; nslot as returned by plan_exp. Defined in
/// ao_grid.cpp, which owns the buffer type.
struct Work {
  template <class T>
  struct Ptr {  // what batch_loop reads from the buffers: data()
    T* p;
    T* data() const noexcept { return p; }
  };
  Ptr<simd::vd> radial, obuf, ecache;
  Ptr<const ShellView> views;  // the shells of the list, in list order
  Ptr<const int> eplan;
  Ptr<const unsigned char> sreuse;
  std::size_t nslot;
};
Work prepare(drv::ThreadState& st, const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out,
             int ncomp, int nr);
}  // namespace ao_detail

namespace {

using simd::vd;
constexpr int W = simd::width;
constexpr int kMaxCart = ncart(max_angular_momentum);
constexpr int kMaxSph = 2 * max_angular_momentum + 1;

/// Stores lanes 0..nv-1 of v[0..n) to the rows dst + lane * stride (n consecutive doubles per row).
inline void store_rows(const vd* v, int n, int nv, double* dst, std::size_t stride) {
  for (int l = 0; l < nv; ++l) {
    double* d = dst + static_cast<std::size_t>(l) * stride;
    for (int m = 0; m < n; ++m) d[m] = simd::lane(v[m], l);
  }
}

/// Stores lanes 0..nv-1 of v[0..n) (lane = point) to the rows dst + lane * stride: for full batches
/// 4 x 4 register transposes, so that every row receives whole vectors.
inline void store_block(const vd* v, std::size_t n, int nv, double* dst, std::size_t stride) {
  std::size_t m = 0;
#if BITE_SIMD_WIDTH == 4  // BITE_SHUF4: __builtin_shufflevector (clang), __builtin_shuffle (GCC 11)
  if (nv == 4)
    for (; m + 4 <= n; m += 4) {
      const vd a = v[m], b = v[m + 1], c = v[m + 2], d = v[m + 3];
      const vd t0 = BITE_SHUF4(a, b, 0, 4, 2, 6), t1 = BITE_SHUF4(a, b, 1, 5, 3, 7);
      const vd t2 = BITE_SHUF4(c, d, 0, 4, 2, 6), t3 = BITE_SHUF4(c, d, 1, 5, 3, 7);
      simd::store(dst + m, BITE_SHUF4(t0, t2, 0, 1, 4, 5));
      simd::store(dst + stride + m, BITE_SHUF4(t1, t3, 0, 1, 4, 5));
      simd::store(dst + 2 * stride + m, BITE_SHUF4(t0, t2, 2, 3, 6, 7));
      simd::store(dst + 3 * stride + m, BITE_SHUF4(t1, t3, 2, 3, 6, 7));
    }
#endif
  store_rows(v + m, static_cast<int>(n - m), nv, dst + m, stride);
}

// ---- compile-time angular part, l <= kLt ----------------------------------------------------------------
constexpr int kLt = 6;

constexpr double kSphDense[] = {
#include "math/cart2sph_tables.inc"
};

/// Sparse rows of the cart->sph block of one l (non-zeros of each row in column order), built at compile time
/// from the same table as math::cart2sph_sparse.
template <int L>
struct SphRows {
  static constexpr int ns = nsph(L), nc = ncart(L);
  int cnt[ns]{};
  int idx[ns][nc]{};
  double val[ns][nc]{};
  constexpr SphRows() {
    std::size_t off = 0;
    for (int k = 0; k < L; ++k) off += static_cast<std::size_t>(nsph(k) * ncart(k));
    for (int m = 0; m < ns; ++m)
      for (int c = 0; c < nc; ++c) {
        const double v = kSphDense[off + static_cast<std::size_t>(m * nc + c)];
        if (v != 0.0) {
          idx[m][cnt[m]] = c;
          val[m][cnt[m]] = v;
          ++cnt[m];
        }
      }
  }
};
template <int L>
inline constexpr SphRows<L> kSphRows{};

template <int L, int M, std::size_t... T>
inline vd sph_row(const vd* c, std::index_sequence<T...>) {
  constexpr const SphRows<L>& R = kSphRows<L>;
  vd v = simd::set1(R.val[M][0]) * c[R.idx[M][0]];
  ((v += simd::set1(R.val[M][T + 1]) * c[R.idx[M][T + 1]]), ...);
  return v;
}

/// Spherical components s[0..2L] (rows m = -L..L) of one shell from its cartesian ones c.
template <int L, std::size_t... M>
inline void sph_ct(const vd* c, vd* s, std::index_sequence<M...>) {
  ((s[M] = sph_row<L, static_cast<int>(M)>(c, std::make_index_sequence<kSphRows<L>.cnt[M] - 1>{})), ...);
}

struct Ijk {
  int i, j, k;
};
/// Exponents of cartesian component idx of shell l, lexicographic order (x^l first).
constexpr Ijk cart_ijk(int l, int idx) {
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j, --idx)
      if (idx == 0) return {i, j, l - i - j};
  return {0, 0, 0};
}

/// 1D factors of a monomial for deriv 3 and 4: f[n] = d^n/dx^n x^I = I!/(I-n)! x^(I-n), n = 0..N (N = 3 or 4), zero
/// vector for n > I. fac1d_rt is the same with I known only at run time (same operations, so the same bits). f[0..3]
/// are the same operations for N = 3 and N = 4.
template <int I, int N>
BITE_SIMD_INLINE void fac1d(const vd* p, vd* f) {
  const vd zero = simd::set1(0.0);
  f[0] = p[I];
  if constexpr (I > 0) f[1] = simd::set1(I) * p[I - 1];
  else f[1] = zero;
  if constexpr (I > 1) f[2] = simd::set1(I * (I - 1)) * p[I - 2];
  else f[2] = zero;
  if constexpr (I > 2) f[3] = simd::set1(I * (I - 1) * (I - 2)) * p[I - 3];
  else f[3] = zero;
  if constexpr (N >= 4) {
    if constexpr (I > 3) f[4] = simd::set1(I * (I - 1) * (I - 2) * (I - 3)) * p[I - 4];
    else f[4] = zero;
  }
}
template <int N>
BITE_SIMD_INLINE void fac1d_rt(int i, const vd* p, vd* f) {
  const vd zero = simd::set1(0.0);
  f[0] = p[i];
  f[1] = i > 0 ? simd::set1(i) * p[i - 1] : zero;
  f[2] = i > 1 ? simd::set1(i * (i - 1)) * p[i - 2] : zero;
  f[3] = i > 2 ? simd::set1(i * (i - 1) * (i - 2)) * p[i - 3] : zero;
  if constexpr (N >= 4) f[4] = i > 3 ? simd::set1(i * (i - 1) * (i - 2) * (i - 3)) * p[i - 4] : zero;
}

/// Third derivatives of cartesian component idx (components 10..19: xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz) from
/// the 1D factors of fac1d. Shared by both angular paths.
template <int NC>
BITE_SIMD_INLINE void cart_d3(const vd* fx, const vd* fy, const vd* fz, vd (*cart)[NC], int idx) {
  cart[10][idx] = fx[3] * fy[0] * fz[0];
  cart[11][idx] = fx[2] * fy[1] * fz[0];
  cart[12][idx] = fx[2] * fy[0] * fz[1];
  cart[13][idx] = fx[1] * fy[2] * fz[0];
  cart[14][idx] = fx[1] * fy[1] * fz[1];
  cart[15][idx] = fx[1] * fy[0] * fz[2];
  cart[16][idx] = fx[0] * fy[3] * fz[0];
  cart[17][idx] = fx[0] * fy[2] * fz[1];
  cart[18][idx] = fx[0] * fy[1] * fz[2];
  cart[19][idx] = fx[0] * fy[0] * fz[3];
}

/// Fourth derivatives of cartesian component idx (components 20..34: xxxx xxxy xxxz xxyy xxyz xxzz xyyy xyyz xyzz
/// xzzz yyyy yyyz yyzz yzzz zzzz) from the 1D factors of fac1d<., 4>. Shared by both angular paths.
template <int NC>
BITE_SIMD_INLINE void cart_d4(const vd* fx, const vd* fy, const vd* fz, vd (*cart)[NC], int idx) {
  cart[20][idx] = fx[4] * fy[0] * fz[0];
  cart[21][idx] = fx[3] * fy[1] * fz[0];
  cart[22][idx] = fx[3] * fy[0] * fz[1];
  cart[23][idx] = fx[2] * fy[2] * fz[0];
  cart[24][idx] = fx[2] * fy[1] * fz[1];
  cart[25][idx] = fx[2] * fy[0] * fz[2];
  cart[26][idx] = fx[1] * fy[3] * fz[0];
  cart[27][idx] = fx[1] * fy[2] * fz[1];
  cart[28][idx] = fx[1] * fy[1] * fz[2];
  cart[29][idx] = fx[1] * fy[0] * fz[3];
  cart[30][idx] = fx[0] * fy[4] * fz[0];
  cart[31][idx] = fx[0] * fy[3] * fz[1];
  cart[32][idx] = fx[0] * fy[2] * fz[2];
  cart[33][idx] = fx[0] * fy[1] * fz[3];
  cart[34][idx] = fx[0] * fy[0] * fz[4];
}

/// Component Idx of the cartesian polynomial and its derivatives up to D: the operations of shell_ang_rt
/// with i, j, k fixed.
template <int D, int L, int NC, int Idx>
inline void cart_one(const vd* px, const vd* py, const vd* pz, vd (*cart)[NC]) {
  constexpr Ijk q = cart_ijk(L, Idx);
  constexpr int i = q.i, j = q.j, k = q.k;
  cart[0][Idx] = px[i] * py[j] * pz[k];
  if constexpr (D >= 1) {
    const vd zero = simd::set1(0.0);
    vd dx = zero, dy = zero, dz = zero;
    if constexpr (i > 0) dx = simd::set1(i) * px[i - 1];
    if constexpr (j > 0) dy = simd::set1(j) * py[j - 1];
    if constexpr (k > 0) dz = simd::set1(k) * pz[k - 1];
    cart[1][Idx] = dx * py[j] * pz[k];
    cart[2][Idx] = px[i] * dy * pz[k];
    cart[3][Idx] = px[i] * py[j] * dz;
    if constexpr (D >= 2) {
      if constexpr (i > 1) cart[4][Idx] = simd::set1(i * (i - 1)) * px[i - 2] * py[j] * pz[k];
      else cart[4][Idx] = zero;
      cart[5][Idx] = dx * dy * pz[k];
      cart[6][Idx] = dx * py[j] * dz;
      if constexpr (j > 1) cart[7][Idx] = px[i] * simd::set1(j) * simd::set1(j - 1) * py[j - 2] * pz[k];
      else cart[7][Idx] = zero;
      cart[8][Idx] = px[i] * dy * dz;
      if constexpr (k > 1) cart[9][Idx] = px[i] * py[j] * simd::set1(k) * simd::set1(k - 1) * pz[k - 2];
      else cart[9][Idx] = zero;
      if constexpr (D >= 3) {
        constexpr int nfac = D >= 4 ? 5 : 4;
        vd fx[nfac], fy[nfac], fz[nfac];
        fac1d<i, nfac - 1>(px, fx);
        fac1d<j, nfac - 1>(py, fy);
        fac1d<k, nfac - 1>(pz, fz);
        cart_d3<NC>(fx, fy, fz, cart, Idx);
        if constexpr (D >= 4) cart_d4<NC>(fx, fy, fz, cart, Idx);
      }
    }
  }
}
template <int D, int L, int NC, std::size_t... I>
inline void cart_all(const vd* px, const vd* py, const vd* pz, vd (*cart)[NC], std::index_sequence<I...>) {
  (cart_one<D, L, NC, static_cast<int>(I)>(px, py, pz, cart), ...);
}

/// Number of radial sums per contraction: R0, R1, R2 (and R3 for deriv 3, R3 and R4 for deriv 4).
template <int D>
inline constexpr int kNr = D >= 4 ? 5 : D >= 3 ? 4 : 3;

/// Component index of the second derivative along axes a and b (4 + xx xy xz yy yz zz).
constexpr int i2(int a, int b) { return a > b ? i2(b, a) : 4 + (a == 0 ? b : a == 1 ? 2 + b : 5); }

/// Third derivative along axes A <= B <= C of function m (the formula of the file header, Kronecker terms resolved
/// at compile time). S: angular part [comp][m], component S3 its third derivative; u = x, y, z; u2[i2(a, b) - 4] =
/// u_a u_b; u3 = u_A u_B u_C.
template <int A, int B, int C, int S3, int LD>
BITE_SIMD_INLINE vd d3_out(const vd (*S)[LD], int m, const vd* u, const vd* u2, vd u3, vd R0, vd R1, vd R2, vd R3) {
  static_assert(A <= B && B <= C);
  const vd s0 = S[0][m];
  vd t1 = S[i2(A, B)][m] * u[C] + S[i2(A, C)][m] * u[B] + S[i2(B, C)][m] * u[A];
  vd t2 = S[1 + A][m] * u2[i2(B, C) - 4] + S[1 + B][m] * u2[i2(A, C) - 4] + S[1 + C][m] * u2[i2(A, B) - 4];
  if constexpr (A == C) {  // xxx: 3 S_x (R1) and 3 S x (R2)
    t1 += simd::set1(3.0) * S[1 + A][m];
    t2 += simd::set1(3.0) * s0 * u[A];
  } else if constexpr (A == B) {  // xxy: S_y and S y
    t1 += S[1 + C][m];
    t2 += s0 * u[C];
  } else if constexpr (B == C) {  // xyy: S_x and S x
    t1 += S[1 + A][m];
    t2 += s0 * u[A];
  }
  return S[S3][m] * R0 + t1 * R1 + t2 * R2 + s0 * u3 * R3;
}

// ---- deriv 4 (fourth derivatives, components 20..34), see the formula in ao_grid.cpp -----------------------------
// d^alpha chi = sum_{beta <= alpha} C(alpha, beta) d^beta S d^(alpha - beta) g (Leibniz; C = prod_i binom(alpha_i,
// beta_i)), with the derivatives of the radial part g(r^2) = sum_p c_p exp(-a_p r^2) per contraction,
//   d^gamma g = sum_{j <= gamma / 2} prod_i gamma_i! / (j_i! (gamma_i - 2 j_i)! 2^j_i) u^(gamma - 2j) R_(|gamma| - |j|)
// (product of the 1D Hermite expansions of exp(-a x^2); R_n = sum_p c_p (-2 a_p)^n e_p). The 35 d^gamma g (|gamma|
// <= 4) are formed once per contraction and batch (dg below), so per function a fourth derivative costs
// prod_i (alpha_i + 1) products (5 to 12), the terms with |beta| > l (zero angular derivatives) left out.

/// Derivative orders along x, y, z of output component c (the layout of bite/grid.hpp; the components of order n are
/// the cartesian components of l = n).
constexpr Ijk comp_ord(int c) {
  int n = 0;
  while (n < 4 && ao_ncomp(n) <= c) ++n;
  return cart_ijk(n, n == 0 ? c : c - ao_ncomp(n - 1));
}
constexpr int fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }

/// Terms of d^gamma g for component g: monomial u^(gamma - 2j) as a component index (0: none), radial sum index, factor.
struct GTerms {
  int n = 0;
  int mono[8]{}, r[8]{}, coef[8]{};
};
constexpr GTerms dg_terms(int g) {
  const Ijk o = comp_ord(g);
  const auto h = [](int k, int j) { return fact(k) / (fact(j) * fact(k - 2 * j) * (1 << j)); };
  GTerms t;
  for (int jx = 0; 2 * jx <= o.i; ++jx)
    for (int jy = 0; 2 * jy <= o.j; ++jy)
      for (int jz = 0; 2 * jz <= o.k; ++jz) {
        t.mono[t.n] = ao_comp(o.i - 2 * jx, o.j - 2 * jy, o.k - 2 * jz);
        t.r[t.n] = o.i + o.j + o.k - jx - jy - jz;
        t.coef[t.n] = h(o.i, jx) * h(o.j, jy) * h(o.k, jz);
        ++t.n;
      }
  return t;
}
template <int G>
inline constexpr GTerms kDg = dg_terms(G);

/// Leibniz terms of output component c (20..34) for an angular part with no derivatives above order LM: angular
/// component (beta), radial component (alpha - beta), binomial factor; beta = alpha first.
struct LTerms {
  int n = 0;
  int s[16]{}, g[16]{}, coef[16]{};
};
constexpr LTerms d4_terms(int c, int lm) {
  const Ijk a = comp_ord(c);
  const auto binom = [](int n, int k) { return fact(n) / (fact(k) * fact(n - k)); };
  LTerms t;
  for (int bx = a.i; bx >= 0; --bx)
    for (int by = a.j; by >= 0; --by)
      for (int bz = a.k; bz >= 0; --bz) {
        if (bx + by + bz > lm) continue;
        t.s[t.n] = ao_comp(bx, by, bz);
        t.g[t.n] = ao_comp(a.i - bx, a.j - by, a.k - bz);
        t.coef[t.n] = binom(a.i, bx) * binom(a.j, by) * binom(a.k, bz);
        ++t.n;
      }
  return t;
}
template <int C, int LM>
inline constexpr LTerms kD4 = d4_terms(C, LM);

/// One term coef * a * b (coef an integer known at compile time; no multiplication for 1).
template <int K>
BITE_SIMD_INLINE vd kterm(vd a, vd b) {
  if constexpr (K == 1) return a * b;
  else return simd::set1(static_cast<double>(K)) * a * b;
}

/// Term t of d^gamma g of component G from the monomials U (U[c] = u^(order of c), U[0] unused) and the radial sums
/// Rk[0..4].
template <int G, int T>
BITE_SIMD_INLINE vd dg_term(const vd* U, const vd* Rk) {
  constexpr int mono = kDg<G>.mono[T], r = kDg<G>.r[T], coef = kDg<G>.coef[T];
  if constexpr (mono == 0) {
    if constexpr (coef == 1) return Rk[r];
    else return simd::set1(static_cast<double>(coef)) * Rk[r];
  } else {
    return kterm<coef>(U[mono], Rk[r]);
  }
}
template <int G, std::size_t... T>
BITE_SIMD_INLINE vd dg_one(const vd* U, const vd* Rk, std::index_sequence<T...>) {
  vd v = dg_term<G, 0>(U, Rk);
  ((v += dg_term<G, static_cast<int>(T) + 1>(U, Rk)), ...);
  return v;
}
template <std::size_t... G>
BITE_SIMD_INLINE void dg_all(const vd* U, const vd* Rk, vd* dg, std::index_sequence<G...>) {
  ((dg[G] = dg_one<static_cast<int>(G)>(U, Rk, std::make_index_sequence<kDg<static_cast<int>(G)>.n - 1>{})), ...);
}

/// Fourth derivative, output component C, of function m: sum of the Leibniz terms of kD4<C, LM>.
template <int C, int LM, int T, int LD>
BITE_SIMD_INLINE vd d4_term(const vd (*S)[LD], int m, const vd* dg) {
  return kterm<kD4<C, LM>.coef[T]>(S[kD4<C, LM>.s[T]][m], dg[kD4<C, LM>.g[T]]);
}
template <int C, int LM, int LD, std::size_t... T>
BITE_SIMD_INLINE vd d4_one(const vd (*S)[LD], int m, const vd* dg, std::index_sequence<T...>) {
  vd v = d4_term<C, LM, 0>(S, m, dg);
  ((v += d4_term<C, LM, static_cast<int>(T) + 1>(S, m, dg)), ...);
  return v;
}
template <int LM, int LD, std::size_t... C>
BITE_SIMD_INLINE void d4_all(const vd (*S)[LD], int m, const vd* dg, vd* const* op, std::index_sequence<C...>) {
  ((op[20 + C][m] = d4_one<20 + static_cast<int>(C), LM>(S, m, dg,
                                                         std::make_index_sequence<kD4<20 + static_cast<int>(C), LM>.n - 1>{})),
   ...);
}

/// Value and derivatives of the contracted functions of one shell from the angular part S[comp][m]
/// (nf functions per contraction) and the radial sums R (kNr<D> per contraction: R0 .. R4), written to the
/// batch buffer obuf[comp][column] at column col. LM (deriv 4 only): angular derivatives above order LM are zero (the
/// shell's l when known at compile time), their Leibniz terms are left out. Sep (deriv 4, one primitive): S[20..34]
/// already hold the fourth derivatives divided by the radial part (shell_ang_d4sep), so components 20..34 are S R0.
template <int D, int LD, int LM = 4, bool Sep = false>
inline void shell_out(const vd (*S)[LD], int nf, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf, std::size_t nbf_out,
                      std::size_t col) {
  constexpr int nc = ao_ncomp(D), nr = kNr<D>;
  [[maybe_unused]] vd u[3], u2[6], u3[10];
  if constexpr (D >= 3) {
    u[0] = x, u[1] = y, u[2] = z;
    u2[0] = x * x, u2[1] = x * y, u2[2] = x * z, u2[3] = y * y, u2[4] = y * z, u2[5] = z * z;
    u3[0] = u2[0] * x, u3[1] = u2[0] * y, u3[2] = u2[0] * z, u3[3] = u2[3] * x, u3[4] = u2[1] * z;
    u3[5] = u2[5] * x, u3[6] = u2[3] * y, u3[7] = u2[3] * z, u3[8] = u2[5] * y, u3[9] = u2[5] * z;
  }
  [[maybe_unused]] vd U[35];  // deriv 4: all monomials u^gamma, |gamma| <= 4, indexed as the output components
  if constexpr (D >= 4 && !Sep) {
    for (int i = 0; i < 3; ++i) U[1 + i] = u[i];
    for (int i = 0; i < 6; ++i) U[4 + i] = u2[i];
    for (int i = 0; i < 10; ++i) U[10 + i] = u3[i];
    U[20] = u3[0] * x, U[21] = u3[0] * y, U[22] = u3[0] * z, U[23] = u3[3] * x, U[24] = u3[1] * z;
    U[25] = u3[5] * x, U[26] = u3[6] * x, U[27] = u3[7] * x, U[28] = u3[8] * x, U[29] = u3[9] * x;
    U[30] = u3[6] * y, U[31] = u3[6] * z, U[32] = u3[7] * z, U[33] = u3[8] * z, U[34] = u3[9] * z;
  }
  for (int k = 0; k < ncontr; ++k) {
    const std::size_t ck = col + static_cast<std::size_t>(k) * static_cast<std::size_t>(nf);
    vd* op[nc];  // writes straight into the batch buffer
    for (int c = 0; c < nc; ++c) op[c] = obuf + c * nbf_out + ck;
    const vd R0 = R[nr * k], R1 = R[nr * k + 1], R2 = R[nr * k + 2];
    [[maybe_unused]] vd R3;
    if constexpr (D >= 3) R3 = R[nr * k + 3];
    [[maybe_unused]] vd dg[35];  // deriv 4: d^gamma g of this contraction, |gamma| <= 4
    if constexpr (D >= 4 && !Sep) dg_all(U, R + nr * k, dg, std::make_index_sequence<35>{});
    for (int m = 0; m < nf; ++m) {
      const vd s0 = S[0][m];
      op[0][m] = s0 * R0;
      if constexpr (D >= 1) {
        const vd sx = S[1][m], sy = S[2][m], sz = S[3][m];
        op[1][m] = sx * R0 + s0 * x * R1;
        op[2][m] = sy * R0 + s0 * y * R1;
        op[3][m] = sz * R0 + s0 * z * R1;
        if constexpr (D >= 2) {
          const vd two = simd::set1(2.0);
          op[4][m] = S[4][m] * R0 + two * sx * x * R1 + s0 * (R1 + x * x * R2);
          op[5][m] = S[5][m] * R0 + (sx * y + sy * x) * R1 + s0 * x * y * R2;
          op[6][m] = S[6][m] * R0 + (sx * z + sz * x) * R1 + s0 * x * z * R2;
          op[7][m] = S[7][m] * R0 + two * sy * y * R1 + s0 * (R1 + y * y * R2);
          op[8][m] = S[8][m] * R0 + (sy * z + sz * y) * R1 + s0 * y * z * R2;
          op[9][m] = S[9][m] * R0 + two * sz * z * R1 + s0 * (R1 + z * z * R2);
          if constexpr (D >= 3) {
            op[10][m] = d3_out<0, 0, 0, 10>(S, m, u, u2, u3[0], R0, R1, R2, R3);
            op[11][m] = d3_out<0, 0, 1, 11>(S, m, u, u2, u3[1], R0, R1, R2, R3);
            op[12][m] = d3_out<0, 0, 2, 12>(S, m, u, u2, u3[2], R0, R1, R2, R3);
            op[13][m] = d3_out<0, 1, 1, 13>(S, m, u, u2, u3[3], R0, R1, R2, R3);
            op[14][m] = d3_out<0, 1, 2, 14>(S, m, u, u2, u3[4], R0, R1, R2, R3);
            op[15][m] = d3_out<0, 2, 2, 15>(S, m, u, u2, u3[5], R0, R1, R2, R3);
            op[16][m] = d3_out<1, 1, 1, 16>(S, m, u, u2, u3[6], R0, R1, R2, R3);
            op[17][m] = d3_out<1, 1, 2, 17>(S, m, u, u2, u3[7], R0, R1, R2, R3);
            op[18][m] = d3_out<1, 2, 2, 18>(S, m, u, u2, u3[8], R0, R1, R2, R3);
            op[19][m] = d3_out<2, 2, 2, 19>(S, m, u, u2, u3[9], R0, R1, R2, R3);
            if constexpr (D >= 4) {
              if constexpr (Sep) {
                for (int c = 20; c < 35; ++c) op[c][m] = S[c][m] * R0;
              } else {
                d4_all<LM>(S, m, dg, op, std::make_index_sequence<15>{});
              }
            }
          }
        }
      }
    }
  }
}

// ---- deriv 4, shells of one primitive: separable form ------------------------------------------------------------
// For one primitive, chi = c x^i y^j z^k e^(-a r^2) factorises per axis: d^alpha chi = c e P_i^(ax)(x) P_j^(ay)(y)
// P_k^(az)(z) with d^n/dx^n (x^i e^(-a x^2)) = P_i^(n)(x) e^(-a x^2), P_i^(0) = x^i and P_i^(n+1) = i P_(i-1)^(n) - 2a
// P_(i+1)^(n) (differentiate x^i e^(-a x^2) once, then n times). Components 20..34 are then two products per cartesian
// function (cart->sph as for the other components) and one product with R0 = c e per output function, instead of the
// Leibniz sum (up to 126 products per function) and the 35 d^gamma g per contraction. Used for one-primitive shells
// with 1 <= l <= 6 (def2 and cc polarisation and outer valence shells are uncontracted; also 3-4 % faster for p shells
// than the Leibniz sum, measured); s shells (one Leibniz term per component) and contracted shells keep the sum.

/// P[n][i] = P_i^(n) for n = 0..4, i = 0..L+4-n, from the powers p[0..L+4] of one coordinate; m2a = -2a.
template <int L>
BITE_SIMD_INLINE void d4_ptab(const vd* p, vd m2a, vd (*P)[L + 5]) {
  for (int i = 0; i <= L + 4; ++i) P[0][i] = p[i];
  for (int n = 0; n < 4; ++n) {
    P[n + 1][0] = m2a * P[n][1];
    for (int i = 1; i <= L + 3 - n; ++i) P[n + 1][i] = simd::set1(static_cast<double>(i)) * P[n][i - 1] + m2a * P[n][i + 1];
  }
}
template <int L, int NC, int Idx, std::size_t... T>
BITE_SIMD_INLINE void d4_sep_one(const vd (*Px)[L + 5], const vd (*Py)[L + 5], const vd (*Pz)[L + 5], vd (*cart)[NC],
                                 std::index_sequence<T...>) {
  constexpr Ijk q = cart_ijk(L, Idx);
  ((cart[20 + T][Idx] = Px[comp_ord(20 + static_cast<int>(T)).i][q.i] * Py[comp_ord(20 + static_cast<int>(T)).j][q.j] *
                        Pz[comp_ord(20 + static_cast<int>(T)).k][q.k]),
   ...);
}
template <int L, int NC, std::size_t... I>
BITE_SIMD_INLINE void d4_sep_all(const vd (*Px)[L + 5], const vd (*Py)[L + 5], const vd (*Pz)[L + 5], vd (*cart)[NC],
                                 std::index_sequence<I...>) {
  (d4_sep_one<L, NC, static_cast<int>(I)>(Px, Py, Pz, cart, std::make_index_sequence<15>{}), ...);
}

/// Deriv 4, l = L >= 1, one primitive of exponent a (any number of contractions): components 0..19 by the operations of
/// shell_ang<3, L> (so equal to deriv 3 bit for bit), components 20..34 by the separable form above.
template <int L>
BITE_SIMD_INLINE void shell_ang_d4sep(bool sph, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf, std::size_t nbf_out,
                                      std::size_t col, double a) {
  constexpr int ncc = ncart(L), ns = nsph(L);
  vd px[L + 5], py[L + 5], pz[L + 5];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
  for (int n = 1; n <= L + 4; ++n) {
    px[n] = px[n - 1] * x;
    py[n] = py[n - 1] * y;
    pz[n] = pz[n - 1] * z;
  }
  vd cart[35][ncc];
  cart_all<3, L, ncc>(px, py, pz, cart, std::make_index_sequence<ncc>{});
  {
    const vd m2a = simd::set1(-2.0 * a);
    vd Px[5][L + 5], Py[5][L + 5], Pz[5][L + 5];
    d4_ptab<L>(px, m2a, Px);
    d4_ptab<L>(py, m2a, Py);
    d4_ptab<L>(pz, m2a, Pz);
    d4_sep_all<L, ncc>(Px, Py, Pz, cart, std::make_index_sequence<ncc>{});
  }
  if (sph) {
    vd sbuf[35][ns];
    for (int c = 0; c < 35; ++c) sph_ct<L>(cart[c], sbuf[c], std::make_index_sequence<ns>{});
    shell_out<4, ns, L, true>(sbuf, ns, x, y, z, R, ncontr, obuf, nbf_out, col);
  } else {
    shell_out<4, ncc, L, true>(cart, ncc, x, y, z, R, ncontr, obuf, nbf_out, col);
  }
}

/// Angular part and output of one shell, l = L known at compile time. Always inlined: with two batch loops (with
/// and without exponential reuse) every instance has two call sites, and clang then kept them out of line.
template <int D, int L>
BITE_SIMD_INLINE void shell_ang(bool sph, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf, std::size_t nbf_out,
                                std::size_t col, [[maybe_unused]] double asep) {
  if constexpr (D >= 4 && L >= 1) {  // asep > 0: the exponent of a one-primitive shell
    if (asep > 0.0) return shell_ang_d4sep<L>(sph, x, y, z, R, ncontr, obuf, nbf_out, col, asep);
  }
  constexpr int nc = ao_ncomp(D), ncc = ncart(L), ns = nsph(L);
  vd px[L + 1], py[L + 1], pz[L + 1];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
  for (int n = 1; n <= L; ++n) {
    px[n] = px[n - 1] * x;
    py[n] = py[n - 1] * y;
    pz[n] = pz[n - 1] * z;
  }
  vd cart[nc][ncc];
  cart_all<D, L, ncc>(px, py, pz, cart, std::make_index_sequence<ncc>{});
  if (sph) {
    vd sbuf[nc][ns];
    for (int c = 0; c < nc; ++c) sph_ct<L>(cart[c], sbuf[c], std::make_index_sequence<ns>{});
    shell_out<D, ns, (D >= 4 ? L : 4)>(sbuf, ns, x, y, z, R, ncontr, obuf, nbf_out, col);
  } else {
    shell_out<D, ncc, (D >= 4 ? L : 4)>(cart, ncc, x, y, z, R, ncontr, obuf, nbf_out, col);
  }
}

/// Angular part and output of one shell, any l (runtime loops, generic sparse cart->sph); used for l > kLt. Always
/// inlined, as shell_ang.
template <int D>
BITE_SIMD_INLINE void shell_ang_rt(int l, bool sph, vd x, vd y, vd z, const vd* R, int ncontr, vd* obuf,
                                   std::size_t nbf_out, std::size_t col) {
  constexpr int nc = ao_ncomp(D);
  const int nf = sph ? nsph(l) : ncart(l);
  vd cart[nc][kMaxCart], sbuf[nc][kMaxSph];
  vd px[max_angular_momentum + 1], py[max_angular_momentum + 1], pz[max_angular_momentum + 1];
  px[0] = py[0] = pz[0] = simd::set1(1.0);
  const vd zero = simd::set1(0.0);
  for (int n = 1; n <= l; ++n) {
    px[n] = px[n - 1] * x;
    py[n] = py[n - 1] * y;
    pz[n] = pz[n - 1] * z;
  }
  int idx = 0;
  for (int i = l; i >= 0; --i)
    for (int j = l - i; j >= 0; --j, ++idx) {
      const int k = l - i - j;
      cart[0][idx] = px[i] * py[j] * pz[k];
      if constexpr (D >= 1) {
        const vd dx = i ? simd::set1(i) * px[i - 1] : zero, dy = j ? simd::set1(j) * py[j - 1] : zero,
                 dz = k ? simd::set1(k) * pz[k - 1] : zero;
        cart[1][idx] = dx * py[j] * pz[k];
        cart[2][idx] = px[i] * dy * pz[k];
        cart[3][idx] = px[i] * py[j] * dz;
        if constexpr (D >= 2) {
          cart[4][idx] = i > 1 ? simd::set1(i * (i - 1)) * px[i - 2] * py[j] * pz[k] : zero;
          cart[5][idx] = dx * dy * pz[k];
          cart[6][idx] = dx * py[j] * dz;
          cart[7][idx] = j > 1 ? px[i] * simd::set1(j) * simd::set1(j - 1) * py[j - 2] * pz[k] : zero;
          cart[8][idx] = px[i] * dy * dz;
          cart[9][idx] = k > 1 ? px[i] * py[j] * simd::set1(k) * simd::set1(k - 1) * pz[k - 2] : zero;
          if constexpr (D >= 3) {
            constexpr int nfac = D >= 4 ? 5 : 4;
            vd fx[nfac], fy[nfac], fz[nfac];
            fac1d_rt<nfac - 1>(i, px, fx);
            fac1d_rt<nfac - 1>(j, py, fy);
            fac1d_rt<nfac - 1>(k, pz, fz);
            cart_d3<kMaxCart>(fx, fy, fz, cart, idx);
            if constexpr (D >= 4) cart_d4<kMaxCart>(fx, fy, fz, cart, idx);
          }
        }
      }
    }
  if (sph) {
    const math::Cart2SphRow* srow = math::cart2sph_sparse(l);
    for (int c = 0; c < nc; ++c)
      for (int m = 0; m < nf; ++m) {
        vd v = zero;
        for (int t = 0; t < srow[m].count; ++t) v += simd::set1(srow[m].val[t]) * cart[c][srow[m].idx[t]];
        sbuf[c][m] = v;
      }
    shell_out<D, kMaxSph>(sbuf, nf, x, y, z, R, ncontr, obuf, nbf_out, col);
  } else {
    shell_out<D, kMaxCart>(cart, nf, x, y, z, R, ncontr, obuf, nbf_out, col);
  }
}

/// Deriv 4: shell_ang<4, L> and shell_ang_rt<4> as functions of their own, shared by both batch loops. Inlined into
/// them, all variants (l, spherical / cartesian, separable or not) end up in one function, which took clang more than
/// 10 minutes to compile; the call costs little against the 35 components of a shell. L < 0: any l.
template <int L>
BITE_NOINLINE void shell_ang_d4(int l, bool sph, const vd& x, const vd& y, const vd& z, const vd* R, int ncontr,
                                vd* obuf, std::size_t nbf_out, std::size_t col, double asep) {
  if constexpr (L >= 0) shell_ang<4, L>(sph, x, y, z, R, ncontr, obuf, nbf_out, col, asep);
  else shell_ang_rt<4>(l, sph, x, y, z, R, ncontr, obuf, nbf_out, col);
}

// The values of one batch go to a [comp][column] buffer of vectors first and leave it row by row with
// whole-vector stores (store_block). Reuse: the exponentials follow work.eplan / work.sreuse (plan_exp); without
// it every primitive computes its own.
template <int D, bool Reuse, class Buf>
BITE_SIMD_INLINE void batch_loop(const Basis& basis, const std::size_t* /*shells*/, std::size_t nsh, std::size_t nbf_out,
                                 std::size_t npts, const double* pts, double* out, Buf& work) {
  constexpr int nc = ao_ncomp(D);
  const bool sph = basis.angular() == Angular::Spherical;
  const std::size_t plane = npts * nbf_out;
  auto& radial = work.radial;  // R0, R1, R2 (R3, R4) per contraction
  auto& obuf = work.obuf;      // [comp][column] of one batch
  const ShellView* const views = work.views.data();
  const int* const eplan = work.eplan.data();
  const unsigned char* const sreuse = work.sreuse.data();
  vd* const ecache = work.ecache.data();
  const vd zero = simd::set1(0.0), ezero = simd::set1(kernel::kExpNegZero);

  for (std::size_t g0 = 0; g0 < npts; g0 += W) {
    const int nv = static_cast<int>(std::min<std::size_t>(W, npts - g0));
    vd X, Y, Z;
    {
      alignas(64) double bx[W], by[W], bz[W];
      for (int l = 0; l < W; ++l) {
        const double* p = pts + 3 * (g0 + static_cast<std::size_t>(std::min(l, nv - 1)));
        bx[l] = p[0];
        by[l] = p[1];
        bz[l] = p[2];
      }
      X = simd::load(bx);
      Y = simd::load(by);
      Z = simd::load(bz);
    }
    double* rows = out + g0 * nbf_out;
    std::size_t col = 0;
    const int* ep = eplan;  // reuse plan of the primitives of shell s
    for (std::size_t s = 0; s < nsh; ++s) {
      const ShellView& sh = views[s];
      const vd x = X - simd::set1(sh.center[0]), y = Y - simd::set1(sh.center[1]), z = Z - simd::set1(sh.center[2]);
      const vd r2 = x * x + y * y + z * z;

      // radial sums; exp_of(p, a) gives exp(-a r^2) of primitive p, computed or taken from ecache
      vd* R = radial.data();
      std::fill(R, R + kNr<D> * sh.ncontr, zero);
      // exp_of(p, arg, e) returns false when exp(-arg) is +0 in every lane (kExpNegZero): the primitive then adds +0 or
      // -0 to the sums, which never changes them (they start at +0 and cannot become -0), so it is skipped
      const auto radial_sums = [&](auto exp_of) BITE_LAMBDA_INLINE {
        for (int p = 0; p < sh.nprim; ++p) {
          const double a = sh.exps[p];
          vd e;
          if (!exp_of(p, simd::set1(a) * r2, e)) continue;
          if constexpr (D == 0) {
            for (int k = 0; k < sh.ncontr; ++k) R[3 * k] += simd::set1(sh.coefs[k * sh.nprim + p]) * e;
          } else if constexpr (D >= 4) {  // R0 .. R3 as for deriv 3, R4 = sum c (16 a^4) e
            const vd e1 = simd::set1(-2.0 * a) * e, e2 = simd::set1(4.0 * a * a) * e;
            const vd e3 = simd::set1(-8.0 * a * a * a) * e, e4 = simd::set1(16.0 * a * a * a * a) * e;
            for (int k = 0; k < sh.ncontr; ++k) {
              const vd c = simd::set1(sh.coefs[k * sh.nprim + p]);
              R[5 * k] += c * e;
              R[5 * k + 1] += c * e1;
              R[5 * k + 2] += c * e2;
              R[5 * k + 3] += c * e3;
              R[5 * k + 4] += c * e4;
            }
          } else if constexpr (D >= 3) {
            const vd e1 = simd::set1(-2.0 * a) * e, e2 = simd::set1(4.0 * a * a) * e;
            const vd e3 = simd::set1(-8.0 * a * a * a) * e;
            for (int k = 0; k < sh.ncontr; ++k) {
              const vd c = simd::set1(sh.coefs[k * sh.nprim + p]);
              R[4 * k] += c * e;
              R[4 * k + 1] += c * e1;
              R[4 * k + 2] += c * e2;
              R[4 * k + 3] += c * e3;
            }
          } else {
            const vd e1 = simd::set1(-2.0 * a) * e, e2 = simd::set1(4.0 * a * a) * e;
            for (int k = 0; k < sh.ncontr; ++k) {
              const vd c = simd::set1(sh.coefs[k * sh.nprim + p]);
              R[3 * k] += c * e;
              R[3 * k + 1] += c * e1;
              R[3 * k + 2] += c * e2;
            }
          }
        }
      };
      // shells without repeated primitives keep the plain loop (no per-primitive branch)
      if (Reuse && sreuse[s]) {
        radial_sums([&](int p, vd arg, vd& e) BITE_LAMBDA_INLINE {
          const int code = ep[p];
          if (code & 1) {
            e = ecache[(code >> 1) - 1];
            return true;
          }
          if (simd::all(simd::gt(arg, ezero))) {
            if (code != 0) ecache[(code >> 1) - 1] = zero;
            return false;
          }
          e = kernel::exp_neg(arg);
          if (code != 0) ecache[(code >> 1) - 1] = e;
          return true;
        });
      } else {
        radial_sums([&](int, vd arg, vd& e) BITE_LAMBDA_INLINE {
          if (simd::all(simd::gt(arg, ezero))) return false;
          e = kernel::exp_neg(arg);
          return true;
        });
      }

      // angular polynomial, its derivatives, cart->sph and the output of every contraction
      vd* ob = obuf.data();
      const double asep = D >= 4 && sh.nprim == 1 ? sh.exps[0] : 0.0;  // deriv 4: separable form (shell_ang_d4sep)
      if constexpr (D >= 4) {
        switch (sh.l) {
          case 0: shell_ang_d4<0>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 1: shell_ang_d4<1>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 2: shell_ang_d4<2>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 3: shell_ang_d4<3>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 4: shell_ang_d4<4>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 5: shell_ang_d4<5>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 6: shell_ang_d4<6>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          default: shell_ang_d4<-1>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
        }
      } else {
        switch (sh.l) {
          case 0: shell_ang<D, 0>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 1: shell_ang<D, 1>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 2: shell_ang<D, 2>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 3: shell_ang<D, 3>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 4: shell_ang<D, 4>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 5: shell_ang<D, 5>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          case 6: shell_ang<D, 6>(sph, x, y, z, R, sh.ncontr, ob, nbf_out, col, asep); break;
          default: shell_ang_rt<D>(sh.l, sph, x, y, z, R, sh.ncontr, ob, nbf_out, col); break;
        }
      }
      static_assert(kLt == 6, "the switch above covers l = 0..kLt");
      col += static_cast<std::size_t>(sh.nfunc);
      if constexpr (Reuse) ep += sh.nprim;
    }
    for (int c = 0; c < nc; ++c) store_block(obuf.data() + c * nbf_out, nbf_out, nv, rows + c * plane, nbf_out);
  }
}

}  // namespace
}  // namespace bite
