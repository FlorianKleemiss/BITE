// Fused pnucp kernel (declared in pnucp_kernel.hpp).
//
// For a primitive pair, d/dx x_A^i exp(-a x_A^2) = i x_A^(i-1) - 2a x_A^(i+1), so the 1-D expansion of
// d_x G_i(a) d_x G_j(b) in Hermite Gaussians is
//   D_t^{ij} = 4ab E_t^{i+1,j+1} - 2a j E_t^{i+1,j-1} - 2b i E_t^{i-1,j+1} + ij E_t^{i-1,j-1},  t <= i+j+2,
// all from the one table E(la+1, lb+1). With the charge-summed Rsum_{tuv} (L = la+lb+2, as in nuclear_batch.cpp):
//   W_ab = (2 pi / p) sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz)_{tuv} Rsum_{tuv},
// contracted in three stages (contract() below): the z sums depend only on (ka, kb) and are shared by every
// cartesian pair with those z powers, the y and x sums run per pair over the shared z intermediates.
#include "integrals/pnucp_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {
inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }

// Map box rows to the charge kernel's Hermite order once for each L. In box order the
// innermost z contraction reads consecutive elements.
const std::vector<int>& box_to_herm(int L) {
  static const auto maps = [] {
    std::array<std::vector<int>, 2 * max_angular_momentum + 1> out;
    for (int l = 0; l <= 2 * max_angular_momentum; ++l)
      for (int t = 0; t <= l; ++t)
        for (int u = 0; u <= l - t; ++u)
          for (int v = 0; v <= l - t - u; ++v) out[sz(l)].push_back(md::herm_index(t, u, v));
    return out;
  }();
  return maps[sz(L)];
}

inline double dot(const double* a, const double* r, int n) noexcept {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += a[i] * r[i];
  return sum;
}

// D tables of the three directions from E (both in the layout of e_size(la+1, lb+1)); entries t > i+j+2 untouched.
// Each term is added only over the t range where its E factor can be nonzero (E^{i'j'}_t = 0 for t > i'+j'), so the
// result equals the full-range sum bit for bit and the inner loops carry no branches. LA, LB >= 0 fix la, lb at
// compile time (see primitive_loop); -1 takes them from the arguments.
template <int LA, int LB>
[[gnu::always_inline]] inline void derivative_tables(int la_rt, int lb_rt, double a, double b, const double* E,
                                                     double* D) noexcept {
  const int la = LA >= 0 ? LA : la_rt, lb = LB >= 0 ? LB : lb_rt;
  const int La = la + 1, Lb = lb + 1;
  const std::size_t n1 = md::e_size(La, Lb);
  const double cpp = 4.0 * a * b;
  for (int d = 0; d < 3; ++d) {
    const double* e = E + sz(d) * n1;
    double* o = D + sz(d) * n1;
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        const double* pp = e + md::e_index(La, Lb, i + 1, j + 1, 0);
        double* oo = o + md::e_index(La, Lb, i, j, 0);
        for (int t = 0; t <= i + j + 2; ++t) oo[t] = cpp * pp[t];
        if (j > 0) {
          const double* pm = e + md::e_index(La, Lb, i + 1, j - 1, 0);
          const double c = -2.0 * a * j;
          for (int t = 0; t <= i + j; ++t) oo[t] += c * pm[t];
        }
        if (i > 0) {
          const double* mp = e + md::e_index(La, Lb, i - 1, j + 1, 0);
          const double c = -2.0 * b * i;
          for (int t = 0; t <= i + j; ++t) oo[t] += c * mp[t];
        }
        if (i > 0 && j > 0) {
          const double* mm = e + md::e_index(La, Lb, i - 1, j - 1, 0);
          const double c = static_cast<double>(i * j);
          for (int t = 0; t <= i + j - 2; ++t) oo[t] += c * mm[t];
        }
      }
  }
}

// prim[ca*ncb + cb] = sum_{tuv} (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz) R, E and D in the (la+1, lb+1) layout, factorised:
//   G[t][u] = sum_v Ez[v] R_tuv (t+u <= T),  H[t][u] = sum_v Dz[v] R_tuv (t+u <= T-2),  T = L - ka - kb,
// once per z-power pair (ka, kb), then per cartesian pair with those z powers
//   W = sum_t Dx[t] sum_u Ey[u] G[t][u] + sum_t Ex[t] sum_u (Ey[u] H[t][u] + Dy[u] G[t][u]).
// Every R index read has t+u+v <= L (an E factor is zero beyond i+j, a D factor beyond i+j+2). ca_of / cb_of map
// (j, k) to the cartesian index (j * (l+1) + k); G and H hold (L+1)^2 doubles each.
template <int LA, int LB>
[[gnu::always_inline]] inline void contract(int la_rt, int lb_rt, const double* E, const double* D, const double* R,
                                            const int* ca_of, const int* cb_of, double* G, double* H,
                                            double* prim) noexcept {
  const int la = LA >= 0 ? LA : la_rt, lb = LB >= 0 ? LB : lb_rt;
  const int La = la + 1, Lb = lb + 1, ncb = ncart(lb);
  const int L = la + lb + 2;
  const std::size_t n1 = md::e_size(La, Lb);
  const double *Ex = E, *Ey = E + n1, *Ez = E + 2 * n1;
  const double *Dx = D, *Dy = D + n1, *Dz = D + 2 * n1;
  for (int ka = 0; ka <= la; ++ka)
    for (int kb = 0; kb <= lb; ++kb) {
      const int nz = ka + kb, T = L - nz, S = T + 1;  // S: row stride of G and H
      const double* ez = Ez + md::e_index(La, Lb, ka, kb, 0);
      const double* dz = Dz + md::e_index(La, Lb, ka, kb, 0);
      for (int t = 0; t <= T; ++t) {
        const double* line = R + md::box_off(L, t, 0);
        double* g = G + sz(t) * sz(S);
        double* h = H + sz(t) * sz(S);
        for (int u = 0; u <= T - t; ++u) {
          g[u] = dot(ez, line, nz + 1);
          if (t + u <= T - 2) h[u] = dot(dz, line, nz + 3);
          line += L - t - u + 1;
        }
      }
      for (int ja = 0; ja <= la - ka; ++ja) {
        const int ia = la - ka - ja;
        const int ca = ca_of[ja * (la + 1) + ka];
        for (int jb = 0; jb <= lb - kb; ++jb) {
          const int ib = lb - kb - jb;
          const int tx = ia + ib, ty = ja + jb;
          const std::size_t ox = md::e_index(La, Lb, ia, ib, 0), oy = md::e_index(La, Lb, ja, jb, 0);
          const double *ex = Ex + ox, *dx = Dx + ox, *ey = Ey + oy, *dy = Dy + oy;
          double acc = 0.0;
          for (int t = 0; t <= tx; ++t) {
            const double* g = G + sz(t) * sz(S);
            const double* h = H + sz(t) * sz(S);
            double ye = 0.0, yd = 0.0;
            for (int u = 0; u <= ty; ++u) {
              ye += ey[u] * g[u];
              yd += ey[u] * h[u] + dy[u] * g[u];
            }
            yd += dy[ty + 1] * g[ty + 1] + dy[ty + 2] * g[ty + 2];
            acc += dx[t] * ye + ex[t] * yd;
          }
          for (int t = tx + 1; t <= tx + 2; ++t) acc += dx[t] * dot(ey, G + sz(t) * sz(S), ty + 1);
          prim[sz(ca) * sz(ncb) + sz(cb_of[jb * (lb + 1) + kb])] = acc;
        }
      }
    }
}

void accumulate_pair(const ContractionIndex& a, const ContractionIndex& b, double scale, const double* prim,
                     double* out, std::size_t stride) noexcept {
  for (int i = 0; i < a.ncontr; ++i) {
    const double ca = a.w[sz(i) * sz(a.stride)];
    if (ca == 0.0) continue;
    for (int j = 0; j < b.ncontr; ++j) {
      const double cb = b.w[sz(j) * sz(b.stride)];
      if (cb == 0.0) continue;
      const double w = (scale * ca) * cb;
      double* dst = out + sz(i) * sz(a.ncart) * stride + sz(j) * sz(b.ncart);
      for (int ca_index = 0; ca_index < a.ncart; ++ca_index) {
        double* row = dst + sz(ca_index) * stride;
        const double* src = prim + sz(ca_index) * sz(b.ncart);
        for (int cb_index = 0; cb_index < b.ncart; ++cb_index) row[cb_index] += w * src[cb_index];
      }
    }
  }
}
// md::hermite_e_1d(la, lb, ...) with the same operations in the same order (bit-identical), inlined so that fixed
// LA, LB unroll it; -1 calls md::hermite_e_1d.
template <int LA, int LB>
[[gnu::always_inline]] inline void e_1d(int la_rt, int lb_rt, double a, double b, double XAB, double* E) noexcept {
  if constexpr (LA < 0 || LB < 0) {
    md::hermite_e_1d(la_rt, lb_rt, a, b, XAB, E);
  } else {
    constexpr int la = LA, lb = LB;
    std::fill_n(E, md::e_size(la, lb), 0.0);
    const double p = a + b;
    const double oo2p = 0.5 / p;
    const double XPA = -(b / p) * XAB;
    const double XPB = (a / p) * XAB;
    const double mu = a * b / p;
    auto at = [&](int i, int j) noexcept { return E + md::e_index(la, lb, i, j, 0); };
    at(0, 0)[0] = std::exp(-mu * XAB * XAB);
    for (int i = 0; i < la; ++i) {  // raise i with j = 0
      const double* s = at(i, 0);
      double* d = at(i + 1, 0);
      for (int t = 0; t <= i + 1; ++t) {
        double v = XPA * s[t];  // s[i+1] == 0
        if (t > 0) v += oo2p * s[t - 1];
        if (t + 1 <= i) v += (t + 1) * s[t + 1];
        d[t] = v;
      }
    }
    for (int i = 0; i <= la; ++i)  // raise j for every i
      for (int j = 0; j < lb; ++j) {
        const double* s = at(i, j);
        double* d = at(i, j + 1);
        const int tmax = i + j;  // s[t] = 0 for t > tmax
        for (int t = 0; t <= tmax + 1; ++t) {
          double v = (t <= tmax) ? XPB * s[t] : 0.0;
          if (t > 0) v += oo2p * s[t - 1];
          if (t + 1 <= tmax) v += (t + 1) * s[t + 1];
          d[t] = v;
        }
      }
  }
}

struct Buffers {
  std::size_t nq;
  const double *cx, *cy, *cz, *w;  // charges with q != 0 (structure of arrays), w = -q
  const int *ca_of, *cb_of, *permutation;
  double *G, *H, *E, *D, *prim, *Rsum, *Rbox, *scratch;
};

// All primitive pairs of the shell pair, accumulated into contr. LA, LB >= 0: a.l, b.l fixed at compile time, so the
// small loops of the frequent low-l pairs have constant bounds; -1: any l.
template <int LA, int LB>
void primitive_loop(const ShellView& a, const ShellView& b, const Buffers& f, double* contr,
                    std::size_t contr_stride) noexcept {
  const int la = LA >= 0 ? LA : a.l, lb = LB >= 0 ? LB : b.l, L = la + lb + 2;
  const std::size_t esz = md::e_size(la + 1, lb + 1);
  const int nh = md::nherm(L);
  double* E = f.E;
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib];
      const double p = ea + eb;
      for (int d = 0; d < 3; ++d)  // as md::hermite_e_3d(la + 1, lb + 1, ...)
        e_1d<LA < 0 ? -1 : LA + 1, LB < 0 ? -1 : LB + 1>(la + 1, lb + 1, ea, eb, a.center[d] - b.center[d],
                                                         E + sz(d) * esz);
      if (E[0] * E[esz] * E[2 * esz] == 0.0) continue;  // Gaussian product underflows
      double P[3];
      for (int d = 0; d < 3; ++d) {  // as nuclear_batch.cpp: P = A exactly for coincident centres
        const double XAB = a.center[d] - b.center[d];
        P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB : b.center[d] + (ea / p) * XAB;
      }
      md::hermite_r_batch_sum(L, p, P, f.nq, f.cx, f.cy, f.cz, f.w, 0.0, f.Rsum, f.scratch);
      for (int h = 0; h < nh; ++h) f.Rbox[h] = f.Rsum[f.permutation[h]];
      derivative_tables<LA, LB>(la, lb, ea, eb, E, f.D);
      contract<LA, LB>(la, lb, E, f.D, f.Rbox, f.ca_of, f.cb_of, f.G, f.H, f.prim);
      accumulate_pair(contraction_index(a, ia), contraction_index(b, ib), 2.0 * md::pi / p, f.prim, contr,
                      contr_stride);
    }
}

using LoopFn = void (*)(const ShellView&, const ShellView&, const Buffers&, double*, std::size_t) noexcept;
constexpr int fixed_l = 3;  // every (la, lb) <= (3, 3) has its own instantiation (up to f: def2-TZVP, cc-pVTZ)

template <int... I>
constexpr std::array<LoopFn, sizeof...(I)> loop_table(std::integer_sequence<int, I...>) {
  return {&primitive_loop<I / (fixed_l + 1), I % (fixed_l + 1)>...};
}
constexpr auto fixed_loops = loop_table(std::make_integer_sequence<int, (fixed_l + 1) * (fixed_l + 1)>());
}  // namespace

void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out, std::size_t stride) {
  Workspace::Scope scope(ws);
  const int la = a.l, lb = b.l, L = la + lb + 2;
  const int nca = ncart(la), ncb = ncart(lb);
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  const bool cart = ang == Angular::Cartesian;
  if (stride == 0) stride = cart ? cols : sz(b.nfunc);
  const std::size_t contr_stride = cart ? stride : cols;
  double* contr = cart ? out : ws.alloc(rows * cols);
  for (std::size_t i = 0; i < rows; ++i) std::fill_n(contr + i * contr_stride, cols, 0.0);

  std::size_t nq = 0;
  for (const PointCharge& c : q)
    if (c.charge != 0.0) ++nq;
  if (nq > 0) {
    double* cx = ws.alloc(nq);
    double* cy = ws.alloc(nq);
    double* cz = ws.alloc(nq);
    double* w = ws.alloc(nq);
    std::size_t k = 0;
    for (const PointCharge& c : q) {
      if (c.charge == 0.0) continue;
      cx[k] = c.position[0];
      cy[k] = c.position[1];
      cz[k] = c.position[2];
      w[k] = -c.charge;
      ++k;
    }
    int ca_of[10 * 10], cb_of[10 * 10];  // cartesian index of the powers (j, k) at [j * (l+1) + k], l <= 9
    for (int c = 0; c < nca; ++c) {
      int i, j, k;
      cart_powers(la, c, i, j, k);
      ca_of[j * (la + 1) + k] = c;
    }
    for (int c = 0; c < ncb; ++c) {
      int i, j, k;
      cart_powers(lb, c, i, j, k);
      cb_of[j * (lb + 1) + k] = c;
    }
    const std::size_t esz = md::e_size(la + 1, lb + 1);
    const std::vector<int>& permutation = box_to_herm(L);
    Buffers f{};
    f.nq = nq;
    f.cx = cx;
    f.cy = cy;
    f.cz = cz;
    f.w = w;
    f.ca_of = ca_of;
    f.cb_of = cb_of;
    f.permutation = permutation.data();
    f.G = ws.alloc(sz(L + 1) * sz(L + 1));
    f.H = ws.alloc(sz(L + 1) * sz(L + 1));
    f.E = ws.alloc(3 * esz);
    f.D = ws.alloc(3 * esz);
    f.prim = ws.alloc(sz(nca) * sz(ncb));
    f.Rsum = ws.alloc(sz(md::nherm(L)));
    f.Rbox = ws.alloc(permutation.size());
    f.scratch = ws.alloc(md::hermite_r_batch_scratch_size(L));
    // shortcut: shells above f take the run-time-bound loop (no own instantiation, to bound the code size); primitive
    // pairs are screened only by the underflow test; spherical blocks go through a workspace block before cart->sph.
    const LoopFn loop =
        la <= fixed_l && lb <= fixed_l ? fixed_loops[sz(la * (fixed_l + 1) + lb)] : &primitive_loop<-1, -1>;
    loop(a, b, f, contr, contr_stride);
  }
  if (!cart) {
    double* temp = ws.alloc(sz(a.nfunc) * cols);
    math::cart2sph_transform(la, sz(a.ncontr), cols, contr, temp);
    for (std::size_t i = 0; i < sz(a.nfunc); ++i)
      math::cart2sph_transform(lb, sz(b.ncontr), 1, temp + i * cols, out + i * stride);
  }
}

// =================================================================================================
// First derivatives (pnucp_deriv_atoms, pnucp_gradient; drivers/pnucp_deriv.cpp)
// =================================================================================================
// Per primitive pair, with R^c_tuv = R_tuv(p, P - C_c) of order L1 = la + lb + 3 (one batch over the charges):
//  * function centre A (auxiliary-shell form): d/dA_x of a primitive is 2 alpha G_{i+1} - i G_{i-1}, which commutes
//    with the electron derivatives inside W, so
//        dW/dA_x [a][b] = 2 alpha W[a + 1_x][b] - a_x W[a - 1_x][b]
//    with the primitive W blocks of the shells la + 1 and la - 1: contract() over E(la+2, lb+1) and the box-L1 table,
//    and over E(la, lb+1) and the box-(L1-2) table of the charge-summed R;
//  * charge c: d/dC_x R_tuv(P - C) = -R_{t+1,u,v}, so dW/dC_x = -contract() of the (la, lb) tables with the R table
//    shifted by e_x (box order of L = la + lb + 2, read from the order-L1 table);
//  * B by translational invariance: dB = -(dA + sum_c dC_c) (in the drivers).
// The density-contracted form contracts the weights with the (la, lb) tables once per primitive pair
// (contract_t, the transpose of contract) and dots the result with every charge's shifted R table.
namespace {

constexpr int kChargeChunk = 64;  // charges per R batch (bounds the R buffer to nherm(L1) x 64 doubles)

// box(L) index -> herm index of (t, u, v) + e_x, x = 0, 1, 2 (into a table of order L + 1)
const std::array<std::vector<int>, 3>& box_shift_to_herm(int L) {
  static const auto maps = [] {
    std::array<std::array<std::vector<int>, 3>, 2 * max_angular_momentum> out;
    for (int l = 0; l < 2 * max_angular_momentum; ++l)
      for (int t = 0; t <= l; ++t)
        for (int u = 0; u <= l - t; ++u)
          for (int v = 0; v <= l - t - u; ++v) {
            out[sz(l)][0].push_back(md::herm_index(t + 1, u, v));
            out[sz(l)][1].push_back(md::herm_index(t, u + 1, v));
            out[sz(l)][2].push_back(md::herm_index(t, u, v + 1));
          }
    return out;
  }();
  return maps[sz(L)];
}

// Transpose of contract(): X[box(L)] = sum_{ca, cb} M[ca][cb] (Dx Ey Ez + Ex Dy Ez + Ex Ey Dz)_{tuv}, OVERWRITTEN,
// so that sum_h X[h] R[h] = sum_{ca, cb} M[ca][cb] contract(R)[ca][cb] for every box-L table R. Factorised as
// contract(): per z-power pair (ka, kb) the x-y sums go to G (Dx Ey + Ex Dy, t+u <= T) and H (Ex Ey, t+u <= T-2),
// then X[t][u][v] += G[t][u] Ez[v] + H[t][u] Dz[v].
template <int LA, int LB>
[[gnu::always_inline]] inline void contract_t(int la_rt, int lb_rt, const double* E, const double* D, const double* M,
                                              const int* ca_of, const int* cb_of, double* G, double* H,
                                              double* X) noexcept {
  const int la = LA >= 0 ? LA : la_rt, lb = LB >= 0 ? LB : lb_rt;
  const int La = la + 1, Lb = lb + 1, ncb = ncart(lb);
  const int L = la + lb + 2;
  const std::size_t n1 = md::e_size(La, Lb);
  const double *Ex = E, *Ey = E + n1, *Ez = E + 2 * n1;
  const double *Dx = D, *Dy = D + n1, *Dz = D + 2 * n1;
  std::fill_n(X, md::nherm(L), 0.0);
  for (int ka = 0; ka <= la; ++ka)
    for (int kb = 0; kb <= lb; ++kb) {
      const int nz = ka + kb, T = L - nz, S = T + 1;
      std::fill_n(G, sz(S) * sz(S), 0.0);
      std::fill_n(H, sz(S) * sz(S), 0.0);
      bool any = false;
      for (int ja = 0; ja <= la - ka; ++ja) {
        const int ia = la - ka - ja;
        const int ca = ca_of[ja * (la + 1) + ka];
        for (int jb = 0; jb <= lb - kb; ++jb) {
          const int ib = lb - kb - jb;
          const double m = M[sz(ca) * sz(ncb) + sz(cb_of[jb * (lb + 1) + kb])];
          if (m == 0.0) continue;
          any = true;
          const int tx = ia + ib, ty = ja + jb;
          const std::size_t ox = md::e_index(La, Lb, ia, ib, 0), oy = md::e_index(La, Lb, ja, jb, 0);
          const double *ex = Ex + ox, *dx = Dx + ox, *ey = Ey + oy, *dy = Dy + oy;
          for (int t = 0; t <= tx + 2; ++t) {
            double* g = G + sz(t) * sz(S);
            const double c = m * dx[t];
            for (int u = 0; u <= ty; ++u) g[u] += c * ey[u];
          }
          for (int t = 0; t <= tx; ++t) {
            double* g = G + sz(t) * sz(S);
            double* h = H + sz(t) * sz(S);
            const double c = m * ex[t];
            for (int u = 0; u <= ty + 2; ++u) g[u] += c * dy[u];
            for (int u = 0; u <= ty; ++u) h[u] += c * ey[u];
          }
        }
      }
      if (!any) continue;
      const double* ez = Ez + md::e_index(La, Lb, ka, kb, 0);
      const double* dz = Dz + md::e_index(La, Lb, ka, kb, 0);
      for (int t = 0; t <= T; ++t)
        for (int u = 0; u <= T - t; ++u) {
          double* x = X + md::box_off(L, t, u);
          const double gv = G[sz(t) * sz(S) + sz(u)];
          for (int v = 0; v <= nz; ++v) x[v] += gv * ez[v];
          if (t + u <= T - 2) {
            const double hv = H[sz(t) * sz(S) + sz(u)];
            for (int v = 0; v <= nz + 2; ++v) x[v] += hv * dz[v];
          }
        }
    }
}

struct DerivCtx {
  // the evaluated charges (q != 0), in the order of q: position, weight -q, charge q, group, index in q
  std::size_t nq = 0;
  const double *cx = nullptr, *cy = nullptr, *cz = nullptr, *w = nullptr, *qc = nullptr;
  const int *grp = nullptr, *qidx = nullptr;
  int ngroup = 0;
  bool need_a = false;  // dA and the charge-summed derivative
  bool contracted = false;
  // cartesian index of the powers (j, k) at [j * (l + 1) + k] for la - 1, la, la + 1, lb
  const int *cam = nullptr, *ca0 = nullptr, *cap = nullptr, *cb = nullptr;
  // [x][ca]: index of a + 1_x in la + 1, of a - 1_x in la - 1 (-1: none), the power a_x
  const int *pidx = nullptr, *midx = nullptr;
  const double* mfac = nullptr;
  double *E0, *D0, *Ep, *Dp, *Em, *Dm, *G, *H, *P0, *Pp, *Pm, *dAp, *Rc, *Rsum, *Rg, *Rbox, *Rbm, *Rs, *X, *M, *scratch,
      *PCx, *PCy, *PCz;
  std::size_t ldr = 0;
  // blocks: cartesian contracted accumulators [3 + 3 ngroup + 3][rows][cols] (dA, groups, all charges)
  double* acc = nullptr;
  std::size_t cols = 0, cblk = 0;
  // contracted: cartesian contracted weights [rows][cols]; results
  const double* Wc = nullptr;
  double gA[3] = {0, 0, 0}, gC[3] = {0, 0, 0};
  double* gq = nullptr;
};

// All primitive pairs of the shell pair (see the comment above). LA, LB >= 0 fix a.l, b.l at compile time (the
// l + 1 and l - 1 shells then use fixed bounds as well); -1: any l.
template <int LA, int LB>
void deriv_loop(const ShellView& a, const ShellView& b, DerivCtx& f) noexcept {
  constexpr int LAp = LA < 0 ? -1 : LA + 1, LAm = LA <= 0 ? -1 : LA - 1;
  constexpr int EA0 = LA < 0 ? -1 : LA + 1, EAp = LA < 0 ? -1 : LA + 2, EAm = LA <= 0 ? -1 : LA;
  constexpr int EB = LB < 0 ? -1 : LB + 1;
  const int la = LA >= 0 ? LA : a.l, lb = LB >= 0 ? LB : b.l;
  const int L = la + lb + 2, L1 = L + 1;
  const int nca = ncart(la), ncb = ncart(lb), nab = nca * ncb;
  const std::size_t es0 = md::e_size(la + 1, lb + 1), esp = md::e_size(la + 2, lb + 1);
  const std::size_t esm = la > 0 ? md::e_size(la, lb + 1) : 0;
  const int nh = md::nherm(L), nh1 = md::nherm(L1);
  const std::array<std::vector<int>, 3>& shift = box_shift_to_herm(L);
  const std::vector<int>& bp = box_to_herm(L1);
  const std::vector<int>* bm = la > 0 ? &box_to_herm(L - 1) : nullptr;
  const std::size_t ldr = f.ldr;
  for (int ia = 0; ia < a.nprim; ++ia)
    for (int ib = 0; ib < b.nprim; ++ib) {
      const double ea = a.exps[ia], eb = b.exps[ib];
      const double p = ea + eb;
      double XAB[3];
      for (int d = 0; d < 3; ++d) {
        XAB[d] = a.center[d] - b.center[d];
        e_1d<EA0, EB>(la + 1, lb + 1, ea, eb, XAB[d], f.E0 + sz(d) * es0);
      }
      if (f.E0[0] * f.E0[es0] * f.E0[2 * es0] == 0.0) continue;  // Gaussian product underflows
      const ContractionIndex cia = contraction_index(a, ia), cib = contraction_index(b, ib);
      if (f.contracted) {  // primitive weights M[ca][cb] = sum_{i,j} c_i c_j Wc[i ca][j cb]
        std::fill_n(f.M, nab, 0.0);
        bool any = false;
        for (int i = 0; i < cia.ncontr; ++i) {
          const double ci = cia.w[sz(i) * sz(cia.stride)];
          if (ci == 0.0) continue;
          for (int j = 0; j < cib.ncontr; ++j) {
            const double cij = ci * cib.w[sz(j) * sz(cib.stride)];
            if (cij == 0.0) continue;
            for (int x = 0; x < nca; ++x) {
              const double* src = f.Wc + (sz(i) * sz(nca) + sz(x)) * f.cols + sz(j) * sz(ncb);
              double* dst = f.M + sz(x) * sz(ncb);
              for (int y = 0; y < ncb; ++y) dst[y] += cij * src[y];
            }
          }
        }
        for (int e = 0; e < nab && !any; ++e) any = f.M[e] != 0.0;
        if (!any) continue;
      }
      double P[3];
      for (int d = 0; d < 3; ++d)  // as pnucp_pair: P = A exactly for coincident centres
        P[d] = ea >= eb ? a.center[d] - (eb / p) * XAB[d] : b.center[d] + (ea / p) * XAB[d];
      const double pref = 2.0 * md::pi / p;
      derivative_tables<LA, LB>(la, lb, ea, eb, f.E0, f.D0);
      if (f.need_a) {
        for (int d = 0; d < 3; ++d) e_1d<EAp, EB>(la + 2, lb + 1, ea, eb, XAB[d], f.Ep + sz(d) * esp);
        derivative_tables<LAp, LB>(la + 1, lb, ea, eb, f.Ep, f.Dp);
        if (la > 0) {
          for (int d = 0; d < 3; ++d) e_1d<EAm, EB>(la, lb + 1, ea, eb, XAB[d], f.Em + sz(d) * esm);
          derivative_tables<LAm, LB>(la - 1, lb, ea, eb, f.Em, f.Dm);
        }
        std::fill_n(f.Rsum, nh1, 0.0);
      }
      if (f.contracted) contract_t<LA, LB>(la, lb, f.E0, f.D0, f.M, f.ca0, f.cb, f.G, f.H, f.X);
      if (!f.contracted) std::fill_n(f.Rg, sz(f.ngroup) * sz(nh1), 0.0);
      for (std::size_t c0 = 0; c0 < f.nq; c0 += kChargeChunk) {
        const std::size_t n = std::min<std::size_t>(kChargeChunk, f.nq - c0);
        for (std::size_t i = 0; i < n; ++i) {
          f.PCx[i] = P[0] - f.cx[c0 + i];
          f.PCy[i] = P[1] - f.cy[c0 + i];
          f.PCz[i] = P[2] - f.cz[c0 + i];
        }
        md::hermite_r_batch_common_alpha(L1, n, p, f.PCx, f.PCy, f.PCz, 0.0, f.Rc, ldr, f.scratch);
        if (f.need_a)  // charge by charge in the order of q
          for (int h = 0; h < nh1; ++h) {
            const double* r = f.Rc + sz(h) * ldr;
            double s = f.Rsum[h];
            for (std::size_t i = 0; i < n; ++i) s += f.w[c0 + i] * r[i];
            f.Rsum[h] = s;
          }
        if (!f.contracted) {
          for (std::size_t i = 0; i < n; ++i) {
            const int g = f.grp[c0 + i];
            if (g < 0) continue;
            double* rg = f.Rg + sz(g) * sz(nh1);
            const double wi = f.w[c0 + i];
            for (int h = 0; h < nh1; ++h) rg[h] += wi * f.Rc[sz(h) * ldr + i];
          }
        } else {  // charge position: d/dC_x of (-q) pref sum_h X[h] R_h = q pref sum_h X[h] R_{h+e_x}
          for (std::size_t i = 0; i < n; ++i) {
            const double* r = f.Rc + i;
            const double qp = f.qc[c0 + i] * pref;
            for (int x = 0; x < 3; ++x) {
              const int* s = shift[sz(x)].data();
              double t = 0.0;
              for (int h = 0; h < nh; ++h) t += f.X[h] * r[sz(s[h]) * ldr];
              const double v = qp * t;
              f.gq[3 * sz(f.qidx[c0 + i]) + sz(x)] += v;
              f.gC[x] += v;
            }
          }
        }
      }
      if (f.need_a) {
        // primitive W blocks of the shells la + 1 and la - 1, then dW/dA_x = 2 alpha W[a + 1_x] - a_x W[a - 1_x]
        for (int h = 0; h < nh1; ++h) f.Rbox[h] = f.Rsum[bp[sz(h)]];
        contract<LAp, LB>(la + 1, lb, f.Ep, f.Dp, f.Rbox, f.cap, f.cb, f.G, f.H, f.Pp);
        if (la > 0) {
          const int nhm = md::nherm(L - 1);
          for (int h = 0; h < nhm; ++h) f.Rbm[h] = f.Rsum[(*bm)[sz(h)]];
          contract<LAm, LB>(la - 1, lb, f.Em, f.Dm, f.Rbm, f.cam, f.cb, f.G, f.H, f.Pm);
        }
        const double a2 = 2.0 * ea;
        for (int x = 0; x < 3; ++x) {
          double* o = f.dAp + sz(x) * sz(nab);
          for (int ca = 0; ca < nca; ++ca) {
            const double* pp = f.Pp + sz(f.pidx[x * nca + ca]) * sz(ncb);
            double* oo = o + sz(ca) * sz(ncb);
            for (int cb = 0; cb < ncb; ++cb) oo[cb] = a2 * pp[cb];
            const int mi = f.midx[x * nca + ca];
            if (mi >= 0) {
              const double* pm = f.Pm + sz(mi) * sz(ncb);
              const double fm = f.mfac[x * nca + ca];
              for (int cb = 0; cb < ncb; ++cb) oo[cb] -= fm * pm[cb];
            }
          }
        }
        if (f.contracted) {
          for (int x = 0; x < 3; ++x) {
            const double* o = f.dAp + sz(x) * sz(nab);
            double s = 0.0;
            for (int e = 0; e < nab; ++e) s += f.M[e] * o[e];
            f.gA[x] += pref * s;
          }
        } else {
          for (int x = 0; x < 3; ++x)
            accumulate_pair(cia, cib, pref, f.dAp + sz(x) * sz(nab), f.acc + sz(x) * f.cblk, f.cols);
          const std::size_t all = 3 + 3 * sz(f.ngroup);
          for (int x = 0; x < 3; ++x) {
            const int* s = shift[sz(x)].data();
            for (int h = 0; h < nh; ++h) f.Rs[h] = f.Rsum[s[h]];
            contract<LA, LB>(la, lb, f.E0, f.D0, f.Rs, f.ca0, f.cb, f.G, f.H, f.P0);
            accumulate_pair(cia, cib, -pref, f.P0, f.acc + (all + sz(x)) * f.cblk, f.cols);
          }
        }
      }
      if (!f.contracted)
        for (int g = 0; g < f.ngroup; ++g) {
          const double* rg = f.Rg + sz(g) * sz(nh1);
          for (int x = 0; x < 3; ++x) {
            const int* s = shift[sz(x)].data();
            for (int h = 0; h < nh; ++h) f.Rs[h] = rg[s[h]];
            contract<LA, LB>(la, lb, f.E0, f.D0, f.Rs, f.ca0, f.cb, f.G, f.H, f.P0);
            accumulate_pair(cia, cib, -pref, f.P0, f.acc + (3 + 3 * sz(g) + sz(x)) * f.cblk, f.cols);
          }
        }
    }
}

using DerivLoopFn = void (*)(const ShellView&, const ShellView&, DerivCtx&) noexcept;
template <int... I>
constexpr std::array<DerivLoopFn, sizeof...(I)> deriv_loop_table(std::integer_sequence<int, I...>) {
  return {&deriv_loop<I / (fixed_l + 1), I % (fixed_l + 1)>...};
}
constexpr auto fixed_deriv_loops = deriv_loop_table(std::make_integer_sequence<int, (fixed_l + 1) * (fixed_l + 1)>());

void check_deriv_l(const ShellView& a, const ShellView& b) {
  if (a.l > pnucp_deriv_max_l || b.l > pnucp_deriv_max_l)
    throw std::invalid_argument("bite: pnucp derivatives need shells with l <= " + std::to_string(pnucp_deriv_max_l));
}

// Sets up everything of f but the charges, the mode flags and the outputs; arrays from ws.
void deriv_setup(const ShellView& a, const ShellView& b, DerivCtx& f, int* maps, Workspace& ws) {
  const int la = a.l, lb = b.l, L1 = la + lb + 3;
  const int nca = ncart(la), ncb = ncart(lb), ncap = ncart(la + 1), ncam = la > 0 ? ncart(la - 1) : 1;
  int* cam = maps;          // [121] each
  int* ca0 = maps + 121;
  int* cap = maps + 242;
  int* cbm = maps + 363;
  int* pidx = maps + 484;   // [3 * 55]
  int* midx = maps + 649;
  auto fill = [](int l, int* m) {
    for (int c = 0; c < ncart(l); ++c) {
      int i, j, k;
      cart_powers(l, c, i, j, k);
      m[j * (l + 1) + k] = c;
    }
  };
  if (la > 0) fill(la - 1, cam);
  fill(la, ca0);
  fill(la + 1, cap);
  fill(lb, cbm);
  double* mfac = ws.alloc(3 * sz(nca));
  for (int c = 0; c < nca; ++c) {
    int pw[3];
    cart_powers(la, c, pw[0], pw[1], pw[2]);
    for (int x = 0; x < 3; ++x) {
      int up[3] = {pw[0], pw[1], pw[2]}, dn[3] = {pw[0], pw[1], pw[2]};
      ++up[x];
      --dn[x];
      pidx[x * nca + c] = cap[up[1] * (la + 2) + up[2]];
      midx[x * nca + c] = pw[x] > 0 ? cam[dn[1] * la + dn[2]] : -1;
      mfac[x * nca + c] = pw[x];
    }
  }
  f.cam = cam;
  f.ca0 = ca0;
  f.cap = cap;
  f.cb = cbm;
  f.pidx = pidx;
  f.midx = midx;
  f.mfac = mfac;
  const std::size_t es0 = md::e_size(la + 1, lb + 1), esp = md::e_size(la + 2, lb + 1);
  const std::size_t esm = la > 0 ? md::e_size(la, lb + 1) : 1;
  f.E0 = ws.alloc(3 * es0);
  f.D0 = ws.alloc(3 * es0);
  f.Ep = ws.alloc(3 * esp);
  f.Dp = ws.alloc(3 * esp);
  f.Em = ws.alloc(3 * esm);
  f.Dm = ws.alloc(3 * esm);
  f.G = ws.alloc(sz(L1 + 1) * sz(L1 + 1));
  f.H = ws.alloc(sz(L1 + 1) * sz(L1 + 1));
  f.P0 = ws.alloc(sz(nca) * sz(ncb));
  f.Pp = ws.alloc(sz(ncap) * sz(ncb));
  f.Pm = ws.alloc(sz(ncam) * sz(ncb));
  f.dAp = ws.alloc(3 * sz(nca) * sz(ncb));
  const int nh1 = md::nherm(L1);
  f.ldr = std::min<std::size_t>((f.nq + 7) / 8 * 8, kChargeChunk);
  f.Rc = ws.alloc(sz(nh1) * f.ldr);
  f.Rsum = ws.alloc(sz(nh1));
  f.Rg = ws.alloc(sz(std::max(f.ngroup, 1)) * sz(nh1));
  f.Rbox = ws.alloc(sz(nh1));
  f.Rbm = ws.alloc(sz(md::nherm(std::max(L1 - 2, 0))));
  f.Rs = ws.alloc(sz(md::nherm(L1 - 1)));
  f.X = ws.alloc(sz(md::nherm(L1 - 1)));
  f.M = ws.alloc(sz(nca) * sz(ncb));
  f.scratch = ws.alloc(md::hermite_r_batch_scratch_size(L1));
  f.PCx = ws.alloc(f.ldr);
  f.PCy = ws.alloc(f.ldr);
  f.PCz = ws.alloc(f.ldr);
}

void run_deriv_loop(const ShellView& a, const ShellView& b, DerivCtx& f) {
  const DerivLoopFn loop = a.l <= fixed_l && b.l <= fixed_l ? fixed_deriv_loops[sz(a.l * (fixed_l + 1) + b.l)]
                                                             : &deriv_loop<-1, -1>;
  loop(a, b, f);
}

// cartesian contracted block [rows][cols] -> packed output block in the Angular of the call
void emit_block(const ShellView& a, const ShellView& b, bool cart, const double* src, double* dst, double* temp) {
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  if (cart) {
    std::copy(src, src + rows * cols, dst);
    return;
  }
  math::cart2sph_transform(a.l, sz(a.ncontr), cols, src, temp);
  for (std::size_t i = 0; i < sz(a.nfunc); ++i)
    math::cart2sph_transform(b.l, sz(b.ncontr), 1, temp + i * cols, dst + i * sz(b.nfunc));
}

}  // namespace

void pnucp_deriv_blocks(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, const int* group,
                        int ngroup, bool with_all, Angular ang, Workspace& ws, double* dA, double* dC) {
  check_deriv_l(a, b);
  const std::size_t blk = sz(a.nfunc) * sz(b.nfunc), ncol = sz(ngroup) + (with_all ? 1 : 0);
  std::fill_n(dA, 3 * blk, 0.0);
  std::fill_n(dC, 3 * ncol * blk, 0.0);
  Workspace::Scope scope(ws);
  std::size_t nq = 0;
  for (std::size_t c = 0; c < q.size(); ++c)
    if (q[c].charge != 0.0 && (with_all || group[c] >= 0)) ++nq;
  if (nq == 0) return;
  DerivCtx f;
  f.nq = nq;
  f.ngroup = ngroup;
  f.need_a = with_all;
  f.contracted = false;
  double* cx = ws.alloc(nq);
  double* cy = ws.alloc(nq);
  double* cz = ws.alloc(nq);
  double* w = ws.alloc(nq);
  std::vector<int> ints(2 * nq + 4 * 121 + 2 * 165);
  int* grp = ints.data();
  int* qidx = grp + nq;
  std::size_t k = 0;
  for (std::size_t c = 0; c < q.size(); ++c) {
    if (q[c].charge == 0.0 || !(with_all || group[c] >= 0)) continue;
    cx[k] = q[c].position[0];
    cy[k] = q[c].position[1];
    cz[k] = q[c].position[2];
    w[k] = -q[c].charge;
    grp[k] = group[c];
    qidx[k] = static_cast<int>(c);
    ++k;
  }
  f.cx = cx;
  f.cy = cy;
  f.cz = cz;
  f.w = w;
  f.grp = grp;
  f.qidx = qidx;
  deriv_setup(a, b, f, qidx + nq, ws);
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  f.cols = cols;
  f.cblk = rows * cols;
  const std::size_t nblk = 3 + 3 * sz(ngroup) + 3;
  f.acc = ws.alloc(nblk * f.cblk);
  std::fill_n(f.acc, nblk * f.cblk, 0.0);
  run_deriv_loop(a, b, f);
  const bool cart = ang == Angular::Cartesian;
  double* temp = ws.alloc(sz(a.nfunc) * cols);
  if (with_all)
    for (std::size_t x = 0; x < 3; ++x) {
      emit_block(a, b, cart, f.acc + x * f.cblk, dA + x * blk, temp);
      emit_block(a, b, cart, f.acc + (3 + 3 * sz(ngroup) + x) * f.cblk, dC + (3 * sz(ngroup) + x) * blk, temp);
    }
  for (std::size_t g = 0; g < sz(ngroup); ++g)
    for (std::size_t x = 0; x < 3; ++x)
      emit_block(a, b, cart, f.acc + (3 + 3 * g + x) * f.cblk, dC + (3 * g + x) * blk, temp);
}

void pnucp_deriv_contracted(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                            const double* w, Workspace& ws, double gAB[2][3], double* gq) {
  check_deriv_l(a, b);
  Workspace::Scope scope(ws);
  std::size_t nq = 0;
  for (const PointCharge& c : q)
    if (c.charge != 0.0) ++nq;
  if (nq == 0) return;
  DerivCtx f;
  f.nq = nq;
  f.ngroup = 0;
  f.need_a = true;
  f.contracted = true;
  double* cx = ws.alloc(nq);
  double* cy = ws.alloc(nq);
  double* cz = ws.alloc(nq);
  double* wq = ws.alloc(nq);
  double* qc = ws.alloc(nq);
  std::vector<int> ints(nq + 4 * 121 + 2 * 165);
  int* qidx = ints.data();
  std::size_t k = 0;
  for (std::size_t c = 0; c < q.size(); ++c) {
    if (q[c].charge == 0.0) continue;
    cx[k] = q[c].position[0];
    cy[k] = q[c].position[1];
    cz[k] = q[c].position[2];
    wq[k] = -q[c].charge;
    qc[k] = q[c].charge;
    qidx[k] = static_cast<int>(c);
    ++k;
  }
  f.cx = cx;
  f.cy = cy;
  f.cz = cz;
  f.w = wq;
  f.qc = qc;
  f.qidx = qidx;
  f.gq = gq;
  deriv_setup(a, b, f, qidx + nq, ws);
  // weights in the cartesian contracted basis: Wc = T_a^T w T_b per contraction block (T: cart2sph_matrix)
  const std::size_t rows = sz(cart_block_dim(a)), cols = sz(cart_block_dim(b));
  f.cols = cols;
  if (ang == Angular::Cartesian) {
    f.Wc = w;
  } else {
    const int la = a.l, lb = b.l, nsa = 2 * la + 1, nsb = 2 * lb + 1, nca = ncart(la), ncb = ncart(lb);
    const double* Ta = math::cart2sph_matrix(la);
    const double* Tb = math::cart2sph_matrix(lb);
    const std::size_t nfa = sz(a.nfunc), nfb = sz(b.nfunc);
    double* tmp = ws.alloc(nfa * cols);
    std::fill_n(tmp, nfa * cols, 0.0);
    for (std::size_t r = 0; r < nfa; ++r)
      for (int j = 0; j < b.ncontr; ++j)
        for (int sb = 0; sb < nsb; ++sb) {
          const double v = w[r * nfb + sz(j) * sz(nsb) + sz(sb)];
          if (v == 0.0) continue;
          double* o = tmp + r * cols + sz(j) * sz(ncb);
          const double* t = Tb + sz(sb) * sz(ncb);
          for (int c = 0; c < ncb; ++c) o[c] += v * t[c];
        }
    double* Wc = ws.alloc(rows * cols);
    std::fill_n(Wc, rows * cols, 0.0);
    for (int i = 0; i < a.ncontr; ++i)
      for (int sa = 0; sa < nsa; ++sa) {
        const double* src = tmp + (sz(i) * sz(nsa) + sz(sa)) * cols;
        const double* t = Ta + sz(sa) * sz(nca);
        for (int c = 0; c < nca; ++c) {
          const double tc = t[c];
          if (tc == 0.0) continue;
          double* o = Wc + (sz(i) * sz(nca) + sz(c)) * cols;
          for (std::size_t e = 0; e < cols; ++e) o[e] += tc * src[e];
        }
      }
    f.Wc = Wc;
  }
  run_deriv_loop(a, b, f);
  for (int x = 0; x < 3; ++x) {
    gAB[0][x] += f.gA[x];
    gAB[1][x] -= f.gA[x] + f.gC[x];
  }
}

}  // namespace bite::kernel
