// Density-contracted second-derivative blocks of one shell quartet (contract_coulomb_4c_hess, hess_4c.hpp).
//
// A block is a pair of component views (X | Y) of the two pairs that share the primitive pairs of their plain
// data (make_hess_pair); its value against the weights w[ab][cd] of the plain rows is
//   T[cx][cy] = sum_{x, y} sum_{h, h'} sum_{rx, ry} EX_x[h][cx rx] EY_y[h'][cy ry] sgn pref_xy R_{h+h'}(alpha_xy, P - Q)
//               w[rx][ry]
// (McMurchie-Davidson as coulomb_4c.cpp: P - Q bra minus ket centre, sgn = (-1)^{|h_ket|}). The weights are taken
// into the Y side first, so no block of integrals is formed:
//   F_y[h'][cy rx] = sum_ry EY_y[h'][cy ry] w[rx][ry]                               (per Y primitive)
//   G_x[h][cy rx]  = sum_{y, h'} sgn pref_xy R_{h+h'}(xy) F_y[h'][cy rx]           (per X primitive)
//   T[cx][cy]     += sum_{h, rx} EX_x[h](cx, rx) G_x[h][cy rx]
// Views may have component-major rows [c][r] (make_hess_pair) or component-minor rows [r][c] (kHessCompMinor); the
// T step is register-tiled for component-minor X rows (contiguous components per row r).
// Either pair may play X (the cheaper by the flop count of the three steps; X = ket transposes the weights, and the
// sign then sits on h instead of h'). R (scaled by the prefactor) is evaluated once per primitive quartet for all
// blocks (the largest order; herm_index does not depend on L), in batches of bra primitives; blocks whose X is the
// ket read a transposed copy of the batch so that the summed primitives are contiguous. G is formed either with
// vectors over j (many rows) or over the summed primitives y (contracted pairs, few rows). No primitive-quartet
// screening: every primitive quartet is evaluated.
// Per block the summation order is fixed by the data (independent of threads, of the other blocks of the call and
// of the workspace state).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

#include "core/isa.hpp"
#include "integrals/hess_4c.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite.hpp"
#include "md/hermite_batch.hpp"
#include "md/hermite_scaled_batch.hpp"
#include "math/simd.hpp"

namespace bite::kernel {
namespace {

using std::size_t;
inline size_t sz(int n) noexcept { return static_cast<size_t>(n); }
inline size_t r8(size_t n) noexcept { return (n + 7) & ~size_t{7}; }

constexpr double kTwoPi52 = 34.986836655249725693;  // 2 pi^(5/2)
constexpr int kMaxLV = 2 * max_angular_momentum + 2;  // largest L of one view (pair + 2)
constexpr int kMaxLTot = 40;                          // Boys function limit (as coulomb_4c.cpp)

// idx[h * nhy + h'] = herm_index(t + t', u + u', v + v') for h in box(LX), h' in box(LY) (box order of the views);
// sgn[h] = (-1)^{|h|}. Built lazily per (LX, LY) and kept for the process (lock-free lookup).
struct Plan {
  std::vector<int> idx;
  std::vector<double> sgn;
};
std::atomic<const Plan*> g_plan[kMaxLV + 1][kMaxLV + 1];
std::mutex g_plan_mutex;

const Plan& plan(int LX, int LY) {
  std::atomic<const Plan*>& slot = g_plan[LX][LY];
  const Plan* p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(g_plan_mutex);
  p = slot.load(std::memory_order_acquire);
  if (p) return *p;
  static std::vector<std::unique_ptr<Plan>> storage;  // owns the plans (guarded by the mutex)
  storage.push_back(std::make_unique<Plan>());
  Plan* np = storage.back().get();
  for (int t = 0; t <= LX; ++t)
    for (int u = 0; u <= LX - t; ++u)
      for (int v = 0; v <= LX - t - u; ++v) {
        np->sgn.push_back(((t + u + v) & 1) ? -1.0 : 1.0);
        for (int t2 = 0; t2 <= LY; ++t2)
          for (int u2 = 0; u2 <= LY - t2; ++u2)
            for (int v2 = 0; v2 <= LY - t2 - u2; ++v2) np->idx.push_back(md::herm_index(t + t2, u + u2, v + v2));
      }
  slot.store(np, std::memory_order_release);
  return *np;
}

struct Side {  // one block in X/Y roles
  const ShellPairData* X = nullptr;
  const ShellPairData* Y = nullptr;
  int ncx = 1, ncy = 1;  // components of X and Y
  int nrx = 1, nry = 1;  // plain rows of the X and Y pair
  int nhX = 1, nhY = 1;
  bool swap = false;     // X is the ket pair
  bool xcm = false, ycm = false;  // rows of X / Y component-minor ([row][comp], kHessCompMinor)
  bool lanes = false;    // G with vectors over the summed primitives (F transposed)
  int NJ = 1;            // ncy * nrx
  int NJp = 1;           // NJ rounded up to 4 (j form), else NJ
  size_t fstride = 0;    // lanes form: stride of (h', j) in Ft (summed primitives, padded, zeros beyond)
  const int* idx = nullptr;
  const double* sgnX = nullptr;  // (-1)^{|h|} of X (swap) or null
  double* F = nullptr;   // [nYprim][nhY][NJp] (sign of the ket index folded in when X is the bra), or transposed
                         // [nhY][NJ][nYprim] with lanes
  double* G = nullptr;   // [nXprim of a batch or all ket prims][nhX][NJp]
  double* acc = nullptr; // [ncy][ncx]
  double* out = nullptr;
  int nb = 1, nk = 1;
};

// ---- 4-wide tiles on top of math/simd.hpp (as coulomb_4c.cpp) ----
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

// ---- G, j-vector form: register tile of CW rows h x 4 RW columns j over every (y, h') ----
//   G[h][j] (+)= sum_{y < ny, h'} R[idx(h, h') ldr + lane0 + y] F[(y0 + y) fy + h' NJp + j]
template <int CW, int RW>
BITE_SIMD_INLINE void g_tile(const double* __restrict R, size_t ldr, size_t lane0, int ny, const int* __restrict idx,
                             int nhY, const double* __restrict F, size_t fy, int NJp, int j0, bool add,
                             double* __restrict G) noexcept {
  T4 c[CW][RW];
  BITE_UNROLL_FULL for (int r = 0; r < CW; ++r)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) c[r][q] = add ? t4_load(G + sz(r) * sz(NJp) + sz(j0 + 4 * q))
                                                                 : t4_zero();
  for (int y = 0; y < ny; ++y) {
    const double* __restrict Ry = R + lane0 + sz(y);
    const double* __restrict Fy = F + sz(y) * fy + sz(j0);
    for (int h2 = 0; h2 < nhY; ++h2) {
      T4 b[RW];
      BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) b[q] = t4_load(Fy + sz(h2) * sz(NJp) + 4 * sz(q));
      BITE_UNROLL_FULL for (int r = 0; r < CW; ++r) {
        const double a = Ry[sz(idx[sz(r) * sz(nhY) + sz(h2)]) * ldr];
        BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, b[q], c[r][q]);
      }
    }
  }
  BITE_UNROLL_FULL for (int r = 0; r < CW; ++r)
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(G + sz(r) * sz(NJp) + sz(j0 + 4 * q), c[r][q]);
}

template <int CW>
BITE_SIMD_INLINE void g_rows(const double* R, size_t ldr, size_t lane0, int ny, const int* idx, int nhY,
                             const double* F, size_t fy, int NJp, bool add, double* G) noexcept {
  int j0 = 0;
  for (; j0 + 16 <= NJp; j0 += 16) g_tile<CW, 4>(R, ldr, lane0, ny, idx, nhY, F, fy, NJp, j0, add, G);
  switch ((NJp - j0) / 4) {
    case 3: g_tile<CW, 3>(R, ldr, lane0, ny, idx, nhY, F, fy, NJp, j0, add, G); break;
    case 2: g_tile<CW, 2>(R, ldr, lane0, ny, idx, nhY, F, fy, NJp, j0, add, G); break;
    case 1: g_tile<CW, 1>(R, ldr, lane0, ny, idx, nhY, F, fy, NJp, j0, add, G); break;
    default: break;
  }
}

// lanes form, NJB columns j0.. of one (x, h): a[j] (+)= sum_{h'} sum_{y < nyp} r_h'[y] Ft[h'][j][y0 + y]
template <int NJB>
BITE_SIMD_INLINE void g_lanes(const double* __restrict R, size_t ldr, size_t lane0, int nyp, const int* __restrict ih,
                              int nhY, const double* __restrict Ft, size_t fstride, int NJ, int j0, size_t y0,
                              bool add, double* __restrict a) noexcept {
  constexpr int W = simd::width;
  simd::vd v[NJB];
  BITE_UNROLL_FULL for (int jj = 0; jj < NJB; ++jj) v[jj] = simd::set1(0.0);
  for (int h2 = 0; h2 < nhY; ++h2) {
    const double* __restrict r = R + sz(ih[h2]) * ldr + lane0;
    const double* __restrict f = Ft + (sz(h2) * sz(NJ) + sz(j0)) * fstride + y0;
    for (int y = 0; y < nyp; y += W) {
      const simd::vd rv = simd::load(r + y);
      BITE_UNROLL_FULL for (int jj = 0; jj < NJB; ++jj) v[jj] = simd::fmadd(rv, simd::load(f + sz(jj) * fstride + sz(y)), v[jj]);
    }
  }
  BITE_UNROLL_FULL for (int jj = 0; jj < NJB; ++jj) {
    const double t = simd::hsum(v[jj]);
    a[j0 + jj] = add ? a[j0 + jj] + t : t;
  }
}

// G[x][h][j] (+)= sum_{y, h'} R[idx(h, h')][x ls + y] F(y0 + y, h', j) for x < nx: j form over y < ny, lanes form over
// y < nyp (padded lanes: R = 0, Ft = 0)
void form_g(const Side& s, const double* __restrict R, size_t ldr, size_t ls, int nx, int ny, int nyp, int y0,
            size_t fstride, bool add, double* __restrict G) {
  const int nhX = s.nhX, nhY = s.nhY, NJ = s.NJ, NJp = s.NJp;
  const int* __restrict idx = s.idx;
  if (!s.lanes) {
    const size_t fy = sz(nhY) * sz(NJp);
    const double* F = s.F + sz(y0) * fy;
    for (int x = 0; x < nx; ++x) {
      const size_t lane0 = sz(x) * ls;
      double* Gx = G + sz(x) * sz(nhX) * sz(NJp);
      int h = 0;
      for (; h + 4 <= nhX; h += 4)
        g_rows<4>(R, ldr, lane0, ny, idx + sz(h) * sz(nhY), nhY, F, fy, NJp, add, Gx + sz(h) * sz(NJp));
      switch (nhX - h) {
        case 3: g_rows<3>(R, ldr, lane0, ny, idx + sz(h) * sz(nhY), nhY, F, fy, NJp, add, Gx + sz(h) * sz(NJp)); break;
        case 2: g_rows<2>(R, ldr, lane0, ny, idx + sz(h) * sz(nhY), nhY, F, fy, NJp, add, Gx + sz(h) * sz(NJp)); break;
        case 1: g_rows<1>(R, ldr, lane0, ny, idx + sz(h) * sz(nhY), nhY, F, fy, NJp, add, Gx + sz(h) * sz(NJp)); break;
        default: break;
      }
    }
    return;
  }
  for (int x = 0; x < nx; ++x)
    for (int h = 0; h < nhX; ++h) {
      double* __restrict a = G + (sz(x) * sz(nhX) + sz(h)) * sz(NJp);
      const int* __restrict ih = idx + sz(h) * sz(nhY);
      const size_t lane0 = sz(x) * ls;
      int j0 = 0;
      for (; j0 + 4 <= NJ; j0 += 4) g_lanes<4>(R, ldr, lane0, nyp, ih, nhY, s.F, fstride, NJ, j0, sz(y0), add, a);
      switch (NJ - j0) {
        case 3: g_lanes<3>(R, ldr, lane0, nyp, ih, nhY, s.F, fstride, NJ, j0, sz(y0), add, a); break;
        case 2: g_lanes<2>(R, ldr, lane0, nyp, ih, nhY, s.F, fstride, NJ, j0, sz(y0), add, a); break;
        case 1: g_lanes<1>(R, ldr, lane0, nyp, ih, nhY, s.F, fstride, NJ, j0, sz(y0), add, a); break;
        default: break;
      }
    }
}

// ---- T: acc[cy][cx] += sum_{x, h, rx} sgn(h) EX_x[h](cx, rx) G_x[h][cy nrx + rx] ----
// Component-minor X rows ([rx][cx], or ncx = 1): per (x, h, rx) one contiguous row of ncx values times NCY scalars,
// accumulated in registers over the whole call (NVF full 4-vectors and TAIL scalars per cy).
template <int NCY, int NVF, int TAIL>
void t_tile(const Side& s, const double* __restrict G, int nx, int x0) noexcept {
  const ShellPairData& X = *s.X;
  const int nhX = s.nhX, nrx = s.nrx, NJp = s.NJp;
  constexpr int ncx = 4 * NVF + TAIL;
  T4 c[NCY][NVF > 0 ? NVF : 1];
  double t[NCY][TAIL > 0 ? TAIL : 1];
  BITE_UNROLL_FULL for (int cy = 0; cy < NCY; ++cy) {
    BITE_UNROLL_FULL for (int v = 0; v < NVF; ++v) c[cy][v] = t4_load(s.acc + sz(cy) * sz(ncx) + 4 * sz(v));
    BITE_UNROLL_FULL for (int u = 0; u < TAIL; ++u) t[cy][u] = s.acc[sz(cy) * sz(ncx) + sz(4 * NVF + u)];
  }
  for (int x = 0; x < nx; ++x)
    for (int h = 0; h < nhX; ++h) {
      const double* __restrict e = X.E + (sz(x0 + x) * sz(X.nherm) + sz(h)) * sz(X.nrows_pad);
      const double* __restrict g = G + (sz(x) * sz(nhX) + sz(h)) * sz(NJp);
      const double sg = s.sgnX ? s.sgnX[h] : 1.0;
      for (int rx = 0; rx < nrx; ++rx) {
        const double* __restrict er = e + sz(rx) * sz(ncx);
        T4 ev[NVF > 0 ? NVF : 1];
        BITE_UNROLL_FULL for (int v = 0; v < NVF; ++v) ev[v] = t4_load(er + 4 * sz(v));
        BITE_UNROLL_FULL for (int cy = 0; cy < NCY; ++cy) {
          const double gv = sg * g[sz(cy) * sz(nrx) + sz(rx)];
          BITE_UNROLL_FULL for (int v = 0; v < NVF; ++v) t4_fma(gv, ev[v], c[cy][v]);
          BITE_UNROLL_FULL for (int u = 0; u < TAIL; ++u) t[cy][u] += gv * er[4 * NVF + u];
        }
      }
    }
  BITE_UNROLL_FULL for (int cy = 0; cy < NCY; ++cy) {
    BITE_UNROLL_FULL for (int v = 0; v < NVF; ++v) t4_store(s.acc + sz(cy) * sz(ncx) + 4 * sz(v), c[cy][v]);
    BITE_UNROLL_FULL for (int u = 0; u < TAIL; ++u) s.acc[sz(cy) * sz(ncx) + sz(4 * NVF + u)] = t[cy][u];
  }
}

// any layout and size (component-major X rows, or shapes without a tile)
void t_generic(const Side& s, const double* __restrict G, int nx, int x0) noexcept {
  const ShellPairData& X = *s.X;
  const int nhX = s.nhX, nrx = s.nrx, ncx = s.ncx, NJp = s.NJp;
  const bool cm = s.xcm || ncx == 1;
  for (int x = 0; x < nx; ++x)
    for (int h = 0; h < nhX; ++h) {
      const double* __restrict e = X.E + (sz(x0 + x) * sz(X.nherm) + sz(h)) * sz(X.nrows_pad);
      const double* __restrict g = G + (sz(x) * sz(nhX) + sz(h)) * sz(NJp);
      const double sg = s.sgnX ? s.sgnX[h] : 1.0;
      for (int rx = 0; rx < nrx; ++rx)
        for (int cy = 0; cy < s.ncy; ++cy) {
          const double gv = sg * g[sz(cy) * sz(nrx) + sz(rx)];
          double* __restrict a = s.acc + sz(cy) * sz(ncx);
          for (int cx = 0; cx < ncx; ++cx) a[cx] += gv * e[cm ? sz(rx) * sz(ncx) + sz(cx) : sz(cx) * sz(nrx) + sz(rx)];
        }
    }
}

template <int NCY>
void add_t_ncy(const Side& s, const double* G, int nx, int x0) noexcept {
  switch (s.ncx) {
    case 21: t_tile<NCY, 5, 1>(s, G, nx, x0); return;
    case 6: t_tile<NCY, 1, 2>(s, G, nx, x0); return;
    case 3: t_tile<NCY, 0, 3>(s, G, nx, x0); return;
    case 1: t_tile<NCY, 0, 1>(s, G, nx, x0); return;
    default: t_generic(s, G, nx, x0); return;
  }
}

void add_t(const Side& s, const double* G, int nx, int x0) noexcept {
  if (!(s.xcm || s.ncx == 1)) {
    t_generic(s, G, nx, x0);
    return;
  }
  switch (s.ncy) {
    case 1: add_t_ncy<1>(s, G, nx, x0); return;
    case 3: add_t_ncy<3>(s, G, nx, x0); return;
    case 6: add_t_ncy<6>(s, G, nx, x0); return;
    default: t_generic(s, G, nx, x0); return;
  }
}

// ---- F row: f[0..nrx) = sum_ry a(ry) WT[ry][0..nrxp) (WT padded to nrxp = 4 RW columns, zeros beyond nrx) ----
template <int RW>
BITE_SIMD_INLINE void f_row(const double* __restrict e, size_t estep, int nry, const double* __restrict WT, double sg,
                            int nrx, double* __restrict f) noexcept {
  T4 c[RW];
  BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) c[q] = t4_zero();
  for (int ry = 0; ry < nry; ++ry) {
    const double a = sg * e[sz(ry) * estep];
    const double* __restrict wr = WT + sz(ry) * sz(4 * RW);
    BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_fma(a, t4_load(wr + 4 * sz(q)), c[q]);
  }
  double t[4 * RW];
  BITE_UNROLL_FULL for (int q = 0; q < RW; ++q) t4_store(t + 4 * q, c[q]);
  for (int rx = 0; rx < nrx; ++rx) f[rx] = t[rx];
}

}  // namespace

#if BITE_ISA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copy of the function below (core/isa.hpp)
void contract_coulomb_4c_hess(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                              const double* w, const Hess4cBlock* blk, int nblk);
}  // namespace avx2
#endif
BITE_ISA_BEGIN
void contract_coulomb_4c_hess(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                              const double* w, const Hess4cBlock* blk, int nblk) {
  BITE_ISA_TRY_AVX2(contract_coulomb_4c_hess(ab, cd, omega, ws, w, blk, nblk));
  if (ab.one_centre || cd.one_centre)
    throw std::invalid_argument("bite::kernel::contract_coulomb_4c_hess: expects two-centre pair data");
  if (ab.ang != cd.ang) throw std::invalid_argument("bite::kernel: pair data built for different Angular types");
  const int nab = ab.nrows, ncd = cd.nrows, nP = ab.nprim, nQ = cd.nprim;
  if (nblk < 0 || nblk > kMaxHess4cBlocks)
    throw std::invalid_argument("bite::kernel::contract_coulomb_4c_hess: 0..kMaxHess4cBlocks blocks");
  int Lmax = 0;
  for (int b = 0; b < nblk; ++b) {
    const Hess4cBlock& k = blk[b];
    if (k.nb < 1 || k.nk < 1 || k.bra->nrows != k.nb * nab || k.ket->nrows != k.nk * ncd ||
        k.bra->nprim != nP || k.ket->nprim != nQ || k.bra->ang != ab.ang || k.ket->ang != ab.ang)
      throw std::invalid_argument("bite::kernel::contract_coulomb_4c_hess: views do not match the plain pairs");
    if (k.bra->L + k.ket->L > kMaxLTot)
      throw std::invalid_argument("bite::kernel::contract_coulomb_4c_hess: total L exceeds the Boys function limit");
    Lmax = std::max(Lmax, k.bra->L + k.ket->L);
    std::fill_n(k.out, sz(k.nb) * sz(k.nk), 0.0);
  }
  if (nP == 0 || nQ == 0 || nblk == 0) return;
  Workspace::Scope scope(ws);

  // bra batches: lanes (k, l) for the bra primitives k of a batch and every ket primitive l
  const int nR = md::nherm(Lmax);
  constexpr size_t kRBudget = 32768;  // doubles of R per batch (soft)
  // ket segments of the lanes padded to a multiple of 4 when nQ >= 4 (padding lanes: R = 0), so that the lanes form
  // runs over whole vectors
  const int nQp = nQ >= 4 ? (nQ + 3) & ~3 : nQ;
  const int kb = std::max(1, std::min(nP, static_cast<int>(kRBudget / (sz(nR) * sz(nQp)))));
  const int kbp = kb >= 4 ? (kb + 3) & ~3 : kb;  // padded bra segment of the transposed lanes
  const size_t maxl = sz(kb) * sz(nQp), ldr = r8(maxl), ldrT = r8(sz(nQ) * sz(kbp));

  // ---- roles and sizes per block ----
  Side sd_all[kMaxHess4cBlocks];
  const std::span<Side> sd(sd_all, sz(nblk));
  bool any_swap = false;
  size_t nF = 0, nG = 0, nA = 0;
  int maxrow = 1;
  for (int b = 0; b < nblk; ++b) {
    const Hess4cBlock& k = blk[b];
    const double hB = k.bra->nherm, hK = k.ket->nherm, p = nP, q = nQ;
    // flops of F, G, T with X = bra (i) and X = ket (ii)
    auto p4 = [](double v) { return 4.0 * std::ceil(v / 4.0); };
    const double ci = q * hK * k.nk * ncd * p4(nab) + p * q * hB * hK * p4(k.nk * nab) + p * hB * p4(k.nb) * k.nk * nab;
    const double cii = p * hB * k.nb * nab * p4(ncd) + p * q * hB * hK * p4(k.nb * ncd) + q * hK * p4(k.nk) * k.nb * ncd;
    Side& s = sd[sz(b)];
    s.swap = cii < ci;
    s.X = s.swap ? k.ket : k.bra;
    s.Y = s.swap ? k.bra : k.ket;
    s.xcm = s.swap ? k.ket_cm : k.bra_cm;
    s.ycm = s.swap ? k.bra_cm : k.ket_cm;
    s.ncx = s.swap ? k.nk : k.nb;
    s.ncy = s.swap ? k.nb : k.nk;
    s.nrx = s.swap ? ncd : nab;
    s.nry = s.swap ? nab : ncd;
    s.nhX = s.X->nherm;
    s.nhY = s.Y->nherm;
    s.NJ = s.ncy * s.nrx;
    const int ny = s.swap ? kb : nQ;  // summed primitives per X primitive and batch
    s.lanes = ny >= 4;
    s.NJp = s.lanes ? s.NJ : (s.NJ + 3) & ~3;
    s.fstride = s.lanes ? (s.swap ? sz((nP + 3) & ~3) + 4 : sz(nQp)) : 0;
    const Plan& pl = plan(s.X->L, s.Y->L);
    s.idx = pl.idx.data();
    s.sgnX = s.swap ? pl.sgn.data() : nullptr;
    s.out = k.out;
    s.nb = k.nb;
    s.nk = k.nk;
    any_swap = any_swap || s.swap;
    nF += r8(s.lanes ? sz(s.nhY) * sz(s.NJ) * s.fstride : sz(s.Y->nprim) * sz(s.nhY) * sz(s.NJp));
    nG += r8((s.swap ? sz(nQ) : sz(kb)) * sz(s.nhX) * sz(s.NJp));
    maxrow = std::max(maxrow, s.NJ);
    nA += r8(sz(s.ncy) * sz(s.ncx));
  }
  const size_t nscr = r8(std::max(md::hermite_r_batch_scratch_size(Lmax), md::hermite_r_batch_scaled_scratch(Lmax, maxl)));
  const size_t nW = r8(sz(ncd) * sz((nab + 3) & ~3)) + r8(sz(nab) * sz((ncd + 3) & ~3));
  const size_t nRT = any_swap ? sz(nR) * ldrT : 0;
  if (ws.tracking()) [[unlikely]] {
    // a probe: bound over at most nP and nQ primitives (fewer change the roles and the batches), term by term as above
    const size_t P = sz(nP), Q = sz(nQ), Qp = (Q + 3) & ~size_t{3}, budget = std::max<size_t>(1, kRBudget / sz(nR));
    const size_t kbm = std::min(P, budget), lm = std::min(kbm * Qp, std::max(Qp, budget));
    size_t n = nA + nW + (5 + sz(nR)) * r8(lm) + sz(nR) * r8(lm + 3 * Q) + 8 +
               r8(std::max(md::hermite_r_batch_scratch_size(Lmax), md::hermite_r_batch_scaled_scratch(Lmax, lm)));
    size_t row = 1;
    for (int b = 0; b < nblk; ++b) {
      const Hess4cBlock& k = blk[b];
      const size_t hB = sz(k.bra->nherm), hK = sz(k.ket->nherm);
      const size_t ji = sz(k.nk) * sz(nab), jii = sz(k.nb) * sz(ncd), jip = (ji + 3) & ~size_t{3}, jiip = (jii + 3) & ~size_t{3};
      n += std::max(r8(hK * jip * Qp) + r8(kbm * hB * jip),                                  // X = bra
                    r8(hB * jiip * (((P + 3) & ~size_t{3}) + 4)) + r8(Q * hK * jiip));       // X = ket
      row = std::max({row, ji, jii});
    }
    ws.note(n + r8(row));
  }
  double* base = ws.alloc(nF + nG + nA + nW + 5 * ldr + sz(nR) * ldr + nRT + nscr + r8(sz(maxrow)) + 8);
  double* cur = base;
  for (Side& s : sd) {
    s.F = cur;
    if (s.lanes) {
      const size_t n = sz(s.nhY) * sz(s.NJ) * s.fstride;
      std::fill_n(s.F, n, 0.0);
      cur += r8(n);
    } else {
      if (s.NJp > s.NJ)
        for (size_t r = 0; r < sz(s.Y->nprim) * sz(s.nhY); ++r)
          for (int j = s.NJ; j < s.NJp; ++j) s.F[r * sz(s.NJp) + sz(j)] = 0.0;
      cur += r8(sz(s.Y->nprim) * sz(s.nhY) * sz(s.NJp));
    }
    s.G = cur;
    const size_t ng = (s.swap ? sz(nQ) : sz(kb)) * sz(s.nhX) * sz(s.NJp);
    if (s.swap) std::fill_n(s.G, ng, 0.0);
    cur += r8(ng);
    s.acc = cur;
    std::fill_n(s.acc, sz(s.ncy) * sz(s.ncx), 0.0);
    cur += r8(sz(s.ncy) * sz(s.ncx));
  }
  // weights for the F step, rows ry and padded columns rx: X = bra: wB[cd][ab] (ab padded to nabp), X = ket:
  // wK[ab][cd] (cd padded to ncdp); zeros beyond the rows
  const int nabp = (nab + 3) & ~3, ncdp = (ncd + 3) & ~3;
  double* wB = cur;
  cur += r8(sz(ncd) * sz(nabp));
  double* wK = cur;
  cur += r8(sz(nab) * sz(ncdp));
  std::fill_n(wB, sz(ncd) * sz(nabp), 0.0);
  std::fill_n(wK, sz(nab) * sz(ncdp), 0.0);
  for (int r = 0; r < nab; ++r)
    for (int c = 0; c < ncd; ++c) {
      wB[sz(c) * sz(nabp) + sz(r)] = w[sz(r) * sz(ncd) + sz(c)];
      wK[sz(r) * sz(ncdp) + sz(c)] = w[sz(r) * sz(ncd) + sz(c)];
    }
  double* alpha = cur;
  double* PCx = alpha + ldr;
  double* PCy = PCx + ldr;
  double* PCz = PCy + ldr;
  double* scale = PCz + ldr;
  double* Rb = scale + ldr;
  double* RT = Rb + sz(nR) * ldr;
  double* scratch = RT + nRT;
  double* frow = scratch + nscr;  // one F row (NJ)

  // ---- F per block: the weights taken into the Y side (sign of the ket index when Y is the ket) ----
  //   F[cy nrx + rx] = sgn sum_ry EY(cy, ry) w_x[rx][ry], as updates over the contiguous rx of w_x transposed
  for (Side& s : sd) {
    const ShellPairData& Y = *s.Y;
    const double* WxT = s.swap ? wK : wB;  // [ry][rx padded]
    const int nhY = s.nhY, nrpY = Y.nrows_pad, nrx = s.nrx, nry = s.nry, ncy = s.ncy, NJ = s.NJ, nY = Y.nprim;
    const int RW = (nrx + 3) / 4;
    const bool ycm = s.ycm || ncy == 1;
    const size_t estep = ycm ? sz(ncy) : 1;  // stride of ry within one component
    const double* sgnY = s.swap ? nullptr : plan(Y.L, 0).sgn.data();
    for (int y = 0; y < nY; ++y)
      for (int h = 0; h < nhY; ++h) {
        const double* __restrict e = Y.E + (sz(y) * sz(nhY) + sz(h)) * sz(nrpY);
        const double sg = sgnY ? sgnY[h] : 1.0;
        double* __restrict f = s.lanes ? frow : s.F + (sz(y) * sz(nhY) + sz(h)) * sz(s.NJp);
        for (int cy = 0; cy < ncy; ++cy) {
          const double* ec = e + (ycm ? sz(cy) : sz(cy) * sz(nry));
          double* fc = f + sz(cy) * sz(nrx);
          if (nrx == 1 && estep == 1) {  // one column: w itself is the contiguous column (nab or ncd is 1)
            constexpr int W = simd::width;
            simd::vd v = simd::set1(0.0);
            double t = 0.0;
            int ry = 0;
            for (; ry + W <= nry; ry += W) v = simd::fmadd(simd::load(ec + ry), simd::load(w + ry), v);
            for (; ry < nry; ++ry) t += ec[ry] * w[ry];
            fc[0] = sg * (t + simd::hsum(v));
            continue;
          }
          switch (RW) {
            case 1: f_row<1>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 2: f_row<2>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 3: f_row<3>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 4: f_row<4>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 5: f_row<5>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 6: f_row<6>(ec, estep, nry, WxT, sg, nrx, fc); break;
            case 7: f_row<7>(ec, estep, nry, WxT, sg, nrx, fc); break;
            default:
              for (int rx = 0; rx < nrx; ++rx) {
                double t = 0.0;
                for (int ry = 0; ry < nry; ++ry) t += sg * ec[sz(ry) * estep] * WxT[sz(ry) * sz(4 * RW) + sz(rx)];
                fc[rx] = t;
              }
          }
        }
        if (s.lanes)
          for (int j = 0; j < NJ; ++j) s.F[(sz(h) * sz(NJ) + sz(j)) * s.fstride + sz(y)] = f[j];
      }
  }

  for (int k0 = 0; k0 < nP; k0 += kb) {
    const int k1 = std::min(nP, k0 + kb), kc = k1 - k0, nl = kc * nQp;
    const int kcp = kb >= 4 ? (kc + 3) & ~3 : kc;  // padded whenever a swapped block may use the lanes form
    // ---- lanes (k, l): alpha, P_k - Q_l, prefactor ----
    for (int k = k0; k < k1; ++k) {
      const double p = ab.p[k], px = ab.Px[k], py = ab.Py[k], pz = ab.Pz[k];
      const size_t o = sz(k - k0) * sz(nQp);
      for (int l = nQ; l < nQp; ++l) {  // padding lanes
        alpha[o + sz(l)] = 1.0;
        PCx[o + sz(l)] = PCy[o + sz(l)] = PCz[o + sz(l)] = scale[o + sz(l)] = 0.0;
      }
      for (int l = 0; l < nQ; ++l) {
        const double q = cd.p[l], s = 1.0 / (p + q);
        alpha[o + sz(l)] = p * q * s;
        PCx[o + sz(l)] = px - cd.Px[l];
        PCy[o + sz(l)] = py - cd.Py[l];
        PCz[o + sz(l)] = pz - cd.Pz[l];
        scale[o + sz(l)] = kTwoPi52 / (p * q) * std::sqrt(s);
      }
    }
    for (size_t i = sz(nl); i < r8(sz(nl)); ++i) {  // lane padding
      alpha[i] = 1.0;
      PCx[i] = PCy[i] = PCz[i] = scale[i] = 0.0;
    }
    if (omega == 0.0) {
      md::hermite_r_batch_scaled(Lmax, sz(nl), alpha, PCx, PCy, PCz, scale, Rb, ldr, scratch);
    } else {
      md::hermite_r_batch(Lmax, sz(nl), alpha, PCx, PCy, PCz, omega, Rb, ldr, scratch);
      for (int n = 0; n < nR; ++n) {
        double* __restrict r = Rb + sz(n) * ldr;
        for (int i = 0; i < nl; ++i) r[i] *= scale[i];
      }
    }
    // lanes (l, k) for the blocks whose X is the ket, bra segments padded to kcp (the layout of Rb when nQ or kc
    // is 1 and nothing is padded)
    const bool rt = any_swap && ((kc > 1 && nQ > 1) || kcp != kc || nQp != nQ);
    if (rt)
      for (int n = 0; n < nR; ++n) {
        const double* __restrict r = Rb + sz(n) * ldr;
        double* __restrict t = RT + sz(n) * ldrT;
        for (int l = 0; l < nQ; ++l) {
          for (int k = 0; k < kc; ++k) t[sz(l) * sz(kcp) + sz(k)] = r[sz(k) * sz(nQp) + sz(l)];
          for (int k = kc; k < kcp; ++k) t[sz(l) * sz(kcp) + sz(k)] = 0.0;
        }
      }
    // ---- G and T per block ----
    for (Side& s : sd) {
      if (!s.swap) {  // X = bra: G of the batch's bra primitives, folded into T at once
        form_g(s, Rb, ldr, sz(nQp), kc, nQ, nQp, 0, s.fstride, false, s.G);
        add_t(s, s.G, kc, k0);
      } else {  // X = ket: G accumulated over the bra batches
        form_g(s, rt ? RT : Rb, rt ? ldrT : ldr, rt ? sz(kcp) : sz(kc), nQ, kc, kcp, k0, s.fstride, true, s.G);
      }
    }
  }
  for (Side& s : sd)
    if (s.swap) add_t(s, s.G, nQ, 0);
  // ---- out[cb][ck] ----
  for (Side& s : sd)
    for (int cx = 0; cx < s.ncx; ++cx)
      for (int cy = 0; cy < s.ncy; ++cy) {
        const double t = s.acc[sz(cy) * sz(s.ncx) + sz(cx)];
        if (s.swap)
          s.out[sz(cy) * sz(s.nk) + sz(cx)] = t;
        else
          s.out[sz(cx) * sz(s.nk) + sz(cy)] = t;
      }
}
BITE_ISA_END

}  // namespace bite::kernel
