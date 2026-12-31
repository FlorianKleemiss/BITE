// Second-derivative bra of a two-centre pair (see hess_3c.hpp): block views (make_hess_pair) and the
// density-contracted form (contract_hess_bra). Both sum products of 1-D factor tables into the Hermite box,
// per cartesian component pair and derivative component, without index plans.
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include "integrals/hess_3c.hpp"
#include "math/cart2sph.hpp"
#include "md/hermite.hpp"
#include "md/hermite_box.hpp"

namespace bite::kernel {

namespace {

inline std::size_t sz(int n) noexcept { return static_cast<std::size_t>(n); }
inline int round4(int n) noexcept { return (n + 3) & ~3; }

// factor kinds of one direction and their derivative order
enum Kind : int { kP = 0, kA = 1, kB = 2, kAA = 3, kAB = 4, kBB = 5, kNKind = 6 };
constexpr int kOrd[kNKind] = {0, 1, 1, 2, 2, 2};

// derivative component sets: per component the factor kind of x, y, z
struct CompSet {
  int n = 0, order = 0;
  int kind[21][3] = {};
};
// kSetD1: [A x, y, z | B x, y, z] (first derivatives of both centres); kSetD2: [AA (6) | AB (9) | BB (6)]
enum SetId : int { kSetP = 0, kSetA, kSetB, kSetAA, kSetAB, kSetBB, kSetD1, kSetD2, kNSet };

constexpr CompSet make_set(SetId s) {
  CompSet c{};
  auto fill = [&c](int e, int d0, int k0, int d1, int k1) {
    for (int d = 0; d < 3; ++d) c.kind[e][d] = kP;
    c.kind[e][d0] = k0;
    if (d1 >= 0) c.kind[e][d1] = k1;
  };
  switch (s) {
    case kSetP:
      c.n = 1;
      c.order = 0;
      break;
    case kSetA:
    case kSetB:
      c.n = 3;
      c.order = 1;
      for (int x = 0; x < 3; ++x) fill(x, x, s == kSetA ? kA : kB, -1, kP);
      break;
    case kSetAA:
    case kSetBB: {
      c.n = 6;
      c.order = 2;
      const int one = s == kSetAA ? kA : kB, two = s == kSetAA ? kAA : kBB;
      for (int e = 0; e < 6; ++e) {
        const int x = kHessComp[e][0], y = kHessComp[e][1];
        if (x == y)
          fill(e, x, two, -1, kP);
        else
          fill(e, x, one, y, one);
      }
      break;
    }
    case kSetAB:
      c.n = 9;
      c.order = 2;
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y) {
          if (x == y)
            fill(3 * x + y, x, kAB, -1, kP);
          else
            fill(3 * x + y, x, kA, y, kB);
        }
      break;
    case kSetD1:
      c.n = 6;
      c.order = 1;
      for (int x = 0; x < 3; ++x) {
        fill(x, x, kA, -1, kP);
        fill(3 + x, x, kB, -1, kP);
      }
      break;
    case kSetD2: {
      c.n = 21;
      c.order = 2;
      const CompSet parts[3] = {make_set(kSetAA), make_set(kSetAB), make_set(kSetBB)};
      int e = 0;
      for (const CompSet& p : parts)
        for (int k = 0; k < p.n; ++k, ++e)
          for (int d = 0; d < 3; ++d) c.kind[e][d] = p.kind[k][d];
      break;
    }
    default: break;
  }
  return c;
}
constexpr CompSet kSets[kNSet] = {make_set(kSetP),  make_set(kSetA),  make_set(kSetB),  make_set(kSetAA),
                                  make_set(kSetAB), make_set(kSetBB), make_set(kSetD1), make_set(kSetD2)};

void check_shell(const ShellView& s) {
  if (s.l < 0 || s.l > hess_max_l)
    throw std::invalid_argument("bite::kernel: twice-differentiated shell has l = " + std::to_string(s.l) +
                                " outside [0, " + std::to_string(hess_max_l) + "]");
  if (s.nprim < 1 || s.ncontr < 1 || !s.exps || !s.coefs || !s.center)
    throw std::invalid_argument("bite::kernel: malformed ShellView");
}

// 1-D factor tables of one primitive pair: T[d][kind][i][j][t], i <= la, j <= lb, t <= L2 = la + lb + 2.
struct Tables {
  int la = 0, lb = 0, L2 = 0;
  std::size_t per_kind = 0;  // (la+1)(lb+1)(L2+1)
  double* T = nullptr;
  std::size_t size() const { return 3 * kNKind * per_kind; }
  const double* at(int d, int kind, int i, int j) const {
    return T + sz(d * kNKind + kind) * per_kind + (sz(i) * sz(lb + 1) + sz(j)) * sz(L2 + 1);
  }
};

Tables make_tables(int la, int lb, Workspace& ws, double*& escratch) {
  Tables t;
  t.la = la;
  t.lb = lb;
  t.L2 = la + lb + 2;
  t.per_kind = sz(la + 1) * sz(lb + 1) * sz(t.L2 + 1);
  t.T = ws.alloc(t.size());
  escratch = ws.alloc(md::e_size(la + 2, lb + 2));
  return t;
}

// exponent ratio above which the tight centre's factors are built from the diffuse centre (fill_tables)
constexpr double kHessDisparity = 16.0;

// Fills the kinds selected by kmask (bit per Kind) for primitive pair (ea, eb), separation XAB = A - B.
void fill_tables(Tables& tb, unsigned kmask, double ea, double eb, double oo2p, const double XAB[3], double Kab,
                 double* E) {
  const int la = tb.la, lb = tb.lb, L2 = tb.L2, la2 = la + 2, lb2 = lb + 2;
  const double p = ea + eb;
  for (int d = 0; d < 3; ++d) {
    md::hermite_e_1d_from(la2, lb2, oo2p, -eb / p * XAB[d], ea / p * XAB[d], d == 0 ? Kab : 1.0, E);
    auto e = [&](int i, int j, int t) noexcept -> double {
      return (i < 0 || j < 0) ? 0.0 : E[md::e_index(la2, lb2, i, j, t)];
    };
    for (int i = 0; i <= la; ++i)
      for (int j = 0; j <= lb; ++j) {
        double* out[kNKind];
        for (int k = 0; k < kNKind; ++k) out[k] = const_cast<double*>(tb.at(d, k, i, j));
        const double di = i, dj = j;
        // Direct factors (kA ...) of the tighter centre cancel against each other when the other centre is diffuse
        // (4 ea^2 E(i+2) - 2 ea (2i+1) E ~ ea E, result ~ eb E: relative rounding ~ eps ea / eb, W52 Q47, the
        // G1 of the 1e integrals). With R = rigid shift (E index t -> t - 1, kA + kB = R) the tight side is
        // kA = R - kB, kAA = R^2 - 2 R kB + kBB, kAB = R kB - kBB, built from the diffuse centre only.
        const bool viaB = ea > kHessDisparity * eb, viaA = eb > kHessDisparity * ea;
        auto fa = [&](int t) { return t < 0 ? 0.0 : 2.0 * ea * e(i + 1, j, t) - di * e(i - 1, j, t); };
        auto fb = [&](int t) { return t < 0 ? 0.0 : 2.0 * eb * e(i, j + 1, t) - dj * e(i, j - 1, t); };
        auto faa = [&](int t) {
          return 4.0 * ea * ea * e(i + 2, j, t) - 2.0 * ea * (2.0 * di + 1.0) * e(i, j, t) +
                 di * (di - 1.0) * e(i - 2, j, t);
        };
        auto fbb = [&](int t) {
          return 4.0 * eb * eb * e(i, j + 2, t) - 2.0 * eb * (2.0 * dj + 1.0) * e(i, j, t) +
                 dj * (dj - 1.0) * e(i, j - 2, t);
        };
        for (int t = 0; t <= L2; ++t) {
          const double r1 = t >= 1 ? e(i, j, t - 1) : 0.0, r2 = t >= 2 ? e(i, j, t - 2) : 0.0;
          if (kmask & (1u << kP)) out[kP][t] = e(i, j, t);
          if (kmask & (1u << kA)) out[kA][t] = viaB ? r1 - fb(t) : fa(t);
          if (kmask & (1u << kB)) out[kB][t] = viaA ? r1 - fa(t) : fb(t);
          if (kmask & (1u << kAA)) out[kAA][t] = viaB ? r2 - 2.0 * fb(t - 1) + fbb(t) : faa(t);
          if (kmask & (1u << kBB)) out[kBB][t] = viaA ? r2 - 2.0 * fa(t - 1) + faa(t) : fbb(t);
          if (kmask & (1u << kAB))
            out[kAB][t] = viaB   ? fb(t - 1) - fbb(t)
                          : viaA ? fa(t - 1) - faa(t)
                                 : 4.0 * ea * eb * e(i + 1, j + 1, t) - 2.0 * ea * dj * e(i + 1, j - 1, t) -
                                       2.0 * eb * di * e(i - 1, j + 1, t) + di * dj * e(i - 1, j - 1, t);
        }
      }
  }
}

unsigned kinds_of(SetId s) {
  unsigned m = 0;
  for (int e = 0; e < kSets[s].n; ++e)
    for (int d = 0; d < 3; ++d) m |= 1u << kSets[s].kind[e][d];
  return m | (1u << kP);
}

// out[box(Lout, t, u, v) * stride] += w X[t] Y[u] Z[v], t < nx, u < ny, v < nz
inline void acc_box(int Lout, const double* __restrict X, int nx, const double* __restrict Y, int ny,
                    const double* __restrict Z, int nz, double w, double* __restrict out, std::size_t stride) {
  for (int t = 0; t < nx; ++t) {
    const double wx = w * X[t];
    if (wx == 0.0) continue;
    for (int u = 0; u < ny; ++u) {
      const double wxy = wx * Y[u];
      double* o = out + sz(md::box_off(Lout, t, u)) * stride;
      for (int v = 0; v < nz; ++v) o[sz(v) * stride] += wxy * Z[v];
    }
  }
}

// adds w * component e of set s for cartesian pair (pa, pb) into out[box(L + order)][stride] at column offset
inline void acc_component(const Tables& tb, const CompSet& cs, int e, const int pa[3], const int pb[3], int Lout,
                          double w, double* out, std::size_t stride) {
  const int* k = cs.kind[e];
  acc_box(Lout, tb.at(0, k[0], pa[0], pb[0]), pa[0] + pb[0] + 1 + kOrd[k[0]], tb.at(1, k[1], pa[1], pb[1]),
          pa[1] + pb[1] + 1 + kOrd[k[1]], tb.at(2, k[2], pa[2], pb[2]), pa[2] + pb[2] + 1 + kOrd[k[2]], w, out, stride);
}

// Cartesian weights of one contraction pair: Wc[ca][cb] = sum_{fa,fb} Ca[fa][ca] Cb[fb][cb] w[fa][fb]
// (w[fa * wst_a + fb]; tmp: nfa x ncart(lb) doubles)
void weights_to_cart(Angular ang, int la, int lb, const double* w, std::size_t wst_a, double* tmp, double* Wc) {
  const int nca = ncart(la), ncb = ncart(lb);
  if (ang == Angular::Cartesian) {
    for (int a = 0; a < nca; ++a)
      for (int b = 0; b < ncb; ++b) Wc[sz(a) * sz(ncb) + sz(b)] = w[sz(a) * wst_a + sz(b)];
    return;
  }
  const int nfa = nsph(la), nfb = nsph(lb);
  const double* Ca = math::cart2sph_matrix(la);
  const double* Cb = math::cart2sph_matrix(lb);
  for (int fa = 0; fa < nfa; ++fa)
    for (int cb = 0; cb < ncb; ++cb) {
      double s = 0.0;
      for (int fb = 0; fb < nfb; ++fb) s += w[sz(fa) * wst_a + sz(fb)] * Cb[sz(fb) * sz(ncb) + sz(cb)];
      tmp[sz(fa) * sz(ncb) + sz(cb)] = s;
    }
  for (int ca = 0; ca < nca; ++ca)
    for (int cb = 0; cb < ncb; ++cb) {
      double s = 0.0;
      for (int fa = 0; fa < nfa; ++fa) s += Ca[sz(fa) * sz(nca) + sz(ca)] * tmp[sz(fa) * sz(ncb) + sz(cb)];
      Wc[sz(ca) * sz(ncb) + sz(cb)] = s;
    }
}

// Block view of set s: E[k][h][comp * nr + row], h in box(L + order), rows padded to round4(ncomp nr).
// cm: component-minor rows (row r of component e at r * ncomp + e; kHessCompMinor)
ShellPairData build_view(const ShellPairData& B, const ShellView& a, const ShellView& b, Angular ang, SetId s,
                         Workspace& ws, bool cm = false) {
  const CompSet& cs = kSets[s];
  const int la = a.l, lb = b.l, Lo = la + lb + cs.order, nh = md::nherm(Lo);
  const int nr = B.nrows, nrp = round4(cs.n * nr), npp = B.nprim;
  const int kca = a.ncontr, kcb = b.ncontr, nfa = B.nfa, nfb = B.nfb, nca = ncart(la), ncb = ncart(lb);
  double* E = ws.alloc(sz(npp) * sz(nh) * sz(nrp) + 1);
  ShellPairData v = B;
  v.L = Lo;
  v.nherm = nh;
  v.nrows = cs.n * nr;
  v.nrows_pad = nrp;
  v.E = E;
  v.E1 = nullptr;
  v.e1_size = 0;
  v.nfp = 0;
  v.Eu = nullptr;
  v.wc = nullptr;
  if (npp == 0) return v;
  Workspace::Scope scope(ws);
  double* escr = nullptr;
  Tables tb = make_tables(la, lb, ws, escr);
  const unsigned km = kinds_of(s);
  const std::size_t ncc = sz(nca) * sz(ncb), cst = sz(cs.n) * ncc;  // cartesian block [h][comp][ca][cb]
  double* Ec = ws.alloc(sz(nh) * cst);
  double* Es = ws.alloc(sz(nh) * sz(cs.n) * sz(nfa) * sz(nfb));  // [h][comp][fa][fb]
  double* tmp = ws.alloc(ncc);  // nca x nfb
  const bool sph = ang == Angular::Spherical;
  const double* Ca = sph ? math::cart2sph_matrix(la) : nullptr;
  const double* Cb = sph ? math::cart2sph_matrix(lb) : nullptr;
  const double XAB[3] = {a.center[0] - b.center[0], a.center[1] - b.center[1], a.center[2] - b.center[2]};
  for (int k = 0; k < npp; ++k) {
    const int ia = B.prim_a[k], ib = B.prim_b[k];
    fill_tables(tb, km, a.exps[ia], b.exps[ib], B.inv_2p[k], XAB, B.Kab[k], escr);
    std::memset(Ec, 0, sz(nh) * cst * sizeof(double));
    for (int ca = 0; ca < nca; ++ca) {
      int pa[3];
      cart_powers(la, ca, pa[0], pa[1], pa[2]);
      for (int cb = 0; cb < ncb; ++cb) {
        int pb[3];
        cart_powers(lb, cb, pb[0], pb[1], pb[2]);
        for (int e = 0; e < cs.n; ++e)
          acc_component(tb, cs, e, pa, pb, Lo, 1.0, Ec + sz(e) * ncc + sz(ca) * sz(ncb) + sz(cb), cst);
      }
    }
    // cart -> output functions per (h, comp)
    for (int h = 0; h < nh; ++h)
      for (int e = 0; e < cs.n; ++e) {
        const double* src = Ec + sz(h) * cst + sz(e) * ncc;
        double* dst = Es + (sz(h) * sz(cs.n) + sz(e)) * sz(nfa) * sz(nfb);
        if (!sph) {
          std::memcpy(dst, src, ncc * sizeof(double));
          continue;
        }
        for (int ca = 0; ca < nca; ++ca)
          for (int fb = 0; fb < nfb; ++fb) {
            double t = 0.0;
            for (int cb = 0; cb < ncb; ++cb) t += src[sz(ca) * sz(ncb) + sz(cb)] * Cb[sz(fb) * sz(ncb) + sz(cb)];
            tmp[sz(ca) * sz(nfb) + sz(fb)] = t;
          }
        for (int fa = 0; fa < nfa; ++fa)
          for (int fb = 0; fb < nfb; ++fb) {
            double t = 0.0;
            for (int ca = 0; ca < nca; ++ca) t += Ca[sz(fa) * sz(nca) + sz(ca)] * tmp[sz(ca) * sz(nfb) + sz(fb)];
            dst[sz(fa) * sz(nfb) + sz(fb)] = t;
          }
      }
    // contraction coefficients -> rows
    for (int h = 0; h < nh; ++h) {
      double* row = E + (sz(k) * sz(nh) + sz(h)) * sz(nrp);
      for (int r = cs.n * nr; r < nrp; ++r) row[r] = 0.0;
      for (int e = 0; e < cs.n; ++e) {
        const double* src = Es + (sz(h) * sz(cs.n) + sz(e)) * sz(nfa) * sz(nfb);
        for (int ka = 0; ka < kca; ++ka) {
          const double wa = a.coefs[sz(ka) * sz(a.nprim) + sz(ia)];
          for (int kb = 0; kb < kcb; ++kb) {
            const double w = wa * b.coefs[sz(kb) * sz(b.nprim) + sz(ib)];
            for (int fa = 0; fa < nfa; ++fa) {
              const std::size_t r0 = ((sz(ka) * sz(nfa) + sz(fa)) * sz(kcb) + sz(kb)) * sz(nfb);
              const double* sr = src + sz(fa) * sz(nfb);
              if (cm) {
                for (int fb = 0; fb < nfb; ++fb) row[(r0 + sz(fb)) * sz(cs.n) + sz(e)] = w * sr[fb];
              } else {
                double* d = row + sz(e) * sz(nr) + r0;
                for (int fb = 0; fb < nfb; ++fb) d[fb] = w * sr[fb];
              }
            }
          }
        }
      }
    }
  }
  return v;
}

// Rigid-shift view (kHessNeedR2): r2[k][h + e_x + e_y][comp xy] = E[k][h] for h in box(L), zero elsewhere. A rigid
// shift d of both centres moves P by d with E unchanged, and d/dP_x Lambda_h = Lambda_{h + e_x} in the convention of
// E (the sum of the A and B rules of hess_3c.hpp telescopes to this shift), so no product of exponents appears.
ShellPairData build_rigid2(const ShellPairData& B, Workspace& ws, bool cm) {
  const int L = B.L, Lo = L + 2, nh = md::nherm(Lo), nr = B.nrows, nrp = round4(6 * nr), npp = B.nprim;
  double* E = ws.alloc(sz(npp) * sz(nh) * sz(nrp) + 1);
  ShellPairData v = B;
  v.L = Lo;
  v.nherm = nh;
  v.nrows = 6 * nr;
  v.nrows_pad = nrp;
  v.E = E;
  v.E1 = nullptr;
  v.e1_size = 0;
  v.nfp = 0;
  v.Eu = nullptr;
  v.wc = nullptr;
  if (npp == 0) return v;
  std::memset(E, 0, sz(npp) * sz(nh) * sz(nrp) * sizeof(double));
  for (int k = 0; k < npp; ++k)
    for (int t = 0; t <= L; ++t)
      for (int u = 0; u <= L - t; ++u)
        for (int w = 0; w <= L - t - u; ++w) {
          const double* src = B.E + (sz(k) * sz(B.nherm) + sz(md::box_index(L, t, u, w))) * sz(B.nrows_pad);
          for (int e = 0; e < 6; ++e) {
            int s[3] = {t, u, w};
            ++s[kHessComp[e][0]];
            ++s[kHessComp[e][1]];
            double* dst = E + (sz(k) * sz(nh) + sz(md::box_index(Lo, s[0], s[1], s[2]))) * sz(nrp);
            if (cm)
              for (int r = 0; r < nr; ++r) dst[sz(r) * 6 + sz(e)] = src[r];
            else
              std::memcpy(dst + sz(e) * sz(nr), src, sz(nr) * sizeof(double));
          }
        }
  return v;
}

}  // namespace

HessPair make_hess_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws) {
  check_shell(a);
  check_shell(b);
  HessPair p;
  p.ang = ang;
  p.a = a;
  p.b = b;
  p.base = make_shell_pair_data(a, b, ang, ws);
  p.built = need & (kHessNeedAll | kHessNeedD1 | kHessNeedD2 | kHessNeedR2);
  const bool cm = (need & kHessCompMinor) != 0;
  p.comp_minor = cm;
  if (need & kHessNeedA) p.da = build_view(p.base, a, b, ang, kSetA, ws, cm);
  if (need & kHessNeedB) p.db = build_view(p.base, a, b, ang, kSetB, ws, cm);
  if (need & kHessNeedAA) p.daa = build_view(p.base, a, b, ang, kSetAA, ws, cm);
  if (need & kHessNeedAB) p.dab = build_view(p.base, a, b, ang, kSetAB, ws, cm);
  if (need & kHessNeedBB) p.dbb = build_view(p.base, a, b, ang, kSetBB, ws, cm);
  if (need & kHessNeedD1) p.d1 = build_view(p.base, a, b, ang, kSetD1, ws, cm);
  if (need & kHessNeedD2) p.d2 = build_view(p.base, a, b, ang, kSetD2, ws, cm);
  if (need & kHessNeedR2) p.r2 = build_rigid2(p.base, ws, cm);
  return p;
}

ContractedHessBra contract_hess_bra(const ShellPairData& B, const ShellView& a, const ShellView& b, const double* w,
                                    Workspace& ws, bool need_bb) {
  check_shell(a);
  check_shell(b);
  const int la = a.l, lb = b.l, L = la + lb, npp = B.nprim;
  const int nh0 = md::nherm(L), nh1 = md::nherm(L + 1), nh2 = md::nherm(L + 2);
  const std::size_t n0 = sz(npp) * sz(nh0), n1 = 3 * sz(npp) * sz(nh1), n2 = 6 * sz(npp) * sz(nh2);
  const std::size_t n3 = need_bb ? n2 : 0;
  double* DE = ws.alloc(n0 + n1 + n2 + n3 + 1);
  double* DEA = DE + n0;
  double* DEAA = DEA + n1;
  double* DEBB = DEAA + n2;
  std::memset(DE, 0, (n0 + n1 + n2 + n3) * sizeof(double));
  ContractedHessBra cb{&B, DE, DEA, DEAA, need_bb ? DEBB : nullptr};
  if (npp == 0) return cb;
  const int kca = a.ncontr, kcb = b.ncontr, nfa = B.nfa, nfb = B.nfb, nca = ncart(la), ncb = ncart(lb);
  const std::size_t ncc = sz(nca) * sz(ncb);
  Workspace::Scope scope(ws);
  // cartesian weights per contraction pair (ka, kb)
  const int nkk = kca * kcb;
  double* Wc = ws.alloc(sz(nkk) * ncc);
  double* tmp = ws.alloc(sz(nfa) * sz(ncb));
  const std::size_t wst = sz(kcb) * sz(nfb);  // stride of fa within one contraction pair
  for (int ka = 0; ka < kca; ++ka)
    for (int kb = 0; kb < kcb; ++kb)
      weights_to_cart(B.ang, la, lb, w + sz(ka) * sz(nfa) * wst + sz(kb) * sz(nfb), wst, tmp,
                      Wc + sz(ka * kcb + kb) * ncc);
  double* wk = ws.alloc(ncc);
  double* escr = nullptr;
  Tables tb = make_tables(la, lb, ws, escr);
  const unsigned km = (1u << kP) | (1u << kA) | (1u << kAA) | (need_bb ? (1u << kB) | (1u << kBB) : 0u);
  const CompSet& sBB = kSets[kSetBB];
  const CompSet& sA = kSets[kSetA];
  const CompSet& sAA = kSets[kSetAA];
  const CompSet& sP = kSets[kSetP];
  const double XAB[3] = {a.center[0] - b.center[0], a.center[1] - b.center[1], a.center[2] - b.center[2]};
  for (int k = 0; k < npp; ++k) {
    const int ia = B.prim_a[k], ib = B.prim_b[k];
    bool any = false;
    for (std::size_t e = 0; e < ncc; ++e) wk[e] = 0.0;
    for (int ka = 0; ka < kca; ++ka) {
      const double ca = a.coefs[sz(ka) * sz(a.nprim) + sz(ia)];
      for (int kb = 0; kb < kcb; ++kb) {
        const double c = ca * b.coefs[sz(kb) * sz(b.nprim) + sz(ib)];
        if (c == 0.0) continue;
        const double* W = Wc + sz(ka * kcb + kb) * ncc;
        for (std::size_t e = 0; e < ncc; ++e) wk[e] += c * W[e];
      }
    }
    for (std::size_t e = 0; e < ncc; ++e) any = any || wk[e] != 0.0;
    if (!any) continue;
    fill_tables(tb, km, a.exps[ia], b.exps[ib], B.inv_2p[k], XAB, B.Kab[k], escr);
    double* de = DE + sz(k) * sz(nh0);
    double* dea = DEA + sz(k) * sz(nh1) * 3;
    double* deaa = DEAA + sz(k) * sz(nh2) * 6;
    for (int ca = 0; ca < nca; ++ca) {
      int pa[3];
      cart_powers(la, ca, pa[0], pa[1], pa[2]);
      for (int cbi = 0; cbi < ncb; ++cbi) {
        const double wv = wk[sz(ca) * sz(ncb) + sz(cbi)];
        if (wv == 0.0) continue;
        int pb[3];
        cart_powers(lb, cbi, pb[0], pb[1], pb[2]);
        acc_component(tb, sP, 0, pa, pb, L, wv, de, 1);
        for (int x = 0; x < 3; ++x) acc_component(tb, sA, x, pa, pb, L + 1, wv, dea + x, 3);
        for (int e = 0; e < 6; ++e) acc_component(tb, sAA, e, pa, pb, L + 2, wv, deaa + e, 6);
        if (need_bb)
          for (int e = 0; e < 6; ++e)
            acc_component(tb, sBB, e, pa, pb, L + 2, wv, DEBB + sz(k) * sz(nh2) * 6 + e, 6);
      }
    }
  }
  return cb;
}

}  // namespace bite::kernel
