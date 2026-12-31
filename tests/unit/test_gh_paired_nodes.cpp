// Gauss-Hermite one-body kernels (one_body_gh.cpp) at near-coincident centres and for tight / diffuse pairs:
// every derived kind (overlap / kinetic first derivatives, overlap / kinetic second derivatives, multipoles, their
// first and second derivatives) against the same quantity composed from the plain overlap / kinetic kernels of the
// shifted shells,  d/dA_u x_A^n e^{-a x_A^2} = 2a x_A^(n+1) - n x_A^(n-1)  (one primitive, coefficient 1; the
// multipoles with the origin at A, where x_O^e x_A^n = x_A^(n+e), the origin fixed under the derivatives). The plain
// kernels are pinned against arbitrary-precision references in test_accuracy_audit.cpp. A derivative with respect
// to the tight centre of a tight / diffuse pair is composed on the diffuse function (and the origin) through
// dA + dB + dO = 0: composing it on the tight function cancels (2a x^(n+1) and n x^(n-1) are both ~ sqrt(a / b)
// times the result). Error measure: max |kernel - composed| / max |composed| per component block, bound 1e-13
// (measured <= 8e-14 at W52 Q34). Before W52 Q34 the odd-parity blocks of nearly coincident centres lost accuracy
// like 1e-16 / (sqrt(p) X) (audit Q33 F1, up to 7e-6 here) and the derivative kinds of a tight / diffuse pair
// differentiated the tight function (audit Q35 G1, ~1e-9 here).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "integrals/workspace.hpp"

using namespace bite;

namespace {

int nc(int l) { return (l + 1) * (l + 2) / 2; }

struct Prim {
  int l;
  double e;
  std::array<double, 3> c;
  double one = 1.0;
  ShellView view() const { return ShellView{l, 1, 1, 0, c.data(), &e, &one, 0, nc(l), nc(l)}; }
};

// one term coefficient * x^p[0] y^p[1] z^p[2] of a differentiated primitive
struct Term {
  double c;
  std::array<int, 3> p;
};
// D_u (centre derivative) of sum_t c_t x_A^p_t e^{-a r_A^2}
std::vector<Term> dcentre(const std::vector<Term>& in, int u, double a) {
  std::vector<Term> out;
  for (const Term& t : in) {
    Term up = t;
    up.c *= 2.0 * a;
    up.p[u] += 1;
    out.push_back(up);
    if (t.p[u] > 0) {
      Term dn = t;
      dn.c *= -t.p[u];
      dn.p[u] -= 1;
      out.push_back(dn);
    }
  }
  return out;
}

// multipole term c x_A^pa x_O^po | x_B^pb; with O = A its value is the overlap block <x_A^(pa+po) | x_B^pb>
struct MTerm {
  double c;
  std::array<int, 3> pa, po, pb;
};
using MT = std::vector<MTerm>;
MT dA(const MT& in, int u, double a) {  // centre derivative of the A function
  MT out;
  for (const MTerm& t : in)
    for (const Term& x : dcentre({Term{t.c, t.pa}}, u, a)) out.push_back(MTerm{x.c, x.p, t.po, t.pb});
  return out;
}
MT dB(const MT& in, int u, double b) {
  MT out;
  for (const MTerm& t : in)
    for (const Term& x : dcentre({Term{t.c, t.pb}}, u, b)) out.push_back(MTerm{x.c, t.pa, t.po, x.p});
  return out;
}
MT dO(const MT& in, int u) {  // d/dO_u x_O^e = -e x_O^(e-1)
  MT out;
  for (MTerm t : in)
    if (t.po[u] > 0) {
      t.c *= -t.po[u];
      t.po[u] -= 1;
      out.push_back(t);
    }
  return out;
}
MT neg_sum(MT x, const MT& y) {  // -(x + y)
  x.insert(x.end(), y.begin(), y.end());
  for (MTerm& t : x) t.c = -t.c;
  return x;
}

using Kernel2 = void (*)(const ShellView&, const ShellView&, Angular, kernel::Workspace&, double*);

// <sum_s a-terms | op | sum_t b-terms> from the plain kernel op on shifted shells
struct Composer {
  Prim a, b;
  Kernel2 op;
  kernel::Workspace ws;
  std::vector<std::vector<double>> cache;  // [la' * 16 + lb']
  const std::vector<double>& block(int la, int lb) {
    if (cache.empty()) cache.resize(16 * 16);
    auto& v = cache[static_cast<std::size_t>(la * 16 + lb)];
    if (v.empty()) {
      Prim pa = a, pb = b;
      pa.l = la;
      pb.l = lb;
      v.resize(static_cast<std::size_t>(nc(la) * nc(lb)));
      op(pa.view(), pb.view(), Angular::Cartesian, ws, v.data());
    }
    return v;
  }
  double value(const std::vector<Term>& ta, const std::vector<Term>& tb) {
    double s = 0.0;
    for (const Term& x : ta)
      for (const Term& y : tb) {
        const int la = x.p[0] + x.p[1] + x.p[2], lb = y.p[0] + y.p[1] + y.p[2];
        const auto& blk = block(la, lb);
        s += x.c * y.c *
             blk[static_cast<std::size_t>(cart_index(x.p[0], x.p[1], x.p[2]) * nc(lb) + cart_index(y.p[0], y.p[1], y.p[2]))];
      }
    return s;
  }
};

double mval(Composer& S, const MT& ts) {
  double s = 0.0;
  for (const MTerm& t : ts) {
    const std::array<int, 3> p = {t.pa[0] + t.po[0], t.pa[1] + t.po[1], t.pa[2] + t.po[2]};
    const int la = p[0] + p[1] + p[2], lb = t.pb[0] + t.pb[1] + t.pb[2];
    s += t.c * S.block(la, lb)[static_cast<std::size_t>(cart_index(p[0], p[1], p[2]) * nc(lb) +
                                                       cart_index(t.pb[0], t.pb[1], t.pb[2]))];
  }
  return s;
}

std::vector<Term> mono(int l, int idx, int shift_e = 0, int shift_dir = -1) {
  int i, j, k;
  cart_powers(l, idx, i, j, k);
  Term t{1.0, {i, j, k}};
  if (shift_dir >= 0) t.p[shift_dir] += shift_e;
  return {t};
}

double rel(const double* got, const std::vector<double>& ref) {
  double bm = 0.0, err = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    bm = std::max(bm, std::fabs(ref[i]));
    err = std::max(err, std::fabs(got[i] - ref[i]));
  }
  return bm > 0.0 ? err / bm : err;
}

struct Geometry {
  double ea, eb, X, tol;
};
const Geometry kGeom[] = {
    {1.0, 1.0, 1e-9, 1e-13}, {0.7, 1.9, 1e-6, 1e-13}, {1.3, 0.4, 1e-3, 1e-13},
    {1.0, 1.0, 0.6, 1e-13},  {3e4, 0.01, 2.0, 1e-13}, {0.02, 5e3, 1.5, 1e-13}};
const int kL[][2] = {{1, 0}, {0, 1}, {2, 1}, {3, 2}, {2, 2}, {4, 3}, {5, 4}, {6, 5}};
const std::array<double, 3> kA = {0.1, -0.2, 0.3}, kDir = {0.36, 0.48, 0.8};
const int cu[6] = {0, 0, 0, 1, 1, 2}, cv[6] = {0, 1, 2, 1, 2, 2};

Prim at(int l, double e, double X) {
  Prim p{l, e, kA};
  for (int d = 0; d < 3; ++d) p.c[d] += X * kDir[d];
  return p;
}

}  // namespace

TEST_CASE("Gauss-Hermite derived kinds at near-coincident centres match the composed plain kernels") {
  double worst = 0.0;
  for (const auto& g : kGeom)
    for (const auto& ll : kL) {
      const int la = ll[0], lb = ll[1];
      const Prim a = at(la, g.ea, 0.0), b = at(lb, g.eb, g.X);
      const std::size_t na = static_cast<std::size_t>(nc(la)), nb = static_cast<std::size_t>(nc(lb)), nab = na * nb;
      kernel::Workspace ws;
      Composer S{a, b, &kernel::overlap, {}, {}};
      Composer T{a, b, &kernel::kinetic, {}, {}};
      const bool tight_a = g.ea > 100.0 * g.eb, tight_b = g.eb > 100.0 * g.ea;
      auto check = [&](const std::string& what, int comp, const double* got, const std::vector<double>& ref) {
        const double e = rel(got, ref);
        worst = std::max(worst, e);
        INFO(what << " comp " << comp << " (" << la << "," << lb << ") ea=" << g.ea << " eb=" << g.eb << " X=" << g.X
                  << ": " << e);
        CHECK(e <= g.tol);
      };
      // overlap and kinetic first derivatives (A part; out[2][3][a][b])
      {
        std::vector<double> od(2 * 3 * nab), kd(2 * 3 * nab);
        kernel::overlap_deriv(a.view(), b.view(), Angular::Cartesian, ws, od.data());
        kernel::kinetic_deriv(a.view(), b.view(), Angular::Cartesian, ws, kd.data());
        for (int u = 0; u < 3; ++u) {
          std::vector<double> rs(nab), rt(nab);
          for (std::size_t i = 0; i < na; ++i)
            for (std::size_t j = 0; j < nb; ++j) {
              auto ta = mono(la, static_cast<int>(i)), tb = mono(lb, static_cast<int>(j));
              if (tight_a) {
                tb = dcentre(tb, u, g.eb);
                for (Term& t : tb) t.c = -t.c;
              } else {
                ta = dcentre(ta, u, g.ea);
              }
              rs[i * nb + j] = S.value(ta, tb);
              rt[i * nb + j] = T.value(ta, tb);
            }
          check("overlap_deriv", u, od.data() + static_cast<std::size_t>(u) * nab, rs);
          check("kinetic_deriv", u, kd.data() + static_cast<std::size_t>(u) * nab, rt);
        }
      }
      // overlap / kinetic second derivatives d2/dA_u dA_v (out[6][a][b])
      {
        std::vector<double> oh(6 * nab), kh(6 * nab);
        kernel::overlap_hess(a.view(), b.view(), Angular::Cartesian, ws, oh.data());
        kernel::kinetic_hess(a.view(), b.view(), Angular::Cartesian, ws, kh.data());
        for (int c = 0; c < 6; ++c) {
          std::vector<double> rs(nab), rt(nab);
          for (std::size_t i = 0; i < na; ++i)
            for (std::size_t j = 0; j < nb; ++j) {
              auto ta = mono(la, static_cast<int>(i)), tb = mono(lb, static_cast<int>(j));
              if (tight_a)
                tb = dcentre(dcentre(tb, cv[c], g.eb), cu[c], g.eb);
              else
                ta = dcentre(dcentre(ta, cv[c], g.ea), cu[c], g.ea);
              rs[i * nb + j] = S.value(ta, tb);
              rt[i * nb + j] = T.value(ta, tb);
            }
          check("overlap_hess", c, oh.data() + static_cast<std::size_t>(c) * nab, rs);
          check("kinetic_hess", c, kh.data() + static_cast<std::size_t>(c) * nab, rt);
        }
      }
      // multipoles about O = A, their first and second derivatives (O fixed): composed with MTerm, a derivative
      // with respect to the tight centre through dA + dB + dO = 0 on the diffuse function and the origin
      for (int order = 1; order <= 2; ++order) {
        const int nm = nc(order);
        const std::size_t nmab = static_cast<std::size_t>(nm) * nab;
        std::vector<double> mp(nmab), md(6 * nmab), mh(21 * nmab);
        kernel::multipole(a.view(), b.view(), kA.data(), order, Angular::Cartesian, ws, mp.data());
        kernel::multipole_deriv(a.view(), b.view(), kA.data(), order, Angular::Cartesian, ws, md.data());
        kernel::multipole_hess(a.view(), b.view(), kA.data(), order, Angular::Cartesian, ws, mh.data());
        auto dAx = [&](const MT& t, int u) { return tight_a ? neg_sum(dB(t, u, g.eb), dO(t, u)) : dA(t, u, g.ea); };
        auto dBx = [&](const MT& t, int u) { return tight_b ? neg_sum(dA(t, u, g.ea), dO(t, u)) : dB(t, u, g.eb); };
        for (int m = 0; m < nm; ++m) {
          auto blockref = [&](auto&& op) {
            std::vector<double> r(nab);
            for (std::size_t i = 0; i < na; ++i)
              for (std::size_t j = 0; j < nb; ++j) {
                MTerm t{1.0, {}, {}, {}};
                cart_powers(la, static_cast<int>(i), t.pa[0], t.pa[1], t.pa[2]);
                cart_powers(order, m, t.po[0], t.po[1], t.po[2]);
                cart_powers(lb, static_cast<int>(j), t.pb[0], t.pb[1], t.pb[2]);
                r[i * nb + j] = mval(S, op(MT{t}));
              }
            return r;
          };
          check("multipole", m, mp.data() + static_cast<std::size_t>(m) * nab, blockref([](const MT& t) { return t; }));
          for (int u = 0; u < 3; ++u) {
            check("multipole_deriv A", 10 * u + m, md.data() + (static_cast<std::size_t>(u * nm + m)) * nab,
                  blockref([&](const MT& t) { return dAx(t, u); }));
            check("multipole_deriv B", 10 * u + m, md.data() + (static_cast<std::size_t>((3 + u) * nm + m)) * nab,
                  blockref([&](const MT& t) { return dBx(t, u); }));
          }
          for (int g21 = 0; g21 < 21; ++g21) {
            const std::vector<double> r = blockref([&](const MT& t) {
              if (g21 < 6) return dAx(dAx(t, cv[g21]), cu[g21]);
              if (g21 < 12) return dBx(dBx(t, cv[g21 - 6]), cu[g21 - 6]);
              return dAx(dBx(t, (g21 - 12) % 3), (g21 - 12) / 3);
            });
            check("multipole_hess", g21 * 10 + m, mh.data() + (static_cast<std::size_t>(g21 * nm + m)) * nab, r);
          }
        }
      }
    }
  MESSAGE("largest deviation " << worst);
}

TEST_CASE("Gauss-Hermite kinetic energy is exactly symmetric for swapped shells and within a shell's own block") {
  // The Laplacian acts on the more diffuse function of each primitive pair, which rounds <a|T|b> and <b|T|a>
  // differently unless the kernel fixes the order of the two shells (W52 R34: GCC / portable build, l = 8 / 5,
  // general contractions, asymmetry 1.1 units of the ref test).
  const Shell s8{8, {0.1, -0.2, 0.3}, {40.0, 3.1, 0.25}, {0.3, 0.5, 0.4, -0.2, 0.7, 0.6, 0.1, -0.4, 0.9}, 3};
  const Shell s5{5, {-0.4, 0.5, 0.2}, {7.5, 0.6}, {0.8, 0.3}, 1};
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis bs({s8, s5}, ang);
    const std::size_t n = bs.nbf();
    std::vector<double> T(n * n);
    kernel::Workspace ws;
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t j = 0; j < 2; ++j) {
        const ShellView a = bs.shell(i), b = bs.shell(j);
        const std::size_t da = static_cast<std::size_t>(a.nfunc), db = static_cast<std::size_t>(b.nfunc);
        std::vector<double> blk(da * db);
        kernel::kinetic(a, b, ang, ws, blk.data());
        for (std::size_t x = 0; x < da; ++x)
          for (std::size_t y = 0; y < db; ++y) T[(bs.offset(i) + x) * n + bs.offset(j) + y] = blk[x * db + y];
      }
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) REQUIRE(T[i * n + j] == T[j * n + i]);
  }
}
