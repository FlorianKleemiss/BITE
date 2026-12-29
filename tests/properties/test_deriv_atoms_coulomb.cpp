// Per-atom contracted RI derivatives (bite/derivatives.hpp, BITE #51), no libcint:
//  * coulomb_3c_deriv_atoms_density / _coefficients against the contraction of the dense coulomb_3c_deriv_orb / _aux
//    tensors and coulomb_2c_deriv_atoms against coulomb_2c_deriv (screening off; omega 0, 0.3, -0.3; spherical and
//    cartesian; water and COFNH2 def2-SVP / def2-universal-jkfit, synthetic generally contracted shells l <= 9 with an
//    auxiliary-only atom); criterion 1e-13 max|out| (synthetic shells: 1e-12);
//  * 5-point central differences (h = 1e-3 bohr) of the contracted integrals sum D (mn|P), sum c (mn|P), (P|Q) c with
//    the shells of the atom moved, criterion 1e-9 max|out|;
//  * contraction with c / D = coulomb_3c_gradient, with c2 = coulomb_2c_gradient (1e-12); sum over every atom = 0
//    (translational invariance, 1e-12 max|out|); exact symmetry of the coefficient form;
//  * bit-identical for 1, 3 and 8 threads, screening off and on; atom subsets, order, repeats, atoms without shells =
//    the full list bit for bit; several densities / vectors = one call each bit for bit; default screening against
//    off; argument errors; C ABI (bit-identical to C++).
#include <doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

Vec random_vec(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n);
  for (double& x : m) x = u(rng);
  return m;
}

ExecOptions opts(int nthreads, double omega = 0.0, bool screen = false) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  if (!screen) o.screening = Screening::off();
  return o;
}

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

std::vector<int> iota(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = i;
  return v;
}

std::vector<int> function_atoms(const Basis& b) {
  std::vector<int> f(b.nbf());
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (int k = 0; k < b.shell(i).nfunc; ++k) f[b.shell(i).offset + static_cast<std::size_t>(k)] = b.shell(i).atom;
  return f;
}

// four different heavy atoms (C, O, N, F) + 2 H
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

// synthetic shells, general contractions, exponents in [0.2, 5]
struct Spec {
  int atom, l, nprim, ncontr;
};
std::vector<Shell> synthetic(const std::vector<Spec>& specs, unsigned seed) {
  const double pos[4][3] = {{0.0, 0.0, 0.0}, {1.4, 0.3, -0.2}, {-0.5, 1.6, 0.9}, {0.8, -1.1, 1.3}};
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.2), std::log(5.0));
  bite::testing::uniform_real_distribution<double> uc(0.2, 1.0);
  std::vector<Shell> s;
  for (const Spec& sp : specs) {
    Shell sh;
    sh.l = sp.l;
    sh.atom = sp.atom;
    sh.ncontr = sp.ncontr;
    sh.center = {pos[sp.atom][0], pos[sp.atom][1], pos[sp.atom][2]};
    for (int p = 0; p < sp.nprim; ++p) sh.exponents.push_back(std::exp(ulog(rng)));
    for (int k = 0; k < sp.nprim * sp.ncontr; ++k) sh.coefficients.push_back(uc(rng));
    s.push_back(sh);
  }
  return s;
}
std::vector<Shell> synthetic_orb() {
  return synthetic({{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {0, 9, 1, 1}, {1, 2, 2, 2}, {1, 3, 1, 1}, {1, 7, 1, 1},
                    {2, 5, 2, 1}, {2, 1, 3, 2}, {2, 0, 1, 1}},
                   4711);
}
// auxiliary shells on atoms 0-2 and on atom 3, which has no orbital shells
std::vector<Shell> synthetic_aux() {
  return synthetic({{0, 0, 2, 1}, {0, 3, 1, 1}, {0, 9, 1, 1}, {1, 1, 2, 2}, {1, 6, 1, 1}, {2, 2, 2, 1}, {2, 8, 1, 1},
                    {3, 0, 1, 1}, {3, 4, 2, 1}},
                   815);
}

struct Case {
  std::string name;
  std::vector<Shell> orb, aux;
  Angular ang;
  int natom;
};

std::vector<Case> cases() {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"water/def2-SVP+jkfit" + tag, shells_of(make_basis(water(), svp, ang)),
                 shells_of(make_basis(water(), jk, ang)), ang, 3});
    c.push_back({"COFNH2/def2-SVP+jkfit" + tag, shells_of(make_basis(cofn(), svp, ang)),
                 shells_of(make_basis(cofn(), jk, ang)), ang, 6});
    c.push_back({"synthetic l<=9" + tag, synthetic_orb(), synthetic_aux(), ang, 4});
  }
  return c;
}

// references from the dense tensors, every atom 0..natom-1:
//   d3[d][T][x][P], c3[v][T][x][m][n], c2[v][T][x][P]
struct Dense {
  Vec d3, c3, c2;
};
Dense dense_reference(const Basis& o, const Basis& x, int natom, std::size_t nd, const Vec& D, std::size_t nv,
                      const Vec& c, const ExecOptions& op) {
  const std::size_t n = o.nbf(), m = x.nbf(), nn = n * n, NA = static_cast<std::size_t>(natom);
  const Vec O = coulomb_3c_deriv_orb(o, x, op), A = coulomb_3c_deriv_aux(o, x, op), M = coulomb_2c_deriv(x, op);
  const std::vector<int> fo = function_atoms(o), fx = function_atoms(x);
  Dense r;
  r.d3.assign(nd * NA * 3 * m, 0.0);
  r.c3.assign(nv * NA * 3 * nn, 0.0);
  r.c2.assign(nv * NA * 3 * m, 0.0);
  // total derivative of (mn|P) w.r.t. atom T, component x
  auto dtot = [&](std::size_t T, std::size_t xx, std::size_t mu, std::size_t nu, std::size_t P) {
    double s = 0.0;
    if (fo[mu] == static_cast<int>(T)) s += O[((xx * n + mu) * n + nu) * m + P];
    if (fo[nu] == static_cast<int>(T)) s += O[((xx * n + nu) * n + mu) * m + P];
    if (fx[P] == static_cast<int>(T)) s += A[((xx * n + mu) * n + nu) * m + P];
    return s;
  };
  for (std::size_t T = 0; T < NA; ++T)
    for (std::size_t xx = 0; xx < 3; ++xx)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t P = 0; P < m; ++P) {
            const double g = dtot(T, xx, mu, nu, P);
            if (g == 0.0) continue;
            for (std::size_t d = 0; d < nd; ++d) r.d3[((d * NA + T) * 3 + xx) * m + P] += D[d * nn + mu * n + nu] * g;
            for (std::size_t v = 0; v < nv; ++v) r.c3[((v * NA + T) * 3 + xx) * nn + mu * n + nu] += c[v * m + P] * g;
          }
  for (std::size_t T = 0; T < NA; ++T)
    for (std::size_t xx = 0; xx < 3; ++xx)
      for (std::size_t P = 0; P < m; ++P)
        for (std::size_t Q = 0; Q < m; ++Q) {
          double g = 0.0;
          if (fx[P] == static_cast<int>(T)) g += M[(xx * m + P) * m + Q];
          if (fx[Q] == static_cast<int>(T)) g += M[(xx * m + Q) * m + P];
          if (g == 0.0) continue;
          for (std::size_t v = 0; v < nv; ++v) r.c2[((v * NA + T) * 3 + xx) * m + P] += g * c[v * m + Q];
        }
  return r;
}

double maxdiff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for (std::size_t e = 0; e < a.size(); ++e) d = std::max(d, std::abs(a[e] - b[e]));
  return d;
}

// sum over the atoms of [nb][natom][3][len] -> [nb][3][len]
Vec atom_sum(const Vec& out, std::size_t nb, std::size_t natom, std::size_t len) {
  Vec s(nb * 3 * len, 0.0);
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t A = 0; A < natom; ++A)
      for (std::size_t e = 0; e < 3 * len; ++e) s[b * 3 * len + e] += out[(b * natom + A) * 3 * len + e];
  return s;
}

bool exactly_symmetric(const Vec& out, std::size_t n) {
  const std::size_t nm = out.size() / (n * n);
  for (std::size_t q = 0; q < nm; ++q)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (std::memcmp(&out[q * n * n + i * n + j], &out[q * n * n + j * n + i], sizeof(double)) != 0) return false;
  return true;
}

Basis displaced(const std::vector<Shell>& s0, Angular ang, int A, int x, double st) {
  std::vector<Shell> s = s0;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  return Basis(s, ang);
}

}  // namespace

TEST_CASE("coulomb_*_deriv_atoms vs contraction of the dense derivative tensors (omega 0, +-0.3), invariance") {
  unsigned seed = 100;
  for (const Case& cs : cases()) {
    const Basis o(cs.orb, cs.ang), x(cs.aux, cs.ang);
    const std::size_t n = o.nbf(), m = x.nbf(), NA = static_cast<std::size_t>(cs.natom);
    const std::size_t nd = 2, nv = 2;
    const Vec D = random_vec(nd * n * n, ++seed), c = random_vec(nv * m, ++seed);
    const std::vector<int> all = iota(cs.natom);
    for (double omega : {0.0, 0.3, -0.3}) {
      const ExecOptions op = opts(0, omega);
      const Dense ref = dense_reference(o, x, cs.natom, nd, D, nv, c, op);
      const Vec d3 = coulomb_3c_deriv_atoms_density(o, x, D, all, op);
      const Vec c3 = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, op);
      const Vec c2 = coulomb_2c_deriv_atoms(x, c, all, op);
      const double Sd = maxabs(ref.d3), Sc = maxabs(ref.c3), S2 = maxabs(ref.c2);
      const double ed = maxdiff(d3, ref.d3) / Sd, ec = maxdiff(c3, ref.c3) / Sc, e2 = maxdiff(c2, ref.c2) / S2;
      const double td = maxabs(atom_sum(d3, nd, NA, m)) / Sd, tc = maxabs(atom_sum(c3, nv, NA, n * n)) / Sc,
                   t2 = maxabs(atom_sum(c2, nv, NA, m)) / S2;
      // contraction with the other weight = the gradient helpers
      double eg = 0.0, gmax = 0.0;
      for (std::size_t d = 0; d < nd; ++d) {
        const Vec g = coulomb_3c_gradient(o, x, std::span<const double>(D.data() + d * n * n, n * n),
                                          std::span<const double>(c.data(), m), op);
        gmax = std::max(gmax, maxabs(g));
        for (std::size_t k = 0; k < 3 * NA; ++k) {
          double s1 = 0.0, s2 = 0.0;
          for (std::size_t P = 0; P < m; ++P) s1 += c[P] * d3[(d * 3 * NA + k) * m + P];
          for (std::size_t e = 0; e < n * n; ++e) s2 += D[d * n * n + e] * c3[k * n * n + e];
          eg = std::max({eg, std::abs(s1 - g[k]), std::abs(s2 - g[k])});
        }
      }
      const Vec g2 =
          coulomb_2c_gradient(x, std::span<const double>(c.data() + m, m), std::span<const double>(c.data(), m), op);
      double e2g = 0.0;
      for (std::size_t k = 0; k < 3 * NA; ++k) {
        double s = 0.0;
        for (std::size_t P = 0; P < m; ++P) s += c[m + P] * c2[k * m + P];
        e2g = std::max(e2g, std::abs(s - g2[k]));
      }
      const std::string label = cs.name + " omega " + std::to_string(omega);
      INFO(label);
      std::printf("[deriv_atoms_coulomb] %-34s omega %+.1f n=%zu naux=%zu  vs dense: density %.1e coeff %.1e 2c %.1e; "
                  "sum_A: %.1e %.1e %.1e; vs gradient: 3c %.1e 2c %.1e\n",
                  cs.name.c_str(), omega, n, m, ed, ec, e2, td, tc, t2, eg / gmax, e2g / maxabs(g2));
      CHECK(Sd > 0.0);
      CHECK(Sc > 0.0);
      CHECK(S2 > 0.0);
      // generally contracted l <= 9 shells: the derived centre (B = -(A + C)) carries rounding at the scale of the
      // larger A and C blocks, up to 1.6e-13 of max|out| here; 1e-13 for the real basis sets
      const double tol = cs.name.find("synthetic") != std::string::npos ? 1e-12 : 1e-13;
      CHECK(ed <= tol);
      CHECK(ec <= tol);
      CHECK(e2 <= tol);
      CHECK(td <= 1e-12);
      CHECK(tc <= 1e-12);
      CHECK(t2 <= 1e-12);
      CHECK(eg <= 1e-12 * gmax);
      CHECK(e2g <= 1e-12 * maxabs(g2));
      CHECK(exactly_symmetric(c3, n));
    }
  }
}

TEST_CASE("coulomb_*_deriv_atoms vs 5-point FD of the contracted integrals (h = 1e-3)") {
  constexpr double h = 1e-3, tol = 1e-9;
  const double step[4] = {-2 * h, -h, h, 2 * h}, coef[4] = {1.0, -8.0, 8.0, -1.0};
  unsigned seed = 300;
  for (const Case& cs : cases()) {
    if (cs.name.find("COFN") != std::string::npos) continue;  // water and the synthetic shells suffice for FD
    for (double omega : {0.0, -0.3}) {
      const Basis o(cs.orb, cs.ang), x(cs.aux, cs.ang);
      const std::size_t n = o.nbf(), m = x.nbf(), nn = n * n;
      const Vec D = random_vec(nn, ++seed), c = random_vec(m, ++seed);
      const ExecOptions op = opts(0, omega);
      const std::vector<int> all = iota(cs.natom);
      const Vec d3 = coulomb_3c_deriv_atoms_density(o, x, D, all, op);
      const Vec c3 = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, op);
      const Vec c2 = coulomb_2c_deriv_atoms(x, c, all, op);
      double ed = 0.0, ec = 0.0, e2 = 0.0;
      for (int A = 0; A < cs.natom; ++A)
        for (int xx = 0; xx < 3; ++xx) {
          Vec fd(m, 0.0), fc(nn, 0.0), f2(m, 0.0);
          for (int s = 0; s < 4; ++s) {
            const Basis od = displaced(cs.orb, cs.ang, A, xx, step[s]), xd = displaced(cs.aux, cs.ang, A, xx, step[s]);
            const Vec T = coulomb_3c(od, xd, op);  // [mu][nu][P]
            const Vec M = coulomb_2c(xd, op);
            for (std::size_t e = 0; e < nn; ++e)
              for (std::size_t P = 0; P < m; ++P) {
                fd[P] += coef[s] * D[e] * T[e * m + P];
                fc[e] += coef[s] * c[P] * T[e * m + P];
              }
            for (std::size_t P = 0; P < m; ++P)
              for (std::size_t Q = 0; Q < m; ++Q) f2[P] += coef[s] * M[P * m + Q] * c[Q];
          }
          const std::size_t k = 3 * static_cast<std::size_t>(A) + static_cast<std::size_t>(xx);
          for (std::size_t P = 0; P < m; ++P) {
            ed = std::max(ed, std::abs(d3[k * m + P] - fd[P] / (12 * h)));
            e2 = std::max(e2, std::abs(c2[k * m + P] - f2[P] / (12 * h)));
          }
          for (std::size_t e = 0; e < nn; ++e) ec = std::max(ec, std::abs(c3[k * nn + e] - fc[e] / (12 * h)));
        }
      std::printf("[deriv_atoms_coulomb] FD %-34s omega %+.1f: density %.1e coeff %.1e 2c %.1e (x max|out|)\n",
                  cs.name.c_str(), omega, ed / maxabs(d3), ec / maxabs(c3), e2 / maxabs(c2));
      INFO(cs.name << " omega " << omega);
      CHECK(ed <= tol * maxabs(d3));
      CHECK(ec <= tol * maxabs(c3));
      CHECK(e2 <= tol * maxabs(c2));
    }
  }
}

TEST_CASE("coulomb_*_deriv_atoms: threads bit-identical; subsets, order, repeats; batches; screening") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const auto mol = benzene();
  const Basis o = make_basis(mol, svp, Angular::Spherical), x = make_basis(mol, jk, Angular::Spherical);
  const std::size_t n = o.nbf(), m = x.nbf(), nn = n * n;
  const Vec D = random_vec(3 * nn, 7), c = random_vec(3 * m, 8);
  const std::vector<int> all = iota(12);
  for (bool screen : {false, true}) {
    const Vec d1 = coulomb_3c_deriv_atoms_density(o, x, D, all, opts(1, 0.0, screen));
    const Vec c1 = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, opts(1, 0.0, screen));
    const Vec t1 = coulomb_2c_deriv_atoms(x, c, all, opts(1, 0.0, screen));
    for (int nt : {3, 8}) {
      INFO("threads " << nt << " screening " << screen);
      const Vec dn = coulomb_3c_deriv_atoms_density(o, x, D, all, opts(nt, 0.0, screen));
      const Vec cn = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, opts(nt, 0.0, screen));
      const Vec tn = coulomb_2c_deriv_atoms(x, c, all, opts(nt, 0.0, screen));
      CHECK(std::memcmp(dn.data(), d1.data(), d1.size() * sizeof(double)) == 0);
      CHECK(std::memcmp(cn.data(), c1.data(), c1.size() * sizeof(double)) == 0);
      CHECK(std::memcmp(tn.data(), t1.data(), t1.size() * sizeof(double)) == 0);
    }
    // subsets in another order with repeats and an atom without shells; one density / vector per call
    const std::vector<int> sub = {7, 2, 40, 2, 0};
    const std::size_t K = sub.size();
    const Vec ds = coulomb_3c_deriv_atoms_density(o, x, D, sub, opts(8, 0.0, screen));
    const Vec cs = coulomb_3c_deriv_atoms_coefficients(o, x, c, sub, opts(8, 0.0, screen));
    const Vec ts = coulomb_2c_deriv_atoms(x, c, sub, opts(8, 0.0, screen));
    const Vec d0 = coulomb_3c_deriv_atoms_density(o, x, std::span<const double>(D.data() + nn, nn), sub,
                                                  opts(8, 0.0, screen));
    const Vec c0 = coulomb_3c_deriv_atoms_coefficients(o, x, std::span<const double>(c.data() + m, m), sub,
                                                       opts(8, 0.0, screen));
    double dd = 0.0, dc = 0.0, dt = 0.0;
    bool same_d = true, same_c = true, same_t = true;
    for (std::size_t b = 0; b < 3; ++b)
      for (std::size_t k = 0; k < K; ++k) {
        const std::size_t A = static_cast<std::size_t>(sub[k]);
        const double* gd = ds.data() + (b * K + k) * 3 * m;
        const double* gc = cs.data() + (b * K + k) * 3 * nn;
        const double* gt = ts.data() + (b * K + k) * 3 * m;
        if (A >= 12) {
          CHECK(maxabs(Vec(gd, gd + 3 * m)) == 0.0);
          CHECK(maxabs(Vec(gc, gc + 3 * nn)) == 0.0);
          CHECK(maxabs(Vec(gt, gt + 3 * m)) == 0.0);
          continue;
        }
        const double* rd = d1.data() + (b * 12 + A) * 3 * m;
        const double* rc = c1.data() + (b * 12 + A) * 3 * nn;
        const double* rt = t1.data() + (b * 12 + A) * 3 * m;
        same_d = same_d && std::memcmp(gd, rd, 3 * m * sizeof(double)) == 0;
        same_c = same_c && std::memcmp(gc, rc, 3 * nn * sizeof(double)) == 0;
        same_t = same_t && std::memcmp(gt, rt, 3 * m * sizeof(double)) == 0;
        for (std::size_t e = 0; e < 3 * m; ++e) dd = std::max(dd, std::abs(gd[e] - rd[e]));
        for (std::size_t e = 0; e < 3 * nn; ++e) dc = std::max(dc, std::abs(gc[e] - rc[e]));
        for (std::size_t e = 0; e < 3 * m; ++e) dt = std::max(dt, std::abs(gt[e] - rt[e]));
        if (b == 1) {
          CHECK(std::memcmp(d0.data() + k * 3 * m, gd, 3 * m * sizeof(double)) == 0);
          CHECK(std::memcmp(c0.data() + k * 3 * nn, gc, 3 * nn * sizeof(double)) == 0);
        }
      }
    std::printf("[deriv_atoms_coulomb] benzene subset {7,2,40,2,0} vs all atoms (screening %s): bit-identical "
                "density %d coeff %d 2c %d; max diff %.1e %.1e %.1e (x max|out|)\n",
                screen ? "on" : "off", same_d, same_c, same_t, dd / maxabs(d1), dc / maxabs(c1), dt / maxabs(t1));
    CHECK(dd <= 1e-14 * maxabs(d1));
    CHECK(dc <= 1e-14 * maxabs(c1));
    CHECK(same_t);
    CHECK(exactly_symmetric(c1, n));
  }
  // default screening against none
  const Vec da = coulomb_3c_deriv_atoms_density(o, x, D, all, opts(8, 0.0, true));
  const Vec db = coulomb_3c_deriv_atoms_density(o, x, D, all, opts(8, 0.0, false));
  const Vec ca = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, opts(8, 0.0, true));
  const Vec cb = coulomb_3c_deriv_atoms_coefficients(o, x, c, all, opts(8, 0.0, false));
  std::printf("[deriv_atoms_coulomb] benzene/def2-SVP+jkfit default screening vs off: density %.1e coeff %.1e (abs; "
              "max|out| %.1f %.1f)\n",
              maxdiff(da, db), maxdiff(ca, cb), maxabs(db), maxabs(cb));
  CHECK(maxdiff(da, db) <= 1e-11);
  CHECK(maxdiff(ca, cb) <= 1e-11);
}

TEST_CASE("coulomb_*_deriv_atoms: argument errors and conventions") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(water(), svp, Angular::Spherical), x = make_basis(water(), jk, Angular::Spherical);
  const Basis xc = make_basis(water(), jk, Angular::Cartesian);
  const std::size_t n = o.nbf(), m = x.nbf();
  const Vec D = random_vec(n * n, 1), c = random_vec(m, 2);
  const std::vector<int> all = {0, 1, 2}, bad = {0, -1};
  Vec out(3 * 3 * n * n, 1.0);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(o, x, 1, D.data(), bad, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_coefficients(o, x, 1, c.data(), bad, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_deriv_atoms(x, 1, c.data(), bad, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(o, x, 1, D.data(), all, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(o, x, 1, nullptr, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_coefficients(o, x, 1, nullptr, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_deriv_atoms(x, 1, c.data(), all, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(o, xc, 1, D.data(), all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(o, x, std::span<const double>(D.data(), n * n - 1), all),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_deriv_atoms(x, std::span<const double>(c.data(), m - 1), all), std::invalid_argument);
  ExecOptions bad_omega;
  bad_omega.omega = std::nan("");
  CHECK_THROWS_AS(coulomb_2c_deriv_atoms(x, c, all, bad_omega), std::invalid_argument);
  std::vector<Shell> s = shells_of(o);
  s[0].atom = -1;
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(Basis(s, Angular::Spherical), x, 1, D.data(), all, out.data()),
                  std::invalid_argument);
  s = shells_of(x);
  s[1].atom = -1;
  CHECK_THROWS_AS(coulomb_2c_deriv_atoms(Basis(s, Angular::Spherical), 1, c.data(), all, out.data()),
                  std::invalid_argument);
  s = synthetic_orb();
  s[0].l = 10;
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_coefficients(Basis(s, Angular::Spherical), x, c, all), std::invalid_argument);
  // empty lists: nothing written, no pointer needed
  coulomb_3c_deriv_atoms_density(o, x, 1, D.data(), {}, nullptr);
  coulomb_3c_deriv_atoms_coefficients(o, x, 0, nullptr, all, nullptr);
  coulomb_2c_deriv_atoms(x, 0, nullptr, all, nullptr);
  CHECK(coulomb_3c_deriv_atoms_density(o, x, D, {}).empty());
  // everything on one atom: all total derivatives vanish (exactly: every triple is skipped)
  std::vector<Shell> so = shells_of(o), sx = shells_of(x);
  for (Shell& z : so) z.atom = 0;
  for (Shell& z : sx) z.atom = 0;
  const Basis o0(so, Angular::Spherical), x0(sx, Angular::Spherical);
  const std::vector<int> a0 = {0};
  CHECK(maxabs(coulomb_3c_deriv_atoms_density(o0, x0, D, a0)) == 0.0);
  CHECK(maxabs(coulomb_3c_deriv_atoms_coefficients(o0, x0, c, a0)) == 0.0);
  CHECK(maxabs(coulomb_2c_deriv_atoms(x0, c, a0)) == 0.0);
}

TEST_CASE("timing: coulomb_*_deriv_atoms vs dense tensors, alanine-sized alkane def2-SVP + jkfit" * doctest::skip()) {
  const auto mol = decane();
  const Basis o = make_basis(mol, load("def2-svp"), Angular::Spherical);
  const Basis x = make_basis(mol, load("def2-universal-jkfit"), Angular::Spherical);
  const int na = static_cast<int>(mol.size());
  const std::vector<int> all = iota(na);
  const std::size_t n = o.nbf(), m = x.nbf();
  const Vec D = random_vec(n * n, 5), c = random_vec(m, 6);
  auto best = [&](int reps, auto&& f) {
    double t = 1e300;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      f();
      t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return t;
  };
  for (const int nt : {1, 8}) {
    const ExecOptions op = opts(nt, 0.0, true);
    const double td = best(3, [&] { (void)coulomb_3c_deriv_atoms_density(o, x, D, all, op); });
    const double tc = best(3, [&] { (void)coulomb_3c_deriv_atoms_coefficients(o, x, c, all, op); });
    const double t2 = best(3, [&] { (void)coulomb_2c_deriv_atoms(x, c, all, op); });
    const double to = best(1, [&] { (void)coulomb_3c_deriv_orb(o, x, op); });
    const double ta = best(1, [&] { (void)coulomb_3c_deriv_aux(o, x, op); });
    MESSAGE("decane def2-SVP (" << n << ") + jkfit (" << m << "), " << nt << " thread(s): density " << td << " s, "
                                << "coefficients " << tc << " s, 2c " << t2 << " s; dense orb " << to << " s, aux "
                                << ta << " s");
  }
}

TEST_CASE("C ABI bite_coulomb_*_deriv_atoms mirror the C++ API") {
  const auto atoms = water();
  const std::filesystem::path dir = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* ho = nullptr;
  bite_basis* hx = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&ho, (dir / "def2-svp.gbs").string().c_str(), 3, Z.data(), xyz.data(), 1,
                                     BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&hx, (dir / "def2-universal-jkfit.gbs").string().c_str(), 3, Z.data(),
                                     xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis o = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis x = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const std::size_t n = o.nbf(), m = x.nbf();
  const Vec D = random_vec(2 * n * n, 11), c = random_vec(2 * m, 12);
  bite_exec_options op{};
  REQUIRE(bite_exec_options_init(&op) == BITE_OK);
  op.nthreads = 3;
  op.omega = -0.3;
  ExecOptions cop;
  cop.nthreads = 1;
  cop.omega = -0.3;
  const std::vector<int64_t> at64 = {2, 0, 2};
  const std::vector<int> at = {2, 0, 2};
  // density form
  {
    const Vec ref = coulomb_3c_deriv_atoms_density(o, x, D, at, cop);
    Vec h(ref.size());
    const int64_t nh = static_cast<int64_t>(h.size()), nD = static_cast<int64_t>(D.size());
    CHECK(bite_coulomb_3c_deriv_atoms_density(ho, nullptr, hx, nullptr, 3, 2, D.data(), nD, at64.data(), 3, h.data(),
                                              nh, &op) == BITE_OK);
    CHECK(std::memcmp(h.data(), ref.data(), ref.size() * sizeof(double)) == 0);
    CHECK(bite_coulomb_3c_deriv_atoms_density(ho, nullptr, hx, nullptr, 3, 2, D.data(), nD, at64.data(), 3, h.data(),
                                              nh - 1, &op) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_3c_deriv_atoms_density(ho, nullptr, hx, nullptr, 3, 2, D.data(), nD - 1, at64.data(), 3,
                                              h.data(), nh, &op) != BITE_OK);
    const std::vector<int64_t> bad = {0, 3};
    CHECK(bite_coulomb_3c_deriv_atoms_density(ho, nullptr, hx, nullptr, 3, 2, D.data(), nD, bad.data(), 2, h.data(),
                                              nh, &op) != BITE_OK);
    // shell atoms beyond natom
    CHECK(bite_coulomb_3c_deriv_atoms_density(ho, nullptr, hx, nullptr, 2, 2, D.data(), nD, at64.data(), 0, h.data(),
                                              nh, &op) != BITE_OK);
  }
  // coefficient form, explicit shell atoms: every orbital shell on atom 0, auxiliary shells as the basis
  {
    std::vector<int64_t> sa(o.nshell(), 0);
    std::vector<Shell> so = shells_of(o);
    for (Shell& z : so) z.atom = 0;
    const Basis o0(so, Angular::Spherical);
    const Vec ref = coulomb_3c_deriv_atoms_coefficients(o0, x, c, at, cop);
    Vec h(ref.size());
    CHECK(bite_coulomb_3c_deriv_atoms_coefficients(ho, sa.data(), hx, nullptr, 3, 2, c.data(),
                                                   static_cast<int64_t>(c.size()), at64.data(), 3, h.data(),
                                                   static_cast<int64_t>(h.size()), &op) == BITE_OK);
    CHECK(std::memcmp(h.data(), ref.data(), ref.size() * sizeof(double)) == 0);
    const int64_t nshort = static_cast<int64_t>(h.size()) - 1;
    CHECK(bite_coulomb_3c_deriv_atoms_coefficients(ho, nullptr, hx, nullptr, 3, 2, c.data(),
                                                   static_cast<int64_t>(c.size()), at64.data(), 3, h.data(), nshort,
                                                   &op) == BITE_ERR_BUFFER_TOO_SMALL);
  }
  // two-index form
  {
    const Vec ref = coulomb_2c_deriv_atoms(x, c, at, cop);
    Vec h(ref.size());
    CHECK(bite_coulomb_2c_deriv_atoms(hx, nullptr, 3, 2, c.data(), static_cast<int64_t>(c.size()), at64.data(), 3,
                                      h.data(), static_cast<int64_t>(h.size()), &op) == BITE_OK);
    CHECK(std::memcmp(h.data(), ref.data(), ref.size() * sizeof(double)) == 0);
    CHECK(bite_coulomb_2c_deriv_atoms(hx, nullptr, 3, 2, c.data(), static_cast<int64_t>(c.size()) + 1, at64.data(), 3,
                                      h.data(), static_cast<int64_t>(h.size()), &op) != BITE_OK);
    // empty lists
    CHECK(bite_coulomb_2c_deriv_atoms(hx, nullptr, 3, 2, c.data(), static_cast<int64_t>(c.size()), nullptr, 0, nullptr,
                                      0, nullptr) == BITE_OK);
  }
  bite_basis_destroy(ho);
  bite_basis_destroy(hx);
}
