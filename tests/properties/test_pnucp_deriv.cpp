// pnucp_deriv_atoms / pnucp_gradient (bite/relativistic.hpp, BITE #45), no libcint:
//  * against a 5-point central difference (h = 1e-3 bohr) of pnucp() in every atom coordinate (shells AND charges of
//    the atom move), criterion max|out - FD| <= 1e-9 max|out|: water/cc-pVQZ (s-g), COFNH2/def2-SVP with a charge on a
//    shell-less atom and a fixed one, synthetic generally contracted shells l = 0..8, and every shell pair
//    (la, lb) in 0..5 x 0..5 (contracted, two atoms + a shell-less charge + a fixed charge); spherical and cartesian;
//  * sum_mn D_mn out[A x] = pnucp_gradient (non-symmetric D) to 1e-12 max|g|;
//  * translational invariance: sum_A out[A x] = 0 (<= 1e-12 max|out|) with every charge on an atom; a fixed charge
//    moved onto an extra atom leaves the other atoms' matrices unchanged (bit for bit) and restores the zero sum;
//  * exact symmetry in mu, nu; bit-identical for 1, 3 and 8 threads (both functions); atom subsets, order, repeats,
//    atoms without shells or charges; argument errors;
//  * C ABI bite_pnucp_deriv_atoms / bite_pnucp_gradient (bit-identical to the C++ calls, argument errors).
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

Vec random_matrix(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

ExecOptions threads(int n) {
  ExecOptions o;
  o.nthreads = n;
  return o;
}

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

std::vector<int> iota(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = i;
  return v;
}

std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

struct Spec {
  int atom, l, nprim, ncontr;
};

// shells from specs on atoms at pos[atom]; exponents in [0.2, 5], coefficients in [0.2, 1]
std::vector<Shell> make_shells(const std::vector<Spec>& specs, const double (*pos)[3], unsigned seed) {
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
    for (int p = 0; p < sp.nprim; ++p) {
      const double e = std::exp(ulog(rng));
      sh.exponents.push_back(e);
    }
    for (int k = 0; k < sp.nprim * sp.ncontr; ++k) {
      const double c = uc(rng);
      sh.coefficients.push_back(c);
    }
    s.push_back(sh);
  }
  return s;
}

const double kPos3[3][3] = {{0.0, 0.0, 0.0}, {1.4, 0.3, -0.2}, {-0.5, 1.6, 0.9}};

// three atoms; general contractions (ncontr 2), l = 0..8
std::vector<Shell> synthetic_shells() {
  return make_shells({{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {0, 8, 1, 1}, {1, 2, 2, 2}, {1, 3, 1, 1},
                      {1, 6, 2, 1}, {1, 5, 1, 1}, {2, 5, 2, 1}, {2, 7, 1, 1}, {2, 1, 3, 2}, {2, 0, 1, 1}},
                     kPos3, 4711);
}

struct Case {
  std::string name;
  std::vector<Shell> shells;
  Angular ang;
  std::vector<PointCharge> q;
  std::vector<int> qa;  // empty: charge k on atom k
  int natom;
  bool invariant;  // every charge on an atom
};

std::vector<Case> cases() {
  const BasisSet qz = load("cc-pvqz"), svp = load("def2-svp");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"water/cc-pVQZ" + tag, shells_of(make_basis(water(), qz, ang)), ang, nuclei(water()), {}, 3, true});
    {
      std::vector<PointCharge> q = nuclei(cofn());
      std::vector<int> qa = {0, 1, 2, 3, 4, 5};
      q.push_back({0.37, {q[0].position[0] + 0.6, q[0].position[1] - 0.4, q[0].position[2] + 0.5}});
      qa.push_back(6);
      q.push_back({-0.8, {1.0, 2.5, -1.5}});
      qa.push_back(-1);
      c.push_back({"COFNH2/def2-SVP + 2 charges" + tag, shells_of(make_basis(cofn(), svp, ang)), ang, q, qa, 7,
                   false});
    }
    {
      std::vector<PointCharge> q = {{2.0, {0.0, 0.0, 0.0}},  {1.3, {1.4, 0.3, -0.2}}, {-0.6, {1.9, -0.4, 0.1}},
                                    {0.9, {-0.5, 1.6, 0.9}}, {0.0, {-0.5, 1.6, 0.9}}};
      c.push_back({"synthetic l<=8 + 5 charges" + tag, synthetic_shells(), ang, q, {0, 1, 1, 3, 2}, 4, true});
    }
  }
  return c;
}

int qatom(const std::vector<int>& qa, std::size_t k) { return qa.empty() ? static_cast<int>(k) : qa[k]; }

Vec pnucp_displaced(const std::vector<Shell>& shells, Angular ang, const std::vector<PointCharge>& q0,
                    const std::vector<int>& qa, int A, int x, double st) {
  std::vector<Shell> s = shells;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  std::vector<PointCharge> q = q0;
  for (std::size_t k = 0; k < q.size(); ++k)
    if (qatom(qa, k) == A) q[k].position[static_cast<std::size_t>(x)] += st;
  return pnucp(Basis(s, ang), q);
}

// max |out - 5-point FD of pnucp| over all atoms and directions (out holds natom atoms in order)
double fd_deviation(const std::vector<Shell>& shells, Angular ang, const std::vector<PointCharge>& q,
                    const std::vector<int>& qa, int natom, const Vec& out, std::size_t n) {
  constexpr double h = 1e-3;
  const std::size_t nn = n * n;
  const double step[4] = {-2 * h, -h, h, 2 * h}, coef[4] = {1.0, -8.0, 8.0, -1.0};
  double d = 0.0;
  for (int A = 0; A < natom; ++A)
    for (int x = 0; x < 3; ++x) {
      Vec fd(nn, 0.0);
      for (int s = 0; s < 4; ++s) {
        const Vec W = pnucp_displaced(shells, ang, q, qa, A, x, step[s]);
        for (std::size_t e = 0; e < nn; ++e) fd[e] += coef[s] * W[e];
      }
      const double* o = out.data() + (3 * static_cast<std::size_t>(A) + static_cast<std::size_t>(x)) * nn;
      for (std::size_t e = 0; e < nn; ++e) d = std::max(d, std::abs(o[e] - fd[e] / (12 * h)));
    }
  return d;
}

bool exactly_symmetric(const Vec& out, std::size_t n) {
  const std::size_t nm = out.size() / (n * n);
  for (std::size_t m = 0; m < nm; ++m)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j)
        if (std::memcmp(&out[m * n * n + i * n + j], &out[m * n * n + j * n + i], sizeof(double)) != 0) return false;
  return true;
}

Vec atom_sum(const Vec& out, int natom, std::size_t n) {
  Vec s(3 * n * n, 0.0);
  for (int A = 0; A < natom; ++A)
    for (std::size_t e = 0; e < 3 * n * n; ++e) s[e] += out[static_cast<std::size_t>(A) * 3 * n * n + e];
  return s;
}

// max_m |sum_e D[e] out[m][e] - g[m]|
double gradient_deviation(const Vec& D, const Vec& out, const Vec& g, std::size_t nn) {
  double dg = 0.0;
  for (std::size_t m = 0; m < g.size(); ++m) {
    double s = 0.0;
    for (std::size_t e = 0; e < nn; ++e) s += D[e] * out[m * nn + e];
    dg = std::max(dg, std::abs(s - g[m]));
  }
  return dg;
}

}  // namespace

TEST_CASE("pnucp_deriv_atoms vs 5-point FD of pnucp() (h = 1e-3), symmetry, gradient, invariance") {
  constexpr double tol = 1e-9;
  unsigned seed = 4500;
  for (const Case& c : cases()) {
    const Basis b(c.shells, c.ang);
    const std::size_t n = b.nbf(), nn = n * n;
    const std::vector<int> atoms = iota(c.natom);
    Vec out(static_cast<std::size_t>(c.natom) * 3 * nn);
    pnucp_deriv_atoms(b, c.q, c.qa, atoms, out.data());
    const std::string label = c.name + " N=" + std::to_string(n);
    INFO(label);
    CHECK(exactly_symmetric(out, n));
    const double S = maxabs(out);
    const double d = fd_deviation(c.shells, c.ang, c.q, c.qa, c.natom, out, n);
    const Vec D = random_matrix(n, ++seed);
    Vec g(3 * static_cast<std::size_t>(c.natom));
    pnucp_gradient(b, c.q, D.data(), c.qa, c.natom, g.data());
    const double dg = gradient_deviation(D, out, g, nn), G = maxabs(g);
    double ti;
    if (c.invariant) {
      ti = maxabs(atom_sum(out, c.natom, n));
    } else {  // every fixed charge moved onto a new atom: the old atoms' matrices unchanged, the full sum vanishes
      std::vector<int> qa = c.qa;
      int extra = c.natom;
      for (int& a : qa)
        if (a < 0) a = extra++;
      const Vec o2 = pnucp_deriv_atoms(b, c.q, qa, iota(extra));
      CHECK(std::memcmp(o2.data(), out.data(), out.size() * sizeof(double)) == 0);
      ti = maxabs(atom_sum(o2, extra, n));
    }
    std::printf("[pnucp_deriv] %-40s max|out-FD| = %.2e max|out| (max|out| %.3e); |D.out - grad| = %.1e max|g|; "
                "sum_A out = %.1e max|out|\n",
                label.c_str(), d / S, S, dg / G, ti / S);
    CHECK(S > 0.0);
    CHECK(d <= tol * S);
    CHECK(dg <= 1e-12 * G);
    CHECK(ti <= 1e-12 * S);
  }
}

TEST_CASE("pnucp_deriv_atoms vs FD for every shell pair la, lb = 0..5 (contracted, sph and cart)") {
  // atoms 0, 1 carry one shell each (2 primitives, 2 contractions); charges: on atom 0, on atom 1, on the shell-less
  // atom 2, and a fixed one; the FD moves atoms 0-2
  const std::vector<PointCharge> q = {{1.7, {0.0, 0.0, 0.0}}, {0.8, {1.4, 0.3, -0.2}}, {2.1, {-0.5, 1.6, 0.9}},
                                      {-0.6, {0.9, -1.1, 0.7}}};
  const std::vector<int> qa = {0, 1, 2, -1};
  double worst = 0.0, worst_g = 0.0, worst_t = 0.0;
  std::string where;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 5; ++la)
      for (int lb = 0; lb <= 5; ++lb) {
        const std::vector<Shell> s =
            make_shells({{0, la, 2, 2}, {1, lb, 2, 2}}, kPos3, static_cast<unsigned>(100 + 10 * la + lb));
        const Basis b(s, ang);
        const std::size_t n = b.nbf(), nn = n * n;
        const Vec out = pnucp_deriv_atoms(b, q, qa, iota(3));
        const double S = maxabs(out);
        const double d = fd_deviation(s, ang, q, qa, 3, out, n) / S;
        const Vec D = random_matrix(n, static_cast<unsigned>(la * 6 + lb));
        const Vec g = pnucp_gradient(b, q, D, qa);
        REQUIRE(g.size() == 9);
        const double dg = gradient_deviation(D, out, g, nn) / maxabs(g);
        // invariance with the fixed charge on a fourth atom
        const std::vector<int> qa4 = {0, 1, 2, 3};
        const double ti = maxabs(atom_sum(pnucp_deriv_atoms(b, q, qa4, iota(4)), 4, n)) / S;
        INFO((ang == Angular::Spherical ? "sph" : "cart") << " la=" << la << " lb=" << lb << ": FD " << d
                                                          << ", gradient " << dg << ", invariance " << ti);
        CHECK(S > 0.0);
        CHECK(d <= 1e-9);
        CHECK(dg <= 1e-12);
        CHECK(ti <= 1e-12);
        if (d > worst) {
          worst = d;
          where = std::string(ang == Angular::Spherical ? "sph" : "cart") + " la=" + std::to_string(la) +
                  " lb=" + std::to_string(lb);
        }
        worst_g = std::max(worst_g, dg);
        worst_t = std::max(worst_t, ti);
      }
  std::printf("[pnucp_deriv] l 0..5 pairs (72): largest max|out-FD|/max|out| = %.2e (%s); gradient %.1e; "
              "invariance %.1e\n",
              worst, where.c_str(), worst_g, worst_t);
}

TEST_CASE("pnucp_deriv_atoms / pnucp_gradient: bit-identical for 1, 3, 8 threads; subsets, order, repeats") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const std::size_t n = b.nbf(), nn = n * n;
  const std::vector<PointCharge> q = nuclei(benzene());
  const std::vector<int> atoms = iota(12);
  const Vec o1 = pnucp_deriv_atoms(b, q, {}, atoms, threads(1));
  const Vec D = random_matrix(n, 45);
  const Vec g1 = pnucp_gradient(b, q, D, {}, threads(1));
  for (int nt : {3, 8}) {
    const Vec on = pnucp_deriv_atoms(b, q, {}, atoms, threads(nt));
    const Vec gn = pnucp_gradient(b, q, D, {}, threads(nt));
    INFO(nt << " threads vs 1");
    CHECK(on.size() == o1.size());
    CHECK(std::memcmp(on.data(), o1.data(), o1.size() * sizeof(double)) == 0);
    CHECK(gn.size() == g1.size());
    CHECK(std::memcmp(gn.data(), g1.data(), g1.size() * sizeof(double)) == 0);
  }
  CHECK(exactly_symmetric(o1, n));
  const double dg = gradient_deviation(D, o1, g1, nn);
  const double ti = maxabs(atom_sum(o1, 12, n)), S = maxabs(o1);
  double tg[3] = {0, 0, 0};
  for (std::size_t A = 0; A < 12; ++A)
    for (std::size_t x = 0; x < 3; ++x) tg[x] += g1[3 * A + x];
  const double tgm = std::max({std::abs(tg[0]), std::abs(tg[1]), std::abs(tg[2])});
  std::printf("[pnucp_deriv] benzene/def2-TZVP: |D.out - grad| = %.1e max|g|, sum_A out = %.1e max|out|, "
              "sum_A grad = %.1e max|g|\n",
              dg / maxabs(g1), ti / S, tgm / maxabs(g1));
  CHECK(dg <= 1e-12 * maxabs(g1));
  CHECK(ti <= 1e-12 * S);
  CHECK(tgm <= 1e-12 * maxabs(g1));
  const std::vector<int> sub = {7, 2, 40, 2, 0};
  for (int nt : {1, 8}) {
    const Vec os = pnucp_deriv_atoms(b, q, {}, sub, threads(nt));
    REQUIRE(os.size() == sub.size() * 3 * nn);
    for (std::size_t k = 0; k < sub.size(); ++k) {
      const double* got = os.data() + k * 3 * nn;
      if (sub[k] >= 12) {
        CHECK(maxabs(Vec(got, got + 3 * nn)) == 0.0);
        continue;
      }
      CHECK(std::memcmp(got, o1.data() + static_cast<std::size_t>(sub[k]) * 3 * nn, 3 * nn * sizeof(double)) == 0);
    }
  }
}

TEST_CASE("pnucp_deriv_atoms / pnucp_gradient: argument errors and conventions") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const std::size_t n = b.nbf(), nn = n * n;
  const std::vector<PointCharge> q = nuclei(water());
  const std::vector<int> all = {0, 1, 2}, qa_ok = {0, 1, 2}, qa_short = {0, 1}, qa_neg = {0, -2, 1}, bad = {0, -1};
  Vec out(9 * nn, 1.0);
  CHECK_THROWS_AS(pnucp_deriv_atoms(b, q, qa_short, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_deriv_atoms(b, q, qa_neg, all, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_deriv_atoms(b, q, qa_ok, bad, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_deriv_atoms(b, q, qa_ok, all, nullptr), std::invalid_argument);
  std::vector<Shell> s = shells_of(b);
  s[0].atom = -1;
  CHECK_THROWS_AS(pnucp_deriv_atoms(Basis(s, Angular::Spherical), q, qa_ok, all), std::invalid_argument);
  s = synthetic_shells();
  s[0].l = 9;  // derivatives of pnucp: l <= 8
  CHECK_THROWS_AS(pnucp_deriv_atoms(Basis(s, Angular::Spherical), q, qa_ok, all), std::invalid_argument);
  const Basis b9(s, Angular::Spherical);
  const Vec D9 = random_matrix(b9.nbf(), 1);
  CHECK_THROWS_AS(pnucp_gradient(b9, q, D9), std::invalid_argument);
  // gradient: the rules of nuclear_gradient
  const Vec D = random_matrix(n, 2);
  Vec g(9, 1.0);
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), {}, -1, g.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), {}, 2, g.data()), std::invalid_argument);  // shell atom 2 >= 2
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), qa_short, 3, g.data()), std::invalid_argument);
  const std::vector<int> qa_far = {0, 1, 3};
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), qa_far, 3, g.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), qa_neg, 3, g.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_gradient(b, q, nullptr, {}, 3, g.data()), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_gradient(b, q, D.data(), {}, 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(pnucp_gradient(b, q, std::span<const double>(D.data(), nn - 1)), std::invalid_argument);
  // empty charge_atom == {0, 1, 2}; empty atoms: nothing written
  pnucp_deriv_atoms(b, q, qa_ok, all, out.data());
  const Vec o = pnucp_deriv_atoms(b, q, {}, all);
  REQUIRE(o.size() == 9 * nn);
  CHECK(std::memcmp(o.data(), out.data(), o.size() * sizeof(double)) == 0);
  CHECK(pnucp_deriv_atoms(b, q, {}, {}).empty());
  pnucp_deriv_atoms(b, q, {}, {}, nullptr);
  // charge atoms beyond every shell atom are allowed (charge 2 on atom 5)
  const std::vector<int> qa5 = {0, 1, 5}, a5 = {5};
  CHECK(maxabs(pnucp_deriv_atoms(b, q, qa5, a5)) > 0.0);
  const Vec g5 = pnucp_gradient(b, q, D, qa5);
  CHECK(g5.size() == 18);
  // no charges, or only zero charges: zero matrices and gradients
  CHECK(maxabs(pnucp_deriv_atoms(b, {}, {}, all)) == 0.0);
  const std::vector<PointCharge> qz = {{0.0, {0, 0, 0}}};
  CHECK(maxabs(pnucp_deriv_atoms(b, qz, {}, all)) == 0.0);
  CHECK(maxabs(pnucp_gradient(b, qz, D)) == 0.0);
  // one atom with every shell and every charge: everything cancels
  std::vector<Shell> one = shells_of(b);
  for (Shell& x : one) x.atom = 0;
  const std::vector<int> qa_zero = {0, 0, 0}, a0 = {0};
  CHECK(maxabs(pnucp_deriv_atoms(Basis(one, Angular::Spherical), q, qa_zero, a0)) == 0.0);
  // omega and screening are not inputs
  ExecOptions nan_w;
  nan_w.omega = std::nan("");
  CHECK_NOTHROW((void)pnucp_deriv_atoms(b, q, {}, all, nan_w));
  CHECK_NOTHROW((void)pnucp_gradient(b, q, D, {}, nan_w));
}

TEST_CASE("timing: pnucp_deriv_atoms and pnucp_gradient vs pnucp" * doctest::skip()) {
  for (const char* bs : {"def2-svp", "def2-tzvp"}) {
    const auto mol = benzene();
    const Basis b = make_basis(mol, load(bs), Angular::Spherical);
    const std::vector<PointCharge> q = nuclei(mol);
    const int na = static_cast<int>(mol.size());
    const std::vector<int> all = iota(na);
    const std::size_t n = b.nbf();
    const Vec D = random_matrix(n, 5);
    Vec out(3 * static_cast<std::size_t>(na) * n * n), g(3 * static_cast<std::size_t>(na)), w(n * n);
    for (const int nt : {1, 8}) {
      auto best = [&](int reps, auto&& f) {
        double t = 1e300;
        for (int r = 0; r < reps; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          f();
          t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return t;
      };
      const ExecOptions o = threads(nt);
      const double tw = best(7, [&] { pnucp(b, q, w.data(), o); });
      const double tg = best(7, [&] { pnucp_gradient(b, q, D.data(), {}, na, g.data(), o); });
      const double ta = best(5, [&] { pnucp_deriv_atoms(b, q, {}, all, out.data(), o); });
      MESSAGE("benzene/" << std::string(bs) << " (" << n << " bf), " << nt << " thread(s): pnucp " << tw * 1e3
                         << " ms, gradient "
                         << tg * 1e3 << " ms (" << tg / tw << " x), deriv_atoms " << ta * 1e3 << " ms (" << ta / tw
                         << " x)");
    }
  }
}

TEST_CASE("C ABI bite_pnucp_deriv_atoms / bite_pnucp_gradient mirror the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  std::vector<int> Z;
  std::vector<double> xyz, charge;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    charge.push_back(static_cast<double>(a.Z));
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const std::vector<PointCharge> q = nuclei(atoms);
  const std::size_t n = b.nbf();
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  // deriv_atoms
  const std::vector<int64_t> at64 = {2, 0, 2};
  const std::vector<int> at = {2, 0, 2};
  const std::size_t need = 3 * at.size() * n * n;
  const int64_t nneed = static_cast<int64_t>(need);
  Vec h(need);
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, at64.data(), 3, h.data(), nneed,
                               &o) == BITE_OK);
  const Vec ref = pnucp_deriv_atoms(b, q, {}, at, threads(1));
  CHECK(std::memcmp(h.data(), ref.data(), need * sizeof(double)) == 0);
  const std::vector<int64_t> qa64 = {0, 1, -1};
  const std::vector<int> qa = {0, 1, -1};
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), qa64.data(), at64.data(), 3, h.data(),
                               nneed, &o) == BITE_OK);
  const Vec ref2 = pnucp_deriv_atoms(b, q, qa, at, threads(1));
  CHECK(std::memcmp(h.data(), ref2.data(), need * sizeof(double)) == 0);
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, at64.data(), 3, h.data(),
                               nneed - 1, &o) == BITE_ERR_BUFFER_TOO_SMALL);
  const std::vector<int64_t> bad = {0, 3};
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, bad.data(), 2, h.data(), nneed,
                               &o) != BITE_OK);
  const std::vector<int64_t> badq = {0, 1, 3};
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), badq.data(), at64.data(), 3, h.data(),
                               nneed, &o) != BITE_OK);
  const std::vector<int64_t> zero1 = {0}, qa0b = {0, 0, 0};
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 2, 3, charge.data(), xyz.data(), qa0b.data(), zero1.data(), 1, h.data(),
                               nneed, &o) != BITE_OK);  // a shell on atom 2 >= natom
  CHECK(bite_pnucp_deriv_atoms(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, nullptr, 0, nullptr, 0,
                               nullptr) == BITE_OK);
  std::vector<int64_t> sa(b.nshell(), 0);
  const std::vector<int64_t> qa0 = {0, 0, 0}, one = {1};
  Vec h1(3 * n * n, 1.0);
  CHECK(bite_pnucp_deriv_atoms(hb, sa.data(), 2, 3, charge.data(), xyz.data(), qa0.data(), one.data(), 1, h1.data(),
                               static_cast<int64_t>(h1.size()), nullptr) == BITE_OK);
  CHECK(maxabs(h1) == 0.0);
  // gradient
  const Vec D = random_matrix(n, 3);
  const int64_t nD = static_cast<int64_t>(n * n);
  Vec gc(9, 7.0);
  CHECK(bite_pnucp_gradient(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nD, gc.data(), 9, &o) ==
        BITE_OK);
  const Vec gref = pnucp_gradient(b, q, D, {}, threads(1));
  REQUIRE(gref.size() == 9);
  CHECK(std::memcmp(gc.data(), gref.data(), 9 * sizeof(double)) == 0);
  CHECK(bite_pnucp_gradient(hb, nullptr, 3, 3, charge.data(), xyz.data(), qa64.data(), D.data(), nD, gc.data(), 9,
                            &o) == BITE_OK);
  const Vec gref2 = pnucp_gradient(b, q, D, qa, threads(1));
  CHECK(std::memcmp(gc.data(), gref2.data(), 9 * sizeof(double)) == 0);
  CHECK(bite_pnucp_gradient(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nD, gc.data(), 8, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_pnucp_gradient(hb, nullptr, 3, 3, charge.data(), xyz.data(), nullptr, D.data(), nD - 1, gc.data(), 9,
                            &o) == BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_pnucp_gradient(hb, nullptr, 3, 3, charge.data(), xyz.data(), badq.data(), D.data(), nD, gc.data(), 9,
                            &o) != BITE_OK);
  CHECK(bite_pnucp_gradient(hb, nullptr, 2, 3, charge.data(), xyz.data(), qa0b.data(), D.data(), nD, gc.data(), 9,
                            &o) != BITE_OK);  // a shell on atom 2 >= natom
  bite_basis_destroy(hb);
}
