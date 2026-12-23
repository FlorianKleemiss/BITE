// multipole_hessian / multipole_deriv_atoms (bite/hessians.hpp, BITE #43), no libcint:
//  * multipole_hessian against a 5-point central difference (h = 1e-3 bohr) of the gradient contracted from the
//    existing first-derivative driver multipole_deriv (ip1 form, auxiliary l+-1 shells over the cartesian multipole
//    kernels: an independent code path), criterion max|H - FD| <= 1e-9 max|H| over all components; orders 0..4,
//    origin off the atoms, non-symmetric D; water/cc-pVQZ (s-g) and the synthetic l <= 8 basis (hessian_test_basis),
//    spherical and cartesian;
//  * row sums = origin derivative: sum_B H^c[A x][B y] = e_y(c) g^(c - e_y)[A x], g the gradient of the order - 1
//    multipole (multipole_deriv), <= 1e-11 max|H| (order 0: translational invariance, 0);
//  * order 0 = overlap_hessian; exact symmetry; H(D) = H((D + D^T)/2); bit-identical for 1, 3, 8 threads;
//  * multipole_deriv_atoms against a 5-point central difference of multipole() (Gauss-Hermite kernel) per atom,
//    1e-9 max|out|; against the ip1 tensor multipole_deriv and its transpose; sum over atoms = e_x(c) M^(c - e_x)
//    (multipole() of order - 1); exact mu-nu symmetry; subsets / order / repeats; bit-identical for 1, 3, 8 threads;
//  * argument errors; C ABI bite_multipole_hessian / bite_multipole_deriv_atoms (bit-identical to the C++ calls).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using std::size_t;

const std::array<double, 3> kOrigin = {0.31, -0.74, 0.52};

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

Vec random_matrix(size_t n, unsigned seed) {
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

size_t ncomp(int order) { return static_cast<size_t>((order + 1) * (order + 2) / 2); }

// cartesian monomials of one order in the component order of multipole(): p[c] = {i, j, k}
std::vector<std::array<int, 3>> monomials(int order) {
  std::vector<std::array<int, 3>> p;
  for (int i = order; i >= 0; --i)
    for (int j = order - i; j >= 0; --j) p.push_back({i, j, order - i - j});
  return p;
}
int comp_index(int order, const std::array<int, 3>& m) {
  const auto p = monomials(order);
  for (size_t c = 0; c < p.size(); ++c)
    if (p[c] == m) return static_cast<int>(c);
  return -1;
}

int natom_of(const Basis& b) {
  int m = -1;
  for (size_t s = 0; s < b.nshell(); ++s) m = std::max(m, b.shell(s).atom);
  return m + 1;
}

std::vector<size_t> function_atoms(const Basis& b) {
  std::vector<size_t> at(b.nbf());
  for (size_t s = 0; s < b.nshell(); ++s) {
    const ShellView v = b.shell(s);
    for (int f = 0; f < v.nfunc; ++f) at[v.offset + static_cast<size_t>(f)] = static_cast<size_t>(v.atom);
  }
  return at;
}

// g[c][3 A + x] = sum_mn D_mn dM^c_mn / dR_{A,x} from the ip1 tensor T[x][c][m][n] of multipole_deriv
Vec gradient_ip1(const Basis& b, int order, const Vec& D, int natom) {
  const size_t n = b.nbf(), nc = ncomp(order), n3 = 3 * static_cast<size_t>(natom);
  const Vec T = multipole_deriv(b, kOrigin, order);
  const std::vector<size_t> at = function_atoms(b);
  Vec g(nc * n3, 0.0);
  for (size_t x = 0; x < 3; ++x)
    for (size_t c = 0; c < nc; ++c) {
      const double* t = T.data() + (x * nc + c) * n * n;
      for (size_t m = 0; m < n; ++m)
        for (size_t v = 0; v < n; ++v) {
          g[c * n3 + 3 * at[m] + x] += D[m * n + v] * t[m * n + v];
          g[c * n3 + 3 * at[v] + x] += D[m * n + v] * t[v * n + m];
        }
    }
  return g;
}

// 5-point central difference of f(basis) (any vector) with every shell of atom A moved along x:
// F[(3 A + x)][e] = d f[e] / dR_{A,x}
template <class F>
std::vector<Vec> fd_atoms(const Basis& b, int natom, double h, F&& f) {
  const double step[4] = {-2 * h, -h, h, 2 * h}, wt[4] = {1.0, -8.0, 8.0, -1.0};
  std::vector<Vec> r(3 * static_cast<size_t>(natom));
  for (int a = 0; a < natom; ++a)
    for (int x = 0; x < 3; ++x) {
      Vec& o = r[3 * static_cast<size_t>(a) + static_cast<size_t>(x)];
      for (int s = 0; s < 4; ++s) {
        const Vec v = f(displace_atom(b, a, x, step[s]));
        if (o.empty()) o.assign(v.size(), 0.0);
        for (size_t e = 0; e < v.size(); ++e) o[e] += wt[s] * v[e];
      }
      for (double& e : o) e /= 12.0 * h;
    }
  return r;
}

bool exactly_symmetric(const double* H, size_t n3) {
  for (size_t i = 0; i < n3; ++i)
    for (size_t j = 0; j < i; ++j)
      if (std::memcmp(&H[i * n3 + j], &H[j * n3 + i], sizeof(double)) != 0) return false;
  return true;
}

struct Case {
  std::string name;
  Basis b;
};

std::vector<Case> cases() {
  const BasisSet qz = load("cc-pvqz");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string t = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"water/cc-pVQZ" + t, make_basis(water(), qz, ang)});
    c.push_back({"synthetic l<=8" + t, hessian_test_basis(ang)});
  }
  return c;
}

}  // namespace

TEST_CASE("multipole_hessian vs 5-point FD of the multipole_deriv gradient (h = 1e-3), orders 0..4, row sums") {
  constexpr double h = 1e-3, tol = 1e-9, tol_rows = 1e-11;
  unsigned seed = 4300;
  double worst_fd = 0.0, worst_rows = 0.0;
  for (const Case& cs : cases()) {
    const Basis& b = cs.b;
    const int natom = natom_of(b);
    const size_t n3 = 3 * static_cast<size_t>(natom);
    const Vec D = random_matrix(b.nbf(), ++seed);  // not symmetric
    for (int order = 0; order <= 4; ++order) {
      const size_t nc = ncomp(order);
      const Vec H = multipole_hessian(b, kOrigin, order, D);
      REQUIRE(H.size() == nc * n3 * n3);
      const std::vector<Vec> F = fd_atoms(b, natom, h, [&](const Basis& m) { return gradient_ip1(m, order, D, natom); });
      double d = 0.0;
      for (size_t c = 0; c < nc; ++c)
        for (size_t r = 0; r < n3; ++r)
          for (size_t q = 0; q < n3; ++q) d = std::max(d, std::abs(H[(c * n3 + r) * n3 + q] - F[r][c * n3 + q]));
      const double S = maxabs(H);
      bool sym = true;
      for (size_t c = 0; c < nc; ++c) sym = sym && exactly_symmetric(H.data() + c * n3 * n3, n3);
      // row sums: e_y(c) g^(c - e_y)[A x]
      const Vec g1 = order > 0 ? gradient_ip1(b, order - 1, D, natom) : Vec();
      const auto mono = monomials(order);
      double rs = 0.0;
      for (size_t c = 0; c < nc; ++c)
        for (size_t r = 0; r < n3; ++r)
          for (size_t y = 0; y < 3; ++y) {
            double s = 0.0;
            for (int B = 0; B < natom; ++B) s += H[(c * n3 + r) * n3 + 3 * static_cast<size_t>(B) + y];
            double ref = 0.0;
            if (mono[c][y] > 0) {
              std::array<int, 3> lo = mono[c];
              --lo[y];
              ref = mono[c][y] * g1[static_cast<size_t>(comp_index(order - 1, lo)) * n3 + r];
            }
            rs = std::max(rs, std::abs(s - ref));
          }
      const std::string label = cs.name + " N=" + std::to_string(b.nbf()) + " order " + std::to_string(order);
      std::printf("[hessian_multipole] %-34s max|H-FD| = %.2e = %.2e max|H| (max|H| %.3e), row sums %.1e max|H|\n",
                  label.c_str(), d, d / S, S, rs / S);
      worst_fd = std::max(worst_fd, d / S);
      worst_rows = std::max(worst_rows, rs / S);
      INFO(label << ": max|H - FD| = " << d << ", max|H| = " << S << ", row sums " << rs);
      CHECK(S > 0.0);
      CHECK(sym);
      CHECK(d <= tol * S);
      CHECK(rs <= tol_rows * S);
    }
  }
  std::printf("[hessian_multipole] worst: FD %.2e, row sums %.2e of max|H|\n", worst_fd, worst_rows);
}

TEST_CASE("multipole_hessian: order 0 = overlap_hessian, weights (D + D^T)/2, bit-identical for 1, 3, 8 threads") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const size_t n = b.nbf();
  const Vec D = random_matrix(n, 43);
  Vec Ds(n * n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) Ds[i * n + j] = 0.5 * (D[i * n + j] + D[j * n + i]);
  {
    const Vec H0 = multipole_hessian(b, kOrigin, 0, D), HS = overlap_hessian(b, D);
    const double d = max_abs_diff(H0, HS);
    INFO("order 0 vs overlap_hessian: " << d << " of " << maxabs(HS));
    CHECK(d <= 1e-13 * maxabs(HS));
  }
  for (int order : {1, 2}) {
    const Vec H1 = multipole_hessian(b, kOrigin, order, D, threads(1));
    for (int nt : {3, 8}) {
      const Vec Hn = multipole_hessian(b, kOrigin, order, D, threads(nt));
      INFO("order " << order << ", " << nt << " threads vs 1");
      REQUIRE(Hn.size() == H1.size());
      CHECK(std::memcmp(Hn.data(), H1.data(), H1.size() * sizeof(double)) == 0);
    }
    const Vec Hs = multipole_hessian(b, kOrigin, order, Ds, threads(1));
    INFO("order " << order << ": H(D) vs H((D + D^T)/2): " << max_abs_diff(H1, Hs));
    CHECK(max_abs_diff(H1, Hs) <= 1e-13 * maxabs(H1));
  }
}

TEST_CASE("multipole_deriv_atoms vs 5-point FD of multipole() (h = 1e-3), ip1 tensor, origin term, symmetry") {
  constexpr double h = 1e-3, tol = 1e-9;
  double worst_fd = 0.0, worst_ip1 = 0.0, worst_sum = 0.0;
  for (const Case& cs : cases()) {
    const Basis& b = cs.b;
    const int natom = natom_of(b);
    const size_t n = b.nbf(), nn = n * n;
    std::vector<int> all(static_cast<size_t>(natom));
    for (int a = 0; a < natom; ++a) all[static_cast<size_t>(a)] = a;
    const std::vector<size_t> at = function_atoms(b);
    for (int order = 0; order <= 4; ++order) {
      const size_t nc = ncomp(order);
      const Vec X = multipole_deriv_atoms(b, kOrigin, order, all);
      REQUIRE(X.size() == static_cast<size_t>(natom) * 3 * nc * nn);
      const std::vector<Vec> F = fd_atoms(b, natom, h, [&](const Basis& m) { return multipole(m, kOrigin, order); });
      const Vec T = multipole_deriv(b, kOrigin, order);
      const Vec Mlo = order > 0 ? multipole(b, kOrigin, order - 1) : Vec();
      const auto mono = monomials(order);
      double d = 0.0, dip = 0.0, dsum = 0.0;
      bool sym = true;
      for (size_t A = 0; A < static_cast<size_t>(natom); ++A)
        for (size_t x = 0; x < 3; ++x)
          for (size_t c = 0; c < nc; ++c) {
            const double* o = X.data() + ((A * 3 + x) * nc + c) * nn;
            const double* t = T.data() + (x * nc + c) * nn;
            const Vec& f = F[3 * A + x];
            for (size_t m = 0; m < n; ++m)
              for (size_t v = 0; v < n; ++v) {
                d = std::max(d, std::abs(o[m * n + v] - f[c * nn + m * n + v]));
                const double ip = (at[m] == A ? t[m * n + v] : 0.0) + (at[v] == A ? t[v * n + m] : 0.0);
                dip = std::max(dip, std::abs(o[m * n + v] - ip));
                if (std::memcmp(&o[m * n + v], &o[v * n + m], sizeof(double)) != 0) sym = false;
              }
          }
      for (size_t x = 0; x < 3; ++x)
        for (size_t c = 0; c < nc; ++c) {
          int lo = -1;
          if (mono[c][x] > 0) {
            std::array<int, 3> l = mono[c];
            --l[x];
            lo = comp_index(order - 1, l);
          }
          for (size_t e = 0; e < nn; ++e) {
            double s = 0.0;
            for (size_t A = 0; A < static_cast<size_t>(natom); ++A) s += X[((A * 3 + x) * nc + c) * nn + e];
            const double ref = lo >= 0 ? mono[c][x] * Mlo[static_cast<size_t>(lo) * nn + e] : 0.0;
            dsum = std::max(dsum, std::abs(s - ref));
          }
        }
      const double S = maxabs(X);
      const std::string label = cs.name + " N=" + std::to_string(n) + " order " + std::to_string(order);
      std::printf("[deriv_atoms_multipole] %-34s max|X-FD| %.2e, ip1 %.1e, origin term %.1e of max|X| (%.3e)\n",
                  label.c_str(), d / S, dip / S, dsum / S, S);
      worst_fd = std::max(worst_fd, d / S);
      worst_ip1 = std::max(worst_ip1, dip / S);
      worst_sum = std::max(worst_sum, dsum / S);
      INFO(label << ": FD " << d << ", ip1 " << dip << ", sum over atoms " << dsum << ", max|X| " << S);
      CHECK(sym);
      CHECK(d <= tol * S);
      CHECK(dip <= 1e-13 * S);
      CHECK(dsum <= 1e-12 * S);
    }
  }
  std::printf("[deriv_atoms_multipole] worst: FD %.2e, ip1 %.2e, origin term %.2e of max|X|\n", worst_fd, worst_ip1,
              worst_sum);
}

TEST_CASE("multipole_deriv_atoms: gradient, bit-identical for 1, 3, 8 threads; subsets, order, repeats") {
  const Basis b = make_basis(benzene(), load("def2-tzvp"), Angular::Spherical);
  const size_t n = b.nbf(), nn = n * n, nc = 3;
  std::vector<int> all(12);
  for (int a = 0; a < 12; ++a) all[static_cast<size_t>(a)] = a;
  const Vec X1 = multipole_deriv_atoms(b, kOrigin, 1, all, threads(1));
  for (int nt : {3, 8}) {
    const Vec Xn = multipole_deriv_atoms(b, kOrigin, 1, all, threads(nt));
    INFO(nt << " threads vs 1");
    REQUIRE(Xn.size() == X1.size());
    CHECK(std::memcmp(Xn.data(), X1.data(), X1.size() * sizeof(double)) == 0);
  }
  // another order with repeats and an atom without shells: the same doubles per listed atom
  const std::vector<int> sub = {7, 2, 7, 12};
  const Vec Xs = multipole_deriv_atoms(b, kOrigin, 1, sub, threads(3));
  REQUIRE(Xs.size() == sub.size() * 3 * nc * nn);
  for (size_t k = 0; k < sub.size(); ++k) {
    const size_t blk = 3 * nc * nn;
    if (sub[k] == 12) {
      CHECK(maxabs(Vec(Xs.begin() + static_cast<std::ptrdiff_t>(k * blk), Xs.begin() + static_cast<std::ptrdiff_t>((k + 1) * blk))) == 0.0);
      continue;
    }
    CHECK(std::memcmp(Xs.data() + k * blk, X1.data() + static_cast<size_t>(sub[k]) * blk, blk * sizeof(double)) == 0);
  }
  // sum D out = the gradient of sum D M (from multipole_deriv); multipole_hessian row = its derivative (FD test)
  const Vec D = random_matrix(n, 99);
  const Vec g = gradient_ip1(b, 1, D, 12);
  double d = 0.0, gm = 0.0;
  for (size_t A = 0; A < 12; ++A)
    for (size_t x = 0; x < 3; ++x)
      for (size_t c = 0; c < nc; ++c) {
        const double* o = X1.data() + ((A * 3 + x) * nc + c) * nn;
        double s = 0.0;
        for (size_t e = 0; e < nn; ++e) s += D[e] * o[e];
        const double ref = g[c * 36 + 3 * A + x];
        d = std::max(d, std::abs(s - ref));
        gm = std::max(gm, std::abs(ref));
      }
  INFO("sum D out vs gradient: " << d << " of " << gm);
  CHECK(d <= 1e-12 * gm);
}

TEST_CASE("multipole_hessian / multipole_deriv_atoms: argument errors and conventions") {
  const Basis b = make_basis(water(), load("def2-svp"), Angular::Spherical);
  const size_t n = b.nbf();
  const Vec D = random_matrix(n, 5);
  Vec out(3 * 81, 1.0);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 1, D.data(), 2, out.data()), std::invalid_argument);  // natom
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 1, D.data(), -1, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 1, nullptr, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 1, D.data(), 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 5, D), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, -1, D), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, {0.0, nan, 0.0}, 1, D), std::invalid_argument);
  CHECK_THROWS_AS(multipole_hessian(b, kOrigin, 1, Vec(n * n - 1)), std::invalid_argument);
  std::vector<Shell> s(b.input_shells().begin(), b.input_shells().end());
  s[0].atom = -1;
  CHECK_THROWS_AS(multipole_hessian(Basis(s, Angular::Spherical), kOrigin, 1, D), std::invalid_argument);
  CHECK_THROWS_AS(multipole_deriv_atoms(Basis(s, Angular::Spherical), kOrigin, 1, std::vector<int>{0}),
                  std::invalid_argument);
  std::vector<Shell> hi(b.input_shells().begin(), b.input_shells().end());
  hi[0].l = 9;
  const Basis bhi(hi, Angular::Spherical);
  CHECK_THROWS_AS(multipole_hessian(bhi, kOrigin, 1, random_matrix(bhi.nbf(), 1)), std::invalid_argument);
  CHECK_NOTHROW((void)multipole_deriv_atoms(bhi, kOrigin, 1, std::vector<int>{0}));  // l = 9: first derivative ok
  hi[0].l = 10;
  CHECK_THROWS_AS(multipole_deriv_atoms(Basis(hi, Angular::Spherical), kOrigin, 1, std::vector<int>{0}),
                  std::invalid_argument);
  CHECK_THROWS_AS(multipole_deriv_atoms(b, kOrigin, 1, std::vector<int>{0, -1}), std::invalid_argument);
  CHECK_THROWS_AS(multipole_deriv_atoms(b, kOrigin, 5, std::vector<int>{0}), std::invalid_argument);
  CHECK_THROWS_AS(multipole_deriv_atoms(b, {nan, 0.0, 0.0}, 1, std::vector<int>{0}), std::invalid_argument);
  CHECK_THROWS_AS(multipole_deriv_atoms(b, kOrigin, 1, std::vector<int>{0}, nullptr), std::invalid_argument);
  CHECK(multipole_deriv_atoms(b, kOrigin, 1, std::vector<int>{}).empty());
  // natom larger than needed: extra atoms get zero rows / columns, the rest is unchanged
  multipole_hessian(b, kOrigin, 1, D.data(), 3, out.data());
  Vec big(3 * 144, 1.0);
  multipole_hessian(b, kOrigin, 1, D.data(), 4, big.data());
  for (size_t c = 0; c < 3; ++c)
    for (size_t i = 0; i < 12; ++i)
      for (size_t j = 0; j < 12; ++j) {
        const double ref = (i < 9 && j < 9) ? out[(c * 9 + i) * 9 + j] : 0.0;
        CHECK(big[(c * 12 + i) * 12 + j] == ref);
      }
  // one atom: dipole Hessian zero (d2/dO2 of r - O vanishes, pairs on one atom skipped); quadrupole: d2/dO2 of
  // (x-Ox)^2 is 2 S, so H^xx[x][x] = 2 sum D S, H^xy[x][y] = sum D S
  std::vector<Shell> one(b.input_shells().begin(), b.input_shells().end());
  for (Shell& x : one) x.atom = 0;
  const Basis b1(one, Angular::Spherical);
  CHECK(maxabs(multipole_hessian(b1, kOrigin, 1, D)) == 0.0);
  const Vec Q = multipole_hessian(b1, kOrigin, 2, D);
  const Vec S = overlap(b1);
  double tr = 0.0;
  for (size_t e = 0; e < n * n; ++e) tr += D[e] * S[e];
  CHECK(Q.size() == 6 * 9);
  CHECK(std::abs(Q[0 * 9 + 0] - 2 * tr) <= 1e-12 * std::abs(tr));  // xx component, (x, x)
  CHECK(std::abs(Q[1 * 9 + 1] - tr) <= 1e-12 * std::abs(tr));      // xy component, (x, y)
  CHECK(std::abs(Q[1 * 9 + 0]) <= 1e-12 * std::abs(tr));           // xy component, (x, x)
}

TEST_CASE("timing: multipole_hessian / multipole_deriv_atoms, decane def2-SVP" * doctest::skip()) {
  const auto mol = decane();
  const Basis b = make_basis(mol, load("def2-svp"), Angular::Spherical);
  const int na = static_cast<int>(mol.size());
  std::vector<int> all(static_cast<size_t>(na));
  for (int a = 0; a < na; ++a) all[static_cast<size_t>(a)] = a;
  const size_t n = b.nbf();
  const Vec D = random_matrix(n, 5);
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
    const double ts = best(5, [&] { (void)overlap_hessian(b, D, o); });
    const double th1 = best(5, [&] { (void)multipole_hessian(b, kOrigin, 1, D, o); });
    const double th2 = best(5, [&] { (void)multipole_hessian(b, kOrigin, 2, D, o); });
    const double td = best(5, [&] { (void)multipole_deriv(b, kOrigin, 1, o); });
    const double ta = best(5, [&] { (void)multipole_deriv_atoms(b, kOrigin, 1, all, o); });
    MESSAGE("decane (" << na << " atoms) def2-SVP (" << n << " bf), " << nt << " thread(s): overlap_hessian "
                       << ts * 1e3 << " ms, multipole_hessian order 1 " << th1 * 1e3 << " ms, order 2 " << th2 * 1e3
                       << " ms; multipole_deriv (ip1, order 1) " << td * 1e3 << " ms, multipole_deriv_atoms all atoms "
                       << ta * 1e3 << " ms");
  }
}

TEST_CASE("C ABI bite_multipole_hessian / bite_multipole_deriv_atoms mirror the C++ API") {
  const auto atoms = water();
  const std::filesystem::path path = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "def2-svp.gbs";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, path.string().c_str(), 3, Z.data(), xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis b = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const size_t n = b.nbf();
  const int64_t nn = static_cast<int64_t>(n * n);
  const Vec D = random_matrix(n, 61);  // not symmetric
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.nthreads = 3;
  for (int order : {1, 2}) {
    INFO("order " << order);
    const int64_t nc = static_cast<int64_t>(ncomp(order));
    const Vec ref = multipole_hessian(b, kOrigin, order, D, threads(1));
    Vec h(static_cast<size_t>(nc * 81));
    CHECK(bite_multipole_hessian(hb, nullptr, 3, kOrigin.data(), order, D.data(), nn, h.data(), nc * 81, &o) == BITE_OK);
    CHECK(std::memcmp(h.data(), ref.data(), h.size() * sizeof(double)) == 0);
    CHECK(bite_multipole_hessian(hb, nullptr, 3, kOrigin.data(), order, D.data(), nn, h.data(), nc * 81 - 1, &o) ==
          BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_multipole_hessian(hb, nullptr, 3, kOrigin.data(), order, D.data(), nn - 1, h.data(), nc * 81, &o) !=
          BITE_OK);
    CHECK(bite_multipole_hessian(hb, nullptr, 3, nullptr, order, D.data(), nn, h.data(), nc * 81, &o) != BITE_OK);
    CHECK(bite_multipole_hessian(hb, nullptr, 3, kOrigin.data(), 5, D.data(), nn, h.data(), 21 * 81, &o) != BITE_OK);
    std::vector<int64_t> sa(b.nshell(), 0);
    sa[0] = 2;  // outside [0, natom)
    CHECK(bite_multipole_hessian(hb, sa.data(), 2, kOrigin.data(), order, D.data(), nn, h.data(), nc * 81, &o) !=
          BITE_OK);

    const std::vector<int> at = {2, 0};
    const std::vector<int64_t> at64 = {2, 0};
    const Vec rx = multipole_deriv_atoms(b, kOrigin, order, at, threads(1));
    Vec x(rx.size());
    const int64_t nx = static_cast<int64_t>(x.size());
    CHECK(bite_multipole_deriv_atoms(hb, nullptr, 3, kOrigin.data(), order, at64.data(), 2, x.data(), nx, &o) ==
          BITE_OK);
    CHECK(std::memcmp(x.data(), rx.data(), x.size() * sizeof(double)) == 0);
    CHECK(bite_multipole_deriv_atoms(hb, nullptr, 3, kOrigin.data(), order, at64.data(), 2, x.data(), nx - 1, &o) ==
          BITE_ERR_BUFFER_TOO_SMALL);
    const std::vector<int64_t> bad = {3};
    CHECK(bite_multipole_deriv_atoms(hb, nullptr, 3, kOrigin.data(), order, bad.data(), 1, x.data(), nx, &o) !=
          BITE_OK);
    CHECK(bite_multipole_deriv_atoms(hb, nullptr, 3, nullptr, order, at64.data(), 2, x.data(), nx, &o) != BITE_OK);
  }
  bite_basis_destroy(hb);
}
