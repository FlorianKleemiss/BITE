// Non-finite density / factor entries must reach the output as in an unscreened call (Q14 / review R13): the screening
// maxima are formed with std::max, which ignores a NaN, so a NaN used to be screened away together with its terms.
// For every driver with a density-dependent screening: a screened call with a NaN (or infinity) in the density
// (or coefficients / factors) is bit-identical to Screening::off, and that result does contain a NaN / infinity
// (so the test is not vacuous). Finite inputs are covered by the existing screening tests.
// XREV_W8: the low-rank 3c Hessian on its general route (rank >= 10, F3), ri_jk_gradient with a non-finite density (NaN
// result instead of a backend-dependent exception, F4) and the NaN threshold of the C++ 3c Hessians (F5).
#include <doctest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/hessians.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

bool has_nonfinite(const Vec& v) {
  for (double x : v)
    if (!std::isfinite(x)) return true;
  return false;
}

ExecOptions screened(double tau) {
  ExecOptions o;
  o.nthreads = 3;
  o.screening.threshold = tau;
  return o;
}
ExecOptions unscreened() {
  ExecOptions o;
  o.nthreads = 3;
  o.screening = Screening::off();
  return o;
}

constexpr double kBad[2] = {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};

struct Fixture {
  Basis orb, aux;
  std::size_t n, m;
  std::vector<int> atoms{0, 3};
  Fixture()
      : orb(load_basis(water_dimer_far(), "sto-3g")),
        aux(load_basis(water_dimer_far(), "def2-universal-jkfit")),
        n(orb.nbf()),
        m(aux.nbf()) {}
};

}  // namespace

TEST_CASE("non-finite densities are not screened away (Q14): 4c drivers, 3c contractions, stored JK") {
  const Fixture fx;
  const std::size_t n = fx.n, m = fx.m;
  for (double bad : kBad) {
    // one far-off-diagonal element between the two molecules: its quartets are screened at 1e-8
    Vec D = random_density(fx.orb, 11);
    D[1 * n + (n - 2)] = bad;
    D[(n - 2) * n + 1] = bad;
    Vec D2(2 * n * n);
    {
      const Vec Dg = random_density(fx.orb, 12);
      std::copy(D.begin(), D.end(), D2.begin());
      std::copy(Dg.begin(), Dg.end(), D2.begin() + n * n);
    }
    for (double tau : {1e-8, 1e-12}) {
      INFO("bad = " << bad << " tau = " << tau);
      const ExecOptions s = screened(tau), u = unscreened();
      {
        const JKResult a = build_jk(fx.orb, D2, true, true, s), b = build_jk(fx.orb, D2, true, true, u);
        CHECK(bit_equal(a.J, b.J));
        CHECK(bit_equal(a.K, b.K));
        CHECK(has_nonfinite(b.J));
        CHECK(has_nonfinite(b.K));
      }
      {
        // stored integrals built unscreened (the stored list itself is Schwarz-screened at create(), independent of D)
        const auto st = StoredJK::create(fx.orb, u, std::size_t(1) << 30);
        REQUIRE(st.has_value());
        Vec Js(2 * n * n), Ks(2 * n * n), Jr(2 * n * n), Kr(2 * n * n);
        st->contract(2, D2.data(), Js.data(), Ks.data(), s);
        st->contract(2, D2.data(), Jr.data(), Kr.data(), u);
        CHECK(bit_equal(Js, Jr));
        CHECK(bit_equal(Ks, Kr));
        CHECK(has_nonfinite(Jr));
        CHECK(has_nonfinite(Kr));
      }
      {
        const Vec Db = random_density(fx.orb, 13), cj{1.0}, ck{0.5};
        const Vec a = coulomb_4c_gradient(fx.orb, D, Db, cj, ck, s), b = coulomb_4c_gradient(fx.orb, D, Db, cj, ck, u);
        CHECK(bit_equal(a, b));
        CHECK(has_nonfinite(b));
        const Vec a2 = coulomb_4c_gradient(fx.orb, Db, D, cj, ck, s), b2 = coulomb_4c_gradient(fx.orb, Db, D, cj, ck, u);
        CHECK(bit_equal(a2, b2));
        CHECK(has_nonfinite(b2));
      }
      {
        const Vec Db = random_density(fx.orb, 13), cj{1.0}, ck{0.5};
        const Vec a = coulomb_4c_hessian(fx.orb, D, Db, cj, ck, s), b = coulomb_4c_hessian(fx.orb, D, Db, cj, ck, u);
        CHECK(bit_equal(a, b));
        CHECK(has_nonfinite(b));
      }
      {
        const JKResult a = coulomb_4c_deriv_jk(fx.orb, D, fx.atoms, true, true, s);
        const JKResult b = coulomb_4c_deriv_jk(fx.orb, D, fx.atoms, true, true, u);
        CHECK(bit_equal(a.J, b.J));
        CHECK(bit_equal(a.K, b.K));
        CHECK(has_nonfinite(b.J));
      }
      for (FitMetric metric : {FitMetric::Coulomb, FitMetric::Overlap}) {
        const Vec a = contract_3c_density(fx.orb, fx.aux, metric, D, s), b = contract_3c_density(fx.orb, fx.aux, metric, D, u);
        CHECK(bit_equal(a, b));
        CHECK(has_nonfinite(b));
        Vec c(2 * m);
        for (std::size_t i = 0; i < c.size(); ++i) c[i] = 0.1 * std::sin(1.0 + double(i));
        c[m + 3] = bad;
        const Vec a2 = contract_3c_coefficients(fx.orb, fx.aux, metric, c, s);
        const Vec b2 = contract_3c_coefficients(fx.orb, fx.aux, metric, c, u);
        CHECK(bit_equal(a2, b2));
        CHECK(has_nonfinite(b2));
      }
      {
        const Vec a = coulomb_3c_deriv_atoms_density(fx.orb, fx.aux, D, fx.atoms, s);
        const Vec b = coulomb_3c_deriv_atoms_density(fx.orb, fx.aux, D, fx.atoms, u);
        CHECK(bit_equal(a, b));
        CHECK(has_nonfinite(b));
        Vec c(2 * m);
        for (std::size_t i = 0; i < c.size(); ++i) c[i] = 0.1 * std::sin(1.0 + double(i));
        c[m - 4] = bad;
        const Vec a2 = coulomb_3c_deriv_atoms_coefficients(fx.orb, fx.aux, c, fx.atoms, s);
        const Vec b2 = coulomb_3c_deriv_atoms_coefficients(fx.orb, fx.aux, c, fx.atoms, u);
        CHECK(bit_equal(a2, b2));
        CHECK(has_nonfinite(b2));
      }
    }
  }
}

TEST_CASE("non-finite F / factors are not screened away (Q14): contract_point_potential, single, multi, gradient") {
  const auto mol = water_dimer_far();
  const Basis b = load_basis(mol, "def2-svp");
  const std::size_t n = b.nbf(), np = 300;
  // points around both molecules, 150 each; far points screen most pairs at 1e-8
  Vec p(3 * np);
  for (std::size_t g = 0; g < np; ++g) {
    const bool second = g >= np / 2;
    for (std::size_t d = 0; d < 3; ++d) p[3 * g + d] = (second ? 18.9 : 0.0) * (d == 0) + 1.5 * std::sin(0.37 * double(g * 3 + d + 1));
  }
  for (double bad : kBad) {
    Vec F(np * n), F2(2 * np * n);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = 1e-3 * std::cos(0.11 * double(i));
    for (std::size_t g = 0; g < np / 2; ++g)
      for (std::size_t f = n / 2; f < n; ++f) F[g * n + f] = 0.0;  // localised on the first molecule
    F[10 * n + 5] = bad;  // point 10 (first molecule), function 5
    std::copy(F.begin(), F.end(), F2.begin());
    for (std::size_t i = 0; i < F.size(); ++i) F2[np * n + i] = 2e-3 * std::sin(0.07 * double(i));
    for (double tau : {1e-8, 1e-12}) {
      INFO("bad = " << bad << " tau = " << tau);
      const ExecOptions s = screened(tau), u = unscreened();
      const Vec a = contract_point_potential(b, p, F, s), r = contract_point_potential(b, p, F, u);
      CHECK(bit_equal(a, r));
      CHECK(has_nonfinite(r));
      // the same through the multi-density call (density 1 holds the NaN) and with the NaN in the second density
      Vec a2(2 * np * n), r2(2 * np * n);
      contract_point_potential(b, np, p.data(), 2, F2.data(), a2.data(), s);
      contract_point_potential(b, np, p.data(), 2, F2.data(), r2.data(), u);
      CHECK(bit_equal(a2, r2));
      CHECK(has_nonfinite(r2));
      // gradient overload: NaN in the right factor
      Vec L(np * n), R(np * n);
      for (std::size_t i = 0; i < L.size(); ++i) L[i] = 1e-3 * std::cos(0.13 * double(i)), R[i] = 1e-3 * std::sin(0.05 * double(i));
      R[20 * n + 7] = bad;
      const std::size_t natom = mol.size();
      Vec bga(3 * natom), pga(3 * np), bgr(3 * natom), pgr(3 * np);
      contract_point_potential_gradient(b, p, L, R, bga, pga, s);
      contract_point_potential_gradient(b, p, L, R, bgr, pgr, u);
      CHECK(bit_equal(bga, bgr));
      CHECK(bit_equal(pga, pgr));
      CHECK((has_nonfinite(bgr) || has_nonfinite(pgr)));
    }
  }
}

TEST_CASE("finite inputs keep their screening (Q14): the guard does not switch screening off") {
  const Fixture fx;
  const Vec D = random_density(fx.orb, 11);
  const JKResult a = build_jk(fx.orb, D, true, true, screened(1e-6)), b = build_jk(fx.orb, D, true, true, unscreened());
  // screened and unscreened differ (the dimer is 10 A apart: screening at 1e-6 drops quartets) but only by < tau
  CHECK_FALSE(bit_equal(a.K, b.K));
  CHECK(max_abs(a.K) > 0.0);
}

TEST_CASE("non-finite MO coefficients are not screened away (Q14): coulomb_3c_deriv_atoms_mo / _half") {
  const Fixture fx;
  const std::size_t n = fx.n, nmo = 4;
  for (double bad : kBad) {
    Vec c1(n * nmo), c2(n * nmo);
    for (std::size_t i = 0; i < c1.size(); ++i) c1[i] = 0.3 * std::cos(0.9 * double(i)), c2[i] = 0.2 * std::sin(0.4 * double(i));
    c2[(n - 3) * nmo + 1] = bad;  // a function of the second molecule
    for (double tau : {1e-8, 1e-12}) {
      INFO("bad = " << bad << " tau = " << tau);
      const ExecOptions s = screened(tau), u = unscreened();
      const Vec a = coulomb_3c_deriv_atoms_mo(fx.orb, fx.aux, {nmo, c1}, {nmo, c2}, fx.atoms, s);
      const Vec r = coulomb_3c_deriv_atoms_mo(fx.orb, fx.aux, {nmo, c1}, {nmo, c2}, fx.atoms, u);
      CHECK(bit_equal(a, r));
      CHECK(has_nonfinite(r));
      const Vec ah = coulomb_3c_deriv_atoms_half(fx.orb, fx.aux, {nmo, c2}, fx.atoms, s);
      const Vec rh = coulomb_3c_deriv_atoms_half(fx.orb, fx.aux, {nmo, c2}, fx.atoms, u);
      CHECK(bit_equal(ah, rh));
      CHECK(has_nonfinite(rh));
    }
  }
}

TEST_CASE("non-finite D / c are not lost by the remaining drivers (Q16): nuclear / multipole / 3c gradient and hessian") {
  const Fixture fx;
  const std::size_t n = fx.n, m = fx.m;
  const std::vector<PointCharge> ch{{1.0, {0.5, 0.2, 3.0}}, {-0.7, {9.0, 0.0, 1.0}}};
  const std::vector<int> ca{-1, -1};
  Vec c(m);
  for (std::size_t i = 0; i < m; ++i) c[i] = 0.1 * std::sin(1.0 + double(i));
  for (double bad : kBad) {
    // (0, 0) is a 1 x 1 shell block (O 1s): a NaN filling a whole block used to be dropped by the "block max == 0" test
    for (std::size_t pos : {std::size_t(0), n - 1, std::size_t(2) * n + 9}) {
      Vec D = random_density(fx.orb, 11);
      D[pos < n ? pos * n + pos : pos] = bad;
      for (double tau : {1e-8, 1e-12}) {
        INFO("bad = " << bad << " pos = " << pos << " tau = " << tau);
        const ExecOptions s = screened(tau), u = unscreened();
        auto same = [&](const Vec& a, const Vec& r) {
          CHECK(bit_equal(a, r));
          CHECK(has_nonfinite(r));
        };
        same(nuclear_gradient(fx.orb, ch, D, ca, s), nuclear_gradient(fx.orb, ch, D, ca, u));
        same(nuclear_hessian(fx.orb, ch, D, ca, s), nuclear_hessian(fx.orb, ch, D, ca, u));
        same(multipole_hessian(fx.orb, {0.1, 0.2, 0.3}, 2, D, s), multipole_hessian(fx.orb, {0.1, 0.2, 0.3}, 2, D, u));
        same(coulomb_3c_gradient(fx.orb, fx.aux, D, c, s), coulomb_3c_gradient(fx.orb, fx.aux, D, c, u));
        same(coulomb_3c_hessian(fx.orb, fx.aux, D, c, s), coulomb_3c_hessian(fx.orb, fx.aux, D, c, u));
      }
    }
    const Vec D = random_density(fx.orb, 11);
    for (std::size_t ci : {std::size_t(0), m / 2, m - 1}) {
      Vec cb = c;
      cb[ci] = bad;
      for (double tau : {1e-8, 1e-12}) {
        INFO("bad c = " << bad << " at " << ci << " tau = " << tau);
        const ExecOptions s = screened(tau), u = unscreened();
        const Vec a = coulomb_3c_hessian(fx.orb, fx.aux, D, cb, s), r = coulomb_3c_hessian(fx.orb, fx.aux, D, cb, u);
        CHECK(bit_equal(a, r));
        CHECK(has_nonfinite(r));
        const Vec ag = coulomb_3c_gradient(fx.orb, fx.aux, D, cb, s), rg = coulomb_3c_gradient(fx.orb, fx.aux, D, cb, u);
        CHECK(bit_equal(ag, rg));
        CHECK(has_nonfinite(rg));
      }
    }
  }
}

TEST_CASE("non-finite factors are not lost by coulomb_3c_hessian_lowrank (XREV_W8 F3): fused and general routes") {
  const Fixture fx;
  const std::size_t n = fx.n, m = fx.m;
  for (double bad : kBad)
    for (std::size_t rank : {std::size_t(3), std::size_t(12)})  // 12: the general route with the factor-maxima bound
      for (double a0 : {0.0, 0.05}) {
        // a column that is zero except the bad entry: its shell maxima used to be 0, the bound 0, every pair skipped
        Vec a(n * rank, a0), b(n * rank, 0.05), c(m * rank, 0.01);
        a[(n / 2) * rank + 1] = bad;
        for (double tau : {1e-8, 1e-12}) {
          INFO("bad = " << bad << " rank = " << rank << " a0 = " << a0 << " tau = " << tau);
          const Vec h = coulomb_3c_hessian_lowrank(fx.orb, fx.aux, a, b, c, rank, screened(tau));
          const Vec r = coulomb_3c_hessian_lowrank(fx.orb, fx.aux, a, b, c, rank, unscreened());
          CHECK(bit_equal(h, r));
          CHECK(has_nonfinite(r));
        }
      }
}

TEST_CASE("ri_jk_gradient with a non-finite density: NaN result, no error, in every build (XREV_W8 F4)") {
  const Fixture fx;
  const DensityFitter fit(fx.aux);
  const std::size_t n = fx.n;
  const std::vector<double> cj{0.5}, ck{-0.25}, cj0{}, ck_only{-0.25};
  for (double bad : kBad)
    for (std::size_t pos : {std::size_t(0), n * n - 1, std::size_t(3) * n + 5}) {
      Vec D = random_density(fx.orb, 11);
      D[pos] = bad;
      INFO("bad = " << bad << " pos = " << pos);
      for (const ExecOptions& o : {screened(1e-10), unscreened()}) {
        Vec g;
        CHECK_NOTHROW(g = ri_jk_gradient(fx.orb, fit, D, cj, ck, o));
        CHECK(g.size() == 3 * 6);
        CHECK(has_nonfinite(g));
        CHECK_NOTHROW(g = ri_jk_gradient(fx.orb, fit, D, cj0, ck_only, o));
        CHECK(has_nonfinite(g));
      }
    }
}

TEST_CASE("NaN screening threshold: the C++ 3c Hessians reject it as every screening driver (XREV_W8 F5, Q19)") {
  const Fixture fx;
  const std::size_t n = fx.n, m = fx.m, rank = 2;
  const Vec D = random_density(fx.orb, 11);
  Vec c(m, 0.1), G(n * n * m, 0.01), a(n * rank, 0.1), b(n * rank, 0.2), cr(m * rank, 0.01);
  ExecOptions o = screened(std::numeric_limits<double>::quiet_NaN());
  CHECK_THROWS_AS(coulomb_3c_hessian(fx.orb, fx.aux, D, c, o), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(fx.orb, fx.aux, G, o), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(fx.orb, fx.aux, a, b, cr, rank, o), std::invalid_argument);
  // screening disabled: the threshold is not read (as in the other drivers)
  o.screening.enabled = false;
  CHECK_NOTHROW((void)coulomb_3c_hessian(fx.orb, fx.aux, D, c, o));
  CHECK_NOTHROW((void)coulomb_3c_hessian_lowrank(fx.orb, fx.aux, a, b, cr, rank, o));
}
