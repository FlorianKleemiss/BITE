// Integral-direct J / K (build_jk) against the contraction of the dense (mu nu|la si) tensor of
// coulomb_4c (Screening::off) on small systems (water def2-SVP / def2-TZVP, ammonia, water dimer 10 A
// apart; 1/r, erf, erfc), random and core-Hamiltonian densities; screening on/off errors (1e-14 default,
// 1e-12, 1e-9); several densities at once (from 14 planes the interleaved update: bit-identical per density to single calls
// where the screening weights agree, capped or not); J-only / K-only; non-symmetric D; thread-count independence
// (bit-identical); J against RI-J (benzene def2-SVP + jkfit) within the fitting error. The J-engine path (J-only calls:
// every quartet; J + K with screening: the quartets whose K test fails): equal to the full path to rounding, the
// screening contract, thread counts, many densities, non-symmetric D.
#include <doctest.h>

#include <cmath>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

ExecOptions opts(double tau, double omega = 0.0, int nt = 0) {
  ExecOptions o;
  o.omega = omega;
  o.nthreads = nt;
  if (tau > 0)
    o.screening.threshold = tau;
  else
    o.screening = Screening::off();
  return o;
}

void run(const std::string& label, const std::vector<Atom>& atoms, const char* bas, double omega, bool thresholds) {
  const Basis orb = load_basis(atoms, bas);
  const std::size_t n = orb.nbf(), n2 = n * n;
  Vec D = random_density(orb, 21);
  const Vec Dc = core_density(orb, atoms);
  D.insert(D.end(), Dc.begin(), Dc.end());
  Vec Jr, Kr;
  reference_jk(orb, 2, D.data(), Jr, Kr, omega);
  const std::string tag = label + " omega=" + std::to_string(omega);
  const JKResult x = build_jk(orb, D, true, true, opts(0.0, omega));
  for (int d = 0; d < 2; ++d) {
    const std::span<const double> j(x.J.data() + d * n2, n2), jr(Jr.data() + d * n2, n2);
    const std::span<const double> k(x.K.data() + d * n2, n2), kr(Kr.data() + d * n2, n2);
    INFO(tag << " d=" << d << " J err " << rel_err(j, jr) << " K err " << rel_err(k, kr));
    CHECK(rel_err(j, jr) <= 1e-11);
    CHECK(rel_err(k, kr) <= 1e-11);
  }
  const JKResult s = build_jk(orb, D, true, true, opts(1e-14, omega));
  MESSAGE(tag << ": default screening rel. error J " << rel_err(s.J, x.J) << ", K " << rel_err(s.K, x.K));
  CHECK(rel_err(s.J, x.J) <= 1e-12);
  CHECK(rel_err(s.K, x.K) <= 1e-12);
  if (thresholds)
    for (double tau : {1e-12, 1e-9}) {
      const JKResult t = build_jk(orb, D, true, true, opts(tau, omega));
      double ej = 0.0, ek = 0.0;
      for (std::size_t i = 0; i < t.J.size(); ++i) {
        ej = std::max(ej, std::fabs(t.J[i] - x.J[i]));
        ek = std::max(ek, std::fabs(t.K[i] - x.K[i]));
      }
      const JKResult tj = build_jk(orb, D, true, false, opts(tau, omega));  // J only: the J-engine for every quartet
      double ejo = 0.0;
      for (std::size_t i = 0; i < t.J.size(); ++i) ejo = std::max(ejo, std::fabs(tj.J[i] - x.J[i]));
      MESSAGE(tag << ": tau=" << tau << " max abs error J " << ej << " (max " << max_abs(x.J) << "), K " << ek
                  << " (max " << max_abs(x.K) << "), J only " << ejo);
      CHECK(ej <= 100 * tau);
      CHECK(ek <= 100 * tau);
      CHECK(ejo <= 100 * tau);
    }
  // J only / K only give the same matrices (with screening off: K bit-identical; J only forms J with the J-engine
  // (Hermite densities, no AO block) for every quartet, the J + K call through the full blocks: equal to rounding)
  const JKResult jo = build_jk(orb, D, true, false, opts(0.0, omega));
  const JKResult ko = build_jk(orb, D, false, true, opts(0.0, omega));
  CHECK(jo.K.empty());
  CHECK(ko.J.empty());
  MESSAGE(tag << ": J only (J-engine) vs J + K, screening off: rel. difference " << rel_err(jo.J, x.J));
  CHECK(rel_err(jo.J, x.J) <= 1e-13);
  CHECK(bit_equal(ko.K, x.K));
}

}  // namespace

TEST_CASE("build_jk vs dense (ab|cd): water, ammonia, water dimer") {
  run("water/def2-svp", water(), "def2-svp", 0.0, true);
  run("water/def2-svp", water(), "def2-svp", 0.3, false);
  run("water/def2-svp", water(), "def2-svp", -0.3, false);
  run("water/def2-tzvp", water(), "def2-tzvp", 0.0, false);
  run("ammonia/def2-svp", ammonia(), "def2-svp", 0.0, false);
  run("water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp", 0.0, true);
  run("water-dimer-10A/def2-svp", water_dimer_far(), "def2-svp", -0.3, true);
}

TEST_CASE("build_jk: several densities, non-symmetric D, exact symmetry, threads") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n;
  Vec D3;
  for (int s = 0; s < 2; ++s) {
    const Vec d = random_density(orb, 300 + static_cast<std::uint64_t>(s));
    D3.insert(D3.end(), d.begin(), d.end());
  }
  const Vec Dc = core_density(orb, at);
  D3.insert(D3.end(), Dc.begin(), Dc.end());
  const JKResult all = build_jk(orb, D3);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < a; ++b) {
      REQUIRE(all.J[a * n + b] == all.J[b * n + a]);
      REQUIRE(all.K[a * n + b] == all.K[b * n + a]);
    }
  for (int s = 0; s < 3; ++s) {
    const JKResult one = build_jk(orb, std::span<const double>(D3.data() + s * n2, n2));
    // screening weights are maxima over all densities: equal to 1e-13 (bit-identical with screening off)
    CHECK(rel_err(std::span<const double>(all.J.data() + s * n2, n2), one.J) <= 1e-13);
    CHECK(rel_err(std::span<const double>(all.K.data() + s * n2, n2), one.K) <= 1e-13);
  }
  {
    const JKResult a0 = build_jk(orb, std::span<const double>(D3.data(), 2 * n2), true, true, opts(0.0));
    const JKResult b0 = build_jk(orb, std::span<const double>(D3.data() + n2, n2), true, true, opts(0.0));
    CHECK(bit_equal(std::span<const double>(a0.J.data() + n2, n2), b0.J));
    CHECK(bit_equal(std::span<const double>(a0.K.data() + n2, n2), b0.K));
  }
  const Vec Dn = random_density(orb, 77, false);
  Vec Dsym(n2);
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b) Dsym[a * n + b] = 0.5 * (Dn[a * n + b] + Dn[b * n + a]);
  const JKResult xn = build_jk(orb, Dn), xs = build_jk(orb, Dsym);
  CHECK(rel_err(xn.J, xs.J) <= 1e-14);
  CHECK(rel_err(xn.K, xs.K) <= 1e-14);
  for (int nt : {1, 5, 16, 32}) {
    const JKResult t = build_jk(orb, D3, true, true, opts(1e-14, 0.0, nt));
    INFO("nthreads " << nt);
    CHECK(bit_equal(t.J, all.J));
    CHECK(bit_equal(t.K, all.K));
  }
}

TEST_CASE("build_jk: many densities in one call are bit-identical per density to single calls") {
  // From 14 density planes on build_jk uses the density-interleaved update; it must do exactly the planar update's
  // arithmetic per density. Copies of one density have the screening weights and chunk cuts of that density alone,
  // so every copy equals the single call bit for bit (screening on; J alone to rounding, see below); with screening
  // off any densities do.
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n;
  const int nc = 16;
  const Vec Dc = core_density(orb, at), Dn = random_density(orb, 91, false);
  for (const bool nonsym : {false, true}) {
    const Vec& D1 = nonsym ? Dn : Dc;
    Vec Dk;
    for (int s = 0; s < nc; ++s) Dk.insert(Dk.end(), D1.begin(), D1.end());
    for (const double tau : {1e-14, 1e-10}) {
      for (const int which : {0, 1, 2}) {  // J + K, J only, K only
        ExecOptions o = opts(tau, 0.0, 7);
        o.nonsymmetric_k = nonsym;
        const bool wj = which != 2, wk = which != 1;
        const JKResult one = build_jk(orb, D1, wj, wk, o), many = build_jk(orb, Dk, wj, wk, o);
        INFO("nonsymmetric " << nonsym << " tau " << tau << " which " << which);
        // J of the single call comes from the J-engine (ndens = 1, J only), that of the 16-density call from the AO
        // path (the J-engine is used only for one density): equal to rounding; the copies among themselves bit for bit
        for (int s = 0; s < nc; ++s) {
          if (wj) {
            const std::span<const double> js(many.J.data() + s * n2, n2);
            CHECK(rel_err(js, one.J) <= 1e-14);
            CHECK(bit_equal(js, std::span<const double>(many.J.data(), n2)));
          }
          if (wk) CHECK(bit_equal(std::span<const double>(many.K.data() + s * n2, n2), one.K));
        }
      }
    }
  }
  // different densities, screening off (water dimer def2-SVP): 15 densities, every third non-symmetric (20 planes)
  const auto wd = water_dimer_far();
  const Basis ow = load_basis(wd, "def2-svp");
  const std::size_t m2 = ow.nbf() * ow.nbf();
  Vec Dm;
  for (int s = 0; s < 15; ++s) {
    const Vec d = random_density(ow, 500 + static_cast<std::uint64_t>(s), s % 3 != 1);
    Dm.insert(Dm.end(), d.begin(), d.end());
  }
  for (const double omega : {0.0, -0.3}) {
    ExecOptions o = opts(0.0, omega, 3);
    o.nonsymmetric_k = true;
    const JKResult all = build_jk(ow, Dm, true, true, o);
    for (int s = 0; s < 15; ++s) {
      const JKResult one = build_jk(ow, std::span<const double>(Dm.data() + s * m2, m2), true, true, o);
      INFO("omega " << omega << " density " << s);
      CHECK(bit_equal(std::span<const double>(all.J.data() + s * m2, m2), one.J));
      CHECK(bit_equal(std::span<const double>(all.K.data() + s * m2, m2), one.K));
    }
  }
}

TEST_CASE("build_jk: J against RI-J (benzene def2-SVP + def2-universal-jkfit)") {
  const auto at = benzene();
  const Basis orb = load_basis(at, "def2-svp"), aux = load_basis(at, "def2-universal-jkfit");
  const std::size_t n = orb.nbf();
  const Vec D = core_density(orb, at);
  const JKResult x = build_jk(orb, D, true, false);
  const Vec Jri = coulomb_matrix_ri(orb, aux, D);
  const double e = rel_err(Jri, x.J);
  const double E = 0.5 * trace_product(D.data(), x.J.data(), n * n), Eri = 0.5 * trace_product(D.data(), Jri.data(), n * n);
  MESSAGE("RI-J vs direct J: max rel. error " << e << "; Coulomb energy " << E << " vs RI " << Eri << " (diff " << E - Eri
                                              << ")");
  CHECK(e <= 1e-3);
  CHECK(e >= 1e-9);  // a genuine fit, not an identity
  // Coulomb-metric RI underestimates the Coulomb energy (variational) by a small relative amount
  CHECK(Eri <= E);
  CHECK((E - Eri) / E <= 1e-4);
}

TEST_CASE("build_jk J-engine: J + K split, threads, many densities, non-symmetric D (water dimer 10 A, decane)") {
  for (const bool dimer : {true, false}) {
    const auto at = dimer ? water_dimer_far() : decane();
    const Basis orb = load_basis(at, "def2-svp");
    const std::size_t n = orb.nbf(), n2 = n * n;
    const Vec D = core_density(orb, at);
    const std::string tag = dimer ? "water dimer 10 A" : "decane";
    for (double omega : {0.0, 0.3, -0.3}) {
      const JKResult off = build_jk(orb, D, true, true, opts(0.0, omega));
      for (double tau : {1e-12, 1e-10}) {
        // J + K with screening: quartets whose K bound is below tau take the J-engine path
        const JKResult t = build_jk(orb, D, true, true, opts(tau, omega, 1));
        const JKResult tj = build_jk(orb, D, true, false, opts(tau, omega, 1));
        double ej = 0.0, ejo = 0.0;
        for (std::size_t i = 0; i < n2; ++i) {
          ej = std::max(ej, std::fabs(t.J[i] - off.J[i]));
          ejo = std::max(ejo, std::fabs(tj.J[i] - off.J[i]));
        }
        MESSAGE(tag << " omega " << omega << " tau " << tau << ": max|J - J_off| J+K " << ej << ", J only " << ejo
                    << " (max|J| " << max_abs(off.J) << ")");
        // the screening contract: each skipped block changes an element by at most (functions)^2 tau max(1, w)
        const double bnd = static_cast<double>(n2) * tau * std::max(1.0, max_abs(D));
        CHECK(ej <= bnd);
        CHECK(ejo <= bnd);
        for (int nt : {3, 8}) {  // fixed chunks, fixed order: bit-identical for every thread count
          INFO(tag << " omega " << omega << " tau " << tau << " nthreads " << nt);
          const JKResult a = build_jk(orb, D, true, true, opts(tau, omega, nt));
          const JKResult b = build_jk(orb, D, true, false, opts(tau, omega, nt));
          CHECK(bit_equal(a.J, t.J));
          CHECK(bit_equal(a.K, t.K));
          CHECK(bit_equal(b.J, tj.J));
        }
      }
    }
    // 16 copies of one density (interleaved layout for J + K): the J-engine is used only for a single density, so the
    // copies take the AO path: equal to the single call to rounding, bit-identical among themselves; non-symmetric D:
    // J of its symmetric part, which the call forms exactly
    Vec D16;
    for (int c = 0; c < 16; ++c) D16.insert(D16.end(), D.begin(), D.end());
    const JKResult one = build_jk(orb, D, true, false, opts(1e-12));
    const JKResult onejk = build_jk(orb, D, true, true, opts(1e-12));
    const JKResult many = build_jk(orb, D16, true, false, opts(1e-12));
    const JKResult manyjk = build_jk(orb, D16, true, true, opts(1e-12));
    for (int c = 0; c < 16; ++c) {
      INFO(tag << " copy " << c);
      const std::span<const double> jc(many.J.data() + c * n2, n2), jkc(manyjk.J.data() + c * n2, n2);
      CHECK(rel_err(jc, one.J) <= 1e-14);
      CHECK(rel_err(jkc, onejk.J) <= 1e-14);
      CHECK(bit_equal(jc, std::span<const double>(many.J.data(), n2)));
      CHECK(bit_equal(jkc, std::span<const double>(manyjk.J.data(), n2)));
    }
    const Vec Dn = random_density(orb, 78, false);
    Vec Dsym(n2);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) Dsym[a * n + b] = 0.5 * (Dn[a * n + b] + Dn[b * n + a]);
    CHECK(bit_equal(build_jk(orb, Dn, true, false, opts(1e-12)).J, build_jk(orb, Dsym, true, false, opts(1e-12)).J));
  }
}
