// coulomb_4c_deriv_jk (per-atom derivative J / K matrices), no libcint:
//  * vs a reference loop over every ordered shell quartet of DerivEngine::coulomb(a, b, c, d) blocks (all four
//    centres) contracted with the density, as DUSK's exact-integral Hessian did: random generally contracted bases with
//    several shells per atom (l <= 3), spherical and cartesian, omega 0, 0.3, -0.3, two densities (one non-symmetric),
//    screening default and off; an atom subset with repeats and an atom without shells;
//  * contraction with a second density D' against coulomb_4c_gradient (cj = 1 / ck = 1, Da = D', Db = D), D' = D too;
//  * 5-point central differences of build_jk's J and K at displaced geometries (densities fixed);
//  * sum over all atoms = 0; exact mu <-> nu symmetry; screening error against the threshold; 1 / 3 / 4 threads and a
//    one-buffer window bit-identical; argument checks.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Pos = std::array<double, 3>;
const std::vector<Pos> kAtoms = {{0.0, 0.0, 0.0}, {1.9, 0.4, -0.3}, {-0.6, 1.7, 0.9}};

struct Spec {
  int atom;
  ShellSpec s;
};
const std::vector<Spec> kSpecs = {{0, {0, 3, 2}}, {0, {1, 2, 1}}, {0, {2, 2, 1}}, {1, {0, 2, 1}},
                                  {1, {3, 1, 1}}, {1, {1, 3, 2}}, {2, {0, 1, 1}}, {2, {2, 2, 2}}};

Basis make_random(const std::vector<Pos>& at, Angular ang, unsigned seed = 11) {
  std::mt19937_64 rng(seed);
  std::vector<Shell> sh;
  for (const Spec& sp : kSpecs) {
    Shell s = random_shell(rng, sp.s.l, sp.s.nprim, sp.s.ncontr);
    s.center = at[static_cast<std::size_t>(sp.atom)];
    s.atom = sp.atom;
    sh.push_back(std::move(s));
  }
  return Basis(std::move(sh), ang);
}

Vec symmetrised(const Vec& D, std::size_t n) {
  Vec S(D.size());
  const std::size_t n2 = n * n;
  for (std::size_t d = 0; d < D.size() / n2; ++d)
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b)
        S[d * n2 + a * n + b] = 0.5 * (D[d * n2 + a * n + b] + D[d * n2 + b * n + a]);
  return S;
}

// Reference: every ordered shell quartet, the four centre blocks of DerivEngine::coulomb, each added to the atom of its
// centre: J[d][X][x][a][b] += g D_cd, K[d][X][x][a][c] += g D_bd. Result [nd][natom][3][n][n].
JKResult reference(const Basis& b, const Vec& D, int natom, double omega) {
  const std::size_t n = b.nbf(), n2 = n * n, nd = D.size() / n2, ns = b.nshell(), pl = 3 * n2;
  const Vec P = symmetrised(D, n);
  JKResult r;
  r.J.assign(nd * static_cast<std::size_t>(natom) * pl, 0.0);
  r.K.assign(r.J.size(), 0.0);
  DerivEngine eng(b.angular());
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j < ns; ++j)
      for (std::size_t k = 0; k < ns; ++k)
        for (std::size_t l = 0; l < ns; ++l) {
          const ShellView s[4] = {b.shell(i), b.shell(j), b.shell(k), b.shell(l)};
          const std::span<const double> g = eng.coulomb(s[0], s[1], s[2], s[3], omega);
          const std::size_t da = static_cast<std::size_t>(s[0].nfunc), db = static_cast<std::size_t>(s[1].nfunc),
                            dc = static_cast<std::size_t>(s[2].nfunc), dd = static_cast<std::size_t>(s[3].nfunc);
          const std::size_t nq = da * db * dc * dd;
          for (std::size_t cen = 0; cen < 4; ++cen)
            for (std::size_t x = 0; x < 3; ++x) {
              const double* gx = g.data() + (cen * 3 + x) * nq;
              for (std::size_t m = 0; m < nd; ++m) {
                const double* Pm = P.data() + m * n2;
                const std::size_t off = (m * static_cast<std::size_t>(natom) + static_cast<std::size_t>(s[cen].atom)) * pl + x * n2;
                double* Jx = r.J.data() + off;
                double* Kx = r.K.data() + off;
                for (std::size_t a = 0; a < da; ++a)
                  for (std::size_t bb = 0; bb < db; ++bb)
                    for (std::size_t c = 0; c < dc; ++c)
                      for (std::size_t e = 0; e < dd; ++e) {
                        const double v = gx[((a * db + bb) * dc + c) * dd + e];
                        const std::size_t mu = s[0].offset + a, nu = s[1].offset + bb, la = s[2].offset + c,
                                          si = s[3].offset + e;
                        Jx[mu * n + nu] += v * Pm[la * n + si];
                        Kx[mu * n + la] += v * Pm[nu * n + si];
                      }
              }
            }
        }
  return r;
}

double maxdiff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

bool exactly_symmetric(const Vec& M, std::size_t n) {
  const std::size_t n2 = n * n;
  for (std::size_t p = 0; p < M.size() / n2; ++p)
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < a; ++b)
        if (M[p * n2 + a * n + b] != M[p * n2 + b * n + a]) return false;
  return true;
}

// rows [d][k] of a [nd][nk][3 n^2] result for the atom indices `pick`
Vec pick_atoms(const Vec& M, std::size_t nd, std::size_t nk, std::size_t pl, const std::vector<int>& pick) {
  Vec r;
  for (std::size_t d = 0; d < nd; ++d)
    for (const int a : pick) {
      const double* src = M.data() + (d * nk + static_cast<std::size_t>(a)) * pl;
      r.insert(r.end(), src, src + pl);
    }
  return r;
}

Vec two_densities(const Basis& b) {
  Vec D = random_density(b, 1);
  const Vec D2 = random_density(b, 2, false);  // non-symmetric: enters as (D + D^T)/2
  D.insert(D.end(), D2.begin(), D2.end());
  return D;
}

const std::vector<int> kAll = {0, 1, 2};

}  // namespace

TEST_CASE("coulomb_4c_deriv_jk vs a DerivEngine::coulomb reference loop") {
  const int natom = static_cast<int>(kAtoms.size());
  double worst = 0.0;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const double omega : {0.0, 0.3, -0.3}) {
      const Basis b = make_random(kAtoms, ang);
      const std::size_t n = b.nbf(), pl = 3 * n * n;
      const Vec D = two_densities(b);
      const JKResult ref = reference(b, D, natom, omega);
      const double SJ = max_abs(ref.J), SK = max_abs(ref.K);
      for (const bool off : {false, true}) {
        ExecOptions o;
        o.omega = omega;
        if (off) o.screening = Screening::off();
        const JKResult r = coulomb_4c_deriv_jk(b, D, kAll, true, true, o);
        const double dJ = maxdiff(r.J, ref.J) / SJ, dK = maxdiff(r.K, ref.K) / SK;
        worst = std::max({worst, dJ, dK});
        INFO(std::string(ang == Angular::Spherical ? "sph" : "cart") << " omega " << omega << (off ? " off" : " default")
                                                           << ": rel J " << dJ << ", rel K " << dK);
        CHECK(dJ <= 1e-12);
        CHECK(dK <= 1e-12);
        CHECK(exactly_symmetric(r.J, n));
        CHECK(exactly_symmetric(r.K, n));
        // translational invariance: sum over all atoms
        double sJ = 0.0, sK = 0.0;
        for (std::size_t d = 0; d < 2; ++d)
          for (std::size_t e = 0; e < pl; ++e) {
            double tj = 0.0, tk = 0.0;
            for (int a = 0; a < natom; ++a) {
              tj += r.J[(d * 3 + static_cast<std::size_t>(a)) * pl + e];
              tk += r.K[(d * 3 + static_cast<std::size_t>(a)) * pl + e];
            }
            sJ = std::max(sJ, std::fabs(tj));
            sK = std::max(sK, std::fabs(tk));
          }
        CHECK(sJ <= 1e-12 * SJ);
        CHECK(sK <= 1e-12 * SK);
      }
      // subset in another order with repeats, and an atom without shells (zero matrices); J only / K only
      const std::vector<int> sub = {2, 0, 2, 7};
      ExecOptions o;
      o.omega = omega;
      const JKResult rs = coulomb_4c_deriv_jk(b, D, sub, true, true, o);
      const JKResult rj = coulomb_4c_deriv_jk(b, D, sub, true, false, o);
      const JKResult rk = coulomb_4c_deriv_jk(b, D, sub, false, true, o);
      CHECK(rj.K.empty());
      CHECK(rk.J.empty());
      CHECK(maxdiff(rj.J, rs.J) <= 1e-12 * SJ);  // the K request changes only screening decisions
      const Vec refJ = pick_atoms(ref.J, 2, 3, pl, {2, 0, 2}), refK = pick_atoms(ref.K, 2, 3, pl, {2, 0, 2});
      const Vec gotJ = pick_atoms(rs.J, 2, 4, pl, {0, 1, 2}), gotK = pick_atoms(rs.K, 2, 4, pl, {0, 1, 2});
      CHECK(maxdiff(gotJ, refJ) <= 1e-12 * SJ);
      CHECK(maxdiff(gotK, refK) <= 1e-12 * SK);
      CHECK(maxdiff(pick_atoms(rk.K, 2, 4, pl, {0, 1, 2}), refK) <= 1e-12 * SK);
      CHECK(max_abs(pick_atoms(rs.J, 2, 4, pl, {3})) == 0.0);
      CHECK(max_abs(pick_atoms(rs.K, 2, 4, pl, {3})) == 0.0);
      CHECK(bit_equal(pick_atoms(rs.J, 2, 4, pl, {0}), pick_atoms(rs.J, 2, 4, pl, {2})));  // repeats copied
      // one atom alone: single-centre kernel calls where they suffice
      for (const int a : kAll) {
        const JKResult r1 = coulomb_4c_deriv_jk(b, D, std::vector<int>{a}, true, true, o);
        CHECK(maxdiff(r1.J, pick_atoms(ref.J, 2, 3, pl, {a})) <= 1e-12 * SJ);
        CHECK(maxdiff(r1.K, pick_atoms(ref.K, 2, 3, pl, {a})) <= 1e-12 * SK);
      }
    }
  MESSAGE("coulomb_4c_deriv_jk vs DerivEngine reference loop: largest relative deviation " << worst);
}

TEST_CASE("coulomb_4c_deriv_jk contracted with a second density equals coulomb_4c_gradient") {
  const Basis b = make_random(kAtoms, Angular::Spherical);
  const std::size_t n = b.nbf(), n2 = n * n, pl = 3 * n2;
  const Vec P = random_density(b, 4), Dp = random_density(b, 5);
  double worst = 0.0;
  for (const double omega : {0.0, 0.3, -0.3}) {
    ExecOptions o;
    o.omega = omega;
    o.screening = Screening::off();
    const JKResult r = coulomb_4c_deriv_jk(b, P, kAll, true, true, o);
    for (const Vec* Dx : {&Dp, &P}) {
      const Vec one = {1.0};
      const Vec gJ = coulomb_4c_gradient(b, *Dx, P, one, Vec{}, o);
      const Vec gK = coulomb_4c_gradient(b, *Dx, P, Vec{}, one, o);
      Vec tJ(gJ.size()), tK(gK.size());
      for (std::size_t a = 0; a < kAll.size(); ++a)
        for (std::size_t x = 0; x < 3; ++x) {
          tJ[3 * a + x] = trace_product(Dx->data(), r.J.data() + a * pl + x * n2, n2);
          tK[3 * a + x] = trace_product(Dx->data(), r.K.data() + a * pl + x * n2, n2);
        }
      const double dJ = maxdiff(tJ, gJ) / max_abs(gJ), dK = maxdiff(tK, gK) / max_abs(gK);
      worst = std::max({worst, dJ, dK});
      INFO("omega " << omega << (Dx == &P ? " D' = D" : " D' != D") << ": rel J " << dJ << ", rel K " << dK);
      CHECK(dJ <= 1e-12);
      CHECK(dK <= 1e-12);
    }
  }
  MESSAGE("tr(D' J^Ax), tr(D' K^Ax) vs coulomb_4c_gradient: largest relative deviation " << worst);
}

TEST_CASE("coulomb_4c_deriv_jk vs finite differences of build_jk (densities fixed)") {
  const Basis b0 = make_random(kAtoms, Angular::Spherical);
  const std::size_t n = b0.nbf(), n2 = n * n, pl = 3 * n2;
  const Vec D = random_density(b0, 6);
  for (const double omega : {0.0, -0.3}) {
    ExecOptions o;
    o.omega = omega;
    o.screening = Screening::off();
    const JKResult r = coulomb_4c_deriv_jk(b0, D, kAll, true, true, o);
    const double h = 1e-3;
    double wJ = 0.0, wK = 0.0;
    for (std::size_t a = 0; a < kAtoms.size(); ++a)
      for (std::size_t x = 0; x < 3; ++x) {
        const double st[4] = {-2 * h, -h, h, 2 * h};
        JKResult f[4];
        for (int s = 0; s < 4; ++s) {
          auto at = kAtoms;
          at[a][x] += st[s];
          f[s] = build_jk(make_random(at, Angular::Spherical), D, true, true, o);
        }
        for (std::size_t e = 0; e < n2; ++e) {
          const double fJ = (f[0].J[e] - 8 * f[1].J[e] + 8 * f[2].J[e] - f[3].J[e]) / (12 * h);
          const double fK = (f[0].K[e] - 8 * f[1].K[e] + 8 * f[2].K[e] - f[3].K[e]) / (12 * h);
          wJ = std::max(wJ, std::fabs(fJ - r.J[a * pl + x * n2 + e]));
          wK = std::max(wK, std::fabs(fK - r.K[a * pl + x * n2 + e]));
        }
      }
    const double SJ = max_abs(r.J), SK = max_abs(r.K);
    MESSAGE("FD of build_jk, omega " << omega << ": max|d| J " << wJ << " (scale " << SJ << "), K " << wK << " (scale "
                                     << SK << ")");
    CHECK(wJ <= 1e-8 * SJ);
    CHECK(wK <= 1e-8 * SK);
  }
}

TEST_CASE("coulomb_4c_deriv_jk: screening against the threshold, thread counts, buffer window (water dimer def2-SVP)") {
  const auto atoms = water_dimer_far();
  const std::vector<int> all = {0, 1, 2, 3, 4, 5};
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    Vec D = core_density(b, atoms);
    const Vec D2 = random_density(b, 7);
    D.insert(D.end(), D2.begin(), D2.end());
    const double np = 0.5 * static_cast<double>(b.nshell()) * static_cast<double>(b.nshell() + 1);
    const double nquartet = 0.5 * np * (np + 1.0);
    ExecOptions off;
    off.screening = Screening::off();
    const JKResult r_off = coulomb_4c_deriv_jk(b, D, all, true, true, off);
    const double SJ = max_abs(r_off.J), SK = max_abs(r_off.K);
    for (const double tau : {1e-14, 1e-10, 1e-8, 1e-6}) {
      ExecOptions o;
      o.screening.threshold = tau;
      const JKResult r = coulomb_4c_deriv_jk(b, D, all, true, true, o);
      const double eJ = maxdiff(r.J, r_off.J), eK = maxdiff(r.K, r_off.K);
      MESSAGE(std::string(ang == Angular::Spherical ? "sph" : "cart") << " threshold " << tau << ": max|J - J_off| " << eJ
                                                            << " (max|J| " << SJ << "), max|K - K_off| " << eK
                                                            << " (max|K| " << SK << ")");
      CHECK(eJ <= std::max(tau * nquartet, 1e-13 * SJ));  // rigorous: < tau per skipped quartet, plus rounding
      CHECK(eK <= std::max(tau * nquartet, 1e-13 * SK));
      if (tau >= 1e-8) CHECK(!bit_equal(r.J, r_off.J));  // quartets are skipped
    }
    for (const double omega : {0.0, -0.3}) {
      ExecOptions o1, o3, o4, ow;
      o1.nthreads = 1;
      o3.nthreads = 3;
      o4.nthreads = 4;
      ow.nthreads = 4;
      ow.buffer_bytes = 1;  // one buffer at a time
      o1.omega = o3.omega = o4.omega = ow.omega = omega;
      const JKResult r1 = coulomb_4c_deriv_jk(b, D, all, true, true, o1);
      const JKResult r3 = coulomb_4c_deriv_jk(b, D, all, true, true, o3);
      const JKResult r4 = coulomb_4c_deriv_jk(b, D, all, true, true, o4);
      const JKResult rw = coulomb_4c_deriv_jk(b, D, all, true, true, ow);
      CHECK(bit_equal(r1.J, r3.J));
      CHECK(bit_equal(r1.K, r3.K));
      CHECK(bit_equal(r1.J, r4.J));
      CHECK(bit_equal(r1.K, r4.K));
      CHECK(bit_equal(r1.J, rw.J));
      CHECK(bit_equal(r1.K, rw.K));
    }
  }
}

// Review R12 reproducer: three s shells on atoms 0, 1, 2, D nonzero only in the (1, 2) block. The only quartet that
// reaches K[0][0] is the orbit of (s1 s0|s2 s0) (bra and ket share shell 0), whose members (s1 s0|s2 s0) and
// (s2 s0|s1 s0) both add D_12 to it: up to 2 x 2M |D_12|. With the weight counted once, a threshold just above 2M |D_12|
// skipped the quartet and changed K[0][0] by up to 1.97 tau; the bound now doubles the K weight for such quartets.
TEST_CASE("coulomb_4c_deriv_jk: one skipped quartet changes no element by more than the threshold (shared shell)") {
  double worst = 0.0;
  for (const double e0 : {0.3, 1.0, 3.0})
    for (const double e1 : {0.3, 1.0, 3.0})
      for (const double y : {0.0, 0.4, 1.0})
        for (const double x2 : {0.5, 1.0, 2.0}) {
          std::vector<Shell> sh(3);
          const double ex[3] = {e0, e1, e1};
          const Pos pos[3] = {{0.0, 0.0, 0.0}, {x2, 0.0, 0.0}, {x2, y, 0.2}};
          for (int k = 0; k < 3; ++k) {
            sh[static_cast<std::size_t>(k)].l = 0;
            sh[static_cast<std::size_t>(k)].center = pos[k];
            sh[static_cast<std::size_t>(k)].exponents = {ex[k]};
            sh[static_cast<std::size_t>(k)].coefficients = {1.0};
            sh[static_cast<std::size_t>(k)].atom = k;
          }
          const Basis b(std::move(sh), Angular::Spherical);
          Vec D(9, 0.0);
          D[1 * 3 + 2] = D[2 * 3 + 1] = 1.0;
          const std::vector<ShellPair> pairs = {{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}};
          const Coulomb3cDerivBounds bd = coulomb_3c_deriv_bounds(b, pairs, b);
          const double M = std::max(bd.pair_qd[1] * bd.pair_q[3], bd.pair_q[1] * bd.pair_qd[3]);
          ExecOptions off;
          off.screening = Screening::off();
          const JKResult r0 = coulomb_4c_deriv_jk(b, D, kAll, true, true, off);
          for (const double f : {1.0001, 1.9999, 2.0001, 4.0001}) {  // tau in units of 2M |D_12|
            ExecOptions o;
            o.screening.threshold = f * 2.0 * M;
            const JKResult r = coulomb_4c_deriv_jk(b, D, kAll, true, true, o);
            const double tau = o.screening.threshold;
            const double eK = maxdiff(r.K, r0.K) / tau, eJ = maxdiff(r.J, r0.J) / tau;
            worst = std::max({worst, eK, eJ});
            INFO("e0 " << e0 << " e1 " << e1 << " y " << y << " x2 " << x2 << " tau/2M " << f << ": K " << eK << " tau, J "
                       << eJ << " tau");
            CHECK(eK < 1.0);
            CHECK(eJ < 1.0);
          }
        }
  MESSAGE("shared-shell reproducer: largest |change| / tau " << worst);
}

TEST_CASE("coulomb_4c_deriv_jk: argument checks and empty cases") {
  const auto atoms = water();
  const Basis b = load_basis(atoms, "sto-3g");
  const std::size_t n = b.nbf();
  const Vec D(n * n, 0.1);
  std::vector<Shell> sh(b.input_shells().begin(), b.input_shells().end());
  sh[0].atom = -1;
  const Basis noatom(sh, Angular::Spherical);
  const std::vector<int> a0 = {0};
  CHECK_THROWS_AS(coulomb_4c_deriv_jk(noatom, D, a0), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_deriv_jk(b, D, std::vector<int>{0, -1}), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_deriv_jk(b, Vec(3), a0), std::invalid_argument);
  Vec J(3 * n * n), K(3 * n * n);
  CHECK_THROWS_AS(coulomb_4c_deriv_jk(b, 1, nullptr, a0, J.data(), K.data()), std::invalid_argument);
  ExecOptions bad;
  bad.omega = std::nan("");
  CHECK_THROWS_AS(coulomb_4c_deriv_jk(b, D, a0, true, true, bad), std::invalid_argument);
  // no atoms, no densities, nothing requested: nothing written / empty results
  const JKResult e = coulomb_4c_deriv_jk(b, D, std::vector<int>{});
  CHECK(e.J.empty());
  CHECK(e.K.empty());
  CHECK(coulomb_4c_deriv_jk(b, Vec{}, a0).J.empty());
  coulomb_4c_deriv_jk(b, 1, D.data(), a0, nullptr, nullptr);
  // an atom without shells: zeros (overwritten)
  std::fill(J.begin(), J.end(), 1.0);
  coulomb_4c_deriv_jk(b, 1, D.data(), std::vector<int>{9}, J.data(), nullptr);
  CHECK(max_abs(J) == 0.0);
}
