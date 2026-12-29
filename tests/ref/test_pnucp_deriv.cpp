// pnucp_deriv_atoms against libcint (independent reference), per atom K and direction x:
//   ref_K = - ( [mu on K] ip[x][mu][nu] + [nu on K] ip[x][nu][mu] )                       function centres
//           - sum_{c on K} q_c ( iprv_c[x][mu][nu] + iprv_c[x][nu][mu] )                  operator centres
// with ip = int1e_ippnucp (<nabla p mu| V_nuc . p |nu>, V of every charge) and iprv_c = int1e_ipprinvp with the rinv
// origin at charge c (<nabla p mu| 1/|r - C_c| . p |nu>): the electron gradient on the bra is minus the centre
// derivative (bite d/dA = - libcint ip), and the charge term follows from translational invariance of the single
// charge's integral, dW^c/dC = -(dW^c/dA + dW^c/dB). libcint reads integer charges (int1e_ippnucp), so the charges
// are positive integers here (libcint takes |Z|). Criterion: max |ours - ref| <= 1e-10 max |ref| for la + lb <= 7
// (libcint needs la + 1 + lb <= 8 for its own 1e-10, see test_pnucp.cpp), 5e-9 above. Also pnucp_gradient against the contracted reference.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/basis_io.hpp"
#include "bite/relativistic.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "libcint_adapter.hpp"
#include "libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

// libcint 3-component block [x][a][b] of fn for shells i, j (libcint: [comp][b][a] column-major)
void ref_block3(CINTIntegralFunction* fn, const ref::CintEnv& e, std::vector<int>& atm, std::vector<double>& env,
                const Basis& b, std::size_t i, std::size_t j, Vec& out) {
  const ShellView vi = b.shell(i), vj = b.shell(j);
  const std::size_t di = static_cast<std::size_t>(vi.nfunc), dj = static_cast<std::size_t>(vj.nfunc);
  std::vector<int> bas = (e.bas)();
  Vec raw(3 * di * dj, 0.0);
  int shls[2] = {static_cast<int>(i), static_cast<int>(j)};
  fn(raw.data(), nullptr, shls, atm.data(), static_cast<int>(atm.size() / ATM_SLOTS), bas.data(), e.nbas(), env.data(),
     nullptr, nullptr);
  out.assign(3 * di * dj, 0.0);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t f = 0; f < di; ++f)
      for (std::size_t g = 0; g < dj; ++g) out[(x * di + f) * dj + g] = raw[(x * dj + g) * di + f];
}

// full [3][n][n] tensor T[x][mu][nu] of a libcint 3-component integral
Vec ref_tensor3(CINTIntegralFunction* fn, const ref::CintEnv& e, std::vector<int>& atm, std::vector<double>& env,
                const Basis& b) {
  const std::size_t n = b.nbf();
  Vec t(3 * n * n, 0.0), blk;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      ref_block3(fn, e, atm, env, b, i, j, blk);
      const ShellView vi = b.shell(i), vj = b.shell(j);
      const std::size_t di = static_cast<std::size_t>(vi.nfunc), dj = static_cast<std::size_t>(vj.nfunc);
      for (std::size_t x = 0; x < 3; ++x)
        for (std::size_t f = 0; f < di; ++f)
          for (std::size_t g = 0; g < dj; ++g)
            t[(x * n + vi.offset + f) * n + vj.offset + g] = blk[(x * di + f) * dj + g];
    }
  return t;
}

// reference per-atom derivative matrices [natom][3][n][n]
Vec ref_deriv_atoms(const Basis& b, const std::vector<PointCharge>& q, const std::vector<int>& qa, int natom) {
  const std::size_t n = b.nbf(), nn = n * n;
  const bool sph = b.angular() == Angular::Spherical;
  ref::CintEnv e({&b});
  // ippnucp: the charges as extra libcint atoms (integer charges, as ref::pnucp)
  std::vector<int> atm = (e.atm)();
  std::vector<double> env = (e.env)();
  for (const PointCharge& c : q) {
    REQUIRE(c.charge == std::round(c.charge));
    const std::size_t ia = atm.size() / ATM_SLOTS;
    atm.resize(atm.size() + ATM_SLOTS, 0);
    atm[ia * ATM_SLOTS + CHARGE_OF] = static_cast<int>(c.charge);
    atm[ia * ATM_SLOTS + PTR_COORD] = static_cast<int>(env.size());
    env.insert(env.end(), c.position.begin(), c.position.end());
  }
  const Vec ip = ref_tensor3(sph ? int1e_ippnucp_sph : int1e_ippnucp_cart, e, atm, env, b);
  std::vector<int> fatom(n);
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (int f = 0; f < b.shell(i).nfunc; ++f) fatom[b.shell(i).offset + static_cast<std::size_t>(f)] = b.shell(i).atom;
  Vec r(static_cast<std::size_t>(natom) * 3 * nn, 0.0);
  for (std::size_t A = 0; A < static_cast<std::size_t>(natom); ++A)
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          double v = 0.0;
          if (fatom[mu] == static_cast<int>(A)) v -= ip[x * nn + mu * n + nu];
          if (fatom[nu] == static_cast<int>(A)) v -= ip[x * nn + nu * n + mu];
          r[(3 * A + x) * nn + mu * n + nu] = v;
        }
  // ipprinvp per charge on an atom
  for (std::size_t c = 0; c < q.size(); ++c) {
    const int A = qa.empty() ? static_cast<int>(c) : qa[c];
    if (A < 0 || q[c].charge == 0.0) continue;
    ref::CintEnv ec({&b});
    ec.set_rinv_origin(q[c].position);
    std::vector<int> atm2 = (ec.atm)();
    std::vector<double> env2 = (ec.env)();
    const Vec pr = ref_tensor3(sph ? int1e_ipprinvp_sph : int1e_ipprinvp_cart, ec, atm2, env2, b);
    for (std::size_t x = 0; x < 3; ++x)
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          r[(3 * static_cast<std::size_t>(A) + x) * nn + mu * n + nu] -=
              q[c].charge * (pr[x * nn + mu * n + nu] + pr[x * nn + nu * n + mu]);
  }
  return r;
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

double check(const std::string& what, const Basis& b, const std::vector<PointCharge>& q, const std::vector<int>& qa,
             int natom, double rel) {
  std::vector<int> atoms(static_cast<std::size_t>(natom));
  for (int i = 0; i < natom; ++i) atoms[static_cast<std::size_t>(i)] = i;
  const Vec ours = pnucp_deriv_atoms(b, q, qa, atoms);
  const Vec ref = ref_deriv_atoms(b, q, qa, natom);
  REQUIRE(ours.size() == ref.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, std::abs(ours[i] - ref[i]));
  const double R = maxabs(ref);
  // the contracted form against the reference contracted with a non-symmetric D
  const std::size_t n = b.nbf(), nn = n * n;
  std::mt19937_64 rng(n);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec D(nn);
  for (double& x : D) x = u(rng);
  Vec g(3 * static_cast<std::size_t>(natom));
  pnucp_gradient(b, q, D.data(), qa, natom, g.data());
  double dg = 0.0, G = 0.0;
  for (std::size_t m = 0; m < g.size(); ++m) {
    double s = 0.0;
    for (std::size_t e = 0; e < nn; ++e) s += D[e] * ref[m * nn + e];
    dg = std::max(dg, std::abs(s - g[m]));
    G = std::max(G, std::abs(s));
  }
  const std::string tag = what + (b.angular() == Angular::Spherical ? " sph" : " cart");
  INFO(tag << ": max|ours-ref| = " << worst << " = " << worst / R << " max|ref|; gradient " << dg / G);
  CHECK(R > 0.0);
  CHECK(worst <= rel * R);
  CHECK(dg <= rel * G);
  MESSAGE(tag << " nbf=" << n << " deriv_atoms " << worst / R << ", gradient " << dg / G);
  return std::max(worst / R, dg / G);
}

std::vector<PointCharge> nuclei(const std::vector<Atom>& atoms) {
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) q.push_back({static_cast<double>(a.Z), a.position});
  return q;
}

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

}  // namespace

TEST_CASE("pnucp_deriv_atoms vs libcint int1e_ippnucp + int1e_ipprinvp: water, ammonia") {
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    check("water/def2-SVP", make_basis(water(), load("def2-svp"), ang), nuclei(water()), {}, 3, 1e-10);
    check("water/cc-pVTZ", make_basis(water(), load("cc-pvtz"), ang), nuclei(water()), {}, 3, 1e-10);
    // a fixed charge (charge_atom -1) and a charge on a shell-less atom 4; positive, because libcint's nuclear
    // operator uses -|Z| of every atm entry (g1e.c), so a negative charge would enter its V with the wrong sign
    std::vector<PointCharge> q = nuclei(ammonia());
    q.push_back({2.0, {1.1, -0.9, 0.6}});
    q.push_back({1.0, {-1.5, 0.8, 1.2}});
    check("ammonia/def2-TZVP + 2 charges", make_basis(ammonia(), load("def2-tzvp"), ang), q, {0, 1, 2, 3, 4, -1}, 5,
          1e-10);
  }
}

TEST_CASE("pnucp_deriv_atoms vs libcint: random contracted shells, la, lb = 0..5") {
  std::mt19937_64 rng(4545);
  bite::testing::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  bite::testing::uniform_real_distribution<double> ux(-2.0, 2.0);
  double worst_lo = 0.0, worst_hi = 0.0, inv_hi = 0.0;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (int la = 0; la <= 5; ++la)
      for (int lb = 0; lb <= 5; ++lb) {
        std::vector<Shell> shells = {random_shell(rng, {la, unp(rng), unc(rng)}),
                                     random_shell(rng, {lb, unp(rng), unc(rng)})};
        shells[0].atom = 0;
        shells[1].atom = 1;
        const Basis b(shells, ang);
        const std::vector<PointCharge> q = {{1.0, shells[0].center},
                                            {3.0, shells[1].center},
                                            {2.0, {ux(rng), ux(rng), ux(rng)}},
                                            {1.0, {ux(rng), ux(rng), ux(rng)}}};
        // la + lb > 7: libcint-limited (largest measured 3.0e-9, cart la = 4, lb = 5, where the 5-point FD of bite's
        // pnucp agrees with bite to 5e-11, properties.test_pnucp_deriv); arbitrated below by libcint's own
        // translational invariance (the fixed charge on a fourth atom), which it violates by up to 1e-9 there
        const bool hi = la + lb > 7;
        const double d = check("random la=" + std::to_string(la) + " lb=" + std::to_string(lb), b, q, {0, 1, 2, -1},
                               3, hi ? 5e-9 : 1e-10);
        (hi ? worst_hi : worst_lo) = std::max(hi ? worst_hi : worst_lo, d);
        if (hi) {
          const std::size_t n = b.nbf(), m = 3 * n * n;
          const Vec r4 = ref_deriv_atoms(b, q, {0, 1, 2, 3}, 4);
          Vec s(m, 0.0);
          for (std::size_t A = 0; A < 4; ++A)
            for (std::size_t e = 0; e < m; ++e) s[e] += r4[A * m + e];
          inv_hi = std::max(inv_hi, maxabs(s) / maxabs(r4));
        }
      }
  std::printf("[pnucp_deriv vs libcint] random la, lb <= 5: largest relative deviation %.2e (la + lb <= 7), %.2e "
              "(la + lb > 7; libcint's own translational sum there: up to %.2e)\n",
              worst_lo, worst_hi, inv_hi);
}
