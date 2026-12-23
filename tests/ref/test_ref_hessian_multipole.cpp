// multipole_hessian (order 1, the dipole of an electric-field perturbation; BITE #43) against libcint, nothing from
// BITE on the reference side but the basis: Hessians contracted in plain loops from libcint's SECOND-derivative
// dipole integrals with the common origin O, every block directly (no invariance, pairs on one atom included):
//     int1e_ipipr <nabla nabla a| r - O |b>  [u][v][c]       int1e_iprip <nabla a| r - O |nabla b>  [u][c][v]
// (27 components in the order of the operator names; u, v the derivative directions, c the dipole component).
// Two electron-coordinate gradients give the centre derivatives with sign (+1). For each ordered shell pair (I, J)
// and weight D_mn: H^c[aI aI] += D ipipr(I, J), H^c[aJ aJ] += D ipipr(J, I)^T, H^c[aI aJ] += D iprip(I, J) and its
// transpose to H^c[aJ aI]. The pairs on one atom sum to zero (d2/dO2 of r - O vanishes; multipole_hessian skips
// them), checked within 1e-13 of the sum of the magnitudes of their terms. Tolerance 1e-10 max|H| for the molecules,
// 1e-8 max|H| for the synthetic l <= 8 shells (libcint's digit loss at high l, as for overlap / kinetic:
// tests/ref/test_ref_hessian_1e.cpp, docs/libcint_accuracy_notes.md).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "common/compare.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "libcint_adapter.hpp"
#include "ref/libcint_api.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;
using std::size_t;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec random_matrix(size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n * n);
  for (double& x : m) x = u(rng);
  return m;
}

// libcint 27-component block of shells (I, J): r[k][j][i] (first index fastest)
Vec lc_block27(const ref::CintEnv& env, CINTIntegralFunction* f, size_t I, size_t J) {
  const Basis& b = env.basis(0);
  int shls[4] = {env.shell_index(0, I), env.shell_index(0, J), 0, 0};
  Vec r(27 * static_cast<size_t>(b.shell(I).nfunc) * static_cast<size_t>(b.shell(J).nfunc), 0.0);
  f(r.data(), nullptr, shls, const_cast<int*>((env.atm)().data()), env.natm(), const_cast<int*>((env.bas)().data()),
    env.nbas(), const_cast<double*>((env.env)().data()), nullptr, nullptr);
  return r;
}

struct RefH {
  Vec H, same, mag;  // [3][3 natom][3 natom]: pairs on two atoms + one atom, one-atom pairs, their magnitudes
};

RefH ref_hessian(const Basis& b, const std::array<double, 3>& O, const Vec& D, int natom) {
  ref::CintEnv env({&b});
  env.set_common_origin(O);
  const bool sph = b.angular() == Angular::Spherical;
  CINTIntegralFunction* ipip = sph ? int1e_ipipr_sph : int1e_ipipr_cart;
  CINTIntegralFunction* ipXip = sph ? int1e_iprip_sph : int1e_iprip_cart;
  const size_t n = b.nbf(), n3 = 3 * static_cast<size_t>(natom), m3 = n3 * n3;
  RefH r{Vec(3 * m3, 0.0), Vec(3 * m3, 0.0), Vec(3 * m3, 0.0)};
  for (size_t I = 0; I < b.nshell(); ++I)
    for (size_t J = 0; J < b.nshell(); ++J) {
      const ShellView si = b.shell(I), sj = b.shell(J);
      const size_t di = static_cast<size_t>(si.nfunc), dj = static_cast<size_t>(sj.nfunc), blk = di * dj;
      const size_t ai = 3 * static_cast<size_t>(si.atom), aj = 3 * static_cast<size_t>(sj.atom);
      const bool one = si.atom == sj.atom;
      const Vec AA = lc_block27(env, ipip, I, J), BB = lc_block27(env, ipip, J, I), AB = lc_block27(env, ipXip, I, J);
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const double w = D[(si.offset + x) * n + sj.offset + y];
          for (size_t c = 0; c < 3; ++c) {
            double* H = r.H.data() + c * m3;
            double* S = r.same.data() + c * m3;
            double* M = r.mag.data() + c * m3;
            for (size_t u = 0; u < 3; ++u)
              for (size_t v = 0; v < 3; ++v) {
                const size_t k = 9 * u + 3 * v + c, kx = 9 * u + 3 * c + v;  // ipipr [u][v][c], iprip [u][c][v]
                const double aa = w * AA[k * blk + y * di + x], bb = w * BB[k * blk + x * dj + y];
                const double ab = w * AB[kx * blk + y * di + x];
                H[(ai + u) * n3 + ai + v] += aa;
                H[(aj + u) * n3 + aj + v] += bb;
                H[(ai + u) * n3 + aj + v] += ab;
                H[(aj + v) * n3 + ai + u] += ab;
                if (one) {
                  S[(ai + u) * n3 + ai + v] += aa + bb + ab;
                  S[(ai + v) * n3 + ai + u] += ab;
                  M[(ai + u) * n3 + ai + v] += std::abs(aa) + std::abs(bb) + 2 * std::abs(ab);
                }
              }
          }
        }
    }
  return r;
}

// four different heavy atoms (C, O, N, F) + 2 H
std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

}  // namespace

TEST_CASE("ref hessians: multipole_hessian (dipole) vs libcint int1e_ipipr / int1e_iprip (water, COFNH2, l<=8)") {
  struct C {
    std::string name;
    Basis b;
    int natom;
    bool synthetic;
  };
  std::vector<C> cs;
  const BasisSet qz = load("cc-pvqz"), tz = load("cc-pvtz");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string t = ang == Angular::Spherical ? " sph" : " cart";
    cs.push_back({"water/cc-pVQZ" + t, make_basis(water(), qz, ang), 3, false});
    cs.push_back({"COFNH2/cc-pVTZ" + t, make_basis(cofn(), tz, ang), 6, false});
    cs.push_back({"synthetic l<=8" + t, hessian_test_basis(ang), 4, true});
  }
  const std::array<double, 3> O = {0.31, -0.74, 0.52};
  unsigned seed = 4343;
  double worst_mol = 0.0, worst_syn = 0.0;
  for (const C& c : cs) {
    const Vec D = random_matrix(c.b.nbf(), ++seed);  // not symmetric
    const Vec H = multipole_hessian(c.b, O, 1, D);
    const RefH ref = ref_hessian(c.b, O, D, c.natom);
    double scale = 0.0, same = 0.0, mag = 0.0;
    for (double x : H) scale = std::max(scale, std::abs(x));
    REQUIRE(scale > 0.0);
    for (size_t e = 0; e < ref.same.size(); ++e) {
      same = std::max(same, std::abs(ref.same[e]));
      mag = std::max(mag, ref.mag[e]);
    }
    const double tol = c.synthetic ? 1e-8 : 1e-10;
    const CompareResult r = compare(H, ref.H, tol * scale, 0.0);
    const std::string label = c.name + " N=" + std::to_string(c.b.nbf());
    std::printf("[ref_hessian_multipole] %-28s libcint ipipr/iprip %.2e max|H| (max|H| %.3e); same-atom sum %.1e of "
                "its terms\n",
                label.c_str(), r.max_abs / scale, scale, same / mag);
    (c.synthetic ? worst_syn : worst_mol) = std::max(c.synthetic ? worst_syn : worst_mol, r.max_abs / scale);
    INFO(label << " vs libcint second-derivative dipole integrals: " << describe(r, H, ref.H));
    CHECK(r.ok);
    INFO(label << ": same-atom pairs " << same << " of " << mag);
    CHECK(same <= 1e-13 * mag);
  }
  std::printf("[ref_hessian_multipole] worst: molecules %.2e, synthetic l<=8 %.2e of max|H|\n", worst_mol, worst_syn);
}
