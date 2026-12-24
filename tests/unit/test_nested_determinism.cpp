// "Identical across thread counts" also when a driver is called from inside someone else's parallel region (Q14,
// review R16). Selected drivers run (a) serially with 1 thread (the reference), (b) serially with several team sizes,
// (c) concurrently from the callers of an outer `omp parallel for` (3 callers, dynamic schedule), with
// omp_set_dynamic(1) / (0), nested levels 1 and 4, and ExecOptions::nthreads 0 / 2 / 5 / 16; every result must equal the
// reference byte for byte. The callers are the loop iterations (not omp_get_thread_num()): with dynamic adjustment the
// outer team can be smaller than requested, and result slots indexed by thread number would stay empty (the R16
// "difference" with OMP_DYNAMIC=true was exactly that, not the library: no driver reads the team size).
#include <doctest.h>

#include <array>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace bite;
using namespace bite::testing;

namespace {

struct Case {
  std::string name;
  std::function<Vec(int nthreads)> run;
};

bool same_bytes(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

}  // namespace

TEST_CASE("drivers give the same bytes serially, at several thread counts and inside an outer parallel region (Q14)") {
  const std::vector<Atom> mol = alkane(9);
  const Basis svp = load_basis(mol, "def2-svp"), sto = load_basis(water_dimer_far(), "sto-3g");
  const Basis jkfit = load_basis(mol, "def2-universal-jkfit");
  const std::vector<Atom> water_atoms = bite::testing::water();
  const Basis water = load_basis(water_atoms, "def2-svp");
  const Vec Dm = random_density(svp, 7, false), Ds = random_density(sto, 8), Dw = random_density(water, 9);
  const Vec Ds2 = random_density(sto, 10);
  const std::array<double, 3> org{0.3, -0.2, 0.1};
  const int natom = static_cast<int>(mol.size());
  // points for the point-potential drivers
  const std::size_t np = 400;
  Vec pts(3 * np), F(np * water.nbf()), L(np * water.nbf()), R(np * water.nbf());
  for (std::size_t g = 0; g < np; ++g)
    for (std::size_t d = 0; d < 3; ++d) pts[3 * g + d] = 2.5 * std::sin(0.31 * double(3 * g + d + 1));
  for (std::size_t i = 0; i < F.size(); ++i) {
    F[i] = 1e-2 * std::cos(0.17 * double(i));
    L[i] = 1e-2 * std::cos(0.13 * double(i));
    R[i] = 1e-2 * std::sin(0.07 * double(i));
  }
  const Vec cj{1.0}, ck{0.4};
  std::vector<Case> cases;
  // multipole_hessian: orders 1 (fixed chunks) and 2, 3 (atom-pair tasks for this size)
  for (int order : {1, 2, 3})
    cases.push_back({"multipole_hessian o" + std::to_string(order), [&, order](int nt) {
                       ExecOptions o;
                       o.nthreads = nt;
                       return multipole_hessian(svp, org, order, std::span<const double>(Dm), o);
                     }});
  cases.push_back({"multipole_hessian water o2", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     return multipole_hessian(water, org, 2, std::span<const double>(Dw), o);
                   }});
  cases.push_back({"build_jk", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     const JKResult r = build_jk(sto, Ds, true, true, o);
                     Vec v = r.J;
                     v.insert(v.end(), r.K.begin(), r.K.end());
                     return v;
                   }});
  cases.push_back({"coulomb_4c_gradient", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     return coulomb_4c_gradient(sto, Ds, Ds2, cj, ck, o);
                   }});
  cases.push_back({"coulomb_4c_hessian", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     return coulomb_4c_hessian(sto, Ds, Ds2, cj, ck, o);
                   }});
  cases.push_back({"contract_3c_density", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     return contract_3c_density(svp, jkfit, FitMetric::Coulomb, Dm, o);
                   }});
  cases.push_back({"contract_point_potential", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     return contract_point_potential(water, pts, F, o);
                   }});
  cases.push_back({"contract_point_potential_gradient", [&](int nt) {
                     ExecOptions o;
                     o.nthreads = nt;
                     Vec bg(3 * water_atoms.size()), pg(3 * np);
                     contract_point_potential_gradient(water, pts, L, R, bg, pg, o);
                     bg.insert(bg.end(), pg.begin(), pg.end());
                     return bg;
                   }});
  (void)natom;

  for (const Case& c : cases) {
    const Vec ref = c.run(1);
    REQUIRE(!ref.empty());
    for (int nt : {0, 2, 3, 5, 16}) {
      INFO(c.name << " serial nthreads " << nt);
      CHECK(same_bytes(ref, c.run(nt)));
    }
#ifdef _OPENMP
    const int dyn0 = omp_get_dynamic(), lev0 = omp_get_max_active_levels();
    for (int levels : {1, 4})
      for (int dyn : {0, 1})
        for (int nt : {0, 2, 5, 16}) {
          omp_set_max_active_levels(levels);
          omp_set_dynamic(dyn);
          constexpr int kCallers = 3;
          std::vector<Vec> got(kCallers);
          std::vector<int> failed(kCallers, 0);
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
          for (int k = 0; k < kCallers; ++k) {
            try {
              got[k] = c.run(nt);
            } catch (...) {
              failed[k] = 1;
            }
          }
          for (int k = 0; k < kCallers; ++k) {
            INFO(c.name << " in parallel region: levels " << levels << " dynamic " << dyn << " nthreads " << nt
                        << " caller " << k);
            CHECK(failed[k] == 0);
            CHECK(same_bytes(ref, got[k]));
          }
        }
    omp_set_dynamic(dyn0);
    omp_set_max_active_levels(lev0);
#endif
  }
}
