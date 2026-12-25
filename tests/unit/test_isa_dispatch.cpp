// Run-time AVX2 + FMA dispatch of the integral kernels (src/core/isa.hpp). In a portable x86-64 build with the
// copies compiled in and a CPU that has AVX2 + FMA: every driver below is computed with the baseline kernels
// (isa::set_mode(0), the test hook) and with the AVX2 copies (set_mode(1)); the two agree to 1e-12 relative to the
// largest element, each mode is deterministic (a second run is bit-identical) and build_jk / coulomb_4c_gradient give
// the same bits for 1 and 3 threads in each mode; likewise for the drivers dispatched later (ECP, point potentials,
// StoredJK, the built-in linear algebra without BLAS, the #51 per-atom 3c derivative kernels and the blocked eigh with
// its OpenMP team). Other builds and CPUs: only the bookkeeping is checked. The
// instruction-level checks (no VEX code outside the avx2 namespace and the copies) are the ctest entry
// unit.isa_dispatch_objs (tests/isa_dispatch_objs.sh).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "bite/bite.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "core/isa.hpp"
#include "drivers/linalg.hpp"
#include "math/boys_simd.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

struct ModeReset {
  ~ModeReset() { isa::set_mode(-1); }
};

struct Case {
  std::string name;
  std::function<Vec(int)> run;  // argument: thread count
  bool thread_bits;             // documented bit-identical for every thread count
};

/// Every case with the baseline kernels and with the AVX2 copies (see the head comment)
void compare_modes(const std::vector<Case>& cases);

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

ExecOptions threads(int n, double omega = 0.0) {
  ExecOptions o;
  o.nthreads = n;
  o.omega = omega;
  return o;
}

}  // namespace

TEST_CASE("isa dispatch: BITE_ISA values") {
  CHECK(isa::parse_env(nullptr) == 0);
  for (const char* a : {"", "  ", "auto", "AVX2", "avx2", " Auto ", "1", "ON"}) CHECK(isa::parse_env(a) == 0);
  for (const char* b : {"baseline", "Baseline", "BASELINE", " baseline\n", "sse2", "SSE2", "0", "off"})
    CHECK(isa::parse_env(b) == 1);
  for (const char* u : {"basline", "avx512", "x86-64-v3", "base line", "a-very-long-unknown-value"})
    CHECK(isa::parse_env(u) == -1);
}

TEST_CASE("isa dispatch: mode switch and bookkeeping") {
  ModeReset reset;
  CHECK(isa::set_mode(0) == 0);
  CHECK(isa::active() == 0);
  const int a = isa::set_mode(-1);
  CHECK((a == 0 || a == 1));
  if (!isa::avx2_compiled()) {
    CHECK(a == 0);
    CHECK(isa::set_mode(1) == 0);
    MESSAGE("AVX2 copies not compiled in (x86-64-v3 / native build, BITE_AVX2_DISPATCH=OFF or not clang x86-64)");
    return;
  }
  if (isa::set_mode(1) == 1) {
    CHECK(math::boys_simd_width() == 4);  // the AVX2 copy of boys_simd.cpp answers
    CHECK(isa::set_mode(0) == 0);
    CHECK(math::boys_simd_width() == 2);  // the SSE2 baseline
  } else {
    MESSAGE("this CPU / OS lacks AVX2 + FMA: the baseline kernels run");
  }
}

TEST_CASE("isa dispatch: AVX2 + FMA copies against the baseline kernels") {
  ModeReset reset;
  if (!isa::avx2_compiled() || isa::set_mode(1) != 1) {
    MESSAGE("no AVX2 copies or no AVX2 + FMA on this CPU: nothing to compare");
    return;
  }
  const auto atoms = water();
  const Basis orb = load_basis(atoms, "def2-svp");
  const Basis aux = load_basis(atoms, "def2-universal-jkfit");
  const std::size_t nb = orb.nbf(), nb2 = nb * nb;
  const int natom = static_cast<int>(atoms.size());
  const Vec D = core_density(orb, atoms);
  const Vec c(aux.nbf(), 0.01);
  const std::vector<int> atoms3{0, 1, 2};
  const std::vector<Case> cases = {
      {"coulomb_4c", [&](int nt) { return coulomb_4c(orb, threads(nt)); }, false},
      {"coulomb_3c_packed", [&](int nt) { return coulomb_3c_packed(orb, aux, threads(nt)); }, false},
      {"coulomb_3c_packed erf", [&](int nt) { return coulomb_3c_packed(orb, aux, threads(nt, 0.4)); }, false},
      {"coulomb_3c_packed erfc", [&](int nt) { return coulomb_3c_packed(orb, aux, threads(nt, -0.4)); }, false},
      {"coulomb_2c", [&](int nt) { return coulomb_2c(aux, threads(nt)); }, false},
      {"overlap_3c", [&](int nt) { return overlap_3c(orb, aux, threads(nt)); }, false},
      {"overlap + kinetic",
       [&](int nt) {
         Vec s = overlap(orb, threads(nt)), t = kinetic(orb, threads(nt));
         s.insert(s.end(), t.begin(), t.end());
         return s;
       },
       false},
      {"build_jk",
       [&](int nt) {
         Vec jk(2 * nb2);
         build_jk(orb, 1, D.data(), jk.data(), jk.data() + nb2, threads(nt));
         return jk;
       },
       true},
      {"coulomb_4c_gradient",
       [&](int nt) {
         const double cj = 2.0, ck = -1.0;
         Vec g(3 * natom);
         coulomb_4c_gradient(orb, 1, D.data(), D.data(), &cj, &ck, natom, g.data(), threads(nt));
         return g;
       },
       true},
      {"coulomb_3c_gradient",
       [&](int nt) {
         Vec g(3 * natom);
         coulomb_3c_gradient(orb, aux, D.data(), c.data(), natom, g.data(), threads(nt));
         return g;
       },
       false},
      {"coulomb_2c_deriv", [&](int nt) { return coulomb_2c_deriv(aux, threads(nt)); }, false},
      // #51 kernels contract_deriv_pair_rows / coulomb_3c_deriv_ket_contracted (XREV_W8 F2: their copies were dead)
      {"coulomb_3c_deriv_atoms_density",
       [&](int nt) { return coulomb_3c_deriv_atoms_density(orb, aux, D, atoms3, threads(nt)); }, true},
      {"coulomb_3c_deriv_atoms_coefficients",
       [&](int nt) { return coulomb_3c_deriv_atoms_coefficients(orb, aux, c, atoms3, threads(nt)); }, true},
  };
  compare_modes(cases);
}

TEST_CASE("isa dispatch: ECP / point potentials / StoredJK / built-in linear algebra") {
  ModeReset reset;
  if (!isa::avx2_compiled() || isa::set_mode(1) != 1) {
    MESSAGE("no AVX2 copies or no AVX2 + FMA on this CPU: nothing to compare");
    return;
  }
  const std::string root = BITE_SOURCE_DIR;
  const std::string heavy_file = root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs";
  BasisSet set = load_gaussian94(root + "/data/basis/def2-svp.gbs");
  const BasisSet heavy = load_gaussian94(heavy_file);
  for (int z : heavy.elements()) {
    const auto sh = heavy.shells(z);
    set.set_element(z, std::vector<ElementShell>(sh.begin(), sh.end()));
  }
  const EcpSet ecps = load_gaussian94_ecp(heavy_file);
  const double A = bohr_per_angstrom;
  const std::vector<Atom> hi = {{37, {0, 0, 0}}, {1, {0, 0, 2.37 * A}}};  // RbH (bench/scf_cases_ecp.hpp)
  const Basis bh = make_basis(hi, set, Angular::Spherical);
  const std::vector<EcpCenter> cs = make_ecp(hi, ecps);
  const Vec Dh = core_density(bh, hi);

  const auto atoms = water();
  const Basis orb = load_basis(atoms, "def2-svp");
  const std::size_t nb = orb.nbf(), nb2 = nb * nb, np = 200;
  const Vec D = core_density(orb, atoms);
  Vec pts(3 * np), F(np * nb), F2(2 * np * nb);
  for (std::size_t i = 0; i < pts.size(); ++i) pts[i] = 4.0 * std::sin(1.3 * static_cast<double>(i) + 0.2);
  for (std::size_t i = 0; i < F2.size(); ++i) F2[i] = std::cos(0.7 * static_cast<double>(i));
  std::copy(F2.begin(), F2.begin() + static_cast<std::ptrdiff_t>(F.size()), F.begin());
  const auto screened = [](int nt) {
    ExecOptions o = threads(nt);
    o.screening.threshold = 1e-11;
    return o;
  };
  const int n = 150;
  Vec M(static_cast<std::size_t>(n) * n), S(M.size());
  for (std::size_t i = 0; i < M.size(); ++i) M[i] = std::sin(0.37 * static_cast<double>(i));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double v = 0.0;
      for (int k = 0; k < n; ++k) v += M[static_cast<std::size_t>(i * n + k)] * M[static_cast<std::size_t>(j * n + k)];
      S[static_cast<std::size_t>(i * n + j)] = v + (i == j ? n : 0.0);
    }
  const int ne = 300;
  Vec E(static_cast<std::size_t>(ne) * ne);
  for (int i = 0; i < ne; ++i)
    for (int j = 0; j <= i; ++j)
      E[static_cast<std::size_t>(i * ne + j)] = E[static_cast<std::size_t>(j * ne + i)] =
          std::sin(0.37 * (i + 1) * (j + 2)) + (i == j ? 0.01 * i : 0.0);
  const std::vector<Case> cases = {
      {"ecp", [&](int nt) { return ecp(bh, cs, threads(nt)); }, true},
      {"ecp_gradient", [&](int nt) { return ecp_gradient(bh, cs, Dh, threads(nt)); }, true},
      {"contract_point_potential", [&](int nt) { return contract_point_potential(orb, pts, F, screened(nt)); }, true},
      {"contract_point_potential 2 densities",
       [&](int nt) {
         Vec G(F2.size());
         contract_point_potential(orb, np, pts.data(), 2, F2.data(), G.data(), screened(nt));
         return G;
       },
       true},
      {"contract_point_potential_gradient (plan)",
       [&](int nt) {
         const PointPotentialPlan plan(orb, true, screened(nt));
         Vec bg(3 * atoms.size()), pg(pts.size());
         contract_point_potential_gradient(plan, pts, F, F, bg, pg, screened(nt));
         bg.insert(bg.end(), pg.begin(), pg.end());
         return bg;
       },
       true},
      {"StoredJK contract",
       [&](int nt) {
         const auto st = StoredJK::create(orb, threads(nt), std::size_t{1} << 30);
         Vec jk(2 * nb2);
         st->contract(1, D.data(), jk.data(), jk.data() + nb2, threads(nt));
         return jk;
       },
       true},
      {"la::gemm",
       [&](int nt) {
         Vec C(M.size(), 0.5);
         la::gemm(false, true, n, n, n, 0.7, M.data(), n, S.data(), n, 0.3, C.data(), n, nt);
         return C;
       },
       false},
      {"la::trmm_right_upper",
       [&](int nt) {
         Vec B = M;
         la::trmm_right_upper(n, n, S.data(), B.data(), nt);
         return B;
       },
       false},
      {"la::cholesky_fixed_tiles",
       [&](int nt) {
         Vec L = S;
         REQUIRE(la::cholesky_fixed_tiles(n, L.data(), nt) == 0);
         return L;
       },
       false},
      // n > kSymvSerial: the reduction's panels run in an OpenMP team (XREV_W8 F1); the built-in eigh gives the same
      // bits for every thread count, LAPACK need not
      {"la::eigh n = 300",
       [&](int nt) {
         Vec V = E;
         Vec w(static_cast<std::size_t>(ne));
         REQUIRE(la::eigh(ne, V.data(), w.data(), nt) == 0);
         V.insert(V.end(), w.begin(), w.end());
         return V;
       },
       !(BITE_HAVE_MKL || BITE_HAVE_OPENBLAS || BITE_HAVE_ACCELERATE)},
  };
  compare_modes(cases);
}

namespace {
void compare_modes(const std::vector<Case>& cases) {
  int identical = 0;
  for (const Case& k : cases) {
    CAPTURE(k.name);
    REQUIRE(isa::set_mode(0) == 0);
    const Vec base = k.run(1);
    REQUIRE(same_bits(base, k.run(1)));
    REQUIRE(isa::set_mode(1) == 1);
    const Vec avx = k.run(1);
    REQUIRE(same_bits(avx, k.run(1)));
    CHECK(rel_err(avx, base) <= 1e-12);
    identical += same_bits(avx, base) ? 1 : 0;
    if (k.thread_bits) {
      CHECK(same_bits(avx, k.run(3)));
      REQUIRE(isa::set_mode(0) == 0);
      CHECK(same_bits(base, k.run(3)));
    }
  }
  MESSAGE(identical << " of " << cases.size() << " results bit-identical between the baseline and the AVX2 copies");
}
}  // namespace
