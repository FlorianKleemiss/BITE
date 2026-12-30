// coulomb_3c_hessian (bite/hessians.hpp), no libcint (libcint: tests/ref/test_ref_hessian_3c.cpp):
//  * 5-point central difference (h = 1e-3 bohr) of coulomb_3c_gradient (screening off) over whole-atom
//    displacements, |H - H_FD| <= 1e-9 max|H|, omega 0 / erf 0.3 / erfc 0.3, spherical and Cartesian:
//    water def2-SVP (s-d) and cc-pVQZ (s-g) + def2-universal-jkfit; a synthetic contracted orbital basis (l = 0..4,
//    general contractions) with the synthetic aux basis l = 0..8 of fd_hessian.hpp, five atoms of which two
//    coincide (atom 4 sits on atom 0); a non-symmetric density throughout;
//  * the contraction of the piece-3 blocks (kernel::coulomb_3c_hess, every centre pair direct) on the synthetic
//    system, |H - H_blocks| <= 1e-11 max|H|;
//  * exact symmetry, translational invariance (row sums <= 1e-12 max|H|);
//  * bit-identical for 1, 3 and 8 threads; pointer and vector overloads agree; argument checks; C ABI.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/hessians.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

Vec random_vector(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec v(n);
  for (double& x : v) x = u(rng);
  return v;
}

ExecOptions opts(int nthreads, double omega = 0.0, bool screen = true) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  o.screening.enabled = screen;
  return o;
}

int natom_of(const Basis& a, const Basis& b) {
  int n = 0;
  for (const Basis* x : {&a, &b})
    for (std::size_t s = 0; s < x->nshell(); ++s) n = std::max(n, x->shell(s).atom + 1);
  return n;
}

// synthetic contracted orbital basis l = 0..4 on the four atoms of hessian_test_basis plus atom 4 on atom 0's
// position (two atoms at one point); moderate exponents for an accurate FD reference
Basis synthetic_orb(Angular ang) {
  std::mt19937_64 rng(20261214);
  bite::testing::uniform_real_distribution<double> ue(std::log(0.25), std::log(4.0));
  const std::array<double, 3> pos[5] = {
      {0.0, 0.0, 0.0}, {2.1, 0.3, -0.4}, {-0.5, 1.9, 0.8}, {0.7, -1.2, 2.2}, {0.0, 0.0, 0.0}};
  const ShellSpec spec[5][2] = {{{4, 2, 2}, {0, 2, 1}}, {{1, 2, 2}, {2, 1, 1}}, {{3, 2, 1}, {-1, 0, 0}},
                                {{0, 3, 2}, {2, 2, 2}}, {{1, 1, 1}, {4, 1, 1}}};
  std::vector<Shell> sh;
  for (int a = 0; a < 5; ++a)
    for (const ShellSpec& sp : spec[a]) {
      if (sp.l < 0) continue;
      Shell s = random_shell(rng, sp);
      for (double& e : s.exponents) e = std::exp(ue(rng));
      s.center = pos[a];
      s.atom = a;
      sh.push_back(s);
    }
  return Basis(sh, ang);
}

struct FdResult {
  double err, scale, asym, resid;
};

FdResult fd_check(const Basis& orb, const Basis& aux, double omega, unsigned seed) {
  const int natom = natom_of(orb, aux);
  const std::size_t n = orb.nbf(), g = 3 * static_cast<std::size_t>(natom);
  const Vec D = random_vector(n * n, seed), c = random_vector(aux.nbf(), seed + 1);
  Vec H(g * g);
  coulomb_3c_hessian(orb, aux, D.data(), c.data(), natom, H.data(), opts(0, omega));
  const Vec F = fd_hessian(natom, 1e-3, [&](int a, int x, double d) {
    Vec gr(g);
    coulomb_3c_gradient(displace_atom(orb, a, x, d), displace_atom(aux, a, x, d), D.data(), c.data(), natom,
                        gr.data(), opts(0, omega, false));
    return gr;
  });
  return {max_abs_diff(H, F), max_abs(H), max_asymmetry(H, natom), translation_residual(H, natom)};
}

void check_fd(const std::string& label, const FdResult& r) {
  MESSAGE(label << ": max|H - H_FD| = " << r.err << " (" << r.err / r.scale << " rel), max|H| = " << r.scale
                << ", asym " << r.asym << ", row-sum residual " << r.resid << " (" << r.resid / r.scale << " rel)");
  CHECK(r.scale > 0.0);
  CHECK(r.err <= 1e-9 * r.scale);
  CHECK(r.asym == 0.0);
  CHECK(r.resid <= 1e-12 * r.scale);
}

bool bit_equal(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

std::string tag(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

// sum_{mn P} D_mn c_P d^2 (mn|P) from the piece-3 blocks: every ordered orbital pair, every aux shell, all 45
// components direct (no translational invariance)
Vec hessian_from_blocks(const Basis& orb, const Basis& aux, const Vec& D, const Vec& c, double omega) {
  const int natom = natom_of(orb, aux);
  const std::size_t n = orb.nbf(), g = 3 * static_cast<std::size_t>(natom);
  const Angular ang = orb.angular();
  Vec H(g * g, 0.0);
  kernel::Workspace ws;
  struct CP {
    int c0, c1, off;
    bool sym;
  };
  const CP cps[6] = {{0, 0, kernel::kH3AA, true},  {0, 1, kernel::kH3AB, false}, {0, 2, kernel::kH3AC, false},
                     {1, 1, kernel::kH3BB, true},  {1, 2, kernel::kH3BC, false}, {2, 2, kernel::kH3CC, true}};
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j < orb.nshell(); ++j) {
      kernel::Workspace::Scope scope(ws);
      const ShellView A = orb.shell(i), B = orb.shell(j);
      const kernel::HessPair hp = kernel::make_hess_pair(A, B, ang, kernel::kHessNeedAll, ws);
      for (std::size_t k = 0; k < aux.nshell(); ++k) {
        kernel::Workspace::Scope s2(ws);
        const ShellView C = aux.shell(k);
        const kernel::ShellPairData c1 = kernel::make_one_centre_data(C, ang, ws);
        const std::size_t da = static_cast<std::size_t>(A.nfunc), db = static_cast<std::size_t>(B.nfunc),
                          dc = static_cast<std::size_t>(C.nfunc), blk = da * db * dc;
        Vec h(kernel::kHess3cNcomp * blk);
        kernel::coulomb_3c_hess(hp, c1, omega, ws, h.data());
        const std::size_t at[3] = {3 * static_cast<std::size_t>(A.atom), 3 * static_cast<std::size_t>(B.atom),
                                   3 * static_cast<std::size_t>(C.atom)};
        for (const CP& cp : cps)
          for (int e = 0; e < (cp.sym ? 6 : 9); ++e) {
            const std::size_t x = static_cast<std::size_t>(cp.sym ? kernel::kHessComp[e][0] : e / 3);
            const std::size_t y = static_cast<std::size_t>(cp.sym ? kernel::kHessComp[e][1] : e % 3);
            const double* b = h.data() + static_cast<std::size_t>(cp.off + e) * blk;
            double s = 0.0;
            for (std::size_t p = 0; p < da; ++p)
              for (std::size_t q = 0; q < db; ++q) {
                const double d = D[(A.offset + p) * n + B.offset + q];
                for (std::size_t r = 0; r < dc; ++r) s += d * c[C.offset + r] * b[(p * db + q) * dc + r];
              }
            const std::size_t r0 = at[cp.c0] + x, c0 = at[cp.c1] + y;
            H[r0 * g + c0] += s;
            if (cp.sym) {
              if (x != y) H[(at[cp.c0] + y) * g + at[cp.c1] + x] += s;
            } else {
              H[c0 * g + r0] += s;
            }
          }
      }
    }
  return H;
}

}  // namespace

TEST_CASE("coulomb_3c_hessian vs 5-point FD of coulomb_3c_gradient: water def2-SVP (s-d) / def2-universal-jkfit") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    for (const double omega : {0.0, 0.3, -0.3})
      check_fd(std::string("water/SVP ") + tag(ang) + " omega " + std::to_string(omega), fd_check(orb, aux, omega, 11));
  }
}

TEST_CASE("coulomb_3c_hessian vs 5-point FD of coulomb_3c_gradient: water cc-pVQZ (s-g) / def2-universal-jkfit") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("cc-pvqz"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    REQUIRE(orb.max_l() == 4);
    for (const double omega : {0.0, 0.3, -0.3}) {
      if (ang == Angular::Cartesian && omega != -0.3) continue;  // cartesian: one omega (cost)
      check_fd(std::string("water/QZ ") + tag(ang) + " omega " + std::to_string(omega), fd_check(orb, aux, omega, 12));
    }
  }
}

TEST_CASE("coulomb_3c_hessian: synthetic contracted orb l <= 4, aux l <= 8, coincident atoms; FD and piece-3 blocks") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = synthetic_orb(ang), aux = hessian_test_basis(ang);
    REQUIRE(orb.max_l() == 4);
    REQUIRE(aux.max_l() == 8);
    for (const double omega : {0.0, 0.3, -0.3})
      check_fd(std::string("synthetic ") + tag(ang) + " omega " + std::to_string(omega), fd_check(orb, aux, omega, 21));
    const int natom = natom_of(orb, aux);
    const Vec D = random_vector(orb.nbf() * orb.nbf(), 23), c = random_vector(aux.nbf(), 24);
    for (const double omega : {0.0, -0.3}) {
      const Vec H = coulomb_3c_hessian(orb, aux, D, c, opts(0, omega));
      const Vec R = hessian_from_blocks(orb, aux, D, c, omega);
      const double d = max_abs_diff(H, R), s = max_abs(R);
      MESSAGE("synthetic " << tag(ang) << " omega " << omega << ": max|H - H_blocks| = " << d << " (" << d / s
                           << " rel), natom " << natom);
      CHECK(d <= 1e-11 * s);
    }
  }
}

TEST_CASE("3c Hessians: two-atom triples against __float128, the lone centre in each position, all forms (W53 Q50, RM1C)") {
  // one raw s function each: a (exponent 1e5, orbital or auxiliary) on atom 0, b (0.003) on atom 1, weight 1 on one
  // element. H[0][0] is tiny against the same-atom blocks of the two a: deriving it loses ~9 digits (2.3e-9 relative
  // for (ab|a)). (ab|a) with b as the first and as the second orbital shell: the drivers build the pair (i, j <= i),
  // so that the lone centre is its second shell (d^2 / dB^2, kLoneBExponent) or its first one. (aa|b): lone auxiliary.
  // The plain, the general and the low-rank driver each have their own copy of the branches.
  // Reference: analytic McMurchie-Davidson second derivatives in __float128; (aa|b): mpmath, 70 digits, closed form.
  auto shell = [](double e, int atom, std::array<double, 3> x) {
    Shell s;
    s.l = 0;
    s.atom = atom;
    s.center = x;
    s.exponents = {e};
    s.coefficients = {1.0};
    return s;
  };
  const Shell a = shell(1e5, 0, {0.0, 0.0, 0.0}), b = shell(0.003, 1, {0.4, -0.3, 1.6});
  using M3 = std::array<double, 9>;
  const M3 aba = {-4.65010412248165916e-14, -3.35129212484434225e-17, 1.78735579991698278e-16,
                  -3.35129212484434225e-17, -4.65205904288781857e-14, -1.34051684993773690e-16,
                  1.78735579991698278e-16,  -1.34051684993773690e-16, -4.58307827998477213e-14};
  const M3 aab = {-2.5931212706913581e-7,  -1.11979308776587918e-10, 5.97222980141802283e-10,
                  -1.11979308776587918e-10, -2.5937744833258882e-7,  -4.47917235106351671e-10,
                  5.97222980141802283e-10, -4.47917235106351671e-10, -2.57072540893604051e-7};
  struct Case {
    std::string name;
    std::vector<Shell> orb;
    Shell aux;
    std::vector<double> l, r;  // D = l r^T, one element 1
    M3 ref;
  };
  const Case cases[] = {{"(ab|a), b second in the pair", {b, a}, a, {0.0, 1.0}, {1.0, 0.0}, aba},
                        {"(ba|a), b first in the pair", {a, b}, a, {0.0, 1.0}, {1.0, 0.0}, aba},
                        {"(aa|b)", {a}, b, {1.0}, {1.0}, aab}};
  ExecOptions o;
  o.screening = Screening::off();
  for (const Case& k : cases) {
    const Basis orb(k.orb, Angular::Cartesian, Normalization::Raw), aux({k.aux}, Angular::Cartesian, Normalization::Raw);
    const std::size_t n = orb.nbf();
    Vec D(n * n);
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q) D[p * n + q] = k.l[p] * k.r[q];
    // rank 2 (the driver with the rank loop inside) and rank 10 (through the general driver), equal terms
    auto lowrank = [&](std::size_t rank) {
      Vec l, r, c(rank, 1.0 / static_cast<double>(rank));
      for (std::size_t p = 0; p < n; ++p) {  // [function][term]
        l.insert(l.end(), rank, k.l[p]);
        r.insert(r.end(), rank, k.r[p]);
      }
      return coulomb_3c_hessian_lowrank(orb, aux, l, r, c, rank, o);
    };
    const std::pair<std::string, Vec> forms[] = {{"plain", coulomb_3c_hessian(orb, aux, D, Vec{1.0}, o)},
                                                 {"general", coulomb_3c_hessian_general(orb, aux, D, o)},
                                                 {"low rank 2", lowrank(2)},
                                                 {"low rank 10", lowrank(10)}};
    double scale = 0.0;
    for (double v : k.ref) scale = std::max(scale, std::fabs(v));
    for (const auto& [form, H] : forms) {
      REQUIRE(H.size() == 36);
      double err = 0.0;
      for (std::size_t p = 0; p < 2; ++p)
        for (std::size_t q = 0; q < 2; ++q)
          for (std::size_t x = 0; x < 3; ++x)
            for (std::size_t y = 0; y < 3; ++y)
              err = std::max(err, std::fabs(H[(3 * p + x) * 6 + 3 * q + y] - (p == q ? 1.0 : -1.0) * k.ref[3 * x + y]));
      INFO(k.name << ", " << form << ": " << err / scale << " relative");
      CHECK(err <= 1e-12 * scale);
    }
  }
}

TEST_CASE("coulomb_3c_hessian: bit-identical for 1, 3 and 8 threads; overloads; symmetry; invariance") {
  const auto atoms = benzene();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const Vec D = random_vector(orb.nbf() * orb.nbf(), 31), c = random_vector(aux.nbf(), 32);
    for (const double omega : {0.0, -0.3}) {
      const Vec h1 = coulomb_3c_hessian(orb, aux, D, c, opts(1, omega));
      const Vec h3 = coulomb_3c_hessian(orb, aux, D, c, opts(3, omega));
      const Vec h8 = coulomb_3c_hessian(orb, aux, D, c, opts(8, omega));
      CHECK(bit_equal(h1, h3));
      CHECK(bit_equal(h1, h8));
      const int natom = static_cast<int>(atoms.size());
      REQUIRE(h1.size() == 9 * atoms.size() * atoms.size());
      Vec p(h1.size(), 7.0);  // overwritten
      coulomb_3c_hessian(orb, aux, D.data(), c.data(), natom, p.data(), opts(3, omega));
      CHECK(bit_equal(h1, p));
      CHECK(max_asymmetry(h1, natom) == 0.0);
      const double resid = translation_residual(h1, natom);
      MESSAGE("benzene " << tag(ang) << " omega " << omega << ": row-sum residual " << resid / max_abs(h1) << " rel");
      CHECK(resid <= 1e-12 * max_abs(h1));
      // the transposed density gives the same Hessian up to rounding (only D + D^T enters)
      Vec Dt(D.size());
      const std::size_t n = orb.nbf();
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Dt[j * n + i] = D[i * n + j];
      CHECK(max_abs_diff(h1, coulomb_3c_hessian(orb, aux, Dt, c, opts(1, omega))) <= 1e-13 * max_abs(h1));
    }
  }
}

TEST_CASE("coulomb_3c_hessian: extra atoms without shells get zero rows; argument checks") {
  const auto atoms = water();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-svp-rifit"), Angular::Spherical);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const Vec D = random_vector(n * n, 41), c = random_vector(m, 42);
  const Vec h3 = coulomb_3c_hessian(orb, aux, D, c);
  Vec h5(15 * 15, 1.0);
  coulomb_3c_hessian(orb, aux, D.data(), c.data(), 5, h5.data());
  for (std::size_t r = 0; r < 15; ++r)
    for (std::size_t col = 0; col < 15; ++col) CHECK(h5[r * 15 + col] == (r < 9 && col < 9 ? h3[r * 9 + col] : 0.0));
  Vec out(81);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, D.data(), c.data(), 2, out.data()), std::invalid_argument);  // natom
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, nullptr, c.data(), 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, D.data(), nullptr, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, D.data(), c.data(), 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, Vec(n * n - 1), c), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, aux, D, Vec(m + 1)), std::invalid_argument);
  const Basis auxc = make_basis(atoms, load("def2-svp-rifit"), Angular::Cartesian);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, auxc, D, Vec(auxc.nbf())), std::invalid_argument);  // mixed Angular
  std::vector<Shell> sh(orb.input_shells().begin(), orb.input_shells().end());
  sh[1].atom = -1;
  CHECK_THROWS_AS(coulomb_3c_hessian(Basis(sh, Angular::Spherical), aux, D, c), std::invalid_argument);
  // l = 9 is beyond the Hessian limit (l <= 8) on either basis
  std::vector<Shell> hi = {Shell{9, {0, 0, 0}, {1.0}, {1.0}, 1, 0}, Shell{0, {1, 0, 0}, {1.0}, {1.0}, 1, 1}};
  const Basis bh(hi, Angular::Spherical);
  const Vec Dh(bh.nbf() * bh.nbf(), 1.0), ch(bh.nbf(), 1.0);
  CHECK_THROWS_AS(coulomb_3c_hessian(bh, aux, Dh, c), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian(orb, bh, D, ch), std::invalid_argument);
  // empty aux: zero Hessian; zero density: zero Hessian
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  Vec z(81, 3.0);
  coulomb_3c_hessian(orb, empty, D.data(), nullptr, 3, z.data());
  CHECK(max_abs(z) == 0.0);
  CHECK(max_abs(coulomb_3c_hessian(orb, aux, Vec(n * n, 0.0), c)) == 0.0);
}

TEST_CASE("C ABI bite_coulomb_3c_hessian mirrors the C++ API") {
  const auto atoms = water();
  const std::filesystem::path dir = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis *ho = nullptr, *hx = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&ho, (dir / "def2-svp.gbs").string().c_str(), 3, Z.data(), xyz.data(), 1,
                                     BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&hx, (dir / "def2-universal-jkfit.gbs").string().c_str(), 3, Z.data(), xyz.data(),
                                     1, BITE_NORM_UNIT) == 0);
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const int64_t nn = static_cast<int64_t>(n * n), nm = static_cast<int64_t>(m);
  const Vec D = random_vector(n * n, 51), c = random_vector(m, 52);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.omega = -0.3;
  o.nthreads = 3;
  Vec h(81);
  CHECK(bite_coulomb_3c_hessian(ho, nullptr, hx, nullptr, 3, D.data(), nn, c.data(), nm, h.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(h, coulomb_3c_hessian(orb, aux, D, c, opts(1, -0.3))));
  CHECK(bite_coulomb_3c_hessian(ho, nullptr, hx, nullptr, 3, D.data(), nn, c.data(), nm, h.data(), 80, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_hessian(ho, nullptr, hx, nullptr, 3, D.data(), nn - 1, c.data(), nm, h.data(), 81, &o) !=
        BITE_OK);
  CHECK(bite_coulomb_3c_hessian(ho, nullptr, hx, nullptr, 3, D.data(), nn, c.data(), nm - 1, h.data(), 81, &o) !=
        BITE_OK);
  // explicit shell atoms: everything on atom 0 of a 2-atom system -> zero Hessian
  std::vector<int64_t> so(orb.nshell(), 0), sx(aux.nshell(), 0);
  Vec h2(36, 1.0);
  CHECK(bite_coulomb_3c_hessian(ho, so.data(), hx, sx.data(), 2, D.data(), nn, c.data(), nm, h2.data(), 36, nullptr) ==
        BITE_OK);
  CHECK(max_abs(h2) == 0.0);
  bite_basis_destroy(ho);
  bite_basis_destroy(hx);
}

TEST_CASE("timing: coulomb_3c_hessian vs coulomb_3c_gradient, decane def2-SVP / def2-universal-jkfit" *
          doctest::skip()) {
  const auto atoms = decane();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const Vec D = random_vector(orb.nbf() * orb.nbf(), 61), c = random_vector(aux.nbf(), 62);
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
    const int reps = nt == 1 ? 2 : 3;
    const double tg = best(reps, [&] { (void)coulomb_3c_gradient(orb, aux, D, c, opts(nt)); });
    const double tg0 = best(reps, [&] { (void)coulomb_3c_gradient(orb, aux, D, c, opts(nt, 0.0, false)); });
    const double th = best(reps, [&] { (void)coulomb_3c_hessian(orb, aux, D, c, opts(nt)); });
    MESSAGE("decane (" << atoms.size() << " atoms) def2-SVP (" << orb.nbf() << " bf) / def2-universal-jkfit ("
                       << aux.nbf() << " bf), " << nt << " thread(s): gradient " << tg * 1e3 << " ms (screening off "
                       << tg0 * 1e3 << " ms), hessian " << th * 1e3 << " ms = " << th / tg << " gradients ("
                       << th / tg0 << " unscreened); 5-point FD needs " << 12 * atoms.size() << " gradients");
  }
}
