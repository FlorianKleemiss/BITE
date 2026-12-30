// coulomb_4c_hessian (bite/hessians.hpp), no libcint (blocks vs libcint: tests/ref/test_ref_hess_4c_blocks.cpp):
//  * 5-point central difference (h = 1e-3 bohr) of coulomb_4c_gradient (screening off) over whole-atom displacements,
//    |H - H_FD| <= 1e-9 max|H|: J only, K only, J + K (two terms, Da != Db, non-symmetric densities), omega 0 / erf
//    0.3 / erfc 0.3, spherical and Cartesian; water def2-SVP and a synthetic contracted basis (l <= 3, general
//    contractions) on four atoms of which two coincide (atom 3 sits on atom 0) and several shells per atom;
//  * the contraction of the piece-14 blocks (kernel::coulomb_4c_hess, all 78 components direct, every ordered
//    quartet, no symmetry or invariance), |H - H_blocks| <= 1e-11 max|H|;
//  * exact symmetry, translational invariance (row sums <= 1e-12 max|H|), bit-identical for 1, 3 and 8 threads,
//    pointer and vector overloads agree, only the symmetric parts of the densities enter;
//  * screening: off is one computation for every way of switching it off; every element of a screened Hessian
//    deviates by at most (skipped quartets) x tau; the bound of a single quartet is never below its largest element;
//  * exponent disparity (W52 G2 / Q36): two-atom s / p reproducers with a / b up to 1e6 against mpmath references
//    (<= 1e-14 of max|H|), and the rigid-shift view of make_hess_pair (kHessNeedR2) against AA + AB + BA + BB;
//  * argument checks, extra atoms, C ABI;
//  * skipped cases ("long:" / "measure:"): cc-pVTZ water FD, l = 4 synthetic FD, timing and memory against
//    coulomb_4c_gradient on water/def2-TZVP and decane/def2-SVP.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/hessians.hpp"
#include "common/contracted.hpp"
#include "common/fd_hessian.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"
#include "common/random_shells.hpp"
#include "drivers/hessians_4c_detail.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/hess_4c.hpp"
#include "integrals/kernels.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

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
ExecOptions sopts(int nthreads, double omega, Screening s) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  o.screening = s;
  return o;
}
Screening thr(double t) {
  Screening s;
  s.threshold = t;
  return s;
}

int natom_of(const Basis& b) {
  int n = 0;
  for (std::size_t s = 0; s < b.nshell(); ++s) n = std::max(n, b.shell(s).atom + 1);
  return n;
}

std::string tag(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

// density terms of the J / K energy
struct Terms {
  std::size_t nterm = 0;
  Vec Da, Db, cj, ck;
  std::string label;
};
enum class Kind { J, K, JK };
// two terms, Da != Db, non-symmetric (only the symmetric parts enter)
Terms make_terms(const Basis& b, Kind k, unsigned seed) {
  const std::size_t n2 = b.nbf() * b.nbf();
  Terms t;
  t.nterm = 2;
  t.Da = random_vector(2 * n2, seed);
  t.Db = random_vector(2 * n2, seed + 1);
  if (k != Kind::K) t.cj = {0.5, -0.8};
  if (k != Kind::J) t.ck = {-0.25, 0.6};
  t.label = k == Kind::J ? "J" : k == Kind::K ? "K" : "J+K";
  return t;
}
const double* ptr(const Vec& v) { return v.empty() ? nullptr : v.data(); }

Vec hessian(const Basis& b, const Terms& t, const ExecOptions& o) {
  return coulomb_4c_hessian(b, t.Da, t.Db, t.cj, t.ck, o);
}

// synthetic contracted basis l <= lmax on four atoms; atom 3 sits on atom 0's position (two atoms at one point),
// several shells per atom; moderate exponents (0.25..4) for an accurate FD reference
Basis synthetic(Angular ang, int lmax) {
  std::mt19937_64 rng(20261215);
  bite::testing::uniform_real_distribution<double> ue(std::log(0.25), std::log(4.0));
  const std::array<double, 3> pos[4] = {{0.0, 0.0, 0.0}, {2.1, 0.3, -0.4}, {-0.5, 1.9, 0.8}, {0.0, 0.0, 0.0}};
  const ShellSpec spec[4][2] = {{{3, 2, 2}, {0, 2, 1}}, {{1, 2, 2}, {2, 1, 1}}, {{0, 3, 2}, {-1, 0, 0}},
                                {{1, 1, 1}, {4, 1, 1}}};
  std::vector<Shell> sh;
  for (int a = 0; a < 4; ++a)
    for (const ShellSpec& sp : spec[a]) {
      if (sp.l < 0 || sp.l > lmax) continue;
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

FdResult fd_check(const Basis& b, const Terms& t, double omega) {
  const int natom = natom_of(b);
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  const Vec H = hessian(b, t, opts(0, omega));
  const Vec F = fd_hessian(natom, 1e-3, [&](int a, int x, double d) {
    Vec gr(g);
    coulomb_4c_gradient(displace_atom(b, a, x, d), t.nterm, t.Da.data(), t.Db.data(), ptr(t.cj), ptr(t.ck), natom,
                        gr.data(), opts(0, omega, false));
    return gr;
  });
  return {max_abs_diff(H, F), max_abs(H), max_asymmetry(H, natom), translation_residual(H, natom)};
}

void check_fd(const std::string& label, const FdResult& r) {
  MESSAGE(label << ": max|H - H_FD| = " << r.err << " (" << r.err / r.scale << " rel), max|H| = " << r.scale
                << ", asym " << r.asym << ", row-sum residual " << r.resid / r.scale << " rel");
  CHECK(r.scale > 0.0);
  CHECK(r.err <= 1e-9 * r.scale);
  CHECK(r.asym == 0.0);
  CHECK(r.resid <= 1e-12 * r.scale);
}

// The Hessian from the 78-component blocks: every ordered shell quartet, every centre pair direct, weights
// cj A_mn B_ls + ck A_ml B_ns of the symmetrised densities.
Vec hessian_from_blocks(const Basis& b, const Terms& t, double omega) {
  const int natom = natom_of(b);
  const std::size_t n = b.nbf(), n2 = n * n, g = 3 * static_cast<std::size_t>(natom), ns = b.nshell();
  const Angular ang = b.angular();
  Vec A(t.nterm * n2), B(t.nterm * n2);
  for (std::size_t k = 0; k < t.nterm; ++k)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        A[k * n2 + i * n + j] = 0.5 * (t.Da[k * n2 + i * n + j] + t.Da[k * n2 + j * n + i]);
        B[k * n2 + i * n + j] = 0.5 * (t.Db[k * n2 + i * n + j] + t.Db[k * n2 + j * n + i]);
      }
  Vec H(g * g, 0.0);
  kernel::Workspace ws, pws;
  std::vector<kernel::HessPair> hp(ns * ns);
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j < ns; ++j)
      hp[i * ns + j] =
          kernel::make_hess_pair(b.shell(i), b.shell(j), ang, kernel::kHessNeedD1 | kernel::kHessNeedD2, pws);
  for (std::size_t I = 0; I < ns; ++I)
    for (std::size_t J = 0; J < ns; ++J)
      for (std::size_t K = 0; K < ns; ++K)
        for (std::size_t L = 0; L < ns; ++L) {
          const ShellView s[4] = {b.shell(I), b.shell(J), b.shell(K), b.shell(L)};
          const std::size_t d[4] = {static_cast<std::size_t>(s[0].nfunc), static_cast<std::size_t>(s[1].nfunc),
                                    static_cast<std::size_t>(s[2].nfunc), static_cast<std::size_t>(s[3].nfunc)};
          const std::size_t blk = d[0] * d[1] * d[2] * d[3];
          Vec w(blk, 0.0);
          for (std::size_t a = 0; a < d[0]; ++a)
            for (std::size_t bb = 0; bb < d[1]; ++bb)
              for (std::size_t c = 0; c < d[2]; ++c)
                for (std::size_t e = 0; e < d[3]; ++e) {
                  const std::size_t m = s[0].offset + a, nn = s[1].offset + bb, l = s[2].offset + c,
                                    sg = s[3].offset + e;
                  double x = 0.0;
                  for (std::size_t k = 0; k < t.nterm; ++k) {
                    if (!t.cj.empty()) x += t.cj[k] * A[k * n2 + m * n + nn] * B[k * n2 + l * n + sg];
                    if (!t.ck.empty()) x += t.ck[k] * A[k * n2 + m * n + l] * B[k * n2 + nn * n + sg];
                  }
                  w[((a * d[1] + bb) * d[2] + c) * d[3] + e] = x;
                }
          kernel::Workspace::Scope scope(ws);
          Vec h(kernel::kHess4cNcomp * blk);
          kernel::coulomb_4c_hess(hp[I * ns + J], hp[K * ns + L], omega, ws, h.data());
          const std::size_t at[4] = {3 * static_cast<std::size_t>(s[0].atom), 3 * static_cast<std::size_t>(s[1].atom),
                                     3 * static_cast<std::size_t>(s[2].atom), 3 * static_cast<std::size_t>(s[3].atom)};
          for (int X = 0; X < 4; ++X)
            for (int Y = X; Y < 4; ++Y) {
              const bool sym = X == Y;
              for (int e = 0; e < (sym ? 6 : 9); ++e) {
                const std::size_t x = static_cast<std::size_t>(sym ? kernel::kHessComp[e][0] : e / 3);
                const std::size_t y = static_cast<std::size_t>(sym ? kernel::kHessComp[e][1] : e % 3);
                const double* bl = h.data() + static_cast<std::size_t>(kernel::kHess4cOff[X][Y] + e) * blk;
                double sum = 0.0;
                for (std::size_t q = 0; q < blk; ++q) sum += w[q] * bl[q];
                H[(at[X] + x) * g + at[Y] + y] += sum;
                if (!sym)
                  H[(at[Y] + y) * g + at[X] + x] += sum;
                else if (x != y)
                  H[(at[X] + y) * g + at[X] + x] += sum;
              }
            }
        }
  return H;
}

struct Run {
  Vec H;
  bite::detail::Hess4cCount n;
};
Run run(const Basis& b, const Terms& t, const ExecOptions& o) {
  const int na = natom_of(b);
  Run r;
  r.H.assign(9 * static_cast<std::size_t>(na) * static_cast<std::size_t>(na), 0.0);
  r.n = bite::detail::coulomb_4c_hessian_counted(b, t.nterm, t.Da.data(), t.Db.data(), ptr(t.cj), ptr(t.ck), na,
                                                 r.H.data(), o);
  return r;
}

}  // namespace

TEST_CASE("contract_coulomb_4c_hess equals contract_coulomb_4c_deriv / deriv2 on the same views (every quartet)") {
  // synthetic l <= 3 (general contractions, two atoms at one point), every ordered shell quartet, random weights,
  // the blocks of the driver: generic (d2|base) (d1|da) (base|daa), bra on one atom (base|d2), ket (d2|base)
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = synthetic(ang, 3);
    const std::size_t ns = b.nshell();
    kernel::Workspace ws, pws;
    constexpr unsigned need = kernel::kHessNeedA | kernel::kHessNeedAA | kernel::kHessNeedD1 | kernel::kHessNeedD2;
    std::vector<kernel::HessPair> hp(ns * ns), hm(ns * ns);  // views [comp][row] and component-minor
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j < ns; ++j) {
        hp[i * ns + j] = kernel::make_hess_pair(b.shell(i), b.shell(j), ang, need, pws);
        hm[i * ns + j] = kernel::make_hess_pair(b.shell(i), b.shell(j), ang, need | kernel::kHessCompMinor, pws);
      }
    for (const double omega : {0.0, 0.3, -0.3}) {
      double worst = 0.0;
      std::size_t nq = 0;
      unsigned seed = 7;
      for (std::size_t P = 0; P < ns * ns; ++P)
        for (std::size_t Q = 0; Q < ns * ns; ++Q) {
          const kernel::HessPair &ab = hp[P], &cd = hp[Q], &am = hm[P], &cm = hm[Q];
          const std::size_t nw = static_cast<std::size_t>(ab.base.nrows) * static_cast<std::size_t>(cd.base.nrows);
          const Vec w = random_vector(nw, seed++);
          kernel::Workspace::Scope sc(ws);
          double r21[21], r18[18], r6[6], k21[21], n21[21], n18[18], n6[6], m21[21], c21[21], c18[18], c6[6], q21[21];
          kernel::contract_coulomb_4c_deriv(ab.d2, cd.base, omega, ws, w.data(), 21, true, r21);
          kernel::contract_coulomb_4c_deriv2(ab.d1, cd.da, omega, ws, w.data(), 6, 3, r18);
          kernel::contract_coulomb_4c_deriv(ab.base, cd.daa, omega, ws, w.data(), 6, false, r6);
          kernel::contract_coulomb_4c_deriv(ab.base, cd.d2, omega, ws, w.data(), 21, false, k21);
          const kernel::Hess4cBlock g[3] = {
              {&ab.d2, 21, &cd.base, 1, n21}, {&ab.d1, 6, &cd.da, 3, n18}, {&ab.base, 1, &cd.daa, 6, n6}};
          kernel::contract_coulomb_4c_hess(ab.base, cd.base, omega, ws, w.data(), g, 3);
          const kernel::Hess4cBlock k1{&ab.base, 1, &cd.d2, 21, m21};
          kernel::contract_coulomb_4c_hess(ab.base, cd.base, omega, ws, w.data(), &k1, 1);
          // component-minor views (the driver's layout)
          const kernel::Hess4cBlock gm[3] = {{&am.d2, 21, &cm.base, 1, c21, true, true},
                                             {&am.d1, 6, &cm.da, 3, c18, true, true},
                                             {&am.base, 1, &cm.daa, 6, c6, true, true}};
          kernel::contract_coulomb_4c_hess(am.base, cm.base, omega, ws, w.data(), gm, 3);
          const kernel::Hess4cBlock km{&am.base, 1, &cm.d2, 21, q21, true, true};
          kernel::contract_coulomb_4c_hess(am.base, cm.base, omega, ws, w.data(), &km, 1);
          double scale = 0.0, dev = 0.0;
          auto cmp = [&](const double* x, const double* y, int n) {
            for (int e = 0; e < n; ++e) {
              scale = std::max(scale, std::fabs(y[e]));
              dev = std::max(dev, std::fabs(x[e] - y[e]));
            }
          };
          cmp(n21, r21, 21);
          cmp(n18, r18, 18);
          cmp(n6, r6, 6);
          cmp(m21, k21, 21);
          cmp(c21, r21, 21);
          cmp(c18, r18, 18);
          cmp(c6, r6, 6);
          cmp(q21, k21, 21);
          // the ket block alone equals the same block of the three-block call (one block or several: same values)
          double a21[21];
          const kernel::Hess4cBlock a1{&ab.d2, 21, &cd.base, 1, a21};
          kernel::contract_coulomb_4c_hess(ab.base, cd.base, omega, ws, w.data(), &a1, 1);
          CHECK(std::memcmp(a21, n21, sizeof a21) == 0);
          if (scale > 0.0) worst = std::max(worst, dev / scale);
          ++nq;
        }
      MESSAGE(tag(ang) << " omega " << omega << ": " << nq << " quartets, max |new - old| / max |old| per quartet = "
                       << worst);
      CHECK(worst <= 1e-12);
    }
    // a view whose rows do not match its plain pair is refused
    double o[21];
    const kernel::Hess4cBlock bad{&hp[0].d2, 20, &hp[0].base, 1, o};
    CHECK_THROWS_AS(kernel::contract_coulomb_4c_hess(hp[0].base, hp[0].base, 0.0, ws, o, &bad, 1),
                    std::invalid_argument);
  }
}

TEST_CASE("coulomb_4c_hessian: (aa|ab) quartets on two atoms against a __float128 reference (W53 Q50)") {
  // one raw s function each: a (exponent 1e5) on atom 0, b (0.003) on atom 1; J = (aa|ab), K from D_aa and D_ab.
  // Deriving the atom block from the same-atom blocks loses 2.6e-10 relative. Reference: analytic
  // McMurchie-Davidson second derivatives in __float128.
  auto shell = [](double e, int atom, std::array<double, 3> x) {
    Shell s;
    s.l = 0;
    s.atom = atom;
    s.center = x;
    s.exponents = {e};
    s.coefficients = {1.0};
    return s;
  };
  const Basis orb({shell(0.003, 1, {0.4, -0.3, 1.6}), shell(1e5, 0, {0.0, 0.0, 0.0})}, Angular::Cartesian,
                  Normalization::Raw);
  const std::vector<double> Da = {0.0, 0.0, 0.0, 1.0}, Db = {0.0, 1.0, 1.0, 0.0};
  const std::vector<double> cj = {0.5}, ck = {-0.25};
  const double ref[9] = {-9.49198533181187140e-15, -6.84079644387208129e-18, 3.64842477006511064e-17,
                         -6.84079644387208129e-18, -9.49597579640412991e-15, -2.73631857754883252e-17,
                         3.64842477006511064e-17,  -2.73631857754883252e-17, -9.35516940293442948e-15};
  ExecOptions o;
  o.screening = Screening::off();
  const auto H = coulomb_4c_hessian(orb, Da, Db, cj, ck, o);
  REQUIRE(H.size() == 36);
  for (int x = 0; x < 3; ++x)
    for (int y = 0; y < 3; ++y) {
      CAPTURE(x);
      CAPTURE(y);
      CHECK(std::fabs(H[static_cast<std::size_t>(6 * x + y)] - ref[3 * x + y]) <= 1e-12 * 9.5e-15);
    }
}

TEST_CASE("coulomb_4c_hessian: (aa|ab) with the lone centre in each of the four positions, __float128 (W53 RM1C)") {
  // J alone, one quartet: a (exponent 1e5) on atom 0 as one or two shells a1, a2 with the same function, b (0.003) on
  // atom 1. The driver takes a quartet as (ij|kl), i >= j, k >= l, pair ij >= pair kl, so that the order of the shells
  // sets the position of b; each position has its own line in the driver. Reference as in the test above, times 2.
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
  struct Case {
    std::string name;
    std::vector<Shell> sh;
    std::array<std::size_t, 2> aa, ab;  // the quartet's pairs
  };
  const Case cases[] = {{"(b a|a a)", {a, b}, {0, 0}, {1, 0}},
                        {"(a b|a a)", {a, b, a}, {0, 0}, {2, 1}},
                        {"(a a|b a)", {a, b, a}, {2, 2}, {1, 0}},
                        {"(a a|a b)", {b, a}, {1, 1}, {1, 0}}};
  const double ref[9] = {-1.89839706636237428e-14, -1.36815928877441626e-17, 7.29684954013022128e-17,
                         -1.36815928877441626e-17, -1.89919515928082598e-14, -5.47263715509766504e-17,
                         7.29684954013022128e-17,  -5.47263715509766504e-17, -1.87103388058688590e-14};
  ExecOptions o;
  o.screening = Screening::off();
  for (const Case& k : cases) {
    const Basis orb(k.sh, Angular::Cartesian, Normalization::Raw);
    const std::size_t n = orb.nbf();
    std::vector<double> Da(n * n, 0.0), Db(n * n, 0.0);
    Da[k.aa[0] * n + k.aa[1]] = 1.0;
    Db[k.ab[0] * n + k.ab[1]] = Db[k.ab[1] * n + k.ab[0]] = 1.0;
    const auto H = coulomb_4c_hessian(orb, Da, Db, std::vector<double>{0.5}, std::vector<double>{0.0}, o);
    REQUIRE(H.size() == 36);
    double err = 0.0;
    for (std::size_t p = 0; p < 2; ++p)
      for (std::size_t q = 0; q < 2; ++q)
        for (std::size_t x = 0; x < 3; ++x)
          for (std::size_t y = 0; y < 3; ++y)
            err = std::max(err, std::fabs(H[(3 * p + x) * 6 + 3 * q + y] - (p == q ? 1.0 : -1.0) * ref[3 * x + y]));
    INFO(k.name << ": " << err / 1.9e-14 << " relative");
    CHECK(err <= 1e-12 * 1.9e-14);
  }
}

TEST_CASE("make_hess_pair kHessNeedR2: the rigid-shift view equals AA + AB + BA + BB of the same pair") {
  // every ordered shell pair of the synthetic l <= 3 basis (pairs on one atom, on two atoms and on two atoms at one
  // point), both layouts: r2_xy = AA_xy + AB_xy + AB_yx + BB_xy per primitive pair, Hermite index and row, up to the
  // rounding of the O(mu) terms of the derivative views (moderate exponents here)
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian})
    for (const bool cm : {false, true}) {
      const Basis b = synthetic(ang, 3);
      const std::size_t ns = b.nshell();
      kernel::Workspace ws;
      double worst = 0.0;
      for (std::size_t i = 0; i < ns; ++i)
        for (std::size_t j = 0; j < ns; ++j) {
          kernel::Workspace::Scope sc(ws);
          const unsigned need = kernel::kHessNeedD2 | kernel::kHessNeedR2 | (cm ? kernel::kHessCompMinor : 0u);
          const kernel::HessPair h = kernel::make_hess_pair(b.shell(i), b.shell(j), ang, need, ws);
          const kernel::ShellPairData &r2 = h.r2, &d2 = h.d2;
          REQUIRE(r2.L == d2.L);
          REQUIRE(r2.nherm == d2.nherm);
          REQUIRE(r2.nrows == 6 * h.base.nrows);
          const int nr = h.base.nrows;
          auto at = [&](const kernel::ShellPairData& v, int nc, int k, int hh, int e, int r) {
            const int row = cm ? r * nc + e : e * nr + r;
            const std::size_t kh = static_cast<std::size_t>(k * v.nherm + hh);
            return v.E[kh * static_cast<std::size_t>(v.nrows_pad) + static_cast<std::size_t>(row)];
          };
          double scale = 0.0, dev = 0.0;
          for (int k = 0; k < h.base.nprim; ++k)
            for (int hh = 0; hh < r2.nherm; ++hh)
              for (int e = 0; e < 6; ++e) {
                const int x = kernel::kHessComp[e][0], y = kernel::kHessComp[e][1];
                for (int r = 0; r < nr; ++r) {
                  const double aa = at(d2, 21, k, hh, e, r), bb = at(d2, 21, k, hh, 15 + e, r);
                  const double ab = at(d2, 21, k, hh, 6 + 3 * x + y, r), ba = at(d2, 21, k, hh, 6 + 3 * y + x, r);
                  scale = std::max({scale, std::fabs(aa), std::fabs(ab), std::fabs(bb)});
                  dev = std::max(dev, std::fabs(at(r2, 6, k, hh, e, r) - (aa + ab + ba + bb)));
                }
              }
          if (scale > 0.0) worst = std::max(worst, dev / scale);
        }
      MESSAGE(tag(ang) << (cm ? " component-minor" : " component-major")
                       << ": max |r2 - (AA + AB + BA + BB)| / max |view| = " << worst);
      CHECK(worst <= 1e-14);
    }
}

TEST_CASE("make_hess_pair exponent disparity (W52 Q47): AA + AB + BA + BB of a tight / diffuse pair equals r2") {
  // the derivative factors of the tight centre are built from the diffuse one (hess_bra.cpp, kHessDisparity), so that
  // the sum of the four blocks, which is the rigid shift r2 (no arithmetic), keeps its accuracy relative to |r2|
  // (before: ~ eps x ea / eb ~ 1e-11 for ea / eb = 2e5)
  for (const int la : {0, 1, 2})
    for (const int lb : {0, 1, 2})
      for (const bool tight_first : {true, false}) {
        Shell s0, s1;
        s0.l = la;
        s0.atom = 0;
        s0.center = {0.0, 0.0, 0.0};
        s0.exponents = tight_first ? std::vector<double>{790.0, 3.0} : std::vector<double>{0.0034, 0.3};
        s0.coefficients = {0.7, 0.4};
        s1.l = lb;
        s1.atom = 1;
        s1.center = {0.3, -0.2, 1.1};
        s1.exponents = tight_first ? std::vector<double>{0.0034, 0.3} : std::vector<double>{790.0, 3.0};
        s1.coefficients = {0.5, 0.9};
        const Basis b({s0, s1}, Angular::Cartesian, Normalization::Raw);
        kernel::Workspace ws;
        const kernel::HessPair h = kernel::make_hess_pair(
            b.shell(0), b.shell(1), Angular::Cartesian, kernel::kHessNeedD2 | kernel::kHessNeedR2, ws);
        const int nr = h.base.nrows;
        auto at = [&](const kernel::ShellPairData& v, int nc, int k, int hh, int e, int r) {
          return v.E[static_cast<std::size_t>(k * v.nherm + hh) * static_cast<std::size_t>(v.nrows_pad) +
                     static_cast<std::size_t>(e * nr + r)];
        };
        double scale = 0.0, dev = 0.0;
        for (int k = 0; k < h.base.nprim; ++k)
          for (int hh = 0; hh < h.r2.nherm; ++hh)
            for (int e = 0; e < 6; ++e) {
              const int x = kernel::kHessComp[e][0], y = kernel::kHessComp[e][1];
              for (int r = 0; r < nr; ++r) {
                const double sum = at(h.d2, 21, k, hh, e, r) + at(h.d2, 21, k, hh, 6 + 3 * x + y, r) +
                                   at(h.d2, 21, k, hh, 6 + 3 * y + x, r) + at(h.d2, 21, k, hh, 15 + e, r);
                const double r2 = at(h.r2, 6, k, hh, e, r);
                scale = std::max(scale, std::fabs(r2));
                dev = std::max(dev, std::fabs(r2 - sum));
              }
            }
        CAPTURE(la);
        CAPTURE(lb);
        CAPTURE(tight_first);
        CHECK(dev <= 1e-14 * scale);
      }
}

namespace {

// W52 G2 / Q36 reproducers: one primitive shell on each of two atoms (atom 0 at the origin, atom 1 at (0, 0, R)),
// Cartesian, Normalization::Raw, screening off; exponent ratio a / b up to 1e6. References: mpmath (70 digits,
// central differences of the exact (ab|cd), audit/w52/q35 q35fam.ref_hess), the upper triangle of the 6 x 6 Hessian.
struct G2Entry {
  int m, n;
  double x;
};
struct G2Case {
  const char* name;
  int la, lb;
  double a, b, R, cj, ck;
  std::vector<G2Entry> Da, Db;
  std::vector<std::size_t> pos;
  std::vector<double> ref;
};
const std::vector<G2Case> kG2Cases = {
    {"l00 a/b 1e+02 R 2", 0, 0, 100.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.41419973047941579e-04, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.41419973047941579e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41419973047941579e-04, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.41419973047941579e-04, 0.00000000000000000e+00, -4.71730217729154379e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.71730217729154379e-04, 2.41419973047941579e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41419973047941579e-04, 0.00000000000000000e+00,
      -4.71730217729154379e-04}},
    {"l00 a/b 1e+04 R 2", 0, 0, 10000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.41956654868678520e-07, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.41956654868678520e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41956654868678520e-07, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.41956654868678520e-07, 0.00000000000000000e+00, -4.79696280364378320e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.79696280364378320e-07, 2.41956654868678520e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41956654868678520e-07, 0.00000000000000000e+00,
      -4.79696280364378320e-07}},
    {"l00 a/b 1e+06 R 2", 0, 0, 1000000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.41961792268023435e-10, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.41961792268023435e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41961792268023435e-10, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.41961792268023435e-10, 0.00000000000000000e+00, -4.79773333219356065e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.79773333219356065e-10, 2.41961792268023435e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.41961792268023435e-10, 0.00000000000000000e+00,
      -4.79773333219356065e-10}},
    {"l11 a/b 1e+02 R 2", 1, 1, 100.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.57290691695460969e-07, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.57290691695460969e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.58735186191397530e-07, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.58735186191397530e-07, 0.00000000000000000e+00, -4.57837137148127765e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.57837137148127765e-07, 2.57290691695460969e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.58735186191397530e-07, 0.00000000000000000e+00,
      -4.57837137148127765e-07}},
    {"l11 a/b 1e+04 R 2", 1, 1, 10000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.61361998067244306e-12, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.61361998067244306e-12,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.61377485349371975e-12, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.61377485349371975e-12, 0.00000000000000000e+00, -4.81077463501032526e-12,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.81077463501032526e-12, 2.61361998067244306e-12,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.61377485349371975e-12, 0.00000000000000000e+00,
      -4.81077463501032526e-12}},
    {"l11 a/b 1e+06 R 2", 1, 1, 1000000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {{0, 5, 1.0}, {5, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {2.61403490793138490e-17, 0.00000000000000000e+00, 0.00000000000000000e+00, -2.61403490793138490e-17,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.61403645768677463e-17, 0.00000000000000000e+00,
      0.00000000000000000e+00, -2.61403645768677463e-17, 0.00000000000000000e+00, -4.81309704054255804e-17,
      0.00000000000000000e+00, 0.00000000000000000e+00, 4.81309704054255804e-17, 2.61403490793138490e-17,
      0.00000000000000000e+00, 0.00000000000000000e+00, 2.61403645768677463e-17, 0.00000000000000000e+00,
      -4.81309704054255804e-17}},
    {"l01 a/b 1e+02 R 2", 0, 1, 100.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {1.02435502874066177e-04, 0.00000000000000000e+00, 0.00000000000000000e+00, -1.02435502874066177e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.02435502874066177e-04, 0.00000000000000000e+00,
      0.00000000000000000e+00, -1.02435502874066177e-04, 0.00000000000000000e+00, -1.69198189868370743e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.69198189868370743e-04, 1.02435502874066177e-04,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.02435502874066177e-04, 0.00000000000000000e+00,
      -1.69198189868370743e-04}},
    {"l01 a/b 1e+04 R 2", 0, 1, 10000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {1.04540810941829852e-07, 0.00000000000000000e+00, 0.00000000000000000e+00, -1.04540810941829852e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.04540810941829852e-07, 0.00000000000000000e+00,
      0.00000000000000000e+00, -1.04540810941829852e-07, 0.00000000000000000e+00, -1.92293974350418642e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.92293974350418642e-07, 1.04540810941829852e-07,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.04540810941829852e-07, 0.00000000000000000e+00,
      -1.92293974350418642e-07}},
    {"l01 a/b 1e+06 R 2", 0, 1, 1000000.0, 1.0, 2.0, 0.5, -0.25,
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {{0, 3, 1.0}, {3, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {1.04561356515913679e-10, 0.00000000000000000e+00, 0.00000000000000000e+00, -1.04561356515913679e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.04561356515913679e-10, 0.00000000000000000e+00,
      0.00000000000000000e+00, -1.04561356515913679e-10, 0.00000000000000000e+00, -1.92522511752799478e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.92522511752799478e-10, 1.04561356515913679e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, 1.04561356515913679e-10, 0.00000000000000000e+00,
      -1.92522511752799478e-10}},
    {"l00 a/b 1e+04 R 0.2", 0, 0, 10000.0, 1.0, 0.2, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {3.91659354020582623e-06, 0.00000000000000000e+00, 0.00000000000000000e+00, -3.91659354020582623e-06,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.91659354020582623e-06, 0.00000000000000000e+00,
      0.00000000000000000e+00, -3.91659354020582623e-06, 0.00000000000000000e+00, 3.54497572654083496e-06,
      0.00000000000000000e+00, 0.00000000000000000e+00, -3.54497572654083496e-06, 3.91659354020582623e-06,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.91659354020582623e-06, 0.00000000000000000e+00,
      3.54497572654083496e-06}},
    {"l00 a/b 1e+06 R 0.2", 0, 0, 1000000.0, 1.0, 0.2, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {3.93071941016329900e-09, 0.00000000000000000e+00, 0.00000000000000000e+00, -3.93071941016329900e-09,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.93071941016329900e-09, 0.00000000000000000e+00,
      0.00000000000000000e+00, -3.93071941016329900e-09, 0.00000000000000000e+00, 3.55684168099105536e-09,
      0.00000000000000000e+00, 0.00000000000000000e+00, -3.55684168099105536e-09, 3.93071941016329900e-09,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.93071941016329900e-09, 0.00000000000000000e+00,
      3.55684168099105536e-09}},
    {"l00 a/b 1e+06 R 4", 0, 0, 1000000.0, 1.0, 4.0, 0.5, -0.25,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {3.02795670706028055e-11, 0.00000000000000000e+00, 0.00000000000000000e+00, -3.02795670706028055e-11,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.02795670706028055e-11, 0.00000000000000000e+00,
      0.00000000000000000e+00, -3.02795670706028055e-11, 0.00000000000000000e+00, -6.05591341410488345e-11,
      0.00000000000000000e+00, 0.00000000000000000e+00, 6.05591341410488345e-11, 3.02795670706028055e-11,
      0.00000000000000000e+00, 0.00000000000000000e+00, 3.02795670706028055e-11, 0.00000000000000000e+00,
      -6.05591341410488345e-11}},
    {"l00 a/b 1e+06 R 2 J (aa|bb) only", 0, 0, 1000000.0, 1.0, 2.0, 1.0, 0.0,
     {{0, 0, 1.0}},
     {{1, 1, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {-4.83923684126343207e-10, 0.00000000000000000e+00, 0.00000000000000000e+00, 4.83923684126343207e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, -4.83923684126343207e-10, 0.00000000000000000e+00,
      0.00000000000000000e+00, 4.83923684126343207e-10, 0.00000000000000000e+00, 9.59548160291564140e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, -9.59548160291564140e-10, -4.83923684126343207e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, -4.83923684126343207e-10, 0.00000000000000000e+00,
      9.59548160291564140e-10}},
    {"l00 a/b 1e+06 R 2 K cross only", 0, 0, 1000000.0, 1.0, 2.0, 0.0, 1.0,
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {{0, 1, 1.0}, {1, 0, 1.0}},
     {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17, 21, 22, 23, 28, 29, 35},
     {-9.67847434646217304e-10, 0.00000000000000000e+00, 0.00000000000000000e+00, 9.67847434646217304e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, -9.67847434646217304e-10, 0.00000000000000000e+00,
      0.00000000000000000e+00, 9.67847434646217304e-10, 0.00000000000000000e+00, 1.91909731648502934e-09,
      0.00000000000000000e+00, 0.00000000000000000e+00, -1.91909731648502934e-09, -9.67847434646217304e-10,
      0.00000000000000000e+00, 0.00000000000000000e+00, -9.67847434646217304e-10, 0.00000000000000000e+00,
      1.91909731648502934e-09}},

};

}  // namespace

TEST_CASE("coulomb_4c_hessian with exponent disparity (W52 G2): pairs on one atom vs mpmath, <= 1e-14 of max|H|") {
  // Before Q36 the quartets with both pairs on one atom each ((aa|bb)) summed CC + 2 CD + DD of the tight pair, whose
  // O(mu) terms cancel only in exact arithmetic: 2.7e-10 (s-s), 7.4e-10 (p-p), 5.3e-10 (s-p) at a / b = 1e6. With the
  // rigid-shift view (kHessNeedR2) the measured error is <= 1e-15 in every case.
  for (const G2Case& c : kG2Cases) {
    std::vector<Shell> sh(2);
    sh[0].l = c.la;
    sh[0].center = {0.0, 0.0, 0.0};
    sh[0].exponents = {c.a};
    sh[0].coefficients = {1.0};
    sh[0].atom = 0;
    sh[1].l = c.lb;
    sh[1].center = {0.0, 0.0, c.R};
    sh[1].exponents = {c.b};
    sh[1].coefficients = {1.0};
    sh[1].atom = 1;
    const Basis b(sh, Angular::Cartesian, Normalization::Raw);
    const std::size_t n = b.nbf();
    Vec Da(n * n, 0.0), Db(n * n, 0.0);
    for (const G2Entry& e : c.Da) Da[static_cast<std::size_t>(e.m) * n + static_cast<std::size_t>(e.n)] = e.x;
    for (const G2Entry& e : c.Db) Db[static_cast<std::size_t>(e.m) * n + static_cast<std::size_t>(e.n)] = e.x;
    const Vec cj{c.cj}, ck{c.ck};
    const Vec H = coulomb_4c_hessian(b, Da, Db, cj, ck, opts(1, 0.0, false));
    REQUIRE(H.size() == 36);
    double err = 0.0, mx = 0.0;
    for (std::size_t k = 0; k < c.pos.size(); ++k) {
      err = std::max(err, std::fabs(H[c.pos[k]] - c.ref[k]));
      mx = std::max(mx, std::fabs(c.ref[k]));
    }
    const Vec H3 = coulomb_4c_hessian(b, Da, Db, cj, ck, opts(3, 0.0, false));
    MESSAGE(std::string(c.name) << ": max |H - H_ref| / max |H_ref| = " << err / mx << ", row-sum residual "
                   << translation_residual(H, 2) / mx << " rel");
    CHECK(mx > 0.0);
    CHECK(err <= 1e-14 * mx);
    CHECK(translation_residual(H, 2) <= 1e-14 * mx);
    CHECK(max_asymmetry(H, 2) == 0.0);
    CHECK(std::memcmp(H.data(), H3.data(), H.size() * sizeof(double)) == 0);
  }
}

TEST_CASE("coulomb_4c_hessian vs 5-point FD of coulomb_4c_gradient: water def2-SVP, J / K / J+K, omega 0 / +-0.3") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    for (const Kind k : {Kind::J, Kind::K, Kind::JK}) {
      const Terms t = make_terms(b, k, 11);
      for (const double omega : {0.0, 0.3, -0.3})
        check_fd("water/SVP " + tag(ang) + " " + t.label + " omega " + std::to_string(omega), fd_check(b, t, omega));
    }
  }
}

TEST_CASE("coulomb_4c_hessian vs 5-point FD: synthetic contracted l <= 3, coincident atoms, several shells per atom") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = synthetic(ang, 3);
    REQUIRE(b.max_l() == 3);
    const Terms t = make_terms(b, Kind::JK, 21);
    // spherical: 1/r and erfc, Cartesian: erf (l <= 4 with all three in both: the "long:" case)
    for (const double omega : ang == Angular::Spherical ? std::vector<double>{0.0, -0.3} : std::vector<double>{0.3})
      check_fd("synthetic l<=3 " + tag(ang) + " J+K omega " + std::to_string(omega), fd_check(b, t, omega));
  }
}

TEST_CASE("coulomb_4c_hessian vs the contraction of the (ab|cd) second-derivative blocks (every ordered quartet)") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = synthetic(ang, 2);
    for (const Kind k : {Kind::J, Kind::K, Kind::JK})
      for (const double omega : {0.0, -0.3}) {
        const Terms t = make_terms(b, k, 31);
        const Vec H = hessian(b, t, opts(0, omega));
        const Vec R = hessian_from_blocks(b, t, omega);
        const double d = max_abs_diff(H, R), s = max_abs(R);
        MESSAGE("synthetic l<=2 " << tag(ang) << " " << t.label << " omega " << omega << ": max|H - H_blocks| = " << d
                                  << " (" << d / s << " rel)");
        CHECK(s > 0.0);
        CHECK(d <= 1e-11 * s);
      }
  }
}

TEST_CASE("coulomb_4c_hessian: bit-identical for 1, 3 and 8 threads; overloads; symmetry; invariance") {
  const auto atoms = ammonia();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    const int natom = static_cast<int>(atoms.size());
    const Terms t = make_terms(b, Kind::JK, 41);
    for (const double omega : {0.0, -0.3}) {
      const Vec h1 = hessian(b, t, opts(1, omega));
      const Vec h3 = hessian(b, t, opts(3, omega));
      const Vec h8 = hessian(b, t, opts(8, omega));
      CHECK(bit_equal(h1, h3));
      CHECK(bit_equal(h1, h8));
      REQUIRE(h1.size() == 9 * atoms.size() * atoms.size());
      Vec p(h1.size(), 7.0);  // overwritten
      coulomb_4c_hessian(b, t.nterm, t.Da.data(), t.Db.data(), t.cj.data(), t.ck.data(), natom, p.data(),
                         opts(3, omega));
      CHECK(bit_equal(h1, p));
      CHECK(max_asymmetry(h1, natom) == 0.0);
      const double resid = translation_residual(h1, natom);
      MESSAGE("ammonia " << tag(ang) << " omega " << omega << ": row-sum residual " << resid / max_abs(h1) << " rel");
      CHECK(resid <= 1e-12 * max_abs(h1));
      // the transposed densities give the same Hessian up to rounding (only the symmetric parts enter)
      Terms tt = t;
      const std::size_t n = b.nbf(), n2 = n * n;
      for (std::size_t k = 0; k < t.nterm; ++k)
        for (std::size_t i = 0; i < n; ++i)
          for (std::size_t j = 0; j < n; ++j) {
            tt.Da[k * n2 + j * n + i] = t.Da[k * n2 + i * n + j];
            tt.Db[k * n2 + j * n + i] = t.Db[k * n2 + i * n + j];
          }
      CHECK(max_abs_diff(h1, hessian(b, tt, opts(1, omega))) <= 1e-13 * max_abs(h1));
    }
  }
}

TEST_CASE("coulomb_4c_hessian buffer_bytes: streamed views bit-identical to resident for every cap and thread count") {
  // water dimer def2-SVP: 300 shell pairs > 128 chunks, so chunks hold several rows and small caps split them;
  // synthetic Cartesian l <= 3 with coincident atoms: pairs on one atom (other view sets) as bra and as ket
  struct Case {
    std::string label;
    Basis b;
    double omega;
    Screening s;
    std::vector<double> caps;  // fractions of the resident views
    std::vector<int> threads;
  };
  std::vector<Case> cases;
  cases.push_back({"water dimer SVP default screening", load_basis(water_dimer_far(), "def2-svp"), 0.0, Screening{},
                   {0.999, 0.5, 0.25, 0.05, 0.0}, {1, 3, 8}});
  cases.push_back({"water dimer SVP screening off", load_basis(water_dimer_far(), "def2-svp"), 0.0, Screening::off(),
                   {0.25, 0.0}, {1, 8}});
  cases.push_back({"synthetic cart l<=3 erfc", synthetic(Angular::Cartesian, 3), -0.3, thr(1e-10), {0.0}, {3}});
  for (const Case& c : cases) {
    const Terms t = make_terms(c.b, Kind::JK, 61);
    const Run r0 = run(c.b, t, sopts(3, c.omega, c.s));  // default buffer_bytes: resident
    REQUIRE(!r0.n.streamed);
    CHECK(r0.n.held_doubles == r0.n.pair_doubles);
    const std::size_t all = r0.n.pair_doubles * sizeof(double);
    bool split = false;
    for (const double f : c.caps)
      for (const int nt : c.threads) {
        ExecOptions o = sopts(nt, c.omega, c.s);
        o.buffer_bytes = static_cast<std::size_t>(f * static_cast<double>(all));
        const Run r = run(c.b, t, o);
        CAPTURE(c.label);
        CAPTURE(f);
        CAPTURE(nt);
        CHECK(r.n.streamed);
        CHECK(bit_equal(r.H, r0.H));
        CHECK(r.n.computed == r0.n.computed);
        CHECK(r.n.pair_doubles == r0.n.pair_doubles);  // the planned sizes are those of the built views
        CHECK(r.n.held_doubles <= std::max(o.buffer_bytes / sizeof(double), r.n.floor_doubles));
        if (o.buffer_bytes / sizeof(double) >= r.n.floor_doubles) CHECK(r.n.held_doubles <= o.buffer_bytes / sizeof(double));
        split = split || r.n.split_chunks > 0;
        if (nt == c.threads.back())
          MESSAGE(c.label << " cap " << f << " of " << all / 1024 << " KiB: held " << r.n.held_doubles * 8 / 1024
                          << " KiB (floor " << r.n.floor_doubles * 8 / 1024 << " KiB), " << r.n.split_chunks
                          << " split chunks");
      }
    CHECK(split);
  }
}

TEST_CASE("coulomb_4c_hessian screening off: one computation for every way of switching it off") {
  const auto atoms = water_dimer_far();
  const Basis b = load_basis(atoms, "def2-svp");
  const Terms t = make_terms(b, Kind::JK, 51);
  for (const double omega : {0.0, -0.3}) {
    const Run off = run(b, t, sopts(0, omega, Screening::off()));
    CHECK(off.n.visited > 0);
    CHECK(off.n.computed == off.n.visited);
    Screening dis = thr(1e-3);
    dis.enabled = false;
    for (const Screening s : {thr(0.0), thr(-1.0), thr(std::numeric_limits<double>::infinity()), dis}) {
      const Run r = run(b, t, sopts(0, omega, s));
      CHECK(bit_equal(r.H, off.H));
      CHECK(r.n.computed == off.n.visited);
    }
    CHECK(bit_equal(hessian(b, t, sopts(3, omega, Screening::off())), off.H));
    // a NaN threshold with screening enabled is an argument error (as coulomb_4c_gradient)
    CHECK_THROWS_AS(run(b, t, sopts(0, omega, thr(std::numeric_limits<double>::quiet_NaN()))), std::invalid_argument);
  }
}

TEST_CASE("coulomb_4c_hessian screening: error <= skipped x tau, threads bit-identical, exact symmetry") {
  const auto atoms = water_dimer_far();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "def2-svp", ang);
    const int na = static_cast<int>(atoms.size());
    // realistic density decay: the core-Hamiltonian density (J + K, RHF weights) and a K-only term
    Terms t;
    t.nterm = 1;
    t.Da = core_density(b, atoms);
    t.Db = t.Da;
    t.cj = {0.5};
    t.ck = {-0.25};
    t.label = "RHF";
    for (const double omega : {0.0, -0.3}) {
      const Run off = run(b, t, sopts(1, omega, Screening::off()));
      const double hmax = max_abs(off.H);
      std::size_t last_skip = 0;
      for (const double tau : {Screening{}.threshold, 1e-10, 1e-7, 1e-4}) {
        const Run s1 = run(b, t, sopts(1, omega, thr(tau)));
        const Run s3 = run(b, t, sopts(3, omega, thr(tau)));
        const Run s8 = run(b, t, sopts(8, omega, thr(tau)));
        CHECK(bit_equal(s1.H, s3.H));
        CHECK(bit_equal(s1.H, s8.H));
        CHECK(s1.n.visited == off.n.visited);
        CHECK(s1.n.computed == s8.n.computed);
        CHECK(max_asymmetry(s1.H, na) == 0.0);
        const std::size_t skip = s1.n.visited - s1.n.computed;
        CHECK(skip >= last_skip);
        last_skip = skip;
        const double err = max_abs_diff(s1.H, off.H);
        CHECK(err <= static_cast<double>(skip) * tau + 1e-13 * hmax);
        MESSAGE("water dimer " << tag(ang) << " omega " << omega << " tau " << tau << ": skipped "
                               << 100.0 * static_cast<double>(skip) / static_cast<double>(s1.n.visited) << " % of "
                               << s1.n.visited << " quartets, max|H - H_off| = " << err << " = " << err / tau
                               << " tau (max|H| " << hmax << ")");
      }
      CHECK(last_skip > 0);
    }
  }
}

TEST_CASE("coulomb_4c_hessian screening: the bound of one quartet is never below its largest element") {
  std::mt19937_64 rng(20261216);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  double tmin = 1e300, tmax = 0.0;
  int nq = 0;
  for (int trial = 0; trial < 8; ++trial) {
    const Angular ang = trial % 2 == 0 ? Angular::Spherical : Angular::Cartesian;
    const double omega = trial % 3 == 0 ? 0.0 : (trial % 3 == 1 ? 0.3 : -0.3);
    const int geom = trial % 4;  // 0: four atoms, 1: bra on one atom, 2: ket on one atom, 3: shells 0 and 2 on one atom
    std::array<double, 3> pos[4];
    for (int a = 0; a < 4; ++a) {
      const double r = a == 0 ? 0.0 : 0.5 + 5.0 * u(rng);
      const double ct = 2.0 * u(rng) - 1.0, ph = 6.283185307179586 * u(rng), st = std::sqrt(1.0 - ct * ct);
      pos[a] = {r * st * std::cos(ph), r * st * std::sin(ph), r * ct};
    }
    std::vector<Shell> sh;
    for (int s = 0; s < 4; ++s) {
      Shell x = random_shell(rng, ShellSpec{static_cast<int>(u(rng) * 4) % 4, 1 + static_cast<int>(u(rng) * 3) % 3,
                                            1 + static_cast<int>(u(rng) * 2) % 2});
      int a = s;
      if (geom == 1 && s == 1) a = 0;
      if (geom == 2 && s == 3) a = 2;
      if (geom == 3 && s == 2) a = 0;
      x.atom = a;
      x.center = pos[a];
      sh.push_back(x);
    }
    const Basis b(sh, ang);
    const std::size_t n = b.nbf();
    // J only, Da in block (1, 0), Db in block (3, 2): the single quartet (10|32) has a weight
    Terms t;
    t.nterm = 1;
    t.Da.assign(n * n, 0.0);
    t.Db.assign(n * n, 0.0);
    t.cj = {1.0};
    auto fill = [&](Vec& D, std::size_t i, std::size_t j, unsigned seed) {
      const ShellView p = b.shell(i), q = b.shell(j);
      const Vec r = random_vector(static_cast<std::size_t>(p.nfunc * q.nfunc), seed);
      for (int x = 0; x < p.nfunc; ++x)
        for (int y = 0; y < q.nfunc; ++y)
          D[(p.offset + static_cast<std::size_t>(x)) * n + q.offset + static_cast<std::size_t>(y)] =
              r[static_cast<std::size_t>(x * q.nfunc + y)];
    };
    fill(t.Da, 1, 0, 100 + static_cast<unsigned>(trial));
    fill(t.Db, 3, 2, 200 + static_cast<unsigned>(trial));
    const Run off = run(b, t, sopts(1, omega, Screening::off()));
    const double hmax = max_abs(off.H);
    if (hmax == 0.0) continue;
    // with any positive threshold only the weighted quartet can be computed
    REQUIRE(run(b, t, sopts(1, omega, thr(1e-300))).n.computed == 1);
    // rigorous: at tau = max|H| the quartet is kept
    CHECK(run(b, t, sopts(1, omega, thr(hmax))).n.computed == 1);
    double lo = hmax, hi = hmax;
    // bracket the bound within a factor 1e3, then 6 bisection steps in log scale (factor 1.12)
    while (run(b, t, sopts(1, omega, thr(hi))).n.computed == 1) hi *= 1e3;
    lo = std::max(lo, hi * 1e-3);
    for (int it = 0; it < 6; ++it) {
      const double mid = std::sqrt(lo * hi);
      (run(b, t, sopts(1, omega, thr(mid))).n.computed == 1 ? lo : hi) = mid;
    }
    tmin = std::min(tmin, hmax / lo);
    tmax = std::max(tmax, hmax / lo);
    ++nq;
  }
  MESSAGE(nq << " single quartets: max|H| / bound in [" << tmin << ", " << tmax << "]");
  CHECK(nq >= 6);
  CHECK(tmax <= 1.0);
}

TEST_CASE("coulomb_4c_hessian screening: Cartesian l = 5, 6 isolated quartets obey the per-quartet tau contract") {
  // One quartet of single-primitive Cartesian shells (only it carries a density weight). Skipping it costs exactly
  // max|H_off| <= tau; keeping it must reproduce the unscreened Hessian bit for bit.
  std::mt19937_64 rng(20261217);
  bite::testing::uniform_real_distribution<double> u(0.0, 1.0);
  int ncase = 0, nskipped = 0, nkept = 0;
  double worst = 0.0;  // max over skipped runs of err / tau
  for (int trial = 0; trial < 4; ++trial) {
    const double omega = trial % 2 == 0 ? 0.0 : 0.3;
    const bool ktype = trial >= 2;
    std::array<double, 3> pos[4];
    for (int a = 0; a < 4; ++a) {
      const double r = a == 0 ? 0.0 : 0.5 + 3.0 * u(rng);
      const double ct = 2.0 * u(rng) - 1.0, ph = 6.283185307179586 * u(rng), st = std::sqrt(1.0 - ct * ct);
      pos[a] = {r * st * std::cos(ph), r * st * std::sin(ph), r * ct};
    }
    std::vector<Shell> sh;
    for (int s = 0; s < 4; ++s) {
      static const int kl[4][4] = {{6, 5, 0, 1}, {5, 6, 1, 0}, {6, 6, 0, 0}, {5, 5, 0, 1}};  // bra high, ket low (cost)
      Shell x = random_shell(rng, ShellSpec{kl[trial][s], 1, 1});
      x.atom = s;
      x.center = pos[s];
      sh.push_back(x);
    }
    const Basis b(sh, Angular::Cartesian);
    const std::size_t n = b.nbf();
    Terms t;
    t.nterm = 1;
    t.Da.assign(n * n, 0.0);
    t.Db.assign(n * n, 0.0);
    // J: Da on (1,0), Db on (3,2); K: Da on (1,3), Db on (0,2)  (quartet (10|32) either way)
    (ktype ? t.ck : t.cj) = {1.0};
    auto fill = [&](Vec& D, std::size_t i, std::size_t j, unsigned seed) {
      const ShellView p = b.shell(i), q = b.shell(j);
      const Vec r = random_vector(static_cast<std::size_t>(p.nfunc * q.nfunc), seed);
      for (int x = 0; x < p.nfunc; ++x)
        for (int y = 0; y < q.nfunc; ++y)
          D[(p.offset + static_cast<std::size_t>(x)) * n + q.offset + static_cast<std::size_t>(y)] =
              r[static_cast<std::size_t>(x * q.nfunc + y)];
    };
    fill(t.Da, 1, ktype ? 3 : 0, 300 + static_cast<unsigned>(trial));
    fill(t.Db, ktype ? 0 : 3, 2, 400 + static_cast<unsigned>(trial));
    // reference: tau = 1e-300 computes exactly the weighted quartets (the unweighted ones contribute nothing), so the
    // other 54 quartets of l 5/6 shells are not computed (the full unscreened run would cost minutes)
    const Run off = run(b, t, sopts(1, omega, thr(1e-300)));
    const double hmax = max_abs(off.H);
    REQUIRE(hmax > 0.0);
    ++ncase;
    // descending tau from far above max|H| (skipping is cheap) down to 0.1 max|H|: a skipped quartet costs
    // max|H|, which must be <= tau; the first kept run (the expensive one) ends the ladder and is bit-identical
    bool kept = false;
    for (const double f : {1e30, 1e24, 1e18, 1e12, 1e8, 1e4, 1e2, 10.0, 1.0, 0.1}) {
      const double tau = f * hmax;
      const Run s = run(b, t, sopts(1, omega, thr(tau)));
      if (s.n.computed == 0) {
        ++nskipped;
        const double err = max_abs_diff(s.H, off.H);
        worst = std::max(worst, err / tau);
        CHECK(err <= tau);
      } else {
        ++nkept;
        CHECK(max_abs_diff(s.H, off.H) == 0.0);
        CHECK(f >= 1.0);  // rigorous: at tau = max|H| the quartet is kept
        kept = true;
        break;
      }
    }
    CHECK(kept);
  }
  MESSAGE(ncase << " Cartesian l 5/6 quartets: " << nskipped << " skipped runs (max err/tau " << worst << "), "
                << nkept << " kept runs");
  CHECK(nskipped >= 4);
  CHECK(nkept == ncase);
  CHECK(worst <= 1.0);
}

TEST_CASE("coulomb_4c_hessian: extra atoms without shells get zero rows; argument checks") {
  const auto atoms = water();
  const Basis b = load_basis(atoms, "def2-svp");
  const std::size_t n = b.nbf(), n2 = n * n;
  const Terms t = make_terms(b, Kind::JK, 61);
  const Vec h3 = hessian(b, t, {});
  Vec h5(15 * 15, 1.0);
  coulomb_4c_hessian(b, 2, t.Da.data(), t.Db.data(), t.cj.data(), t.ck.data(), 5, h5.data());
  for (std::size_t r = 0; r < 15; ++r)
    for (std::size_t c = 0; c < 15; ++c) CHECK(h5[r * 15 + c] == (r < 9 && c < 9 ? h3[r * 9 + c] : 0.0));
  Vec out(81);
  const double* Da = t.Da.data();
  const double* Db = t.Db.data();
  const double* cj = t.cj.data();
  const double* ck = t.ck.data();
  CHECK_THROWS_AS(coulomb_4c_hessian(b, 2, Da, Db, cj, ck, 2, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, 2, nullptr, Db, cj, ck, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, 2, Da, nullptr, cj, ck, 3, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, 2, Da, Db, cj, ck, 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, Vec(2 * n2 - 1), t.Db, t.cj, t.ck), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, t.Da, Vec(n2), t.cj, t.ck), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, t.Da, t.Db, Vec(3), t.ck), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_4c_hessian(b, t.Da, t.Db, t.cj, Vec(1)), std::invalid_argument);
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e101}) {
    CHECK_THROWS_AS(hessian(b, t, opts(1, bad)), std::invalid_argument);
    CHECK_THROWS_AS(coulomb_4c_hessian(b, 2, Da, Db, t.cj.data(), t.ck.data(), 3, out.data(), opts(1, bad)),
                    std::invalid_argument);
  }
  std::vector<Shell> sh(b.input_shells().begin(), b.input_shells().end());
  sh[1].atom = -1;
  CHECK_THROWS_AS(hessian(Basis(sh, Angular::Spherical), t, {}), std::invalid_argument);
  // l = 9 is beyond the Hessian limit (l <= 8)
  std::vector<Shell> hi = {Shell{9, {0, 0, 0}, {1.0}, {1.0}, 1, 0}, Shell{0, {1, 0, 0}, {1.0}, {1.0}, 1, 1}};
  const Basis bh(hi, Angular::Spherical);
  const Vec Dh(bh.nbf() * bh.nbf(), 1.0);
  CHECK_THROWS_AS(coulomb_4c_hessian(bh, Dh, Dh, Vec{1.0}, Vec{}), std::invalid_argument);
  // no weights or no terms: zero Hessian (overwritten)
  Vec z(81, 3.0);
  coulomb_4c_hessian(b, 2, Da, Db, nullptr, nullptr, 3, z.data());
  CHECK(max_abs(z) == 0.0);
  z.assign(81, 3.0);
  coulomb_4c_hessian(b, 0, nullptr, nullptr, t.cj.data(), t.ck.data(), 3, z.data());
  CHECK(max_abs(z) == 0.0);
  CHECK(max_abs(coulomb_4c_hessian(b, Vec(n2, 0.0), Vec(n2, 0.0), Vec{1.0}, Vec{1.0})) == 0.0);
  // all shells on one atom: zero Hessian
  std::vector<Shell> one(b.input_shells().begin(), b.input_shells().end());
  for (Shell& s : one) s.atom = 0;
  const Basis b1(one, Angular::Spherical);
  CHECK(max_abs(hessian(b1, t, {})) == 0.0);
}

TEST_CASE("C ABI bite_coulomb_4c_hessian mirrors the C++ API") {
  const auto atoms = water();
  const std::filesystem::path dir = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* hb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&hb, (dir / "def2-svp.gbs").string().c_str(), 3, Z.data(), xyz.data(), 1,
                                     BITE_NORM_UNIT) == 0);
  const Basis b = load_basis(atoms, "def2-svp");
  const std::size_t n = b.nbf();
  const Terms t = make_terms(b, Kind::JK, 71);
  const int64_t nd = static_cast<int64_t>(2 * n * n);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.omega = -0.3;
  o.nthreads = 3;
  Vec h(81);
  CHECK(bite_coulomb_4c_hessian(hb, nullptr, 3, 2, t.Da.data(), nd, t.Db.data(), nd, t.cj.data(), 2, t.ck.data(), 2,
                                h.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(h, hessian(b, t, opts(1, -0.3))));
  CHECK(bite_coulomb_4c_hessian(hb, nullptr, 3, 2, t.Da.data(), nd, t.Db.data(), nd, t.cj.data(), 2, t.ck.data(), 2,
                                h.data(), 80, &o) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_4c_hessian(hb, nullptr, 3, 2, t.Da.data(), nd - 1, t.Db.data(), nd, t.cj.data(), 2, t.ck.data(),
                                2, h.data(), 81, &o) != BITE_OK);
  CHECK(bite_coulomb_4c_hessian(hb, nullptr, 3, 2, t.Da.data(), nd, t.Db.data(), nd, t.cj.data(), 1, t.ck.data(), 2,
                                h.data(), 81, &o) != BITE_OK);
  // J only through NULL ck
  Vec hj(81);
  CHECK(bite_coulomb_4c_hessian(hb, nullptr, 3, 2, t.Da.data(), nd, t.Db.data(), nd, t.cj.data(), 2, nullptr, 0,
                                hj.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(hj, coulomb_4c_hessian(b, t.Da, t.Db, t.cj, Vec{}, opts(1, -0.3))));
  // explicit shell atoms: everything on atom 0 of a 2-atom system -> zero Hessian
  std::vector<int64_t> sa(b.nshell(), 0);
  Vec h2(36, 1.0);
  CHECK(bite_coulomb_4c_hessian(hb, sa.data(), 2, 2, t.Da.data(), nd, t.Db.data(), nd, t.cj.data(), 2, t.ck.data(), 2,
                                h2.data(), 36, nullptr) == BITE_OK);
  CHECK(max_abs(h2) == 0.0);
  bite_basis_destroy(hb);
}

TEST_CASE("long: coulomb_4c_hessian vs FD, water cc-pVTZ (s-f) and synthetic l <= 4, J / K / J+K" * doctest::skip()) {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis b = load_basis(atoms, "cc-pvtz", ang);
    for (const Kind k : {Kind::J, Kind::K, Kind::JK})
      for (const double omega : {0.0, 0.3, -0.3})
        check_fd("water/cc-pVTZ " + tag(ang) + " " + make_terms(b, k, 81).label + " omega " + std::to_string(omega),
                 fd_check(b, make_terms(b, k, 81), omega));
    const Basis s = synthetic(ang, 4);
    REQUIRE(s.max_l() == 4);
    for (const double omega : {0.0, 0.3, -0.3})
      check_fd("synthetic l<=4 " + tag(ang) + " J+K omega " + std::to_string(omega),
               fd_check(s, make_terms(s, Kind::JK, 82), omega));
  }
}

TEST_CASE("measure: coulomb_4c_hessian vs coulomb_4c_gradient, water def2-TZVP and decane def2-SVP" * doctest::skip()) {
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
  };
  for (const Sys& s : {Sys{"water/def2-TZVP", water(), "def2-tzvp"}, Sys{"decane/def2-SVP", decane(), "def2-svp"}}) {
    const Basis b = load_basis(s.atoms, s.basis);
    const int na = static_cast<int>(s.atoms.size());
    Terms t;  // RHF two-electron term with the core-Hamiltonian density
    t.nterm = 1;
    t.Da = core_density(b, s.atoms);
    t.Db = t.Da;
    t.cj = {0.5};
    t.ck = {-0.25};
    // pair data of the gradient (da, db, dab and the plain pair of every shell pair) for the memory comparison
    std::size_t gd = 0;
    {
      kernel::Workspace ws;
      for (std::size_t i = 0; i < b.nshell(); ++i)
        for (std::size_t j = 0; j <= i; ++j) {
          kernel::Workspace::Scope sc(ws);
          const kernel::DerivPair p =
              kernel::make_deriv_pair(b.shell(i), b.shell(j), b.angular(), kernel::kPairNeedA | kernel::kPairNeedB, ws);
          for (const kernel::ShellPairData* v : {&p.base, &p.da, &p.db, &p.dab})
            if (v->E) gd += static_cast<std::size_t>(v->nprim) * static_cast<std::size_t>(v->nherm) *
                            static_cast<std::size_t>(v->nrows_pad);
        }
    }
    for (const int nt : {1, 8}) {
      auto best = [&](int reps, auto&& f) {
        double tm = 1e300;
        for (int r = 0; r < reps; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          f();
          tm = std::min(tm, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return tm;
      };
      const int reps = nt == 1 ? 2 : 3;
      Run on, off;
      const double tg = best(reps, [&] { (void)coulomb_4c_gradient(b, t.Da, t.Db, t.cj, t.ck, opts(nt)); });
      const double th = best(reps, [&] { on = run(b, t, opts(nt)); });
      const double th0 = best(1, [&] { off = run(b, t, sopts(nt, 0.0, Screening::off())); });
      MESSAGE(std::string(s.label) << " (" << na << " atoms, " << b.nbf() << " bf, " << b.nshell() << " shells), " << nt
                      << " thread(s): gradient " << tg * 1e3 << " ms, hessian " << th * 1e3 << " ms = " << th / tg
                      << " gradients (screening off " << th0 * 1e3 << " ms); skipped "
                      << 100.0 * static_cast<double>(on.n.visited - on.n.computed) / static_cast<double>(on.n.visited)
                      << " % of " << on.n.visited << " quartets, max|H - H_off| " << max_abs_diff(on.H, off.H)
                      << " (max|H| " << max_abs(off.H) << "); pair data " << on.n.pair_doubles * 8.0 / 1048576.0
                      << " MiB (gradient views " << gd * 8.0 / 1048576.0 << " MiB); 5-point FD needs " << 12 * na
                      << " gradients");
      // the same with the views capped at 32 MiB (streamed unless they fit)
      ExecOptions oc = opts(nt);
      oc.buffer_bytes = std::size_t{32} << 20;
      Run capped;
      const double tc = best(1, [&] { capped = run(b, t, oc); });
      CHECK(bit_equal(capped.H, on.H));
      MESSAGE("  buffer_bytes 32 MiB: " << tc * 1e3 << " ms = " << tc / th << " x default, "
                                        << (capped.n.streamed ? "streamed" : "resident") << ", views held at most "
                                        << capped.n.held_doubles * 8.0 / 1048576.0 << " MiB, "
                                        << capped.n.split_chunks << " split chunks");
    }
  }
}
