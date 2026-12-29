// coulomb_3c_hessian_general / coulomb_2c_hessian_general (bite/hessians.hpp, BITE #50): general weights
// Gamma_mn^P and G_PQ instead of the factorised D_mn c_P and c_P c2_Q.
//  * rank 1: Gamma = D (x) c gives coulomb_3c_hessian to rounding (<= 1e-13 max|H|; the factorised path contracts D
//    at the cartesian level), G = c c2^T gives coulomb_2c_hessian bit for bit;
//  * non-factorisable weights: a rank-3 non-symmetric Gamma = sum_t D_t (x) c_t (and G = sum_t c_t c2_t^T) against
//    a 5-point central difference (h = 1e-3 bohr) of sum_t coulomb_3c_gradient (coulomb_2c_gradient), screening off,
//    |H - H_FD| <= 1e-9 max|H|, omega 0 / erf 0.3 / erfc 0.3, spherical and cartesian, water def2-SVP + jkfit;
//  * a random dense Gamma against the piece-3 blocks (kernel::coulomb_3c_hess, every centre pair direct, every
//    ordered orbital pair) on the synthetic contracted system (orb l <= 4, aux l <= 8, two coincident atoms),
//    |H - H_blocks| <= 1e-11 max|H|; a random dense G against sum_P coulomb_2c_hessian(e_P, G[P][.]);
//  * callback form: bit-identical to the dense form without screening (symmetric and non-symmetric weights), with
//    a pair bound and screening within the screening error; exceptions propagate;
//  * screening with an RI-K weight Gamma_mn^P = sum_ij C_mi C_nj d_ij^P (core-guess orbitals, fitted d): error
//    <= (skipped triples) x tau + rounding at tau = 1e-14 .. 1e-4, threads bit-identical;
//  * exact symmetry, translational invariance, 1 / 3 / 8 threads bit-identical, argument checks, C ABI;
//  * "measure:" (skipped; --no-skip): one general call against nocc (nocc + 1) / 2 factorised calls (RI-K term).
#include <doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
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
#include "drivers/hessians_3c_detail.hpp"
#include "drivers/linalg.hpp"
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
ExecOptions topts(int nthreads, double omega, double tau) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  o.screening.threshold = tau;
  return o;
}

int natom_of(const Basis& a, const Basis& b) {
  int n = 0;
  for (const Basis* x : {&a, &b})
    for (std::size_t s = 0; s < x->nshell(); ++s) n = std::max(n, x->shell(s).atom + 1);
  return n;
}

std::string tag(Angular a) { return a == Angular::Spherical ? "sph" : "cart"; }

// Gamma[mu][nu][P] = sum_t D_t[mu][nu] c_t[P]
Vec gamma_sum(std::size_t n, std::size_t m, const std::vector<Vec>& D, const std::vector<Vec>& c) {
  Vec G(n * n * m, 0.0);
  for (std::size_t t = 0; t < D.size(); ++t)
    for (std::size_t mn = 0; mn < n * n; ++mn)
      for (std::size_t P = 0; P < m; ++P) G[mn * m + P] += D[t][mn] * c[t][P];
  return G;
}

// synthetic contracted orbital basis l = 0..4 (test_hessian_coulomb_3c.cpp): four atoms plus atom 4 on atom 0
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

// sum_{mn P} Gamma[m][n][P] d^2 (mn|P) from the piece-3 blocks: every ordered orbital pair, every aux shell, all 45
// components direct (no translational invariance)
Vec hessian_from_blocks(const Basis& orb, const Basis& aux, const Vec& Gam, double omega) {
  const int natom = natom_of(orb, aux);
  const std::size_t n = orb.nbf(), m = aux.nbf(), g = 3 * static_cast<std::size_t>(natom);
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
                const double* gm = Gam.data() + ((A.offset + p) * n + B.offset + q) * m + C.offset;
                for (std::size_t r = 0; r < dc; ++r) s += gm[r] * b[(p * db + q) * dc + r];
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

// ---- RI-K weights: core-guess occupied orbitals, fitted d_ij^P = sum_Q M^-1_PQ (ij|Q) ------------------------

struct RiK {
  std::size_t n = 0, m = 0, nocc = 0;
  Vec C;      // [n][nocc]
  Vec d;      // [i][j][P], symmetric in i, j
  Vec X;      // [mu][j][P] = sum_i C_mi d_ij^P
  Vec Gamma;  // [mu][nu][P] = sum_j X[mu][j][P] C_nj
};

RiK make_rik(const Basis& orb, const Basis& aux, const std::vector<Atom>& atoms) {
  RiK r;
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const int ni = static_cast<int>(n), mi = static_cast<int>(m);
  int nel = 0;
  std::vector<PointCharge> q;
  for (const Atom& a : atoms) {
    q.push_back({static_cast<double>(a.Z), a.position});
    nel += a.Z;
  }
  const std::size_t nocc = static_cast<std::size_t>(nel / 2);
  const int no = static_cast<int>(nocc);
  r.n = n;
  r.m = m;
  r.nocc = nocc;
  // occupied orbitals of the core Hamiltonian (as core_density in common/contracted.hpp)
  Vec S = overlap(orb), H = kinetic(orb), V = nuclear(orb, q);
  for (std::size_t i = 0; i < n * n; ++i) H[i] += V[i];
  Vec U = S, w(n);
  la::eigh(ni, U.data(), w.data());
  Vec Xs(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < n; ++k) s += U[i * n + k] * U[j * n + k] / std::sqrt(w[k]);
      Xs[i * n + j] = s;
    }
  Vec T(n * n), Hp(n * n);
  la::gemm(false, false, ni, ni, ni, 1.0, H.data(), ni, Xs.data(), ni, 0.0, T.data(), ni);
  la::gemm(false, false, ni, ni, ni, 1.0, Xs.data(), ni, T.data(), ni, 0.0, Hp.data(), ni);
  la::eigh(ni, Hp.data(), w.data());
  Vec Cf(n * n);
  la::gemm(false, false, ni, ni, ni, 1.0, Xs.data(), ni, Hp.data(), ni, 0.0, Cf.data(), ni);
  r.C.resize(n * nocc);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < nocc; ++k) r.C[i * nocc + k] = Cf[i * n + k];
  // (ij|Q) and the fit
  const Vec B3 = coulomb_3c(orb, aux);  // [mu][nu][P]
  Vec T1(nocc * n * m);                 // [i][nu][P] = sum_mu C_mu,i (mu nu|P)
  la::gemm(true, false, no, ni * mi, ni, 1.0, r.C.data(), no, B3.data(), ni * mi, 0.0, T1.data(), ni * mi);
  Vec ijQ(nocc * nocc * m);
  for (std::size_t i = 0; i < nocc; ++i)  // [i][j][P] = sum_nu C_nu,j T1[i][nu][P]
    la::gemm(true, false, no, mi, ni, 1.0, r.C.data(), no, T1.data() + i * n * m, mi, 0.0, ijQ.data() + i * nocc * m,
             mi);
  Vec M = coulomb_2c(aux), wm(m);
  la::eigh(mi, M.data(), wm.data());
  Vec Minv(m * m, 0.0);
  for (std::size_t P = 0; P < m; ++P)
    for (std::size_t Q = 0; Q < m; ++Q) {
      double s = 0.0;
      for (std::size_t k = 0; k < m; ++k) s += M[P * m + k] * M[Q * m + k] / wm[k];
      Minv[P * m + Q] = s;
    }
  r.d.resize(nocc * nocc * m);
  la::gemm(false, false, no * no, mi, mi, 1.0, ijQ.data(), mi, Minv.data(), mi, 0.0, r.d.data(), mi);
  for (std::size_t i = 0; i < nocc; ++i)  // exact symmetry in i, j
    for (std::size_t j = 0; j < i; ++j)
      for (std::size_t P = 0; P < m; ++P) r.d[(j * nocc + i) * m + P] = r.d[(i * nocc + j) * m + P];
  r.X.resize(n * nocc * m);
  la::gemm(false, false, ni, no * mi, no, 1.0, r.C.data(), no, r.d.data(), no * mi, 0.0, r.X.data(), no * mi);
  r.Gamma.resize(n * n * m);
  for (std::size_t mu = 0; mu < n; ++mu)
    la::gemm(false, false, ni, mi, no, 1.0, r.C.data(), no, r.X.data() + mu * nocc * m, mi, 0.0,
             r.Gamma.data() + mu * n * m, mi);
  for (std::size_t mu = 0; mu < n; ++mu)  // exact symmetry in mu, nu
    for (std::size_t nu = 0; nu < mu; ++nu)
      for (std::size_t P = 0; P < m; ++P) r.Gamma[(nu * n + mu) * m + P] = r.Gamma[(mu * n + nu) * m + P];
  return r;
}

// callback over the half-transformed X: block[x][y][P] = sum_j X[mu][j][P] C[nu][j]
Coulomb3cWeights rik_callback(const Basis& orb, const RiK& r) {
  Coulomb3cWeights w;
  w.block = [&orb, &r](std::size_t ish, std::size_t jsh, double* buf) {
    const ShellView a = orb.shell(ish), b = orb.shell(jsh);
    const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc), m = r.m;
    for (std::size_t x = 0; x < di; ++x) {
      const double* X = r.X.data() + (a.offset + x) * r.nocc * m;
      for (std::size_t y = 0; y < dj; ++y) {
        double* o = buf + (x * dj + y) * m;
        std::fill(o, o + m, 0.0);
        const double* c = r.C.data() + (b.offset + y) * r.nocc;
        for (std::size_t j = 0; j < r.nocc; ++j) {
          const double cj = c[j];
          const double* xj = X + j * m;
          for (std::size_t P = 0; P < m; ++P) o[P] += cj * xj[P];
        }
      }
    }
  };
  w.symmetric = true;
  return w;
}

// the RI-K term as nocc (nocc + 1) / 2 factorised calls: D = C_i C_j^T + C_j C_i^T (i < j) or C_i C_i^T, c = d_ij
Vec rik_factorised(const Basis& orb, const Basis& aux, const RiK& r, int natom, const ExecOptions& o) {
  const std::size_t n = r.n, g = 3 * static_cast<std::size_t>(natom);
  Vec H(g * g, 0.0), h(g * g), D(n * n);
  for (std::size_t i = 0; i < r.nocc; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu) {
          const double a = r.C[mu * r.nocc + i] * r.C[nu * r.nocc + j];
          D[mu * n + nu] = i == j ? a : a + r.C[mu * r.nocc + j] * r.C[nu * r.nocc + i];
        }
      coulomb_3c_hessian(orb, aux, D.data(), r.d.data() + (i * r.nocc + j) * r.m, natom, h.data(), o);
      for (std::size_t e = 0; e < g * g; ++e) H[e] += h[e];
    }
  return H;
}

std::vector<Atom> water_cluster(int nx, int ny, int nz) {  // waters on a grid, O-O 3.0 A
  constexpr double kAng = 1.8897261246;
  std::vector<Atom> w;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        for (Atom a : water()) {
          a.position[0] += 3.0 * kAng * i;
          a.position[1] += 3.0 * kAng * j;
          a.position[2] += 3.0 * kAng * k;
          w.push_back(a);
        }
  return w;
}

}  // namespace

// =====================================================================================================================
// three-index weights
// =====================================================================================================================

TEST_CASE("coulomb_3c_hessian_general: Gamma = D (x) c reproduces coulomb_3c_hessian") {
  const auto atoms = water();
  double worst = 0.0;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const Vec D = random_vector(n * n, 101), c = random_vector(m, 102);
    const Vec G = gamma_sum(n, m, {D}, {c});
    for (const double omega : {0.0, 0.3, -0.3})
      for (const bool screen : {false, true}) {
        const Vec Hf = coulomb_3c_hessian(orb, aux, D, c, opts(0, omega, screen));
        const Vec Hg = coulomb_3c_hessian_general(orb, aux, G, opts(0, omega, screen));
        const double d = max_abs_diff(Hg, Hf), s = max_abs(Hf);
        worst = std::max(worst, d / s);
        MESSAGE("water/SVP " << tag(ang) << " omega " << omega << std::string(screen ? " screened" : " off")
                             << ": max|H_general - H_factorised| = " << d << " (" << d / s << " rel)");
        CHECK(d <= 1e-13 * s);
      }
  }
  // synthetic: contracted orb l <= 4, aux l <= 8
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = synthetic_orb(ang), aux = hessian_test_basis(ang);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const Vec D = random_vector(n * n, 103), c = random_vector(m, 104);
    const Vec G = gamma_sum(n, m, {D}, {c});
    const Vec Hf = coulomb_3c_hessian(orb, aux, D, c, opts(0, -0.3, false));
    const Vec Hg = coulomb_3c_hessian_general(orb, aux, G, opts(0, -0.3, false));
    const double d = max_abs_diff(Hg, Hf), s = max_abs(Hf);
    worst = std::max(worst, d / s);
    MESSAGE("synthetic " << tag(ang) << ": max|H_general - H_factorised| = " << d << " (" << d / s << " rel)");
    CHECK(d <= 1e-13 * s);
  }
  MESSAGE("rank 1: largest relative deviation " << worst);
}

TEST_CASE("coulomb_3c_hessian_general: rank-3 non-symmetric Gamma vs 5-point FD of coulomb_3c_gradient") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const int natom = 3;
    const std::size_t g = 9;
    std::vector<Vec> D, c;
    for (unsigned t = 0; t < 3; ++t) {
      D.push_back(random_vector(n * n, 111 + 2 * t));
      c.push_back(random_vector(m, 112 + 2 * t));
    }
    const Vec G = gamma_sum(n, m, D, c);
    for (const double omega : {0.0, 0.3, -0.3}) {
      const Vec H = coulomb_3c_hessian_general(orb, aux, G, opts(0, omega, false));
      const Vec F = fd_hessian(natom, 1e-3, [&](int a, int x, double dd) {
        const Basis o2 = displace_atom(orb, a, x, dd), a2 = displace_atom(aux, a, x, dd);
        Vec gr(g, 0.0), gt(g);
        for (std::size_t t = 0; t < 3; ++t) {
          coulomb_3c_gradient(o2, a2, D[t].data(), c[t].data(), natom, gt.data(), opts(0, omega, false));
          for (std::size_t e = 0; e < g; ++e) gr[e] += gt[e];
        }
        return gr;
      });
      Vec Hs(g * g, 0.0);
      for (std::size_t t = 0; t < 3; ++t) {
        const Vec h = coulomb_3c_hessian(orb, aux, D[t], c[t], opts(0, omega, false));
        for (std::size_t e = 0; e < g * g; ++e) Hs[e] += h[e];
      }
      const double s = max_abs(H), dfd = max_abs_diff(H, F), dsum = max_abs_diff(H, Hs);
      MESSAGE("water/SVP " << tag(ang) << " omega " << omega << ": max|H - H_FD| = " << dfd << " (" << dfd / s
                           << " rel), max|H - sum_t H_t| = " << dsum << " (" << dsum / s << " rel), max|H| = " << s);
      CHECK(s > 0.0);
      CHECK(dfd <= 1e-9 * s);
      CHECK(dsum <= 1e-13 * s);
      CHECK(max_asymmetry(H, natom) == 0.0);
      CHECK(translation_residual(H, natom) <= 1e-12 * s);
      // the same non-symmetric Gamma through a callback with default options (symmetric = false): identical to the
      // dense form without screening, hence also within the FD tolerance; screened within the screening error
      Coulomb3cWeights w;
      CHECK(!w.symmetric);
      w.block = [&](std::size_t ish, std::size_t jsh, double* buf) {
        const ShellView a = orb.shell(ish), b = orb.shell(jsh);
        for (std::size_t x = 0; x < static_cast<std::size_t>(a.nfunc); ++x)
          for (std::size_t y = 0; y < static_cast<std::size_t>(b.nfunc); ++y)
            std::copy_n(G.data() + ((a.offset + x) * n + b.offset + y) * m, m,
                        buf + (x * static_cast<std::size_t>(b.nfunc) + y) * m);
      };
      const Vec Hc = coulomb_3c_hessian_general(orb, aux, w, opts(3, omega, false));
      CHECK(bit_equal(Hc, H));
      CHECK(max_abs_diff(Hc, F) <= 1e-9 * s);
      const Vec Hcs = coulomb_3c_hessian_general(orb, aux, w, opts(3, omega, true));
      MESSAGE("  callback, default options: max|H_cb - H_FD| = " << max_abs_diff(Hc, F) << ", screened vs off "
                                                                 << max_abs_diff(Hcs, H));
      CHECK(max_abs_diff(Hcs, H) <= 1e-12 * s);
    }
  }
}

TEST_CASE("coulomb_3c_hessian_general: random dense Gamma vs piece-3 blocks (synthetic orb l <= 4, aux l <= 8)") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = synthetic_orb(ang), aux = hessian_test_basis(ang);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const Vec G = random_vector(n * n * m, 121);
    {  // one omega per Angular type (the block reference is slow)
      const double omega = ang == Angular::Spherical ? 0.0 : -0.3;
      const Vec H = coulomb_3c_hessian_general(orb, aux, G, opts(0, omega, false));
      const Vec R = hessian_from_blocks(orb, aux, G, omega);
      const double d = max_abs_diff(H, R), s = max_abs(R);
      MESSAGE("synthetic " << tag(ang) << " omega " << omega << ": max|H - H_blocks| = " << d << " (" << d / s
                           << " rel)");
      CHECK(s > 0.0);
      CHECK(d <= 1e-11 * s);
      const int natom = natom_of(orb, aux);
      CHECK(max_asymmetry(H, natom) == 0.0);
      CHECK(translation_residual(H, natom) <= 1e-12 * s);
    }
  }
}

TEST_CASE("coulomb_3c_hessian_general: callback form equals the dense form; bound; exceptions") {
  const auto atoms = water_cluster(2, 1, 1);
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const int natom = static_cast<int>(atoms.size());
  const RiK r = make_rik(orb, aux, atoms);
  // symmetric RI-K weights, screening off: bit-identical (W = 2 Gamma = Gamma + Gamma)
  const Coulomb3cWeights cb = rik_callback(orb, r);
  // the callback recomputes Gamma from X in another order than make_rik: compare with the dense tensor of its blocks
  // (i >= j, mirrored for i > j: the symmetric tensor the callback stands for; diagonal blocks as returned)
  Vec Gcb(n * n * m);
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      const ShellView a = orb.shell(i), b = orb.shell(j);
      Vec blk(static_cast<std::size_t>(a.nfunc * b.nfunc) * m);
      cb.block(i, j, blk.data());
      for (std::size_t x = 0; x < static_cast<std::size_t>(a.nfunc); ++x)
        for (std::size_t y = 0; y < static_cast<std::size_t>(b.nfunc); ++y) {
          const double* src = blk.data() + (x * static_cast<std::size_t>(b.nfunc) + y) * m;
          std::copy_n(src, m, Gcb.data() + ((a.offset + x) * n + b.offset + y) * m);
          if (i != j) std::copy_n(src, m, Gcb.data() + ((b.offset + y) * n + a.offset + x) * m);
        }
    }
  const Vec Hd = coulomb_3c_hessian_general(orb, aux, Gcb, opts(0, 0.0, false));
  CHECK(bit_equal(coulomb_3c_hessian_general(orb, aux, cb, opts(3, 0.0, false)), Hd));
  CHECK(max_abs_diff(Hd, coulomb_3c_hessian_general(orb, aux, r.Gamma, opts(0, 0.0, false))) <= 1e-13 * max_abs(Hd));
  // non-symmetric random weights through a callback over the dense tensor: bit-identical without screening
  const Vec Gr = random_vector(n * n * m, 131);
  Coulomb3cWeights nc;
  nc.symmetric = false;
  nc.block = [&](std::size_t ish, std::size_t jsh, double* buf) {
    const ShellView a = orb.shell(ish), b = orb.shell(jsh);
    for (std::size_t x = 0; x < static_cast<std::size_t>(a.nfunc); ++x)
      for (std::size_t y = 0; y < static_cast<std::size_t>(b.nfunc); ++y)
        std::copy_n(Gr.data() + ((a.offset + x) * n + b.offset + y) * m, m,
                    buf + (x * static_cast<std::size_t>(b.nfunc) + y) * m);
  };
  const Vec Hr = coulomb_3c_hessian_general(orb, aux, Gr, opts(0, -0.3, false));
  CHECK(bit_equal(coulomb_3c_hessian_general(orb, aux, nc, opts(1, -0.3, false)), Hr));
  CHECK(bit_equal(coulomb_3c_hessian_general(orb, aux, nc, opts(8, -0.3, false)), Hr));
  // screening with and without a pair bound: within the screening error of the dense result
  const Vec Hoff = coulomb_3c_hessian_general(orb, aux, Gcb, opts(0, 0.0, false));
  const double hmax = max_abs(Hoff);
  Coulomb3cWeights cbb = cb;
  std::vector<double> pmax(orb.nshell() * orb.nshell(), 0.0);
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j < orb.nshell(); ++j) {
      const ShellView a = orb.shell(i), b = orb.shell(j);
      double mx = 0.0;
      for (std::size_t x = 0; x < static_cast<std::size_t>(a.nfunc); ++x)
        for (std::size_t y = 0; y < static_cast<std::size_t>(b.nfunc); ++y)
          for (std::size_t P = 0; P < m; ++P) mx = std::max(mx, std::fabs(Gcb[((a.offset + x) * n + b.offset + y) * m + P]));
      pmax[i * orb.nshell() + j] = mx;
    }
  const std::size_t ns = orb.nshell();
  cbb.bound = [&pmax, ns](std::size_t i, std::size_t j) { return std::max(pmax[i * ns + j], pmax[j * ns + i]); };
  for (const double tau : {1e-14, 1e-8, 1e-5}) {
    const Vec Hd2 = coulomb_3c_hessian_general(orb, aux, Gcb, topts(0, 0.0, tau));
    const Vec Hc = coulomb_3c_hessian_general(orb, aux, cb, topts(3, 0.0, tau));
    const Vec Hb1 = coulomb_3c_hessian_general(orb, aux, cbb, topts(1, 0.0, tau));
    const Vec Hb8 = coulomb_3c_hessian_general(orb, aux, cbb, topts(8, 0.0, tau));
    CHECK(bit_equal(Hb1, Hb8));
    std::vector<double> o(9 * static_cast<std::size_t>(natom) * static_cast<std::size_t>(natom));
    const auto cnt = bite::detail::coulomb_3c_hessian_general_counted(orb, aux, Gcb.data(), natom, o.data(), topts(0, 0.0, tau));
    const double lim = static_cast<double>(cnt.visited - cnt.computed) * tau + 1e-13 * hmax;
    MESSAGE("water dimer RI-K tau " << tau << ": skipped " << cnt.visited - cnt.computed << " of " << cnt.visited
                                    << ", max|H - H_off| dense " << max_abs_diff(Hd2, Hoff) << ", callback "
                                    << max_abs_diff(Hc, Hoff) << ", callback + bound " << max_abs_diff(Hb1, Hoff));
    CHECK(max_abs_diff(Hd2, Hoff) <= lim);
    CHECK(max_abs_diff(Hc, Hoff) <= lim);
    CHECK(max_abs_diff(Hb1, Hoff) <= lim);
  }
  // a bound of zero everywhere skips every pair (and never calls block)
  Coulomb3cWeights zb = cb;
  zb.bound = [](std::size_t, std::size_t) { return 0.0; };
  zb.block = [](std::size_t, std::size_t, double*) { throw std::runtime_error("block must not be called"); };
  CHECK(max_abs(coulomb_3c_hessian_general(orb, aux, zb, topts(0, 0.0, 1e-14))) == 0.0);
  // exceptions from block propagate; an empty block is an argument error
  Coulomb3cWeights bad;
  bad.block = [](std::size_t, std::size_t, double*) { throw std::runtime_error("consumer failure"); };
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, bad, opts(3)), std::runtime_error);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, Coulomb3cWeights{}, opts(3)), std::invalid_argument);
}

TEST_CASE("coulomb_3c_hessian_general screening (RI-K weights): error <= skipped x tau, threads bit-identical") {
  const auto atoms = alkane(4);
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = load_basis(atoms, "def2-svp", ang), aux = load_basis(atoms, "def2-universal-jkfit", ang);
    const int na = static_cast<int>(atoms.size());
    const std::size_t g = 3 * static_cast<std::size_t>(na);
    const RiK r = make_rik(orb, aux, atoms);
    for (const double omega : {0.0, -0.3}) {
      Vec off(g * g);
      const auto c0 = bite::detail::coulomb_3c_hessian_general_counted(orb, aux, r.Gamma.data(), na, off.data(),
                                                                 opts(0, omega, false));
      CHECK(c0.computed == c0.visited);
      const double hmax = max_abs(off);
      std::size_t last = 0;
      for (const double tau : {Screening{}.threshold, 1e-10, 1e-7, 1e-4}) {
        Vec h1(g * g), h3(g * g), h8(g * g);
        const auto n1 = bite::detail::coulomb_3c_hessian_general_counted(orb, aux, r.Gamma.data(), na, h1.data(),
                                                                   topts(1, omega, tau));
        bite::detail::coulomb_3c_hessian_general_counted(orb, aux, r.Gamma.data(), na, h3.data(), topts(3, omega, tau));
        const auto n8 = bite::detail::coulomb_3c_hessian_general_counted(orb, aux, r.Gamma.data(), na, h8.data(),
                                                                   topts(8, omega, tau));
        CHECK(bit_equal(h1, h3));
        CHECK(bit_equal(h1, h8));
        CHECK(n1.visited == c0.visited);
        CHECK(n1.computed == n8.computed);
        CHECK(max_asymmetry(h1, na) == 0.0);
        const std::size_t skip = n1.visited - n1.computed;
        CHECK(skip >= last);
        last = skip;
        const double err = max_abs_diff(h1, off);
        CHECK(err <= static_cast<double>(skip) * tau + 1e-13 * hmax);
        MESSAGE("butane RI-K " << tag(ang) << " omega " << omega << " tau " << tau << ": skipped "
                               << 100.0 * static_cast<double>(skip) / static_cast<double>(n1.visited) << " % of "
                               << n1.visited << " triples, max|H - H_off| = " << err << " = " << err / tau
                               << " tau (max|H| " << hmax << ")");
      }
      CHECK(last > 0);
    }
  }
}

TEST_CASE("coulomb_3c_hessian_general: threads, overloads, symmetry, invariance, argument checks") {
  const auto atoms = water();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis aux = make_basis(atoms, load("def2-svp-rifit"), Angular::Spherical);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  const Vec G = random_vector(n * n * m, 141);
  const Vec h1 = coulomb_3c_hessian_general(orb, aux, G, opts(1));
  CHECK(bit_equal(h1, coulomb_3c_hessian_general(orb, aux, G, opts(3))));
  CHECK(bit_equal(h1, coulomb_3c_hessian_general(orb, aux, G, opts(8))));
  Vec p(81, 7.0);
  coulomb_3c_hessian_general(orb, aux, G.data(), 3, p.data(), opts(3));
  CHECK(bit_equal(h1, p));
  CHECK(max_asymmetry(h1, 3) == 0.0);
  CHECK(translation_residual(h1, 3) <= 1e-12 * max_abs(h1));
  // extra atoms without shells: zero rows
  Vec h5(15 * 15, 1.0);
  coulomb_3c_hessian_general(orb, aux, G.data(), 5, h5.data(), opts(1));
  for (std::size_t r = 0; r < 15; ++r)
    for (std::size_t col = 0; col < 15; ++col) CHECK(h5[r * 15 + col] == (r < 9 && col < 9 ? h1[r * 9 + col] : 0.0));
  Vec out(81);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, G.data(), 2, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, static_cast<const double*>(nullptr), 3, out.data()),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, G.data(), 3, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, Vec(n * n * m - 1)), std::invalid_argument);
  const Basis auxc = make_basis(atoms, load("def2-svp-rifit"), Angular::Cartesian);
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, auxc, Vec(n * n * auxc.nbf())), std::invalid_argument);
  ExecOptions bad;
  bad.omega = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(coulomb_3c_hessian_general(orb, aux, G, bad), std::invalid_argument);
  // zero weights / empty aux: zero Hessian
  CHECK(max_abs(coulomb_3c_hessian_general(orb, aux, Vec(n * n * m, 0.0))) == 0.0);
  const Basis empty(std::vector<Shell>{}, Angular::Spherical);
  Vec z(81, 3.0);
  coulomb_3c_hessian_general(orb, empty, static_cast<const double*>(nullptr), 3, z.data());
  CHECK(max_abs(z) == 0.0);
}

// =====================================================================================================================
// two-index weights
// =====================================================================================================================

TEST_CASE("coulomb_2c_hessian_general: G = c c2^T is coulomb_2c_hessian bit for bit; general G vs FD and sums") {
  const auto atoms = water();
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const std::size_t m = aux.nbf();
    const int natom = 3;
    const Vec c = random_vector(m, 151), c2 = random_vector(m, 152);
    Vec G(m * m);
    for (std::size_t P = 0; P < m; ++P)
      for (std::size_t Q = 0; Q < m; ++Q) G[P * m + Q] = c[P] * c2[Q];
    for (const double omega : {0.0, 0.3, -0.3}) {
      CHECK(bit_equal(coulomb_2c_hessian_general(aux, G, opts(3, omega)), coulomb_2c_hessian(aux, c, c2, opts(1, omega))));
      // rank 3, non-symmetric: FD of sum_t coulomb_2c_gradient
      std::vector<Vec> a, b;
      Vec G3(m * m, 0.0);
      for (unsigned t = 0; t < 3; ++t) {
        a.push_back(random_vector(m, 153 + 2 * t));
        b.push_back(random_vector(m, 154 + 2 * t));
        for (std::size_t P = 0; P < m; ++P)
          for (std::size_t Q = 0; Q < m; ++Q) G3[P * m + Q] += a[t][P] * b[t][Q];
      }
      const Vec H = coulomb_2c_hessian_general(aux, G3, opts(0, omega));
      const Vec F = fd_hessian(natom, 1e-3, [&](int at, int x, double d) {
        const Basis a2 = displace_atom(aux, at, x, d);
        Vec gr(9, 0.0), gt(9);
        for (std::size_t t = 0; t < 3; ++t) {
          coulomb_2c_gradient(a2, a[t].data(), b[t].data(), natom, gt.data(), opts(0, omega));
          for (std::size_t e = 0; e < 9; ++e) gr[e] += gt[e];
        }
        return gr;
      });
      // random full G against sum_P coulomb_2c_hessian(e_P, G[P][.])
      const Vec Gr = random_vector(m * m, 161);
      const Vec Hr = coulomb_2c_hessian_general(aux, Gr, opts(0, omega));
      Vec R(81, 0.0), e(m, 0.0);
      for (std::size_t P = 0; P < m; ++P) {
        e.assign(m, 0.0);
        e[P] = 1.0;
        const Vec h = coulomb_2c_hessian(aux, e, Vec(Gr.begin() + static_cast<std::ptrdiff_t>(P * m),
                                                    Gr.begin() + static_cast<std::ptrdiff_t>((P + 1) * m)),
                                         opts(0, omega));
        for (std::size_t k = 0; k < 81; ++k) R[k] += h[k];
      }
      const double s = max_abs(H), dfd = max_abs_diff(H, F), sr = max_abs(Hr), dr = max_abs_diff(Hr, R);
      MESSAGE("water/jkfit " << tag(ang) << " omega " << omega << ": rank 3 max|H - H_FD| = " << dfd << " ("
                             << dfd / s << " rel); random G max|H - sum_P H_P| = " << dr << " (" << dr / sr
                             << " rel)");
      CHECK(dfd <= 1e-9 * s);
      CHECK(dr <= 1e-13 * sr);
      CHECK(max_asymmetry(Hr, natom) == 0.0);
      CHECK(translation_residual(Hr, natom) <= 1e-12 * sr);
    }
  }
  // synthetic aux l <= 8, rank 1 bit-identical; threads; argument checks
  const Basis aux = hessian_test_basis(Angular::Spherical);
  const std::size_t m = aux.nbf();
  const Vec c = random_vector(m, 171), c2 = random_vector(m, 172);
  Vec G(m * m);
  for (std::size_t P = 0; P < m; ++P)
    for (std::size_t Q = 0; Q < m; ++Q) G[P * m + Q] = c[P] * c2[Q];
  const Vec h1 = coulomb_2c_hessian_general(aux, G, opts(1, -0.3));
  CHECK(bit_equal(h1, coulomb_2c_hessian(aux, c, c2, opts(1, -0.3))));
  CHECK(bit_equal(h1, coulomb_2c_hessian_general(aux, G, opts(8, -0.3))));
  const int na = natom_of(aux, aux);
  Vec out(9 * static_cast<std::size_t>(na) * static_cast<std::size_t>(na));
  CHECK_THROWS_AS(coulomb_2c_hessian_general(aux, nullptr, na, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_hessian_general(aux, G.data(), na, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_hessian_general(aux, G.data(), na - 1, out.data()), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_2c_hessian_general(aux, Vec(m * m - 1)), std::invalid_argument);
}

// =====================================================================================================================
// C ABI
// =====================================================================================================================

TEST_CASE("C ABI bite_coulomb_2c_hessian_general / bite_coulomb_3c_hessian_general mirror the C++ API") {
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
  const int64_t nG3 = static_cast<int64_t>(n * n * m), nG2 = static_cast<int64_t>(m * m);
  const Vec G3 = random_vector(n * n * m, 181), G2 = random_vector(m * m, 182);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.omega = -0.3;
  o.nthreads = 3;
  Vec h(81);
  CHECK(bite_coulomb_3c_hessian_general(ho, nullptr, hx, nullptr, 3, G3.data(), nG3, h.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(h, coulomb_3c_hessian_general(orb, aux, G3, opts(1, -0.3))));
  CHECK(bite_coulomb_3c_hessian_general(ho, nullptr, hx, nullptr, 3, G3.data(), nG3, h.data(), 80, &o) ==
        BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_hessian_general(ho, nullptr, hx, nullptr, 3, G3.data(), nG3 - 1, h.data(), 81, &o) != BITE_OK);
  CHECK(bite_coulomb_2c_hessian_general(hx, nullptr, 3, G2.data(), nG2, h.data(), 81, &o) == BITE_OK);
  CHECK(bit_equal(h, coulomb_2c_hessian_general(aux, G2, opts(1, -0.3))));
  CHECK(bite_coulomb_2c_hessian_general(hx, nullptr, 3, G2.data(), nG2 - 1, h.data(), 81, &o) != BITE_OK);
  CHECK(bite_coulomb_2c_hessian_general(hx, nullptr, 3, G2.data(), nG2, h.data(), 80, &o) == BITE_ERR_BUFFER_TOO_SMALL);
  // explicit shell atoms: everything on atom 0 of a 2-atom system -> zero Hessian
  std::vector<int64_t> so(orb.nshell(), 0), sx(aux.nshell(), 0);
  Vec h2(36, 1.0);
  CHECK(bite_coulomb_3c_hessian_general(ho, so.data(), hx, sx.data(), 2, G3.data(), nG3, h2.data(), 36, nullptr) ==
        BITE_OK);
  CHECK(max_abs(h2) == 0.0);
  bite_basis_destroy(ho);
  bite_basis_destroy(hx);
}

// =====================================================================================================================
// low-rank weights (coulomb_3c_hessian_lowrank) and the C ABI callback form
// =====================================================================================================================

namespace {

using bite::detail::LowRankRoute;

// Gamma[mu][nu][P] = sum_t a[mu][t] b[nu][t] c[P][t]
Vec gamma_factors(std::size_t n, std::size_t m, std::size_t rank, const Vec& a, const Vec& b, const Vec& c) {
  Vec G(n * n * m, 0.0);
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu < n; ++nu)
      for (std::size_t t = 0; t < rank; ++t) {
        const double ab = a[mu * rank + t] * b[nu * rank + t];
        for (std::size_t P = 0; P < m; ++P) G[(mu * n + nu) * m + P] += ab * c[P * rank + t];
      }
  return G;
}

// the RI-K term of the first k occupied orbitals as factors (pair i <= j, c doubled for i < j) and as dense Gamma
struct LowRank {
  std::size_t n = 0, m = 0, rank = 0;
  Vec a, b, c, Gamma;
};
LowRank rik_factors(const RiK& r, std::size_t k) {
  LowRank f;
  f.n = r.n;
  f.m = r.m;
  f.rank = k * (k + 1) / 2;
  f.a.resize(r.n * f.rank);
  f.b.resize(r.n * f.rank);
  f.c.resize(r.m * f.rank);
  std::size_t t = 0;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j <= i; ++j, ++t) {
      for (std::size_t mu = 0; mu < r.n; ++mu) {
        f.a[mu * f.rank + t] = r.C[mu * r.nocc + i];
        f.b[mu * f.rank + t] = r.C[mu * r.nocc + j];
      }
      for (std::size_t P = 0; P < r.m; ++P)
        f.c[P * f.rank + t] = (i == j ? 1.0 : 2.0) * r.d[(i * r.nocc + j) * r.m + P];
    }
  f.Gamma.assign(r.n * r.n * r.m, 0.0);  // sum_{ij < k} C_mi C_nj d_ij
  for (std::size_t mu = 0; mu < r.n; ++mu)
    for (std::size_t nu = 0; nu < r.n; ++nu)
      for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j) {
          const double w = r.C[mu * r.nocc + i] * r.C[nu * r.nocc + j];
          for (std::size_t P = 0; P < r.m; ++P) f.Gamma[(mu * r.n + nu) * r.m + P] += w * r.d[(i * r.nocc + j) * r.m + P];
        }
  return f;
}

// sum of `rank` factorised calls, D_t = a_t b_t^T
Vec lowrank_factorised(const Basis& orb, const Basis& aux, const LowRank& f, int natom, const ExecOptions& o) {
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  Vec H(g * g, 0.0), h(g * g), D(f.n * f.n), c(f.m);
  for (std::size_t t = 0; t < f.rank; ++t) {
    for (std::size_t mu = 0; mu < f.n; ++mu)
      for (std::size_t nu = 0; nu < f.n; ++nu) D[mu * f.n + nu] = f.a[mu * f.rank + t] * f.b[nu * f.rank + t];
    for (std::size_t P = 0; P < f.m; ++P) c[P] = f.c[P * f.rank + t];
    coulomb_3c_hessian(orb, aux, D.data(), c.data(), natom, h.data(), o);
    for (std::size_t e = 0; e < g * g; ++e) H[e] += h[e];
  }
  return H;
}

Vec lowrank_route(const Basis& orb, const Basis& aux, const LowRank& f, int natom, const ExecOptions& o,
                  LowRankRoute route) {
  Vec H(9 * static_cast<std::size_t>(natom) * static_cast<std::size_t>(natom), -7.0);  // overwritten
  bite::detail::coulomb_3c_hessian_lowrank_route(orb, aux, f.a.data(), f.b.data(), f.c.data(), f.rank, natom,
                                                 H.data(), o, route);
  return H;
}

}  // namespace

TEST_CASE("coulomb_3c_hessian_lowrank: RI-K factors vs the dense general call and the factorised sum, both routes") {
  const auto atoms = water();
  double worst = 0.0;
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = make_basis(atoms, load("def2-svp"), ang), aux = make_basis(atoms, load("def2-universal-jkfit"), ang);
    const RiK r = make_rik(orb, aux, atoms);
    const int na = natom_of(orb, aux);
    for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{3}, r.nocc}) {
      const LowRank f = rik_factors(r, k);
      for (const double omega : {0.0, -0.3})
        for (const bool screen : {false, true}) {
          const ExecOptions o = opts(0, omega, screen);
          const Vec Hd = coulomb_3c_hessian_general(orb, aux, f.Gamma, o);
          const Vec Hf = lowrank_factorised(orb, aux, f, na, o);
          const double s = max_abs(Hd);
          for (const LowRankRoute route : {LowRankRoute::Auto, LowRankRoute::Factorised, LowRankRoute::Fused, LowRankRoute::General}) {
            const Vec H = lowrank_route(orb, aux, f, na, o, route);
            const double d = max_abs_diff(H, Hd), df = max_abs_diff(H, Hf);
            worst = std::max(worst, d / s);
            CAPTURE(tag(ang));
            CAPTURE(k);
            CAPTURE(omega);
            CAPTURE(screen);
            CAPTURE(static_cast<int>(route));
            CHECK(d <= (screen ? 1e-11 : 1e-13) * s);
            CHECK(df <= (screen ? 1e-11 : 1e-13) * s);
          }
          // the public call is the Auto route; exact symmetry
          const Vec Ha = coulomb_3c_hessian_lowrank(orb, aux, f.a, f.b, f.c, f.rank, o);
          CHECK(bit_equal(Ha, lowrank_route(orb, aux, f, na, o, LowRankRoute::Auto)));
          const std::size_t g = 3 * static_cast<std::size_t>(na);
          double asym = 0.0;
          for (std::size_t x = 0; x < g; ++x)
            for (std::size_t y = 0; y < g; ++y) asym = std::max(asym, std::fabs(Ha[x * g + y] - Ha[y * g + x]));
          CHECK(asym == 0.0);
        }
    }
  }
  MESSAGE("largest relative deviation from the dense general call: " << worst);
}

TEST_CASE("coulomb_3c_hessian_lowrank: random non-symmetric factors, synthetic contracted system (orb l <= 4, aux l <= 8)") {
  for (const Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = synthetic_orb(ang), aux = hessian_test_basis(ang);
    const std::size_t n = orb.nbf(), m = aux.nbf();
    const int na = natom_of(orb, aux);
    for (const std::size_t rank : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{7}}) {
      LowRank f;
      f.n = n;
      f.m = m;
      f.rank = rank;
      f.a = random_vector(n * rank, 300 + static_cast<unsigned>(rank));
      f.b = random_vector(n * rank, 400 + static_cast<unsigned>(rank));
      f.c = random_vector(m * rank, 500 + static_cast<unsigned>(rank));
      f.Gamma = gamma_factors(n, m, rank, f.a, f.b, f.c);
      for (const double omega : {0.0, -0.3}) {
        const ExecOptions o = opts(0, omega, false);
        const Vec Hd = coulomb_3c_hessian_general(orb, aux, f.Gamma, o);
        const double s = max_abs(Hd);
        for (const LowRankRoute route : {LowRankRoute::Factorised, LowRankRoute::Fused, LowRankRoute::General}) {
          const Vec H = lowrank_route(orb, aux, f, na, o, route);
          CAPTURE(tag(ang));
          CAPTURE(rank);
          CAPTURE(omega);
          CAPTURE(static_cast<int>(route));
          CHECK(max_abs_diff(H, Hd) <= 1e-13 * s);
        }
      }
    }
  }
}

TEST_CASE("coulomb_3c_hessian_lowrank: threads bit-identical, zero ranks, rank 0, argument checks") {
  const auto atoms = water();
  const Basis orb = make_basis(atoms, load("def2-svp"), Angular::Spherical),
              aux = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const RiK r = make_rik(orb, aux, atoms);
  const int na = natom_of(orb, aux);
  for (const std::size_t k : {std::size_t{2}, std::size_t{4}}) {
    const LowRank f = rik_factors(r, k);
    for (const bool screen : {false, true})
      for (const LowRankRoute route : {LowRankRoute::Auto, LowRankRoute::Factorised, LowRankRoute::Fused, LowRankRoute::General}) {
        const Vec h1 = lowrank_route(orb, aux, f, na, opts(1, 0.0, screen), route);
        CHECK(bit_equal(h1, lowrank_route(orb, aux, f, na, opts(3, 0.0, screen), route)));
        CHECK(bit_equal(h1, lowrank_route(orb, aux, f, na, opts(16, 0.0, screen), route)));
      }
  }
  // a rank with a zero factor contributes nothing; all ranks zero: zero result
  LowRank f = rik_factors(r, 2);
  LowRank g = f;
  for (std::size_t mu = 0; mu < g.n; ++mu) g.a[mu * g.rank + 1] = 0.0;
  for (const LowRankRoute route : {LowRankRoute::Fused, LowRankRoute::General}) {
    LowRank h = f;  // reference: the same weights with the zero rank removed
    h.rank = 2;
    h.a.clear(); h.b.clear(); h.c.clear();
    for (std::size_t mu = 0; mu < g.n; ++mu) {
      h.a.push_back(g.a[mu * 3]); h.a.push_back(g.a[mu * 3 + 2]);
      h.b.push_back(g.b[mu * 3]); h.b.push_back(g.b[mu * 3 + 2]);
    }
    for (std::size_t P = 0; P < g.m; ++P) {
      h.c.push_back(g.c[P * 3]); h.c.push_back(g.c[P * 3 + 2]);
    }
    const Vec Hg = lowrank_route(orb, aux, g, na, opts(0, 0.0, false), route);
    const Vec Hh = lowrank_route(orb, aux, h, na, opts(0, 0.0, false), route);
    CHECK(max_abs_diff(Hg, Hh) <= 1e-13 * max_abs(Hh));
    LowRank z = g;
    std::fill(z.a.begin(), z.a.end(), 0.0);
    CHECK(max_abs(lowrank_route(orb, aux, z, na, opts(2, 0.0, true), route)) == 0.0);
  }
  Vec out(9 * static_cast<std::size_t>(na) * static_cast<std::size_t>(na), 5.0);
  coulomb_3c_hessian_lowrank(orb, aux, nullptr, nullptr, nullptr, 0, na, out.data());
  CHECK(max_abs(out) == 0.0);
  CHECK(max_abs(coulomb_3c_hessian_lowrank(orb, aux, Vec{}, Vec{}, Vec{}, 0)) == 0.0);
  // arguments
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a.data(), f.b.data(), f.c.data(), f.rank, na - 1, out.data()),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, nullptr, f.b.data(), f.c.data(), f.rank, na, out.data()),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a.data(), nullptr, f.c.data(), f.rank, na, out.data()),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a.data(), f.b.data(), nullptr, f.rank, na, out.data()),
                  std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a.data(), f.b.data(), f.c.data(), f.rank, na, nullptr),
                  std::invalid_argument);
  Vec shorta(f.a.begin(), f.a.end() - 1);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, shorta, f.b, f.c, f.rank), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a, f.b, f.c, f.rank + 1), std::invalid_argument);
  ExecOptions bad = opts(2);
  bad.omega = std::nan("");
  CHECK_THROWS_AS(coulomb_3c_hessian_lowrank(orb, aux, f.a, f.b, f.c, f.rank, bad), std::invalid_argument);
}

namespace {
// state of a C callback: the RI-K block callback of the first k orbitals, a call counter, an optional failure
struct CbState {
  const Basis* orb;
  const LowRank* f;
  std::atomic<long> calls{0};
  long fail_at = -1;     // 1-based call number that returns fail_code
  int fail_code = 7;
  bool bound_fail = false;
  std::atomic<long> bound_calls{0};
};
int cb_block(void* user, int64_t ish, int64_t jsh, double* buf) {
  CbState& s = *static_cast<CbState*>(user);
  const long k = ++s.calls;
  if (s.fail_at > 0 && k == s.fail_at) return s.fail_code;
  const LowRank& f = *s.f;
  const ShellView a = s.orb->shell(static_cast<std::size_t>(ish)), b = s.orb->shell(static_cast<std::size_t>(jsh));
  const std::size_t di = static_cast<std::size_t>(a.nfunc), dj = static_cast<std::size_t>(b.nfunc);
  for (std::size_t x = 0; x < di; ++x)
    for (std::size_t y = 0; y < dj; ++y) {
      double* o = buf + (x * dj + y) * f.m;
      std::fill(o, o + f.m, 0.0);
      for (std::size_t t = 0; t < f.rank; ++t) {
        const std::size_t mu = a.offset + x, nu = b.offset + y;  // symmetrised factor weight (Gamma_mn = Gamma_nm)
        const double w = 0.5 * (f.a[mu * f.rank + t] * f.b[nu * f.rank + t] + f.a[nu * f.rank + t] * f.b[mu * f.rank + t]);
        for (std::size_t P = 0; P < f.m; ++P) o[P] += w * f.c[P * f.rank + t];
      }
    }
  return 0;
}
int cb_bound(void* user, int64_t, int64_t, double* bound) {
  CbState& s = *static_cast<CbState*>(user);
  ++s.bound_calls;
  if (s.bound_fail) return 3;
  *bound = 1e300;  // never skips
  return 0;
}
}  // namespace

TEST_CASE("C ABI bite_coulomb_3c_hessian_lowrank / bite_coulomb_3c_hessian_general_cb: results, error paths") {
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
  const RiK r = make_rik(orb, aux, atoms);
  bite_exec_options o{};
  REQUIRE(bite_exec_options_init(&o) == BITE_OK);
  o.omega = -0.3;
  o.nthreads = 3;
  Vec h(81);
  for (const std::size_t k : {std::size_t{2}, std::size_t{4}}) {  // rank 3 (fused) and 10 (general route)
    const LowRank f = rik_factors(r, k);
    const int64_t rk = static_cast<int64_t>(f.rank), na_ = static_cast<int64_t>(f.n * f.rank),
                  nc_ = static_cast<int64_t>(f.m * f.rank);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_, f.c.data(),
                                          nc_, rk, h.data(), 81, &o) == BITE_OK);
    CHECK(bit_equal(h, coulomb_3c_hessian_lowrank(orb, aux, f.a, f.b, f.c, f.rank, opts(1, -0.3))));
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_, f.c.data(),
                                          nc_, rk, h.data(), 80, &o) == BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_ - 1, f.b.data(), na_, f.c.data(),
                                          nc_, rk, h.data(), 81, &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_ + 1, f.c.data(),
                                          nc_, rk, h.data(), 81, &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_, nullptr, nc_,
                                          rk, h.data(), 81, &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_, f.c.data(),
                                          nc_, -1, h.data(), 81, &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_lowrank(nullptr, nullptr, hx, nullptr, 3, f.a.data(), na_, f.b.data(), na_,
                                          f.c.data(), nc_, rk, h.data(), 81, &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_lowrank(ho, nullptr, hx, nullptr, 3, nullptr, 0, nullptr, 0, nullptr, 0, 0, h.data(),
                                          81, &o) == BITE_OK);
    CHECK(max_abs(h) == 0.0);

    // callback form: symmetric weights (RI-K), with and without bound and screening off / default
    CbState st;
    st.orb = &orb;
    st.f = &f;
    Coulomb3cWeights w;
    w.symmetric = true;
    w.block = [&st](std::size_t i, std::size_t j, double* buf) { cb_block(&st, static_cast<int64_t>(i), static_cast<int64_t>(j), buf); };
    for (const bool screen : {false, true}) {
      o.screening = screen ? BITE_SCREEN_RIGOROUS : BITE_SCREEN_OFF;
      const Vec ref = coulomb_3c_hessian_general(orb, aux, w, opts(1, -0.3, screen));
      for (const bite_hessian_bound_fn bf : {static_cast<bite_hessian_bound_fn>(nullptr), &cb_bound}) {
        for (const int sym : {1, 0}) {
          st.calls = 0;
          const int rc = bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, &cb_block, bf, sym, &st, h.data(),
                                                            81, &o);
          CHECK(rc == BITE_OK);
          // symmetric Gamma: both flags give the same Hessian to rounding; sym = 1 is bit-identical to the C++ form
          if (sym == 1) CHECK(bit_equal(h, ref));
          CHECK(max_abs_diff(h, ref) <= 1e-13 * max_abs(ref));
          CHECK(st.calls.load() > 0);
        }
      }
    }
    // error paths: the callback fails at its first / a later call, in bound, NULL block
    for (const long at : {1L, 5L}) {
      st.calls = 0;
      st.fail_at = at;
      st.fail_code = 7;
      Vec hh(81, 3.5);
      const int rc = bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, &cb_block, nullptr, 1, &st,
                                                        hh.data(), 81, &o);
      CHECK(rc == BITE_ERR_INTERNAL);
      CHECK(std::string(bite_last_error()).find("block callback returned 7") != std::string::npos);
      for (double v : hh) CHECK(v == 3.5);  // result untouched on failure
    }
    st.fail_at = -1;
    st.bound_fail = true;
    o.screening = BITE_SCREEN_RIGOROUS;
    CHECK(bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, &cb_block, &cb_bound, 1, &st, h.data(), 81,
                                             &o) == BITE_ERR_INTERNAL);
    CHECK(std::string(bite_last_error()).find("bound callback returned 3") != std::string::npos);
    st.bound_fail = false;
    CHECK(bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, nullptr, nullptr, 1, &st, h.data(), 81, &o) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, &cb_block, nullptr, 1, &st, h.data(), 80, &o) ==
          BITE_ERR_BUFFER_TOO_SMALL);
    CHECK(bite_coulomb_3c_hessian_general_cb(nullptr, nullptr, hx, nullptr, 3, &cb_block, nullptr, 1, &st, h.data(), 81,
                                             &o) == BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_coulomb_3c_hessian_general_cb(ho, nullptr, hx, nullptr, 3, &cb_block, nullptr, 1, &st, nullptr, 81, &o) ==
          BITE_ERR_INVALID_ARGUMENT);
  }
  bite_basis_destroy(ho);
  bite_basis_destroy(hx);
}

// =====================================================================================================================
// measurement (skipped by default)
// =====================================================================================================================

// One general call against nocc (nocc + 1) / 2 factorised calls for the RI-K three-index term, interleaved rounds
// (order alternating), default screening. BITE_I50_ROUNDS (default 10), BITE_I50_THREADS (default 8),
// BITE_I50_WATERS ("3x2x1"). Prints per-round times, the median ratio and a 95 % t-interval of the log ratios.
TEST_CASE("measure: RI-K three-index Hessian term, one general call vs nocc(nocc+1)/2 factorised calls" *
          doctest::skip()) {
  auto env_int = [](const char* k, int d) {
    const char* v = std::getenv(k);
    return v ? std::atoi(v) : d;
  };
  const int rounds = env_int("BITE_I50_ROUNDS", 10), nt = env_int("BITE_I50_THREADS", 8);
  int wx = 3, wy = 2, wz = 1;
  if (const char* v = std::getenv("BITE_I50_WATERS")) std::sscanf(v, "%dx%dx%d", &wx, &wy, &wz);
  const auto atoms = water_cluster(wx, wy, wz);
  const Basis orb = load_basis(atoms, "def2-svp"), aux = load_basis(atoms, "def2-universal-jkfit");
  const int natom = static_cast<int>(atoms.size());
  const std::size_t g = 3 * static_cast<std::size_t>(natom);
  auto t0 = std::chrono::steady_clock::now();
  const RiK r = make_rik(orb, aux, atoms);
  const double tprep = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[i50] (H2O)_%d def2-SVP / def2-universal-jkfit: nbf %zu, naux %zu, nocc %zu, factorised calls %zu, "
              "%d threads, Gamma build (test code) %.2f s\n",
              natom / 3, r.n, r.m, r.nocc, r.nocc * (r.nocc + 1) / 2, nt, tprep);
  const ExecOptions o = opts(nt);
  const Coulomb3cWeights cb = rik_callback(orb, r);
  auto timed = [](auto&& f) {
    const auto a = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  };
  Vec Hg(g * g), Hc(g * g), Hf;
  std::vector<double> lr, lc, tg, tc, tf;
  for (int k = 0; k < rounds; ++k) {
    double a = 0, b = 0, c = 0;
    auto gen = [&] { a = timed([&] { coulomb_3c_hessian_general(orb, aux, r.Gamma.data(), natom, Hg.data(), o); }); };
    auto cal = [&] { c = timed([&] { coulomb_3c_hessian_general(orb, aux, cb, natom, Hc.data(), o); }); };
    auto fac = [&] { b = timed([&] { Hf = rik_factorised(orb, aux, r, natom, o); }); };
    if (k % 2 == 0) {
      gen();
      cal();
      fac();
    } else {
      fac();
      cal();
      gen();
    }
    tg.push_back(a);
    tc.push_back(c);
    tf.push_back(b);
    lr.push_back(std::log(b / a));
    lc.push_back(std::log(b / c));
    std::printf("[i50] round %d: general dense %.3f s, general callback %.3f s, factorised %.3f s\n", k, a, c, b);
  }
  auto stats = [&](std::vector<double> v, const char* what) {
    const std::size_t nn = v.size();
    double mean = 0.0;
    for (double x : v) mean += x;
    mean /= static_cast<double>(nn);
    double var = 0.0;
    for (double x : v) var += (x - mean) * (x - mean);
    var /= static_cast<double>(nn - 1);
    // two-sided 95 % t quantiles for n - 1 = 1..30 degrees of freedom
    static const double tq[31] = {0,     12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                                  2.201, 2.179,  2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080,
                                  2.074, 2.069,  2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
    const double t = tq[std::min<std::size_t>(nn - 1, 30)], hw = t * std::sqrt(var / static_cast<double>(nn));
    std::sort(v.begin(), v.end());
    const double med = nn % 2 ? v[nn / 2] : 0.5 * (v[nn / 2 - 1] + v[nn / 2]);
    std::printf("[i50] speed-up %s: median %.2f, geometric mean %.2f, 95 %% interval [%.2f, %.2f] (n = %zu)\n", what,
                std::exp(med), std::exp(mean), std::exp(mean - hw), std::exp(mean + hw), nn);
  };
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t nn = v.size();
    return nn % 2 ? v[nn / 2] : 0.5 * (v[nn / 2 - 1] + v[nn / 2]);
  };
  std::printf("[i50] median times: general dense %.3f s, general callback %.3f s, factorised %.3f s\n", median(tg),
              median(tc), median(tf));
  stats(lr, "factorised / general dense");
  stats(lc, "factorised / general callback");
  const double s = max_abs(Hf);
  std::printf("[i50] max|H_general - H_factorised| = %.3e (%.3e rel), callback %.3e, max|H| %.3e\n",
              max_abs_diff(Hg, Hf), max_abs_diff(Hg, Hf) / s, max_abs_diff(Hc, Hf), s);
  CHECK(max_abs_diff(Hg, Hf) <= 1e-11 * s);
}

// Low-rank route against the dense general call and the factorised loop for the RI-K term of the first k occupied
// orbitals (rank k (k + 1) / 2), interleaved rounds (rotating order), default screening. BITE_LR_NOCC ("1,2,3,5,10"),
// BITE_I50_ROUNDS (default 10), BITE_I50_THREADS (8), BITE_I50_WATERS ("3x2x1"). Per k: median times, the paired
// geometric-mean ratio route / reference with the 95 % t-interval, deviations from the dense result.
TEST_CASE("measure: low-rank RI-K Hessian term vs dense general call and factorised loop" * doctest::skip()) {
  auto env_int = [](const char* k, int d) {
    const char* v = std::getenv(k);
    return v ? std::atoi(v) : d;
  };
  const int rounds = env_int("BITE_I50_ROUNDS", 10), nt = env_int("BITE_I50_THREADS", 8);
  int wx = 3, wy = 2, wz = 1;
  if (const char* v = std::getenv("BITE_I50_WATERS")) std::sscanf(v, "%dx%dx%d", &wx, &wy, &wz);
  std::vector<std::size_t> ks;
  {
    std::string s = std::getenv("BITE_LR_NOCC") ? std::getenv("BITE_LR_NOCC") : "1,2,3,5,10";
    for (std::size_t p = 0; p < s.size();) {
      const std::size_t q = s.find(',', p);
      ks.push_back(static_cast<std::size_t>(std::atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str())));
      if (q == std::string::npos) break;
      p = q + 1;
    }
  }
  const auto atoms = water_cluster(wx, wy, wz);
  const Basis orb = load_basis(atoms, "def2-svp"), aux = load_basis(atoms, "def2-universal-jkfit");
  const int natom = static_cast<int>(atoms.size());
  const RiK r = make_rik(orb, aux, atoms);
  std::printf("[lr] (H2O)_%d def2-SVP / jkfit: nbf %zu, naux %zu, %d threads, %d rounds\n", natom / 3, r.n, r.m, nt,
              rounds);
  const ExecOptions o = opts(nt);
  auto timed = [](auto&& f) {
    const auto a = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  };
  auto interval = [](const std::vector<double>& lv, double& gm, double& lo, double& hi) {
    const std::size_t nn = lv.size();
    double mean = 0.0, var = 0.0;
    for (double x : lv) mean += x;
    mean /= static_cast<double>(nn);
    for (double x : lv) var += (x - mean) * (x - mean);
    var /= static_cast<double>(nn - 1);
    static const double tq[31] = {0,     12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                                  2.201, 2.179,  2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080,
                                  2.074, 2.069,  2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
    const double hw = tq[std::min<std::size_t>(nn - 1, 30)] * std::sqrt(var / static_cast<double>(nn));
    gm = std::exp(mean);
    lo = std::exp(mean - hw);
    hi = std::exp(mean + hw);
  };
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t nn = v.size();
    return nn % 2 ? v[nn / 2] : 0.5 * (v[nn / 2 - 1] + v[nn / 2]);
  };
  std::vector<std::size_t> rks;  // explicit ranks (first `rank` pairs of 10 occupied orbitals)
  if (const char* v = std::getenv("BITE_LR_RANKS")) {
    std::string sr = v;
    for (std::size_t p = 0; p < sr.size();) {
      const std::size_t q = sr.find(',', p);
      rks.push_back(static_cast<std::size_t>(std::atoi(sr.substr(p, q == std::string::npos ? q : q - p).c_str())));
      if (q == std::string::npos) break;
      p = q + 1;
    }
    ks.clear();
    ks = rks;
  }
  for (const std::size_t k : ks) {
    LowRank f;
    if (rks.empty()) {
      f = rik_factors(r, k);
    } else {  // truncate the factors of 10 occupied orbitals (55 pairs) to rank k
      const LowRank f10 = rik_factors(r, 10);
      f.n = f10.n;
      f.m = f10.m;
      f.rank = k;
      f.a.resize(f.n * k);
      f.b.resize(f.n * k);
      f.c.resize(f.m * k);
      for (std::size_t mu = 0; mu < f.n; ++mu)
        for (std::size_t t = 0; t < k; ++t) {
          f.a[mu * k + t] = f10.a[mu * f10.rank + t];
          f.b[mu * k + t] = f10.b[mu * f10.rank + t];
        }
      for (std::size_t P = 0; P < f.m; ++P)
        for (std::size_t t = 0; t < k; ++t) f.c[P * k + t] = f10.c[P * f10.rank + t];
      f.Gamma = gamma_factors(f.n, f.m, k, f.a, f.b, f.c);
    }
    const std::size_t g = 3 * static_cast<std::size_t>(natom);
    Vec Hd(g * g), Ha, Hfu, Hge, Hfa;
    // columns: 0 auto, 1 fused, 2 general-from-factors, 3 dense general (Gamma prebuilt), 4 factorised loop
    // (rank k = number of pairs when BITE_LR_RANKS is set, nocc otherwise)
    const char* nm[5] = {"auto", "fused", "genfac", "dense", "factorised"};
    std::vector<double> t[5];
    for (int rd = 0; rd < rounds; ++rd) {
      double tt[5] = {0, 0, 0, 0, 0};
      auto run = [&](int c) {
        switch (c) {
          case 0: tt[0] = timed([&] { Ha = lowrank_route(orb, aux, f, natom, o, LowRankRoute::Auto); }); break;
          case 1: tt[1] = timed([&] { Hfu = lowrank_route(orb, aux, f, natom, o, LowRankRoute::Fused); }); break;
          case 2: tt[2] = timed([&] { Hge = lowrank_route(orb, aux, f, natom, o, LowRankRoute::General); }); break;
          case 3: tt[3] = timed([&] { coulomb_3c_hessian_general(orb, aux, f.Gamma.data(), natom, Hd.data(), o); }); break;
          default: tt[4] = timed([&] { Hfa = lowrank_factorised(orb, aux, f, natom, o); }); break;
        }
      };
      for (int c = 0; c < 5; ++c) run((c + rd) % 5);
      for (int c = 0; c < 5; ++c) t[c].push_back(tt[c]);
    }
    std::printf("[lr] nocc %zu (rank %zu): median s:", k, f.rank);  // with BITE_LR_RANKS: first number = rank
    for (int c = 0; c < 5; ++c) std::printf(" %s %.4f", nm[c], median(t[c]));
    std::printf("\n");
    for (int c : {0, 1, 2}) {
      for (int ref : {3, 4}) {
        std::vector<double> lv;
        for (int rd = 0; rd < rounds; ++rd) lv.push_back(std::log(t[c][static_cast<std::size_t>(rd)] / t[ref][static_cast<std::size_t>(rd)]));
        double gm, lo, hi;
        interval(lv, gm, lo, hi);
        std::printf("[lr]   nocc %zu: %s / %s = %.3f [%.3f, %.3f]\n", k, nm[c], nm[ref], gm, lo, hi);
      }
    }
    const double s = max_abs(Hd);
    std::printf("[lr]   nocc %zu: rel dev vs dense: auto %.2e fused %.2e genfac %.2e factorised %.2e\n", k,
                max_abs_diff(Ha, Hd) / s, max_abs_diff(Hfu, Hd) / s, max_abs_diff(Hge, Hd) / s,
                max_abs_diff(Hfa, Hd) / s);
    CHECK(max_abs_diff(Ha, Hd) <= 1e-11 * s);
  }
}
