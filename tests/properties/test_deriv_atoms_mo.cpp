// MO-transformed per-atom RI three-index derivatives (bite/derivatives.hpp, follow-up i51b of BITE #51), no libcint:
//  * coulomb_3c_deriv_atoms_mo / _half against the dense coulomb_3c_deriv_orb / _aux tensors assigned to atoms and
//    contracted with c1, c2 by plain loops (screening off; omega 0, 0.3, -0.3; spherical and cartesian; water and
//    COFNH2 def2-SVP / def2-universal-jkfit, synthetic generally contracted shells l <= 9 with an auxiliary-only atom);
//    criterion 1e-12 max|out|; sum over every atom = 0 (1e-12 max|out|); mo = c1^T half;
//  * 5-point central differences (h = 1e-3 bohr) of the half- and fully transformed coulomb_3c tensors with the shells
//    of the atom moved, criterion 1e-9 max|out|;
//  * bit-identical for 1, 3 and 8 threads (screening off and on, both forms); streamed form = pointer form; atom
//    subsets, order, repeats, atoms without shells; small buffer_bytes (several column blocks and atom batches) equal
//    to rounding; default screening against off; argument errors; C ABI (bit-identical to C++).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "common/molecules.hpp"
#include "common/portable_random.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using Vec = std::vector<double>;

BasisSet load(const char* name) {
  return load_gaussian94(std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / (std::string(name) + ".gbs"));
}

double maxabs(const Vec& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

double maxdiff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for (std::size_t e = 0; e < a.size(); ++e) d = std::max(d, std::abs(a[e] - b[e]));
  return d;
}

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

Vec random_vec(std::size_t n, unsigned seed) {
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> u(-1.0, 1.0);
  Vec m(n);
  for (double& x : m) x = u(rng);
  return m;
}

ExecOptions opts(int nthreads, double omega = 0.0, bool screen = false) {
  ExecOptions o;
  o.nthreads = nthreads;
  o.omega = omega;
  if (!screen) o.screening = Screening::off();
  return o;
}

std::vector<Shell> shells_of(const Basis& b) { return {b.input_shells().begin(), b.input_shells().end()}; }

std::vector<int> iota(int n) {
  std::vector<int> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = i;
  return v;
}

std::vector<int> function_atoms(const Basis& b) {
  std::vector<int> f(b.nbf());
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (int k = 0; k < b.shell(i).nfunc; ++k) f[b.shell(i).offset + static_cast<std::size_t>(k)] = b.shell(i).atom;
  return f;
}

std::vector<Atom> cofn() {
  using bite::testing::detail::atom_ang;
  return {atom_ang(6, 0, 0, 0),         atom_ang(8, 0, 1.20, 0),     atom_ang(7, 1.15, -0.70, 0.05),
          atom_ang(9, -1.10, -0.75, -0.10), atom_ang(1, 1.20, -1.70, 0.10), atom_ang(1, 2.00, -0.15, -0.20)};
}

struct Spec {
  int atom, l, nprim, ncontr;
};
std::vector<Shell> synthetic(const std::vector<Spec>& specs, unsigned seed) {
  const double pos[4][3] = {{0.0, 0.0, 0.0}, {1.4, 0.3, -0.2}, {-0.5, 1.6, 0.9}, {0.8, -1.1, 1.3}};
  std::mt19937_64 rng(seed);
  bite::testing::uniform_real_distribution<double> ulog(std::log(0.2), std::log(5.0));
  bite::testing::uniform_real_distribution<double> uc(0.2, 1.0);
  std::vector<Shell> s;
  for (const Spec& sp : specs) {
    Shell sh;
    sh.l = sp.l;
    sh.atom = sp.atom;
    sh.ncontr = sp.ncontr;
    sh.center = {pos[sp.atom][0], pos[sp.atom][1], pos[sp.atom][2]};
    for (int p = 0; p < sp.nprim; ++p) sh.exponents.push_back(std::exp(ulog(rng)));
    for (int k = 0; k < sp.nprim * sp.ncontr; ++k) sh.coefficients.push_back(uc(rng));
    s.push_back(sh);
  }
  return s;
}
// the orbital shells of atom 0 are split: the l = 9 shell is listed last (atom shells not contiguous)
std::vector<Shell> synthetic_orb() {
  return synthetic({{0, 0, 3, 2}, {0, 1, 2, 1}, {0, 4, 2, 2}, {1, 2, 2, 2}, {1, 3, 1, 1}, {1, 7, 1, 1}, {2, 5, 2, 1},
                    {2, 1, 3, 2}, {2, 0, 1, 1}, {0, 9, 1, 1}},
                   4711);
}
// auxiliary shells on atoms 0-2 and on atom 3, which has no orbital shells
std::vector<Shell> synthetic_aux() {
  return synthetic({{0, 0, 2, 1}, {0, 3, 1, 1}, {1, 1, 2, 2}, {1, 6, 1, 1}, {0, 9, 1, 1}, {2, 2, 2, 1}, {2, 8, 1, 1},
                    {3, 0, 1, 1}, {3, 4, 2, 1}},
                   815);
}

struct Case {
  std::string name;
  std::vector<Shell> orb, aux;
  Angular ang;
  int natom;
};

std::vector<Case> cases() {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  std::vector<Case> c;
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const std::string tag = ang == Angular::Spherical ? " sph" : " cart";
    c.push_back({"water/def2-SVP+jkfit" + tag, shells_of(make_basis(water(), svp, ang)),
                 shells_of(make_basis(water(), jk, ang)), ang, 3});
    c.push_back({"COFNH2/def2-SVP+jkfit" + tag, shells_of(make_basis(cofn(), svp, ang)),
                 shells_of(make_basis(cofn(), jk, ang)), ang, 6});
    c.push_back({"synthetic l<=9" + tag, synthetic_orb(), synthetic_aux(), ang, 4});
  }
  return c;
}

// Dense reference [T][x][p][i][P] for every atom: total derivative from the dense tensors, contracted by loops.
// c1 empty: identity (half form).
Vec dense_reference(const Basis& o, const Basis& x, int natom, const Vec& c1, std::size_t n1, const Vec& c2,
                    std::size_t n2, const ExecOptions& op) {
  const std::size_t n = o.nbf(), m = x.nbf(), NA = static_cast<std::size_t>(natom);
  const bool ident = c1.empty();
  const Vec O = coulomb_3c_deriv_orb(o, x, op), A = coulomb_3c_deriv_aux(o, x, op);
  const std::vector<int> fo = function_atoms(o), fx = function_atoms(x);
  Vec r(NA * 3 * n1 * n2 * m, 0.0), Dt(n * n * m), H(n * n2 * m);
  for (std::size_t T = 0; T < NA; ++T)
    for (std::size_t xx = 0; xx < 3; ++xx) {
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t P = 0; P < m; ++P) {
            double s = 0.0;
            if (fo[mu] == static_cast<int>(T)) s += O[((xx * n + mu) * n + nu) * m + P];
            if (fo[nu] == static_cast<int>(T)) s += O[((xx * n + nu) * n + mu) * m + P];
            if (fx[P] == static_cast<int>(T)) s += A[((xx * n + mu) * n + nu) * m + P];
            Dt[(mu * n + nu) * m + P] = s;
          }
      std::fill(H.begin(), H.end(), 0.0);
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu < n; ++nu)
          for (std::size_t i = 0; i < n2; ++i) {
            const double c = c2[nu * n2 + i];
            for (std::size_t P = 0; P < m; ++P) H[(mu * n2 + i) * m + P] += c * Dt[(mu * n + nu) * m + P];
          }
      double* g = r.data() + (T * 3 + xx) * n1 * n2 * m;
      if (ident) {
        std::copy(H.begin(), H.end(), g);
        continue;
      }
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t p = 0; p < n1; ++p) {
          const double c = c1[mu * n1 + p];
          for (std::size_t e = 0; e < n2 * m; ++e) g[p * n2 * m + e] += c * H[mu * n2 * m + e];
        }
    }
  return r;
}

// sum over atoms of [natom][len]
Vec atom_sum(const Vec& out, std::size_t natom) {
  const std::size_t len = out.size() / natom;
  Vec s(len, 0.0);
  for (std::size_t A = 0; A < natom; ++A)
    for (std::size_t e = 0; e < len; ++e) s[e] += out[A * len + e];
  return s;
}

Basis displaced(const std::vector<Shell>& s0, Angular ang, int A, int x, double st) {
  std::vector<Shell> s = s0;
  for (Shell& sh : s)
    if (sh.atom == A) sh.center[static_cast<std::size_t>(x)] += st;
  return Basis(s, ang);
}

MOCoefficients mo(const Vec& c, std::size_t nmo) { return {nmo, std::span<const double>(c)}; }

}  // namespace

TEST_CASE("coulomb_3c_deriv_atoms_mo / _half vs the dense derivative tensors contracted by loops, invariance") {
  unsigned seed = 900;
  for (const Case& cs : cases()) {
    const Basis o(cs.orb, cs.ang), x(cs.aux, cs.ang);
    const std::size_t n = o.nbf(), m = x.nbf(), NA = static_cast<std::size_t>(cs.natom);
    const std::size_t n1 = n > 4 ? n - 3 : n, n2 = 5;
    const Vec c1 = random_vec(n * n1, ++seed), c2 = random_vec(n * n2, ++seed);
    const std::vector<int> all = iota(cs.natom);
    for (double omega : {0.0, 0.3, -0.3}) {
      const ExecOptions op = opts(0, omega);
      const Vec rmo = dense_reference(o, x, cs.natom, c1, n1, c2, n2, op);
      const Vec rh = dense_reference(o, x, cs.natom, Vec{}, n, c2, n2, op);
      const Vec gmo = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, op);
      const Vec gh = coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), all, op);
      const double Smo = maxabs(rmo), Sh = maxabs(rh);
      const double emo = maxdiff(gmo, rmo) / Smo, eh = maxdiff(gh, rh) / Sh;
      const double tmo = maxabs(atom_sum(gmo, NA)) / Smo, th = maxabs(atom_sum(gh, NA)) / Sh;
      // mo = c1^T half
      Vec t(gmo.size(), 0.0);
      for (std::size_t kx = 0; kx < 3 * NA; ++kx)
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t p = 0; p < n1; ++p)
            for (std::size_t e = 0; e < n2 * m; ++e)
              t[(kx * n1 + p) * n2 * m + e] += c1[mu * n1 + p] * gh[(kx * n + mu) * n2 * m + e];
      const double eth = maxdiff(t, gmo) / Smo;
      INFO(cs.name << " omega " << omega);
      std::printf("[deriv_atoms_mo] %-30s omega %+.1f n=%zu naux=%zu vs dense: mo %.1e half %.1e; sum_A %.1e %.1e; "
                  "mo vs c1^T half %.1e\n",
                  cs.name.c_str(), omega, n, m, emo, eh, tmo, th, eth);
      CHECK(Smo > 0.0);
      CHECK(Sh > 0.0);
      CHECK(emo <= 1e-12);
      CHECK(eh <= 1e-12);
      CHECK(tmo <= 1e-12);
      CHECK(th <= 1e-12);
      CHECK(eth <= 1e-12);
    }
  }
}

TEST_CASE("coulomb_3c_deriv_atoms_mo / _half vs 5-point FD of the transformed coulomb_3c tensor (h = 1e-3)") {
  constexpr double h = 1e-3, tol = 1e-9;
  const double step[4] = {-2 * h, -h, h, 2 * h}, coef[4] = {1.0, -8.0, 8.0, -1.0};
  unsigned seed = 1300;
  for (const Case& cs : cases()) {
    if (cs.name.find("COFN") != std::string::npos) continue;
    for (double omega : {0.0, -0.3}) {
      const Basis o(cs.orb, cs.ang), x(cs.aux, cs.ang);
      const std::size_t n = o.nbf(), m = x.nbf(), n1 = 4, n2 = 3, lh = n * n2 * m, lm = n1 * n2 * m;
      const Vec c1 = random_vec(n * n1, ++seed), c2 = random_vec(n * n2, ++seed);
      const ExecOptions op = opts(0, omega);
      const std::vector<int> all = iota(cs.natom);
      const Vec gh = coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), all, op);
      const Vec gmo = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, op);
      double eh = 0.0, emo = 0.0;
      for (int A = 0; A < cs.natom; ++A)
        for (int xx = 0; xx < 3; ++xx) {
          Vec fh(lh, 0.0), fm(lm, 0.0);
          for (int s = 0; s < 4; ++s) {
            const Basis od = displaced(cs.orb, cs.ang, A, xx, step[s]), xd = displaced(cs.aux, cs.ang, A, xx, step[s]);
            const Vec T = coulomb_3c(od, xd, op);  // [mu][nu][P]
            Vec H(lh, 0.0);
            for (std::size_t mu = 0; mu < n; ++mu)
              for (std::size_t nu = 0; nu < n; ++nu)
                for (std::size_t i = 0; i < n2; ++i)
                  for (std::size_t P = 0; P < m; ++P) H[(mu * n2 + i) * m + P] += c2[nu * n2 + i] * T[(mu * n + nu) * m + P];
            for (std::size_t e = 0; e < lh; ++e) fh[e] += coef[s] * H[e];
            for (std::size_t mu = 0; mu < n; ++mu)
              for (std::size_t p = 0; p < n1; ++p)
                for (std::size_t e = 0; e < n2 * m; ++e) fm[p * n2 * m + e] += coef[s] * c1[mu * n1 + p] * H[mu * n2 * m + e];
          }
          const std::size_t k = 3 * static_cast<std::size_t>(A) + static_cast<std::size_t>(xx);
          for (std::size_t e = 0; e < lh; ++e) eh = std::max(eh, std::abs(gh[k * lh + e] - fh[e] / (12 * h)));
          for (std::size_t e = 0; e < lm; ++e) emo = std::max(emo, std::abs(gmo[k * lm + e] - fm[e] / (12 * h)));
        }
      std::printf("[deriv_atoms_mo] FD %-30s omega %+.1f: half %.1e mo %.1e (x max|out|; abs %.1e %.1e)\n",
                  cs.name.c_str(), omega, eh / maxabs(gh), emo / maxabs(gmo), eh, emo);
      INFO(cs.name << " omega " << omega);
      CHECK(eh <= tol * maxabs(gh));
      CHECK(emo <= tol * maxabs(gmo));
    }
  }
}

TEST_CASE("coulomb_3c_deriv_atoms_mo: threads, streamed form, atom lists, buffer_bytes, screening") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis o = make_basis(cofn(), svp, ang), x = make_basis(cofn(), jk, ang);
    const std::size_t n = o.nbf(), m = x.nbf(), n1 = n, n2 = 7, blk = 3 * n1 * n2 * m, bh = 3 * n * n2 * m;
    const Vec c1 = random_vec(n * n1, 41), c2 = random_vec(n * n2, 42);
    const std::vector<int> all = iota(6), list = {3, 0, 7, 3, 5};  // repeat and an atom without shells
    for (bool screen : {false, true})
      for (double omega : {0.0, -0.3}) {
        INFO("ang " << (ang == Angular::Spherical ? "sph" : "cart") << " screen " << screen << " omega " << omega);
        const Vec r1 = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), list, opts(1, omega, screen));
        const Vec r3 = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), list, opts(3, omega, screen));
        const Vec r8 = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), list, opts(8, omega, screen));
        CHECK(same_bits(r1, r3));
        CHECK(same_bits(r1, r8));
        const Vec h1 = coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), list, opts(1, omega, screen));
        const Vec h8 = coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), list, opts(8, omega, screen));
        CHECK(same_bits(h1, h8));
        // the atom without shells gives zeros, the repeat a copy
        CHECK(maxabs(Vec(r1.begin() + 2 * static_cast<std::ptrdiff_t>(blk), r1.begin() + 3 * static_cast<std::ptrdiff_t>(blk))) == 0.0);
        CHECK(std::memcmp(r1.data(), r1.data() + 3 * blk, blk * sizeof(double)) == 0);
        // streamed form: the same blocks in list order (one batch at the default buffer_bytes: the same bits)
        std::vector<std::size_t> seen;
        Vec s(r1.size());
        coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), list,
                                  [&](std::size_t k, std::span<const double> b) {
                                    REQUIRE(b.size() == blk);
                                    seen.push_back(k);
                                    std::copy(b.begin(), b.end(), s.begin() + static_cast<std::ptrdiff_t>(k * blk));
                                  },
                                  opts(8, omega, screen));
        CHECK(seen == std::vector<std::size_t>{0, 1, 2, 3, 4});
        CHECK(same_bits(s, r1));
        Vec sh(h1.size());
        coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), list,
                                    [&](std::size_t k, std::span<const double> b) {
                                      std::copy(b.begin(), b.end(), sh.begin() + static_cast<std::ptrdiff_t>(k * bh));
                                    },
                                    opts(3, omega, screen));
        CHECK(same_bits(sh, h1));
        // against the full list (same atom, other batch: equal to rounding)
        const Vec full = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, opts(8, omega, screen));
        const double S = maxabs(full);
        const std::size_t map[5] = {3, 0, 99, 3, 5};
        double ea = 0.0;
        for (std::size_t k = 0; k < 5; ++k) {
          if (map[k] == 99) continue;
          for (std::size_t e = 0; e < blk; ++e) ea = std::max(ea, std::abs(r1[k * blk + e] - full[map[k] * blk + e]));
        }
        CHECK(ea <= 1e-14 * S);
        // small buffer_bytes: several column blocks (pointer form) and one atom per batch (streamed), equal to rounding
        ExecOptions small = opts(8, omega, screen);
        small.buffer_bytes = 3 * blk * sizeof(double);
        const Vec rs = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, small);
        double es = maxdiff(rs, full);
        small.buffer_bytes = 1;  // one auxiliary shell per block, one atom per batch
        const Vec rt = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, small);
        es = std::max(es, maxdiff(rt, full));
        Vec st(full.size());
        std::size_t calls = 0;
        coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all,
                                  [&](std::size_t k, std::span<const double> b) {
                                    ++calls;
                                    std::copy(b.begin(), b.end(), st.begin() + static_cast<std::ptrdiff_t>(k * blk));
                                  },
                                  small);
        es = std::max(es, maxdiff(st, full));
        std::printf("[deriv_atoms_mo] COFNH2 %s screen %d omega %+.1f: subset %.1e, small buffer_bytes %.1e (x max|out|)\n",
                    ang == Angular::Spherical ? "sph" : "cart", screen ? 1 : 0, omega, ea / S, es / S);
        CHECK(calls == 6);
        CHECK(es <= 1e-14 * S);
      }
    // default screening against off
    const Vec off = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, opts(8));
    ExecOptions d;
    d.nthreads = 8;
    const Vec on = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, d);
    std::printf("[deriv_atoms_mo] COFNH2 default screening vs off: %.1e (max|out| %.1f)\n", maxdiff(on, off), maxabs(off));
    CHECK(maxdiff(on, off) <= 1e-11);
  }
}

TEST_CASE("coulomb_3c_deriv_atoms_mo: screening error within the budget of the skipped triples") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const auto mol = water_dimer_far();
  const Basis o = make_basis(mol, svp, Angular::Spherical), x = make_basis(mol, jk, Angular::Spherical);
  const std::size_t n = o.nbf(), n1 = n, n2 = 3, ns = o.nshell();
  const Vec c1 = random_vec(n * n1, 61), c2 = random_vec(n * n2, 62);
  const std::vector<int> all = iota(static_cast<int>(mol.size()));
  // a[s] = max_p sum_{mu in s} |c[mu][p]|
  auto colw = [&](const Vec& c, std::size_t nmo) {
    Vec a(ns, 0.0);
    for (std::size_t s = 0; s < ns; ++s)
      for (std::size_t p = 0; p < nmo; ++p) {
        double t = 0.0;
        for (int f = 0; f < o.shell(s).nfunc; ++f) t += std::abs(c[(o.shell(s).offset + static_cast<std::size_t>(f)) * nmo + p]);
        a[s] = std::max(a[s], t);
      }
    return a;
  };
  const Vec a1 = colw(c1, n1), a2 = colw(c2, n2);
  std::vector<ShellPair> pairs;
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  for (double omega : {0.0, -0.3}) {
    const Coulomb3cDerivBounds bnd = coulomb_3c_deriv_bounds(o, pairs, x, opts(1, omega, true));
    const Vec ref = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, opts(8, omega));
    for (double tau : {1e-8, 1e-10, 1e-12}) {
      ExecOptions op = opts(8, omega, true);
      op.screening.threshold = tau;
      const Vec g = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), all, op);
      double budget = 0.0;
      std::size_t skipped = 0;
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        const std::size_t i = pairs[p].i, j = pairs[p].j;
        const double w = i == j ? a1[i] * a2[i] : a1[i] * a2[j] + a1[j] * a2[i];
        for (std::size_t k = 0; k < x.nshell(); ++k)
          if (bnd(p, k) * w < tau) {
            budget += bnd(p, k) * w;
            ++skipped;
          }
      }
      const double err = maxdiff(g, ref);
      std::printf("[deriv_atoms_mo] screening water dimer 10 A omega %+.1f tau %.0e: skipped %zu of %zu triples, "
                  "max err %.1e, budget %.1e (max|out| %.1f)\n",
                  omega, tau, skipped, pairs.size() * x.nshell(), err, budget, maxabs(ref));
      CHECK(err <= budget + 1e-14 * maxabs(ref));
      if (tau == 1e-8) CHECK(skipped > 0);
    }
  }
}

TEST_CASE("coulomb_3c_deriv_atoms_mo: empty dimensions and argument errors") {
  const BasisSet svp = load("def2-svp"), jk = load("def2-universal-jkfit");
  const Basis o = make_basis(water(), svp, Angular::Spherical), x = make_basis(water(), jk, Angular::Spherical);
  const Basis xc = make_basis(water(), jk, Angular::Cartesian);
  const std::size_t n = o.nbf(), m = x.nbf();
  const Vec c1 = random_vec(n * 3, 7), c2 = random_vec(n * 2, 8);
  const std::vector<int> all = iota(3);
  // nmo2 = 0: empty output; the streamed form still sees every entry
  CHECK(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), MOCoefficients{0, {}}, all).empty());
  std::size_t calls = 0;
  coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), MOCoefficients{0, {}}, all,
                            [&](std::size_t, std::span<const double> b) { calls += b.empty() ? 1 : 100; });
  CHECK(calls == 3);
  CHECK(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), mo(c2, 2), std::vector<int>{}).empty());
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 4), mo(c2, 2), all), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_half(o, x, mo(c2, 3), all), std::invalid_argument);
  // an absurd nmo is an argument error, not an allocation failure of the vector overloads
  const std::size_t huge = std::size_t{1} << 62;
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, MOCoefficients{huge, c1}, mo(c2, 2), all), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), MOCoefficients{huge, c2}, all), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_half(o, x, MOCoefficients{huge, c2}, all), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, xc, mo(c1, 3), mo(c2, 2), all), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), mo(c2, 2), std::vector<int>{0, -1}), std::invalid_argument);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), mo(c2, 2), all,
                                            std::function<void(std::size_t, std::span<const double>)>{}),
                  std::invalid_argument);
  Vec out(3 * 3 * 3 * 2 * m);
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_mo(o, x, mo(c1, 3), mo(c2, 2), all, static_cast<double*>(nullptr)),
                  std::invalid_argument);
  // an exception from the sink propagates
  CHECK_THROWS_AS(coulomb_3c_deriv_atoms_half(o, x, mo(c2, 2), all,
                                              [](std::size_t, std::span<const double>) { throw std::runtime_error("x"); }),
                  std::runtime_error);
}

TEST_CASE("bite_coulomb_3c_deriv_atoms_mo / _half (C ABI): bit-identical to C++, errors") {
  const auto atoms = water();
  const std::filesystem::path dir = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis";
  std::vector<int> Z;
  std::vector<double> xyz;
  for (const Atom& a : atoms) {
    Z.push_back(a.Z);
    xyz.insert(xyz.end(), a.position.begin(), a.position.end());
  }
  bite_basis* ob = nullptr;
  bite_basis* xb = nullptr;
  REQUIRE(bite_basis_from_gaussian94(&ob, (dir / "def2-svp.gbs").string().c_str(), 3, Z.data(), xyz.data(), 1,
                                     BITE_NORM_UNIT) == 0);
  REQUIRE(bite_basis_from_gaussian94(&xb, (dir / "def2-universal-jkfit.gbs").string().c_str(), 3, Z.data(),
                                     xyz.data(), 1, BITE_NORM_UNIT) == 0);
  const Basis o = make_basis(atoms, load("def2-svp"), Angular::Spherical);
  const Basis x = make_basis(atoms, load("def2-universal-jkfit"), Angular::Spherical);
  const std::size_t n = o.nbf(), n1 = 6, n2 = 4;
  const Vec c1 = random_vec(n * n1, 17), c2 = random_vec(n * n2, 18);
  const std::vector<int> list = {2, 0, 2};
  const std::vector<int64_t> l64 = {2, 0, 2};
  bite_exec_options eo{};
  REQUIRE(bite_exec_options_init(&eo) == BITE_OK);
  eo.nthreads = 3;
  eo.omega = 0.3;
  ExecOptions op;
  op.nthreads = 1;
  op.omega = 0.3;
  const int64_t i1 = static_cast<int64_t>(n1), i2 = static_cast<int64_t>(n2), l1 = static_cast<int64_t>(c1.size()),
                l2 = static_cast<int64_t>(c2.size());
  const Vec ref = coulomb_3c_deriv_atoms_mo(o, x, mo(c1, n1), mo(c2, n2), list, op);
  const int64_t nr = static_cast<int64_t>(ref.size());
  Vec out(ref.size(), -7.0);
  CHECK(bite_coulomb_3c_deriv_atoms_mo(ob, nullptr, xb, nullptr, 3, c1.data(), i1, l1, c2.data(), i2, l2, l64.data(), 3,
                                       out.data(), nr, &eo) == BITE_OK);
  CHECK(same_bits(out, ref));
  const Vec refh = coulomb_3c_deriv_atoms_half(o, x, mo(c2, n2), list, op);
  Vec outh(refh.size(), -7.0);
  CHECK(bite_coulomb_3c_deriv_atoms_half(ob, nullptr, xb, nullptr, 3, c2.data(), i2, l2, l64.data(), 3, outh.data(),
                                         static_cast<int64_t>(outh.size()), &eo) == BITE_OK);
  CHECK(same_bits(outh, refh));
  // errors leave out untouched
  Vec sent(ref.size(), -7.0);
  CHECK(bite_coulomb_3c_deriv_atoms_mo(ob, nullptr, xb, nullptr, 3, c1.data(), i1, l1 - 1, c2.data(), i2, l2,
                                       l64.data(), 3, sent.data(), nr, &eo) != BITE_OK);
  CHECK(bite_coulomb_3c_deriv_atoms_mo(ob, nullptr, xb, nullptr, 3, c1.data(), i1, l1, c2.data(), i2, l2, l64.data(), 3,
                                       sent.data(), nr - 1, &eo) == BITE_ERR_BUFFER_TOO_SMALL);
  CHECK(bite_coulomb_3c_deriv_atoms_mo(ob, nullptr, xb, nullptr, 3, c1.data(), -1, l1, c2.data(), i2, l2, l64.data(), 3,
                                       sent.data(), nr, &eo) != BITE_OK);
  const std::vector<int64_t> bad = {3};
  CHECK(bite_coulomb_3c_deriv_atoms_half(ob, nullptr, xb, nullptr, 3, c2.data(), i2, l2, bad.data(), 1, sent.data(), nr,
                                         &eo) != BITE_OK);
  CHECK(bite_coulomb_3c_deriv_atoms_mo(nullptr, nullptr, xb, nullptr, 3, c1.data(), i1, l1, c2.data(), i2, l2,
                                       l64.data(), 3, sent.data(), nr, &eo) != BITE_OK);
  CHECK(bite_coulomb_3c_deriv_atoms_half(ob, nullptr, xb, nullptr, 3, nullptr, i2, l2, l64.data(), 3, sent.data(), nr,
                                         &eo) != BITE_OK);
  CHECK(std::all_of(sent.begin(), sent.end(), [](double v) { return v == -7.0; }));
  bite_basis_destroy(ob);
  bite_basis_destroy(xb);
}
