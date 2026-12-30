// RiExchange (bite/ri_exchange.hpp): against K from B in plain loops; the documented error bound at several thresholds;
// identical bits at 1, 3, 16 and 48 threads and for every call; UHF, weights of both signs, several densities; Q passes
// of a small buffer; the workspace cap; NaN / Inf; argument errors; the C ABI. exchange_response(): the same against plain
// loops, self-adjointness and linearity.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "drivers/parallel.hpp"  // set_ri_exchange_always_screen

using namespace bite;
using namespace bite::testing;

namespace {

struct Sys {
  std::vector<Atom> at;
  Basis orb, aux;
  DensityFitter fit;
  std::vector<ShellPair> pairs;
  Vec B;
  std::size_t n, nocc = 0;
  Vec Cocc;  // n x nocc

  explicit Sys(std::vector<Atom> a, FitOptions fo = {}, const char* basis = "def2-svp", Angular ang = Angular::Spherical)
      : at(std::move(a)), orb(load_basis(at, basis, ang)), aux(load_basis(at, "def2-universal-jkfit", ang)), fit(aux, options(fo)),
        pairs(coulomb_3c_significant_pairs(orb, aux, fit.options().exec)), B(pair_blocks_size(orb, aux, pairs)), n(orb.nbf()) {
    fit.b_tensor_pairs(orb, pairs, B.data());
    const Vec C = core_orbitals(orb, at, nocc);
    Cocc = columns(C, 0, nocc);
  }
  static FitOptions options(FitOptions fo) {
    fo.exec.screening.threshold = 1e-12;
    fo.exec.nthreads = 4;
    return fo;
  }
  Vec columns(const Vec& C, std::size_t a, std::size_t e) const {
    Vec r;
    for (std::size_t m = 0; m < n; ++m) r.insert(r.end(), &C[m * n + a], &C[m * n] + e);
    return r;
  }
  /// tau > 0: the screened path whatever it saves (the molecules are too small for it to pay)
  RiExchange screened(double tau, int nt = 4, std::size_t buf = std::size_t{256} << 20, std::size_t cap = 0) const {
    drv::set_ri_exchange_always_screen(true);
    RiExchange x = make(tau, nt, buf, cap);
    drv::set_ri_exchange_always_screen(false);
    return x;
  }
  RiExchange make(double tau, int nt = 4, std::size_t buf = std::size_t{256} << 20, std::size_t cap = 0) const {
    RiExchangeOptions o;
    o.threshold = tau, o.nthreads = nt, o.buffer_bytes = buf, o.workspace_bytes_max = cap;
    return RiExchange(orb, fit, pairs, B.data(), o);
  }
};

const Sys& chain() {
  static const Sys s(testing::alkane(10));
  return s;
}
const Sys& small() {
  static const Sys s(testing::alkane(2));
  return s;
}

Vec run(RiExchange& x, const std::vector<std::size_t>& nc, const Vec& C, const double* w = nullptr) {
  Vec K(nc.size() * x.nbf() * x.nbf(), -7.0);
  x.exchange(nc.size(), nc.data(), C.data(), K.data(), w);
  return K;
}

double max_diff(const Vec& a, const Vec& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

/// K = sum_i w_i sum_Q Z Z^T in plain loops from the listed pairs
Vec reference(const Sys& s, std::size_t r, const Vec& C, const double* w) {
  const std::size_t n = s.n, na = s.aux.nbf();
  Vec T(n * n * na, 0.0), Z(n * r * na, 0.0), K(n * n, 0.0);
  std::size_t o = 0;
  for (const ShellPair& p : s.pairs) {
    const ShellView a = s.orb.shell(p.i), b = s.orb.shell(p.j);
    for (std::size_t i = 0; i < static_cast<std::size_t>(a.nfunc); ++i)
      for (std::size_t j = 0; j < static_cast<std::size_t>(b.nfunc); ++j, o += na)
        for (std::size_t q = 0; q < na; ++q)
          T[((a.offset + i) * n + b.offset + j) * na + q] = T[((b.offset + j) * n + a.offset + i) * na + q] = s.B[o + q];
  }
  for (std::size_t m = 0; m < n; ++m)
    for (std::size_t l = 0; l < n; ++l)
      for (std::size_t i = 0; i < r; ++i)
        for (std::size_t q = 0; q < na; ++q) Z[(m * r + i) * na + q] += C[l * r + i] * T[(m * n + l) * na + q];
  for (std::size_t m = 0; m < n; ++m)
    for (std::size_t v = 0; v < n; ++v)
      for (std::size_t i = 0; i < r; ++i) {
        double x = 0.0;
        for (std::size_t q = 0; q < na; ++q) x += Z[(m * r + i) * na + q] * Z[(v * r + i) * na + q];
        K[m * n + v] += (w ? w[i] : 1.0) * x;
      }
  return K;
}

}  // namespace

TEST_CASE("RiExchange: unscreened K equals plain loops; weights of both signs, spherical and Cartesian, eigen-path fitter") {
  FitOptions eig;
  eig.solver = FitOptions::Solver::Eigen;
  eig.max_condition = 1e5;  // drops columns: B has leading zero columns
  const Sys cart(testing::water(), {}, "def2-svp", Angular::Cartesian), dropped(testing::water(), eig);
  CHECK(dropped.fit.info().ndropped > 0);
  for (const Sys* s : {&small(), &cart, &dropped}) {
    Vec w(s->nocc);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = i % 3 == 0 ? -0.7 : i % 3 == 1 ? 1.3 : 0.0;
    RiExchange x = s->make(0.0);
    for (const double* p : {static_cast<const double*>(nullptr), static_cast<const double*>(w.data())}) {
      const Vec K = run(x, {s->nocc}, s->Cocc, p), R = reference(*s, s->nocc, s->Cocc, p);
      CHECK(max_diff(K, R) <= 1e-12 * std::max(1.0, max_abs(R)));
      for (std::size_t a = 0; a < s->n; ++a)
        for (std::size_t b = 0; b < a; ++b) REQUIRE(K[a * s->n + b] == K[b * s->n + a]);
    }
    CHECK_FALSE(x.stats().screened);
  }
}

TEST_CASE("RiExchange: documented bound |K - K_unscreened| <= threshold * ncol, exact at a tiny threshold") {
  for (const Sys* p : {&chain(), &small()}) {
    const Sys& s = *p;
    RiExchange x0 = s.screened(0.0);
    const Vec K0 = run(x0, {s.nocc}, s.Cocc);
    double worst = 0.0;
    for (double tau : {1e-14, 1e-10, 1e-8, 1e-6, 1e-4}) {
      RiExchange x = s.screened(tau);
      const Vec K = run(x, {s.nocc}, s.Cocc);
      const double e = max_diff(K, K0), bound = tau * static_cast<double>(s.nocc) + 1e-13 * max_abs(K0);
      INFO("tau ", tau, " error ", e, " bound ", bound, " screened ", x.stats().screened);
      CHECK(e <= bound);
      CHECK(x.stats().screened);
      if (tau >= 1e-8 && p == &chain()) {
        CHECK(x.stats().half_fraction + x.stats().product_fraction < 1.9);
        CHECK(e > 0.0);
        worst = std::max(worst, e / (tau * static_cast<double>(s.nocc)));
      }
    }
    MESSAGE("largest error / bound: ", worst);
  }
}

TEST_CASE("RiExchange: identical bits at 1, 3, 16 and 48 threads, call to call, screened and unscreened, any buffer") {
  const Sys& s = chain();
  // UHF-like: two densities of different rank, the second with weights of both signs
  const std::size_t nb = s.nocc - 3, R = s.nocc + nb;
  Vec C, w(R, 1.0);
  for (std::size_t m = 0; m < s.n; ++m) {
    C.insert(C.end(), &s.Cocc[m * s.nocc], &s.Cocc[m * s.nocc] + s.nocc);
    C.insert(C.end(), &s.Cocc[m * s.nocc], &s.Cocc[m * s.nocc] + nb);
  }
  for (std::size_t i = s.nocc; i < R; i += 2) w[i] = -0.25;
  const std::vector<std::size_t> nc = {s.nocc, nb};
  for (double tau : {0.0, 1e-9})
    for (std::size_t buf : {std::size_t{1}, std::size_t{3} << 20, std::size_t{256} << 20}) {
      RiExchange ref = s.screened(tau, 1, buf);
      const Vec K = run(ref, nc, C, w.data());
      CHECK(ref.stats().screened == (tau > 0));
      if (buf < 1000) CHECK(ref.stats().passes > 8);
      CHECK(max_diff(K, run(ref, nc, C, w.data())) == 0.0);
      for (int nt : {3, 16, 48}) {
        RiExchange x = s.screened(tau, nt, buf);
        CHECK(bit_equal(run(x, nc, C, w.data()), K));
        CHECK(bit_equal(run(x, nc, C, w.data()), K));  // kept buffers
        CHECK(x.stats().half_fraction == ref.stats().half_fraction);
        CHECK(x.stats().product_fraction == ref.stats().product_fraction);
      }
      // each density as in a call of its own, to rounding and the bound
      RiExchange one = s.screened(tau, 4, buf);
      const Vec Ka = run(one, {s.nocc}, s.Cocc);
      CHECK(max_diff(Ka, Vec(K.begin(), K.begin() + static_cast<std::ptrdiff_t>(s.n * s.n))) <=
            2.0 * tau * static_cast<double>(s.nocc) + 1e-12 * max_abs(Ka));
    }
}

TEST_CASE("RiExchange: unscreened path with K cut into tiles (few columns per pass): plain loops, bits, both signs") {
  const Sys& s = chain();  // 250 functions, two tile rows; a pass of 8 Q has one slice of columns
  Vec w(s.nocc, 1.0);
  for (std::size_t i = 0; i < w.size(); i += 3) w[i] = -0.5;
  RiExchange x = s.make(0.0, 1, 1);
  const Vec K = run(x, {s.nocc}, s.Cocc, w.data()), R = run(*std::make_unique<RiExchange>(s.make(0.0)), {s.nocc}, s.Cocc, w.data());
  CHECK(max_diff(K, R) <= 1e-12 * max_abs(R));
  for (std::size_t a = 0; a < s.n; ++a)
    for (std::size_t b = 0; b < a; ++b) REQUIRE(K[a * s.n + b] == K[b * s.n + a]);
  for (int nt : {3, 16, 48}) {
    RiExchange y = s.make(0.0, nt, 1);
    CHECK(bit_equal(run(y, {s.nocc}, s.Cocc, w.data()), K));
  }
}

TEST_CASE("RiExchange: compact molecule takes the unscreened path with the same bits as threshold 0") {
  const Sys& s = small();
  RiExchange a = s.make(0.0), b = s.make(1e-10);
  CHECK(bit_equal(run(a, {s.nocc}, s.Cocc), run(b, {s.nocc}, s.Cocc)));
  CHECK_FALSE(b.stats().screened);
}

TEST_CASE("RiExchange: rank-deficient columns, zero columns, no columns, no densities") {
  const Sys& s = chain();
  Vec C2;  // every column twice, and a zero column
  const std::size_t r = 2 * s.nocc + 1;
  for (std::size_t m = 0; m < s.n; ++m) {
    for (int k = 0; k < 2; ++k) C2.insert(C2.end(), &s.Cocc[m * s.nocc], &s.Cocc[m * s.nocc] + s.nocc);
    C2.push_back(0.0);
  }
  RiExchange x = s.screened(1e-10);
  Vec K = run(x, {s.nocc}, s.Cocc);
  for (double& v : K) v *= 2.0;
  const Vec K2 = run(x, {r}, C2);
  CHECK(max_diff(K2, K) <= 1e-10 * static_cast<double>(2 * r) + 1e-12 * max_abs(K));
  CHECK(max_abs(run(x, {0, 0}, {})) == 0.0);
  const Vec K3 = run(x, {0, s.nocc}, s.Cocc);
  CHECK(max_abs(std::span(K3).first(s.n * s.n)) == 0.0);
  x.exchange(0, nullptr, nullptr, nullptr);
}

TEST_CASE("RiExchange: workspace cap cuts the team, keeps the bits, and refuses less than one thread") {
  const Sys& s = chain();
  RiExchange x = s.screened(1e-10, 8);
  const Vec K = run(x, {s.nocc}, s.Cocc);
  const std::size_t one = x.thread_bytes(s.nocc);
  for (std::size_t cap : {one, 3 * one}) {
    RiExchange c = s.screened(1e-10, 8, std::size_t{256} << 20, cap);
    CHECK(bit_equal(run(c, {s.nocc}, s.Cocc), K));
  }
  RiExchange c = s.screened(1e-10, 8, std::size_t{256} << 20, one - 8);
  Vec Ku(s.n * s.n, 3.0);
  CHECK_THROWS_AS(c.exchange(1, &s.nocc, s.Cocc.data(), Ku.data()), workspace_limit_error);
  CHECK(std::all_of(Ku.begin(), Ku.end(), [](double v) { return v == 3.0; }));
  CHECK(x.bytes() > 0);
  x.release_buffers();
  CHECK(bit_equal(run(x, {s.nocc}, s.Cocc), K));
}

TEST_CASE("RiExchange: NaN / Inf in C or B switch the screening off and reach K without an error") {
  const Sys& s = chain();
  for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    Vec C;
    for (std::size_t m = 0; m < s.n; ++m)
      for (int k = 0; k < 2; ++k) C.insert(C.end(), &s.Cocc[m * s.nocc], &s.Cocc[m * s.nocc] + s.nocc);
    C[5 * 2 * s.nocc + 1] = bad;  // density 0 only
    RiExchange x = s.screened(1e-10);
    const Vec K = run(x, {s.nocc, s.nocc}, C);
    CHECK_FALSE(x.stats().screened);
    CHECK_FALSE(std::isfinite(K[5 * s.n + 5]));
    CHECK(std::all_of(K.begin() + static_cast<std::ptrdiff_t>(s.n * s.n), K.end(), [](double v) { return std::isfinite(v); }));
    Vec Bb = s.B;
    Bb[7] = bad;
    RiExchangeOptions o;
    o.nthreads = 3;
    RiExchange y(s.orb, s.fit, s.pairs, Bb.data(), o);
    const Vec Kb = run(y, {s.nocc}, s.Cocc);
    CHECK_FALSE(y.stats().screened);
    CHECK_FALSE(std::isfinite(Kb[0]));
  }
}

TEST_CASE("RiExchange: weights near the underflow limit stay finite (localization)") {
  const Sys w(testing::water(), {}, "def2-svp");
  for (const Sys* s : {&w, &small(), &chain()})
    for (double tiny : {1e-300, 1e-308, 5e-324}) {
      Vec W(s->nocc, 1.0), one(s->nocc, 0.0);
      for (std::size_t i = 0; i < W.size(); ++i)
        if (i % 2 == 1) W[i] = tiny;
        else one[i] = 1.0;
      RiExchange x = s->screened(1e-10);
      const Vec K = run(x, {s->nocc}, s->Cocc, W.data());
      CHECK(x.stats().screened);
      CHECK(std::all_of(K.begin(), K.end(), [](double v) { return std::isfinite(v); }));
      CHECK(max_diff(K, run(x, {s->nocc}, s->Cocc, one.data())) <= 2e-10 * static_cast<double>(s->nocc) + 1e-12);
      const Vec all(s->nocc, tiny);
      CHECK(max_abs(run(x, {s->nocc}, s->Cocc, all.data())) <= 1e-200);
    }
}

TEST_CASE("RiExchange: exchange_if_screened builds K on the screened path only, else leaves it untouched") {
  const Sys& s = chain();
  Vec K(s.n * s.n, -7.0);
  auto untouched = [&] { return std::all_of(K.begin(), K.end(), [](double v) { return v == -7.0; }); };
  RiExchange off = s.make(0.0), pays = s.make(1e-10);  // C10: sampled or refused at once, never worth it
  CHECK_FALSE(off.can_screen());
  CHECK_FALSE(small().make(1e-10).can_screen());  // compact
  CHECK(s.screened(1e-10).can_screen());
  CHECK_FALSE(off.exchange_if_screened(1, &s.nocc, s.Cocc.data(), K.data()));
  CHECK_FALSE(pays.exchange_if_screened(1, &s.nocc, s.Cocc.data(), K.data()));
  CHECK(untouched());
  RiExchange x = s.screened(1e-10);
  const std::size_t none = 0;
  CHECK_FALSE(x.exchange_if_screened(1, &none, nullptr, K.data()));
  Vec bad = s.Cocc;
  bad[3] = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(x.exchange_if_screened(1, &s.nocc, bad.data(), K.data()));
  CHECK(untouched());
  CHECK(x.exchange_if_screened(1, &s.nocc, s.Cocc.data(), K.data()));
  CHECK(x.stats().screened);
  CHECK(bit_equal(K, run(x, {s.nocc}, s.Cocc)));
}

TEST_CASE("RiExchange: an exception in any task reaches the caller, no thread is left waiting, the next call is right") {
  const Sys& s = chain();
  for (double tau : {0.0, 1e-9})
    for (int nt : {1, 3, 16}) {
      RiExchange x = s.screened(tau, nt, std::size_t{8} << 20);  // several passes
      const Vec K = run(x, {s.nocc}, s.Cocc);
      Vec T(K.size());
      // a half transform, the last one, a product, and (unscreened: one task list) later passes
      for (long task : {0L, static_cast<long>(s.n) / 2, static_cast<long>(s.n) - 1, static_cast<long>(s.n) + 2,
                        tau == 0.0 ? 2 * static_cast<long>(s.n) + 5 : 1L}) {
        CAPTURE(tau);
        CAPTURE(nt);
        CAPTURE(task);
        drv::set_ri_exchange_fault(task);
        CHECK_THROWS_WITH_AS(x.exchange(1, &s.nocc, s.Cocc.data(), T.data()), "bite::RiExchange: injected fault",
                             std::runtime_error);
        drv::set_ri_exchange_fault(-1);
        CHECK(bit_equal(run(x, {s.nocc}, s.Cocc), K));
      }
    }
}

namespace {

/// Response sets: npert blocks n x R, values that do not decay
Vec response_sets(std::size_t npert, std::size_t n, std::size_t R) {
  Vec Y(npert * n * R);
  for (std::size_t i = 0; i < Y.size(); ++i) Y[i] = std::sin(0.7 * static_cast<double>(i) + 0.3 * static_cast<double>(i % 11));
  return Y;
}
/// V: npert blocks of n x R doubles, in each the n x ncol[d] matrices one after the other (as the C interface)
Vec respond(RiExchange& x, const std::vector<std::size_t>& nc, const Vec& C, std::size_t npert, const Vec& Y) {
  const std::size_t n = x.nbf();
  std::size_t R = 0;
  for (std::size_t c : nc) R += c;
  Vec V(npert * n * R, -7.0);
  std::vector<const double*> y;
  std::vector<double*> v;
  for (std::size_t p = 0; p < npert; ++p) {
    y.push_back(Y.data() + p * n * R);
    for (std::size_t d = 0, c = 0; d < nc.size(); c += nc[d++]) v.push_back(V.data() + p * n * R + n * c);
  }
  x.exchange_response(nc.size(), nc.data(), C.data(), npert, y.data(), v.data());
  return V;
}
/// columns [a, e) of an n x R matrix
Vec take(const double* M, std::size_t n, std::size_t R, std::size_t a, std::size_t e) {
  Vec r;
  for (std::size_t m = 0; m < n; ++m) r.insert(r.end(), M + m * R + a, M + m * R + e);
  return r;
}
/// K[c y^T + y c^T] c in plain loops: K[(c + y)(c + y)^T] - K[c c^T] - K[y y^T] by reference()
Vec response_reference(const Sys& s, std::size_t r, const Vec& c, const Vec& y) {
  Vec W;
  for (std::size_t m = 0; m < s.n; ++m) {
    for (std::size_t i = 0; i < r; ++i) W.push_back(c[m * r + i] + y[m * r + i]);
    W.insert(W.end(), &c[m * r], &c[m * r] + r);
    W.insert(W.end(), &y[m * r], &y[m * r] + r);
  }
  Vec w(3 * r, -1.0), V(s.n * r, 0.0);
  std::fill_n(w.begin(), r, 1.0);
  const Vec K = reference(s, 3 * r, W, w.data());
  for (std::size_t m = 0; m < s.n; ++m)
    for (std::size_t l = 0; l < s.n; ++l)
      for (std::size_t j = 0; j < r; ++j) V[m * r + j] += K[m * s.n + l] * c[l * r + j];
  return V;
}

}  // namespace

TEST_CASE("RiExchange response: equals plain loops; two densities, an empty one, Cartesian, dropped metric columns") {
  FitOptions eig;
  eig.solver = FitOptions::Solver::Eigen;
  eig.max_condition = 1e5;
  const Sys cart(testing::water(), {}, "def2-svp", Angular::Cartesian), dropped(testing::water(), eig);
  CHECK(dropped.fit.info().ndropped > 0);
  double worst = 0.0;
  for (const Sys* s : {&small(), &cart, &dropped}) {
    const std::size_t n = s->n, np = 3;
    for (const std::vector<std::size_t>& nc : {std::vector<std::size_t>{s->nocc}, {s->nocc - 2, 0, 2}}) {
      const Vec Y = response_sets(np, n, s->nocc);
      for (std::size_t buf : {std::size_t{1}, std::size_t{1} << 20, std::size_t{256} << 20}) {
        RiExchange x = s->make(1e-10, 3, buf);
        const Vec V = respond(x, nc, s->Cocc, np, Y);
        for (std::size_t p = 0; p < np; ++p)
          for (std::size_t d = 0, c = 0; d < nc.size(); c += nc[d++]) {
            if (nc[d] == 0) continue;
            const Vec ref = response_reference(*s, nc[d], take(s->Cocc.data(), n, s->nocc, c, c + nc[d]),
                                               take(&Y[p * n * s->nocc], n, s->nocc, c, c + nc[d]));
            const Vec got(&V[(p * s->nocc + c) * n], &V[(p * s->nocc + c) * n] + n * nc[d]);
            worst = std::max(worst, max_diff(got, ref) / max_abs(ref));
          }
      }
    }
  }
  MESSAGE("largest relative deviation from plain loops: ", worst);
  CHECK(worst <= 1e-12);
}

TEST_CASE("RiExchange response: many columns (the way through K), alone and beside a density with few, small buffers, bits") {
  const Sys& s = small();
  const std::size_t n = s.n, np = 5;
  double worst = 0.0;
  for (const std::vector<std::size_t>& nc : {std::vector<std::size_t>{n / 2}, {n / 3 + 2, 2}, {1, 0, n + 3}, {n - 1, n / 2}}) {
    const std::size_t r = std::accumulate(nc.begin(), nc.end(), std::size_t{0});
    const Vec S = response_sets(np + 1, n, r), C(S.end() - static_cast<std::ptrdiff_t>(n * r), S.end());
    for (std::size_t buf : {std::size_t{1}, std::size_t{1} << 20, std::size_t{256} << 20}) {
      RiExchange x = s.make(0.0, 1, buf);
      const Vec V = respond(x, nc, C, np, S);
      for (std::size_t p = 0; p < np; ++p)
        for (std::size_t d = 0, c = 0; d < nc.size(); c += nc[d++]) {
          if (nc[d] == 0) continue;
          const Vec ref = response_reference(s, nc[d], take(C.data(), n, r, c, c + nc[d]), take(&S[p * n * r], n, r, c, c + nc[d]));
          const Vec got(&V[(p * r + c) * n], &V[(p * r + c) * n] + n * nc[d]);
          worst = std::max(worst, max_diff(got, ref) / max_abs(ref));
        }
      for (int nt : {3, 16}) {
        RiExchange y = s.make(0.0, nt, buf);
        CHECK(bit_equal(respond(y, nc, C, np, S), V));
      }
    }
  }
  MESSAGE("largest relative deviation from plain loops: ", worst);
  CHECK(worst <= 1e-12);
}

TEST_CASE("RiExchange response: few columns avoid K, more than nbf / 3 go through K, with the same result") {
  // The same density with zero columns added on either side of the limit. The scaling tells the two ways apart: with
  // C * a, Y / a and a^2 below the smallest double, C^T (B C) is zero, so the way without K loses the half of V that needs it,
  // while the way through K forms (B Y) (B C)^T first and loses nothing.
  const Sys& s = small();
  const std::size_t n = s.n, np = 2, r = s.nocc, few = n / 3 - 1, many = n / 3 + 3;
  REQUIRE(r <= few);
  const auto padded = [&](const Vec& M, std::size_t blocks, std::size_t R, double f) {
    Vec P(blocks * n * R, 0.0);
    for (std::size_t m = 0; m < blocks * n; ++m)
      for (std::size_t j = 0; j < r; ++j) P[m * R + j] = f * M[m * r + j];
    return P;
  };
  const Vec Y = response_sets(np, n, r);
  const double a = std::ldexp(1.0, -560);
  RiExchange x = s.make(0.0);
  Vec plain[2], scaled[2];
  for (int side : {0, 1}) {
    const std::size_t R = side == 0 ? few : many;
    const auto call = [&](double f) {
      const Vec V = respond(x, {R}, padded(s.Cocc, 1, R, f), np, padded(Y, np, R, 1.0 / f));
      Vec c;
      for (std::size_t m = 0; m < np * n; ++m)
        for (std::size_t j = 0; j < r; ++j) c.push_back(V[m * R + j] / f);
      return c;
    };
    plain[side] = call(1.0), scaled[side] = call(a);
  }
  const double top = max_abs(plain[0]);
  CHECK(max_diff(plain[0], plain[1]) <= 1e-12 * top);
  CHECK(max_diff(scaled[1], plain[1]) <= 1e-12 * top);  // through K
  CHECK(max_diff(scaled[0], plain[0]) >= 1e-3 * top);   // not through K
}

TEST_CASE("RiExchange response: self-adjoint, linear, and consistent with exchange()") {
  const Sys& s = chain();
  const std::size_t n = s.n, r = s.nocc, len = n * r;
  Vec Y = response_sets(3, n, r);
  for (std::size_t i = 0; i < len; ++i) Y[2 * len + i] = 0.25 * Y[i] - 3.0 * Y[len + i];
  RiExchange x = s.make(0.0);
  const Vec V = respond(x, {r}, s.Cocc, 3, Y);
  double a = 0.0, b = 0.0, lin = 0.0;
  for (std::size_t i = 0; i < len; ++i) {
    a += Y[i] * V[len + i], b += Y[len + i] * V[i];
    lin = std::max(lin, std::fabs(0.25 * V[i] - 3.0 * V[len + i] - V[2 * len + i]));
  }
  CHECK(std::fabs(a - b) <= 1e-11 * max_abs(V) * std::sqrt(static_cast<double>(len)));
  CHECK(lin <= 1e-12 * max_abs(V));
  const Vec V1 = respond(x, {r}, s.Cocc, 1, s.Cocc), K = run(x, {r}, s.Cocc);  // Y = C: 2 K[C C^T] C
  double e = 0.0;
  for (std::size_t m = 0; m < n; ++m)
    for (std::size_t j = 0; j < r; ++j) {
      double k = 0.0;
      for (std::size_t l = 0; l < n; ++l) k += 2.0 * K[m * n + l] * s.Cocc[l * r + j];
      e = std::max(e, std::fabs(k - V1[m * r + j]));
    }
  CHECK(e <= 1e-12 * max_abs(V1));
}

TEST_CASE("RiExchange response: identical bits at 1, 3, 16 and 48 threads and call to call, buffer within its bound") {
  const Sys& s = chain();
  const std::size_t np = 7;
  const std::vector<std::size_t> nc = {s.nocc - 4, 4};
  const Vec Y = response_sets(np, s.n, s.nocc);
  Vec first;
  for (std::size_t buf : {std::size_t{1}, std::size_t{10} << 20, std::size_t{256} << 20}) {
    RiExchange ref = s.make(0.0, 1, buf);
    const Vec V = respond(ref, nc, s.Cocc, np, Y);
    if (first.empty()) first = V;
    CHECK(max_diff(V, first) <= 1e-12 * max_abs(V));
    const std::size_t z = ref.response_buffer_bytes(s.nocc, np);
    CHECK(z <= std::max(buf, 16 * (s.n + s.nocc) * s.nocc * sizeof(double)));
    CHECK(ref.bytes() >= z);
    if (buf == 1) CHECK(ref.stats().passes >= np * (s.aux.nbf() / 8));
    CHECK_FALSE(ref.stats().screened);
    // (the passes of 8 Q are slow with more threads than cores)
    for (int nt : buf == 1 ? std::vector<int>{3} : std::vector<int>{3, 16, 48}) {
      RiExchange x = s.make(0.0, nt, buf);
      CHECK(bit_equal(respond(x, nc, s.Cocc, np, Y), V));
      run(x, {s.nocc}, s.Cocc);  // shares the buffers
      CHECK(bit_equal(respond(x, nc, s.Cocc, np, Y), V));
      CHECK(x.stats().passes == ref.stats().passes);
    }
  }
}

TEST_CASE("RiExchange response: workspace cap, NaN stays in its perturbation, exceptions, argument errors, nothing to do") {
  const Sys& s = chain();
  const std::size_t np = 3, r = s.nocc, len = s.n * r;
  Vec Y = response_sets(np, s.n, r);
  RiExchange x = s.make(0.0, 8);
  const Vec V = respond(x, {r}, s.Cocc, np, Y);
  const std::size_t one = x.response_thread_bytes(r);
  for (std::size_t cap : {one, 3 * one}) {
    RiExchange c = s.make(0.0, 8, std::size_t{256} << 20, cap);
    CHECK(bit_equal(respond(c, {r}, s.Cocc, np, Y), V));
  }
  RiExchange c = s.make(0.0, 8, std::size_t{256} << 20, one - 8);
  CHECK_THROWS_AS(respond(c, {r}, s.Cocc, np, Y), workspace_limit_error);
  for (long task : {0L, static_cast<long>(s.n) - 1, 5L}) {
    drv::set_ri_exchange_fault(task);
    CHECK_THROWS_WITH_AS(respond(x, {r}, s.Cocc, np, Y), "bite::RiExchange: injected fault", std::runtime_error);
    drv::set_ri_exchange_fault(-1);
    CHECK(bit_equal(respond(x, {r}, s.Cocc, np, Y), V));
  }
  Y[len + 5] = std::numeric_limits<double>::quiet_NaN();
  const Vec N = respond(x, {r}, s.Cocc, np, Y);
  const auto finite = [&](std::size_t p) {
    return std::all_of(&N[p * len], &N[p * len] + len, [](double v) { return std::isfinite(v); });
  };
  CHECK(finite(0));
  CHECK_FALSE(finite(1));
  CHECK(finite(2));

  const double* y[1] = {Y.data()};
  const double* y0[1] = {nullptr};
  Vec out(len, 3.0);
  double* v[1] = {out.data()};
  double* v0[1] = {nullptr};
  CHECK_THROWS_AS(x.exchange_response(1, nullptr, s.Cocc.data(), 1, y, v), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange_response(1, &r, nullptr, 1, y, v), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange_response(1, &r, s.Cocc.data(), 1, nullptr, v), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange_response(1, &r, s.Cocc.data(), 1, y, nullptr), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange_response(1, &r, s.Cocc.data(), 1, y0, v), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange_response(1, &r, s.Cocc.data(), 1, y, v0), std::invalid_argument);
  // V must not overlap C, Y or itself; blocks that touch are fine
  Vec yy = response_sets(3, s.n, r), cc = s.Cocc;
  cc.resize(2 * len);
  const Vec keep = yy;
  const double* y3[2] = {yy.data(), &yy[len]};
  double* bad[4][2] = {{yy.data(), out.data()}, {out.data(), &yy[2 * len - 1]}, {&cc[len - 1], out.data()}, {out.data(), out.data()}};
  for (auto& b : bad) CHECK_THROWS_AS(x.exchange_response(1, &r, cc.data(), 2, y3, b), std::invalid_argument);
  CHECK(bit_equal(yy, keep));
  CHECK(std::all_of(out.begin(), out.end(), [](double q) { return q == 3.0; }));
  double* touch[2] = {&yy[2 * len], out.data()};
  x.exchange_response(1, &r, cc.data(), 2, y3, touch);
  CHECK(bit_equal(Vec(&yy[0], &yy[0] + 2 * len), Vec(&keep[0], &keep[0] + 2 * len)));
  out.assign(len, 3.0);
  const std::size_t none = 0;
  x.exchange_response(0, nullptr, nullptr, 1, y, v);
  x.exchange_response(1, &r, s.Cocc.data(), 0, nullptr, nullptr);
  x.exchange_response(1, &none, nullptr, 1, y0, v0);
  CHECK(std::all_of(out.begin(), out.end(), [](double q) { return q == 3.0; }));
}

TEST_CASE("RiExchange: argument errors") {
  const Sys& s = small();
  RiExchangeOptions o;
  auto make = [&](const std::vector<ShellPair>& p, const double* B) { return RiExchange(s.orb, s.fit, p, B, o); };
  CHECK_THROWS_AS(make({{1, 2}}, s.B.data()), std::invalid_argument);
  CHECK_THROWS_AS(make({{2, 1}, {0, 0}, {2, 1}}, s.B.data()), std::invalid_argument);
  CHECK_THROWS_AS(make({{100000, 1}}, s.B.data()), std::invalid_argument);
  CHECK_THROWS_AS(make(s.pairs, nullptr), std::invalid_argument);
  o.threshold = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS_AS(make(s.pairs, s.B.data()), std::invalid_argument);
  o = {};
  o.nthreads = max_nthreads + 1;
  CHECK_THROWS_AS(make(s.pairs, s.B.data()), std::invalid_argument);
  RiExchange x = s.make(0.0);
  Vec K(s.n * s.n);
  CHECK_THROWS_AS(x.exchange(1, &s.nocc, nullptr, K.data()), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange(1, &s.nocc, s.Cocc.data(), nullptr), std::invalid_argument);
  CHECK_THROWS_AS(x.exchange(1, nullptr, s.Cocc.data(), K.data()), std::invalid_argument);
}
