// kernel::coulomb_4c_tile_grad (weighted gradient of one bra pair against a list of ket pairs, the ket batches of
// coulomb_4c_gradient) against kernel::coulomb_4c_deriv contracted with the same weights. Random spherical segmented shells
// with l <= 2 and 1-6 primitives, every class with both pair L <= 2, omega = 0 / erf / erfc: every centre piece agrees to
// 1e-13 of sum |w| times the Schwarz bound of the derivative; a ket's result has the same bits whatever other kets are in
// the list; NaN weights and NaN pair data give NaN; pairs the kernel does not take are refused.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "bite/basis.hpp"
#include "common/random_shells.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

using std::size_t;

double schwarz(const kernel::ShellPairData& d) {
  kernel::Workspace w;
  std::vector<double> dg(static_cast<size_t>(d.nrows));
  kernel::coulomb_4c_diag(d, 0.0, w, dg.data());
  return std::sqrt(*std::max_element(dg.begin(), dg.end()));
}

struct GradPairs {
  kernel::Workspace ws;
  std::vector<kernel::DerivPair> d;
  std::vector<kernel::TileGradPair> t;
  std::vector<double> q, qd;
  explicit GradPairs(const Basis& b) {
    d.reserve(b.nshell() * b.nshell());  // TileGradPair::base points into d
    for (size_t i = 0; i < b.nshell(); ++i)
      for (size_t j = 0; j < b.nshell(); ++j) {
        if (b.shell(i).l + b.shell(j).l > kernel::kTileGradMaxL) continue;
        d.push_back(kernel::make_deriv_pair(b.shell(i), b.shell(j), Angular::Spherical, kernel::kPairNeedA | kernel::kPairNeedB, ws));
        t.push_back(kernel::make_tile_grad_pair(d.back(), ws));
        q.push_back(schwarz(d.back().base));
        qd.push_back(schwarz(d.back().dab));
      }
  }
};

}  // namespace

TEST_CASE("coulomb_4c_tile_grad equals the contracted coulomb_4c_deriv; a ket's bits do not depend on the list") {
  std::mt19937_64 rng(533);
  const Basis b = random_basis(rng, {{0, 1, 1}, {0, 6, 1}, {0, 3, 1}, {1, 1, 1}, {1, 4, 1}, {2, 1, 1}, {2, 2, 1}}, Angular::Spherical, 1.5);
  GradPairs P(b);
  kernel::Workspace ws;
  std::uniform_real_distribution<double> uw(-1.0, 1.0);
  std::vector<double> ref(12 * 81);
  for (double omega : {0.0, 0.4, -0.4})
    for (int L = 0; L <= kernel::kTileGradMaxL; ++L) {
      std::vector<size_t> ks;
      for (size_t j = 0; j < P.d.size(); ++j)
        if (P.d[j].base.L == L) ks.push_back(j);
      double worst = 0.0;
      size_t bits = 0;
      for (size_t i = 0; i < P.d.size(); ++i) {
        REQUIRE(P.t[i].base != nullptr);
        std::shuffle(ks.begin(), ks.end(), rng);
        const size_t nab = static_cast<size_t>(P.d[i].base.nrows), pad = (nab + 3) & ~size_t{3};
        std::vector<std::vector<double>> w(ks.size());
        std::vector<double> out(12 * ks.size(), -7.25e77);
        std::vector<kernel::TileGradKet> tk;
        for (size_t j = 0; j < ks.size(); ++j) {
          const size_t ncd = static_cast<size_t>(P.d[ks[j]].base.nrows);
          w[j].assign(ncd * pad, 0.0);
          for (size_t c = 0; c < ncd; ++c)
            for (size_t r = 0; r < nab; ++r) w[j][c * pad + r] = uw(rng);
          tk.push_back({&P.t[ks[j]], w[j].data(), out.data() + 12 * j, j % 2 ? 2.0 : 1.0, j % 5 != 4});
        }
        kernel::coulomb_4c_tile_grad(P.t[i], tk, omega, ws);
        for (size_t j = 0; j < ks.size(); ++j) {
          const size_t ncd = static_cast<size_t>(P.d[ks[j]].base.nrows);
          kernel::coulomb_4c_deriv(P.d[i], P.d[ks[j]], omega, 15u, ws, ref.data());
          double g[12] = {}, sw = 0.0;
          for (size_t r = 0; r < nab; ++r)
            for (size_t c = 0; c < ncd; ++c) {
              sw += std::fabs(w[j][c * pad + r]);
              for (size_t x = 0; x < 12; ++x) g[x] += w[j][c * pad + r] * ref[(x * nab + r) * ncd + c];
            }
          if (!tk[j].ket_force)
            for (size_t x = 6; x < 9; ++x) g[x] += g[x + 3], g[x + 3] = 0.0;
          const double s = sw * std::max(P.qd[i] * P.q[ks[j]], P.q[i] * P.qd[ks[j]]);
          for (size_t x = 0; x < 12; ++x) {
            const double e = std::fabs(tk[j].out[x] / tk[j].scale - g[x]) / s;
            worst = std::isnan(e) ? e : std::max(worst, e);
          }
          double one[12];
          kernel::TileGradKet alone = tk[j];
          alone.out = one;
          kernel::coulomb_4c_tile_grad(P.t[i], std::span<const kernel::TileGradKet>(&alone, 1), omega, ws);
          bits += std::memcmp(one, tk[j].out, sizeof one) != 0;
        }
      }
      CAPTURE(omega);
      CAPTURE(L);
      CHECK(worst < 1e-13);
      CHECK(bits == 0);
    }
}

TEST_CASE("coulomb_4c_tile_grad: NaN, refused pairs, empty list") {
  std::mt19937_64 rng(534);
  const Basis b = random_basis(rng, {{0, 3, 1}, {1, 2, 1}, {2, 1, 1}, {1, 2, 2}}, Angular::Spherical, 1.0);
  kernel::Workspace ps, ws;
  const auto pr = [&](size_t i, size_t j, Angular a) {
    return kernel::make_deriv_pair(b.shell(i), b.shell(j), a, kernel::kPairNeedA | kernel::kPairNeedB, ps);
  };
  const kernel::DerivPair sp = pr(0, 1, Angular::Spherical), ss = pr(0, 0, Angular::Spherical), pd = pr(1, 2, Angular::Spherical),
                          gc = pr(0, 3, Angular::Spherical), ca = pr(0, 1, Angular::Cartesian);
  const kernel::TileGradPair tsp = kernel::make_tile_grad_pair(sp, ps), tss = kernel::make_tile_grad_pair(ss, ps);
  REQUIRE(tsp.base == &sp.base);
  CHECK(kernel::make_tile_grad_pair(pd, ps).base == nullptr);  // L = 3
  CHECK(kernel::make_tile_grad_pair(gc, ps).base == nullptr);  // general contraction
  CHECK(kernel::make_tile_grad_pair(ca, ps).base == nullptr);
  std::vector<double> w(12, 0.5), out(24, 0.0);
  for (size_t c = 0; c < 3; ++c) w[4 * c + 3] = 0.0;
  kernel::coulomb_4c_tile_grad(tsp, {}, 0.0, ws);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (size_t e = 0; e < 11; ++e) {  // one NaN weight reaches every component of every centre
    if (e % 4 == 3) continue;
    std::vector<double> v = w;
    v[e] = nan;
    const kernel::TileGradKet k{&tsp, v.data(), out.data(), 1.0, true};
    kernel::coulomb_4c_tile_grad(tsp, std::span<const kernel::TileGradKet>(&k, 1), 0.0, ws);
    for (size_t x = 0; x < 12; ++x) CHECK(std::isnan(out[x]));
  }
  kernel::ShellPairData bad = sp.base;  // a NaN centre
  std::vector<double> px(sp.base.Px, sp.base.Px + sp.base.nprim);
  px[0] = nan;
  bad.Px = px.data();
  kernel::TileGradPair tbad = tsp;
  tbad.base = &bad;
  for (int side = 0; side < 2; ++side) {
    const kernel::TileGradKet k{side ? &tbad : &tsp, w.data(), out.data(), 1.0, true};
    kernel::coulomb_4c_tile_grad(side ? tsp : tbad, std::span<const kernel::TileGradKet>(&k, 1), 0.0, ws);
    for (size_t x = 0; x < 12; ++x) CHECK(std::isnan(out[x]));
  }
  const kernel::TileGradKet mix[2] = {{&tsp, w.data(), out.data(), 1.0, true}, {&tss, w.data(), out.data() + 12, 1.0, true}};
  CHECK_THROWS_AS(kernel::coulomb_4c_tile_grad(tsp, mix, 0.0, ws), std::invalid_argument);
}
