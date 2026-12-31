// kernel::coulomb_4c_tile (one bra pair against a list of ket pairs, build_jk's ket batches) against kernel::coulomb_4c.
// Random spherical segmented shells with l <= 3 and 1-6 primitives, every class with both pair L <= 3, omega = 0 / erf /
// erfc: agreement to 1e-13 of the block's Schwarz scale; a block has the same bits whatever other kets are in the list, in
// any order and with lists longer than one lane block; nothing is written beyond the block and its slack; NaN input
// gives NaN; pairs the kernel does not take are refused.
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
#include "integrals/kernels.hpp"
#include "integrals/pair_data.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

struct PairSet {
  kernel::Workspace ws;
  std::vector<kernel::ShellPairData> d;
  std::vector<double> q;  // Schwarz factors
};

void fill(PairSet& P, const Basis& b, Angular ang) {
  kernel::Workspace w;
  for (std::size_t i = 0; i < b.nshell(); ++i)
    for (std::size_t j = 0; j < b.nshell(); ++j) {
      if (b.shell(i).l + b.shell(j).l > kernel::kTileMaxL) continue;
      P.d.push_back(kernel::make_shell_pair_data(b.shell(i), b.shell(j), ang, P.ws));
      std::vector<double> dg(static_cast<std::size_t>(P.d.back().nrows));
      kernel::coulomb_4c_diag(P.d.back(), 0.0, w, dg.data());
      P.q.push_back(std::sqrt(*std::max_element(dg.begin(), dg.end())));
    }
}

constexpr std::size_t kBlk = 240;  // 225 + slack, with a guard behind it
constexpr double kGuard = -7.25e77;

}  // namespace

TEST_CASE("coulomb_4c_tile: equal to coulomb_4c, independent of the ket list") {
  std::mt19937_64 rng(531);
  std::vector<ShellSpec> specs;
  for (int l : {0, 1, 2, 3})
    for (int np : {1, 3, l == 0 ? 6 : 2}) specs.push_back({l, np, 1});
  const Basis b = random_basis(rng, specs, Angular::Spherical, 1.5);
  PairSet P;
  fill(P, b, Angular::Spherical);
  kernel::Workspace ws;
  std::vector<double> ref(225), one(kBlk);
  for (double omega : {0.0, 0.4, -0.4})
    for (int L = 0; L <= kernel::kTileMaxL; ++L) {
      std::vector<std::size_t> ks;
      for (std::size_t j = 0; j < P.d.size(); ++j)
        if (P.d[j].L == L) ks.push_back(j);
      std::vector<double> out(kBlk * ks.size());
      double worst = 0.0;
      std::size_t bits = 0, guards = 0;
      for (std::size_t i = 0; i < P.d.size(); ++i) {
        REQUIRE(kernel::coulomb_4c_tile_takes(P.d[i]));
        std::shuffle(ks.begin(), ks.end(), rng);
        std::fill(out.begin(), out.end(), kGuard);
        std::vector<kernel::TileKet> tk;
        for (std::size_t j = 0; j < ks.size(); ++j) tk.push_back({&P.d[ks[j]], out.data() + j * kBlk, j % 2 ? 2.0 : 1.0});
        kernel::coulomb_4c_tile(P.d[i], tk, omega, ws);
        for (std::size_t j = 0; j < ks.size(); ++j) {
          const kernel::ShellPairData& Y = P.d[ks[j]];
          const std::size_t nel = static_cast<std::size_t>(P.d[i].nrows) * static_cast<std::size_t>(Y.nrows);
          kernel::coulomb_4c(P.d[i], Y, omega, ws, ref.data());
          for (std::size_t e = 0; e < nel; ++e) {
            const double x = std::fabs(tk[j].out[e] / tk[j].scale - ref[e]) / (P.q[i] * P.q[ks[j]]);
            worst = std::isnan(x) ? x : std::max(worst, x);
          }
          for (std::size_t e = nel + 3; e < kBlk; ++e) guards += tk[j].out[e] != kGuard;
          const kernel::TileKet alone{&Y, one.data(), tk[j].scale};
          kernel::coulomb_4c_tile(P.d[i], std::span<const kernel::TileKet>(&alone, 1), omega, ws);
          bits += std::memcmp(one.data(), tk[j].out, nel * sizeof(double)) != 0;
        }
      }
      CAPTURE(omega);
      CAPTURE(L);
      CHECK(worst < 1e-13);
      CHECK(bits == 0);
      CHECK(guards == 0);
    }
}

TEST_CASE("coulomb_4c_tile: NaN, refused pairs, empty list") {
  std::mt19937_64 rng(532);
  const Basis b = random_basis(rng, {{0, 3, 1}, {1, 2, 1}, {2, 1, 1}, {1, 2, 2}, {3, 1, 1}}, Angular::Spherical, 1.0);
  kernel::Workspace ps, ws;
  const auto pr = [&](std::size_t i, std::size_t j, Angular a) { return kernel::make_shell_pair_data(b.shell(i), b.shell(j), a, ps); };
  const kernel::ShellPairData sp = pr(0, 1, Angular::Spherical), ss = pr(0, 0, Angular::Spherical);
  std::vector<double> out(kBlk, 0.0);
  kernel::coulomb_4c_tile(sp, {}, 0.0, ws);
  kernel::ShellPairData bad = sp;  // a NaN centre
  std::vector<double> px(sp.Px, sp.Px + sp.nprim);
  px[0] = std::numeric_limits<double>::quiet_NaN();
  bad.Px = px.data();
  for (int side = 0; side < 2; ++side) {
    const kernel::TileKet k{side ? &bad : &sp, out.data(), 1.0};
    kernel::coulomb_4c_tile(side ? sp : bad, std::span<const kernel::TileKet>(&k, 1), 0.0, ws);
    for (int e = 0; e < 9; ++e) CHECK(std::isnan(out[static_cast<std::size_t>(e)]));
  }
  CHECK(kernel::coulomb_4c_tile_takes(pr(1, 2, Angular::Spherical)));        // L = 3
  CHECK_FALSE(kernel::coulomb_4c_tile_takes(pr(1, 4, Angular::Spherical)));  // L = 4
  CHECK_FALSE(kernel::coulomb_4c_tile_takes(pr(0, 3, Angular::Spherical)));  // general contraction
  CHECK_FALSE(kernel::coulomb_4c_tile_takes(pr(0, 1, Angular::Cartesian)));
  const kernel::ShellPairData pd = pr(2, 2, Angular::Spherical);
  const kernel::TileKet kp{&pd, out.data(), 1.0}, mix[2] = {{&sp, out.data(), 1.0}, {&ss, out.data(), 1.0}};
  CHECK_THROWS_AS(kernel::coulomb_4c_tile(sp, std::span<const kernel::TileKet>(&kp, 1), 0.0, ws), std::invalid_argument);
  CHECK_THROWS_AS(kernel::coulomb_4c_tile(sp, mix, 0.0, ws), std::invalid_argument);
}
