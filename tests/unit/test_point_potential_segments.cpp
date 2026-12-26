// Point-potential segments (W52 Q24) and the multi-density bit identity of issue #46 (XREV2_W10 F2, F3; reproducer
// scratch/w52-xrev2/repro/pp46.cpp). The segment and chunk boundaries must not depend on the densities:
// - F2: whether contracted values used two segments depended on blocks x ndens x nbf x 128 doubles <= 64 MiB, so
//   12 identical densities (47 blocks, C6H5F / def2-SVP) gave other bits than the single-density call;
// - F3: the boundaries were cuts in the list of pairs surviving the global bound (max |F| over all densities and
//   points), so a second density that keeps no extra (pair, point) still moved them and changed the first
//   density's rounding (values with 3 / 5 blocks; the gradient alike).
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

#include "bite/point_potential.hpp"
#include "common/contracted.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

Basis c6h5f() {
  std::vector<Atom> mol;
  const double ang = 1.0 / 0.52917721092;
  for (int k = 0; k < 6; ++k) {
    const double t = k * 3.14159265358979323846 / 3.0 + 0.01 * k;
    mol.push_back(Atom{6, {1.397 * std::cos(t) * ang, 1.397 * std::sin(t) * ang, 0.02 * k * ang}});
    mol.push_back(Atom{k == 2 ? 9 : 1, {2.481 * std::cos(t) * ang, 2.481 * std::sin(t) * ang, 0.0}});
  }
  return load_basis(mol, "def2-svp");
}

// npt points on a spiral around the molecule (pp46.cpp)
Vec spiral(std::size_t npt) {
  Vec pts;
  for (std::size_t i = 0; i < npt; ++i) {
    const double t = 0.37 * double(i), r = 0.3 + 6.0 * double(i) / double(npt);
    pts.insert(pts.end(), {r * std::cos(t), r * std::sin(t), 0.5 * std::sin(1.3 * t)});
  }
  return pts;
}

bool same_bits(const double* a, const double* b, std::size_t n) { return std::memcmp(a, b, n * sizeof(double)) == 0; }

}  // namespace

TEST_CASE("contract_point_potential: the number of densities does not change the segments (XREV2 F2)") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf(), nblk = 47, npt = nblk * 128, K = 12;  // 12 x 47 blocks: 71 MB of second segments
  const Vec pts = spiral(npt);
  Vec F1(npt * n);
  for (std::size_t i = 0; i < F1.size(); ++i) F1[i] = 0.1 * std::sin(0.013 * double(i)) * std::exp(-1e-3 * double(i % n));
  Vec FK(K * F1.size());
  for (std::size_t s = 0; s < K; ++s) std::copy(F1.begin(), F1.end(), FK.begin() + static_cast<std::ptrdiff_t>(s * F1.size()));
  for (bool screened : {true, false}) {
    CAPTURE(screened);
    ExecOptions o;
    o.nthreads = 4;
    if (!screened) o.screening = Screening::off();
    Vec G1(F1.size()), GK(FK.size());
    contract_point_potential(bs, npt, pts.data(), F1.data(), G1.data(), o);
    contract_point_potential(bs, npt, pts.data(), K, FK.data(), GK.data(), o);
    for (std::size_t s = 0; s < K; ++s) {
      CAPTURE(s);
      CHECK(same_bits(GK.data() + s * F1.size(), G1.data(), F1.size()));
    }
  }
}

TEST_CASE("point potentials: segment boundaries do not depend on the other densities (XREV2 F3)") {
  const Basis bs = c6h5f();
  const std::size_t n = bs.nbf();
  ExecOptions o;
  o.nthreads = 4;
  for (std::size_t nblk : {3, 5}) {
    CAPTURE(nblk);
    const std::size_t npt = nblk * 128, gf = npt / 2;  // gf: a point 1e9 bohr away
    Vec pts = spiral(npt);
    pts[3 * gf] = 1e9;
    pts[3 * gf + 1] = pts[3 * gf + 2] = 0.0;
    // F_1 about 1e-10 everywhere, 0 at the far point; F_2 = F_1 except 1e-8 at the far point: F_2 raises the global
    // bound (more pairs survive it), but at the far point every pair is skipped, so no (pair, point) is added
    Vec F(2 * npt * n);
    for (std::size_t i = 0; i < npt * n; ++i) F[i] = 1e-10 * std::sin(0.013 * double(i)) * std::exp(-1e-3 * double(i % n));
    for (std::size_t f = 0; f < n; ++f) F[gf * n + f] = 0.0;
    std::copy(F.begin(), F.begin() + static_cast<std::ptrdiff_t>(npt * n), F.begin() + static_cast<std::ptrdiff_t>(npt * n));
    for (std::size_t f = 0; f < n; ++f) F[npt * n + gf * n + f] = 1e-8;
    Vec G1(npt * n), G2(2 * npt * n);
    contract_point_potential(bs, npt, pts.data(), F.data(), G1.data(), o);
    contract_point_potential(bs, npt, pts.data(), 2, F.data(), G2.data(), o);
    double far = 0.0;
    for (std::size_t f = 0; f < n; ++f) far = std::max(far, std::fabs(G2[gf * n + f]) + std::fabs(G2[npt * n + gf * n + f]));
    REQUIRE(far == 0.0);  // nothing kept at the far point
    CHECK(same_bits(G2.data(), G1.data(), npt * n));
    // the gradient: factor pairs (F_s, F_s), whose rule bounds products of two factors: F_1 about 1e-6, F_2's value
    // 1e-3 at a point 1e12 bohr away (more pairs survive the global bound, none is kept at that point)
    pts[3 * gf] = 1e12;
    for (double& x : F) x *= 1e4;
    for (std::size_t f = 0; f < n; ++f) F[npt * n + gf * n + f] = 1e-3;
    const std::size_t natom = 12;
    Vec bg1(3 * natom), pg1(3 * npt), bg2(2 * 3 * natom), pg2(2 * 3 * npt);
    contract_point_potential_gradient(bs, pts, std::span<const double>(F.data(), npt * n),
                                      std::span<const double>(F.data(), npt * n), bg1, pg1, o);
    contract_point_potential_gradient(bs, pts, 2, F, F, bg2, pg2, o);
    for (std::size_t k = 0; k < 6; ++k) far = std::max(far, std::fabs(pg2[(k / 3) * 3 * npt + 3 * gf + k % 3]));
    REQUIRE(far == 0.0);
    CHECK(same_bits(bg2.data(), bg1.data(), bg1.size()));
    CHECK(same_bits(pg2.data(), pg1.data(), pg1.size()));
  }
}
