// When build_jk uses the J-engine (W52 Q27, review R30), shared by the driver (src/drivers/jk_direct.cpp) and its
// workspace estimate (src/drivers/workspace.cpp). Problem data only: never the thread count or the environment.
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>

#include "bite/basis.hpp"

namespace bite::drv {

/// The J-engine only for calls with at most this many densities. Its Hermite contraction is done per primitive
/// quartet and density (2 nd nherm_ab nherm_cd flops; the R tables are already shared by all densities), while the
/// AO path forms a quartet's block once and digests every density per contracted quartet. Measured (R30, 8-12
/// threads, J only, new / old): nd 1 0.6-0.8, nd 2 0.9-1.2 (a compact 14-atom molecule 1.2), nd 3 1.3, nd 4 1.7,
/// nd 12 3.1, nd 69 9.7; J + K alike from nd 2 on. docs/benchmarks.md (W52 Q27, R30 follow-up).
inline constexpr std::size_t kJEngineMaxDensities = 1;

/// Upper bound in doubles of the Hermite densities (nd sum_pairs nprim_pair nherm_pair, held for the call): above it
/// the J-engine is not used (512 MiB; e.g. polyglycine-15 def2-SVP needs at most 2 M doubles per density).
inline constexpr std::size_t kJEngineMaxHermite = std::size_t{1} << 26;

/// Ket pairs per cache tile inside a chunk of build_jk, and the doubles per ket in the block buffer of its ket batches:
/// the largest block kernel::coulomb_4c_tile writes (15 x 15, plus its slack of 3) rounded up to a cache line. A thread
/// holds kJKTile * kJKTileBlock doubles of its arena for a whole chunk if the basis has a pair the kernel takes.
inline constexpr std::size_t kJKTile = 32;
inline constexpr std::size_t kJKTileBlock = 232;

/// J-only quartets (no K update) go to the ket batches if both pairs have L <= kJOnlyTileMaxL and the kernel takes them,
/// else to the J-engine.
inline constexpr int kJOnlyTileMaxL = 2;

/// Number of Hermite functions of total angular momentum L: (L + 1)(L + 2)(L + 3) / 6.
constexpr std::size_t jengine_nherm(int L) noexcept {
  const std::size_t l = static_cast<std::size_t>(L);
  return (l + 1) * (l + 2) * (l + 3) / 6;
}

/// sum over all shell pairs i >= j of nprim_i nprim_j nherm(l_i + l_j): a bound on the Hermite-density doubles of
/// one density (build_jk holds them for its kept pairs, whose primitive pairs are at most these). Grouped by
/// (l, nprim), so the cost is the number of shell classes squared.
inline std::size_t jengine_hermite_bound(const Basis& orb) {
  std::map<std::pair<int, int>, std::size_t> cls;
  for (std::size_t i = 0; i < orb.nshell(); ++i) {
    const ShellView s = orb.shell(i);
    ++cls[{s.l, s.nprim}];
  }
  std::size_t sum = 0;
  for (auto a = cls.begin(); a != cls.end(); ++a)
    for (auto b = cls.begin(); b != std::next(a); ++b) {
      const std::size_t na = a->second, nb = b->second;
      const std::size_t pairs = a == b ? na * (na + 1) / 2 : na * nb;
      const std::size_t prim = static_cast<std::size_t>(a->first.second) * static_cast<std::size_t>(b->first.second);
      sum += pairs * prim * jengine_nherm(a->first.first + b->first.first);
    }
  return sum;
}

}  // namespace bite::drv
