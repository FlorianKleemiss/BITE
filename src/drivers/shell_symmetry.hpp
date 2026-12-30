// ShellSymmetry (bite/fock.hpp) as used by build_jk and StoredJK: checks, orbits of the shell pairs, Schwarz
// factors per orbit (internal header). Shell pairs are indexed in the natural order p = i (i + 1) / 2 + j, i >= j.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/fock.hpp"

namespace bite::drv {

inline bool has_symmetry(const ShellSymmetry* sym) { return sym != nullptr && sym->order > 1; }

/// Checks sym against the basis (std::invalid_argument) and returns for every shell pair the first pair of its orbit.
inline std::vector<std::uint32_t> pair_orbits(const Basis& orb, const ShellSymmetry& sym, const char* who) {
  const std::size_t ns = orb.nshell(), h = sym.order;
  auto bad = [&](const char* what) { throw std::invalid_argument(std::string(who) + ": " + what); };
  if (sym.image == nullptr) bad("ShellSymmetry::image is null");
  const auto shells = orb.input_shells();
  bool identity = false;
  std::vector<char> seen(ns);
  for (std::size_t g = 0; g < h; ++g) {
    const std::uint32_t* im = sym.image + g * ns;
    std::fill(seen.begin(), seen.end(), 0);
    bool id = true;
    for (std::size_t s = 0; s < ns; ++s) {
      const std::size_t t = im[s];
      if (t >= ns || seen[t]) bad("a symmetry image is out of range or an operation is not a permutation of the shells");
      seen[t] = 1;
      id = id && t == s;
      const Shell &a = shells[s], &b = shells[t];
      if (a.l != b.l || a.ncontr != b.ncontr || a.exponents != b.exponents || a.coefficients != b.coefficients)
        bad("the symmetry maps shells that differ in l, ncontr, exponents or coefficients");
    }
    identity = identity || id;
  }
  if (!identity) bad("the identity is not among the symmetry operations");
  // A group, every permutation equally often: a times the list is the list again, for every a. Closed orbits of the
  // shell pairs alone are not enough (Td without one operation has them, and its average is wrong by 0.2 in J).
  std::vector<std::vector<std::uint32_t>> list(h), prod(h, std::vector<std::uint32_t>(ns));
  for (std::size_t g = 0; g < h; ++g) list[g].assign(sym.image + g * ns, sym.image + (g + 1) * ns);
  std::sort(list.begin(), list.end());
  for (std::size_t a = 0; a < h; ++a) {
    for (std::size_t b = 0; b < h; ++b)
      for (std::size_t s = 0; s < ns; ++s) prod[b][s] = sym.image[a * ns + list[b][s]];
    std::sort(prod.begin(), prod.end());
    if (prod != list) bad("the symmetry operations do not form a group (or some are repeated more often than others)");
  }

  std::vector<std::uint32_t> rep(ns * (ns + 1) / 2, UINT32_MAX);
  std::vector<std::uint32_t> orbit;
  auto orbit_of = [&](std::size_t i, std::size_t j, std::vector<std::uint32_t>& out) {
    out.clear();
    for (std::size_t g = 0; g < h; ++g) {
      std::size_t a = sym.image[g * ns + i], b = sym.image[g * ns + j];
      if (a < b) std::swap(a, b);
      out.push_back(static_cast<std::uint32_t>(a * (a + 1) / 2 + b));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
  };
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
  pairs.reserve(rep.size());
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  for (std::size_t p = 0; p < rep.size(); ++p) {
    if (rep[p] != UINT32_MAX) continue;
    orbit_of(pairs[p].first, pairs[p].second, orbit);
    for (const std::uint32_t q : orbit) rep[q] = static_cast<std::uint32_t>(p);
  }
  return rep;
}

/// q: Schwarz factors of all shell pairs. Checks that the geometry has the symmetry and gives every pair the largest
/// factor of its orbit (so that screening keeps or drops whole orbits). The check uses the pairs of two s shells
/// only: the largest (ab|ab) of a pair with l > 0 depends on the orientation of the pair relative to x, y, z and
/// differs within an orbit of a 3- or 6-fold axis; that of an s pair depends on the distance alone.
inline void orbit_schwarz(const Basis& orb, const std::vector<std::uint32_t>& rep, std::vector<double>& q,
                          const char* who) {
  const std::size_t np = rep.size();
  const auto shells = orb.input_shells();
  std::vector<double> lo(np, 0.0), hi(np, 0.0);  // per representative
  double qmax = 0.0;
  for (const double x : q) qmax = std::max(qmax, x);
  std::size_t p = 0;
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    for (std::size_t j = 0; j <= i; ++j, ++p) {
      if (shells[i].l != 0 || shells[j].l != 0) continue;
      const std::size_t r = rep[p];
      if (r == p) lo[r] = hi[r] = q[p];
      lo[r] = std::min(lo[r], q[p]);
      hi[r] = std::max(hi[r], q[p]);
    }
  for (std::size_t r = 0; r < np; ++r)
    if (hi[r] - lo[r] > std::max(1e-8 * hi[r], 1e-12 * qmax))
      throw std::invalid_argument(std::string(who) + ": the geometry does not have this symmetry (Schwarz factors in "
                                                     "one orbit of shell pairs differ)");
  std::fill(hi.begin(), hi.end(), 0.0);
  for (p = 0; p < np; ++p) hi[rep[p]] = std::max(hi[rep[p]], q[p]);
  for (p = 0; p < np; ++p) q[p] = hi[rep[p]];
}

}  // namespace bite::drv
