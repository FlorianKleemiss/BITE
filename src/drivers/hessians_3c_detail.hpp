// Internal companions of coulomb_3c_hessian (src/drivers/hessians_3c.cpp) and coulomb_3c_hessian_general
// (src/drivers/hessians_3c_general.cpp): the same computations with a count of the screened triples, for tests and
// measurements.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "drivers/hessian_accum.hpp"

namespace bite::detail {

/// visited: (orbital shell pair, auxiliary shell) triples of the pairs with a nonzero density block, without the
/// triples on one atom (which contribute nothing); computed: the triples evaluated. Skip fraction of the
/// screening = 1 - computed / visited.
struct Hess3cCount {
  std::size_t visited = 0;
  std::size_t computed = 0;
};

/// coulomb_3c_hessian (bite/hessians.hpp; arguments, result and checks as there) with the triple count.
Hess3cCount coulomb_3c_hessian_counted(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                                       double* out, const ExecOptions& opt = {});

/// coulomb_3c_hessian_general, dense form (bite/hessians.hpp; hessians_3c_general.cpp), with the triple count
/// (visited: triples of the pairs with a nonzero weight block, without the triples on one atom).
Hess3cCount coulomb_3c_hessian_general_counted(const Basis& orb, const Basis& aux, const double* Gamma, int natom,
                                               double* out, const ExecOptions& opt = {});

/// Inner algorithm of coulomb_3c_hessian_lowrank (hessians_3c_lowrank.cpp): Auto picks Factorised for rank 1, Fused
/// for rank <= kLowRankFusedMaxRank, else General; the others force a route (tests and measurements).
enum class LowRankRoute { Auto, Factorised, Fused, General };
inline constexpr std::size_t kLowRankFusedMaxRank = 9;
void coulomb_3c_hessian_lowrank_route(const Basis& orb, const Basis& aux, const double* a, const double* b,
                                      const double* c, std::size_t rank, int natom, double* out,
                                      const ExecOptions& opt, LowRankRoute route);

/// Triple on exactly two atoms (W53 Q50): H[lone][lone] = H[other][other] = -H[lone][other] = X, X (6, kHessSym order)
/// the second derivative of the ONE centre on atom `lone`. No block is derived by invariance: the same-atom blocks of
/// the other two centres are large and cancel only in exact arithmetic.
inline void add_two_atoms(drv::HessianAccumulator& acc, double* slot, int lone, int other, const double x[6]) {
  const double X[9] = {x[0], x[1], x[2], x[1], x[3], x[4], x[2], x[4], x[5]};
  double N[9];
  for (int e = 0; e < 9; ++e) N[e] = -X[e];
  acc.add_self(slot, lone, X);
  acc.add_self(slot, other, X);
  acc.add_pair(slot, lone, other, N);
}

/// (ab|c) with a, c on one atom and b on another: the lone centre b needs d^2 / dB^2 of the pair, which is built only
/// if a function on that atom is tight enough for the cancellation of the derived block to matter (exponent above this
/// for shell a or an auxiliary shell of the atom); otherwise the block is derived by invariance.
inline constexpr double kLoneBExponent = 100.0;

inline double max_exponent(const ShellView& s) {
  double m = 0.0;
  for (int i = 0; i < s.nprim; ++i) m = s.exps[i] > m ? s.exps[i] : m;
  return m;
}

}  // namespace bite::detail
