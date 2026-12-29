// Internal companions of coulomb_3c_hessian (src/drivers/hessians_3c.cpp) and coulomb_3c_hessian_general
// (src/drivers/hessians_3c_general.cpp): the same computations with a count of the screened triples, for tests and
// measurements.
#pragma once

#include <cstddef>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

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

}  // namespace bite::detail
