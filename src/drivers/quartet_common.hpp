// Pieces shared by the four-centre J/K drivers (jk_direct.cpp, jk_gradient.cpp, jk_deriv_atoms.cpp, jk_hessian.cpp;
// view_schwarz also deriv_drivers.cpp): linear quartet index and exact Schwarz factors. Internal header.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/cpu_features.h"
#include "integrals/kernels.hpp"

namespace bite::drv {

inline std::uint64_t tri(std::uint64_t p) { return p * (p + 1) / 2; }

/// row p of linear quartet index L = p(p+1)/2 + q, q <= p
inline std::uint64_t row_of(std::uint64_t L) {
  auto p = static_cast<std::uint64_t>((std::sqrt(8.0 * static_cast<double>(L) + 1.0) - 1.0) / 2.0);
  while (tri(p) > L) --p;
  while (tri(p + 1) <= L) ++p;
  return p;
}

/// sqrt(max diagonal of (v|v)) of a pair-data view (plain pair or derivative view [x][row]): exact Schwarz factor
BITE_ISA_INTERNAL inline double view_schwarz(const kernel::ShellPairData& v, double omega, kernel::Workspace& ws) {
  if (v.nprim == 0 || v.E == nullptr) return 0.0;
  kernel::Workspace::Scope sc(ws);
  double* dg = ws.alloc(static_cast<std::size_t>(v.nrows));
  kernel::coulomb_4c_diag(v, omega, ws, dg);
  double m = 0.0;
  for (int r = 0; r < v.nrows; ++r) m = std::max(m, std::fabs(dg[r]));
  return std::sqrt(m);
}

}  // namespace bite::drv
