// PointPotentialPlan's state and the point-potential drivers' entry points (bite/point_potential.hpp,
// drivers/point_potential.cpp; internal header). Shared by the baseline object of point_potential.cpp and its AVX2 +
// FMA copy (core/isa.hpp): the copy's wrapper includes this header before its target region, so the inline members
// below are baseline code in both objects.
#pragma once

#include <atomic>
#include <cstddef>
#include <span>
#include <vector>

#include "bite/point_potential.hpp"
#include "core/isa.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/hessian_bounds.hpp"
#include "integrals/kernels.hpp"

namespace bite {

struct PointPotentialPlan::Impl {
  Basis basis;
  drv::ctr::Shells S;  // views into basis (Impl is never moved: it lives behind a unique_ptr)
  std::vector<drv::PairEnvelope> env;
  std::vector<drv::hbound::PointGradEnvelope> genv;  // derivative envelopes per packed pair (with_gradient only)
  // The pair data of the first pd.size() packed pairs (all of them without a budget); the other pairs are built per
  // call like the calls without a plan. Storage: one arena per fixed chunk of pairs (value data, then gradient
  // data), starting in a slice of a block of slabs (no budget), or one workspace per pair (budget).
  std::vector<kernel::Workspace> slabs;  // own the memory the chunk arenas of store start in (counted there)
  std::vector<kernel::Workspace> store;
  std::vector<kernel::ShellPairData> pd;
  std::vector<kernel::ShellPairData> deriv;  // empty unless built with_gradient, else same length as pd
  bool gradient = false;
  std::size_t npairs = 0;

  Impl(const Basis& b, bool with_gradient, const ExecOptions& opt, std::size_t budget_bytes);
  const kernel::ShellPairData* pd_at(std::size_t k) const noexcept { return k < pd.size() ? &pd[k] : nullptr; }
  const kernel::ShellPairData* deriv_at(std::size_t k) const noexcept { return k < deriv.size() ? &deriv[k] : nullptr; }
};

namespace drv::pp {
/// Test hooks of the drivers (drv::set_point_potential_chunk_doubles, set_point_potential_block_tests,
/// point_potential_block_stats): one set for the baseline and the AVX2 copy, defined in the baseline object.
extern std::atomic<std::size_t> g_chunk_doubles;
extern std::atomic<bool> g_block_tests;
extern std::atomic<std::size_t> g_block_stats[4];

BITE_ISA_BEGIN  // AVX2 + FMA copies in the inline namespace avx2 (core/isa.hpp)
// The drivers after the public functions' argument checks (point_potential.cpp). plan: nullptr or the plan's state
// for basis == plan->basis.
/// point_potential (F = nullptr) / contract_point_potential with one density
void potential(const Basis& basis, std::size_t npts, const double* points, const double* F, double* out,
               const ExecOptions& opt, const PointPotentialPlan::Impl* plan);
/// contract_point_potential with ndens densities
void potential_multi(const Basis& basis, std::size_t npts, const double* points, const double* F, double* out,
                     const ExecOptions& opt, const PointPotentialPlan::Impl* plan, std::size_t ndens);
void hessian(const Basis& basis, std::size_t npts, const double* points, double* out, const ExecOptions& opt);
void contracted_hessian(const Basis& basis, std::size_t npts, const double* points, const double* D, double* out,
                        const ExecOptions& opt);
void gradient(const Basis& basis, std::span<const double> points, std::span<const double> left,
              std::span<const double> right, std::span<double> basis_gradient, std::span<double> point_gradient,
              const ExecOptions& opt, const PointPotentialPlan::Impl* plan, std::size_t nd);
BITE_ISA_END
}  // namespace drv::pp

}  // namespace bite
