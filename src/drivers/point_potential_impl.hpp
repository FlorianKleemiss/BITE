// PointPotentialPlan's state and the point-potential drivers' entry points (bite/point_potential.hpp,
// drivers/point_potential.cpp; internal header). Shared by the baseline object of point_potential.cpp and its AVX2 +
// FMA copy (core/isa.hpp): the copy's wrapper includes this header before its target region, so the inline members
// below are baseline code in both objects.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "bite/point_potential.hpp"
#include "core/isa.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/hessian_bounds.hpp"
#include "integrals/kernels.hpp"

namespace bite {

struct PointPotentialStore::Impl {
  // The pairs of one group of 8 points: a runs over [pair][row][point], one scale per row
  struct Entry {
    std::uint32_t i, j;  // shells
    float bound;         // of |A| at the group; 0: no potentials (every primitive pair negligible)
    std::uint32_t rows;
  };
  struct Block {
    std::vector<std::uint32_t> e0, r0;  // per group: first entry, first row (groups + 1)
    std::unique_ptr<Entry[]> e;
    std::unique_ptr<std::int16_t[]> a;
    std::unique_ptr<float[]> scale;
    std::vector<float> cap;    // per shell the largest |F| of the block for which the stored pairs are complete
    std::size_t rows_max = 0;  // pairs of up to this many rows are stored, the others computed in every call
    bool all = false;          // nothing else to compute
    std::vector<std::size_t> need;  // bytes of the pairs of each number of rows
    bool other = false;             // pairs that are never stored
    double tau = 0.0;               // screening threshold the stored pairs are complete for
    void clear() { e0.clear(), r0.clear(), e.reset(), a.reset(), scale.reset(), all = false, rows_max = 0; }
    std::size_t bytes() const { return e0.empty() ? 0 : sizeof(Entry) * e0.back() + 20 * std::size_t{r0.back()}; }
  };
  std::vector<Block> blk;
  std::uint64_t key = 0;  // hash of the points and shells of the first call
  std::size_t max_bytes = 0;
  bool collect = true;  // only the largest |F| are taken, nothing is stored yet
  bool off = false;     // too little memory: not used
};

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

/// PointPotentialGrid's state (W52 Q42): the points and, per point block (drv::kPointPotentialBlock points from the
/// first), the cached transposed potentials At[row][point] of some shell pairs, for all points of the block.
struct PointPotentialGrid::Impl {
  const PointPotentialPlan::Impl* plan = nullptr;     // == keep.get()
  std::shared_ptr<const PointPotentialPlan::Impl> keep;  // shared with the plan: valid after the plan is destroyed
  std::vector<double> pts;                          // 3 npts, as given
  std::size_t npts = 0;
  double omega = 0.0;  // the operator the entries were evaluated for (calls must use the same)
  // The entries of block b are [bstart[b], bstart[b + 1]), packed pair indices epair (i (i + 1) / 2 + j) increasing;
  // entry e holds nrows (= da db) rows of ld(b) doubles at data + eoff[e], ld(b) = the block's points rounded up to 8
  // (the columns beyond the points are not read).
  std::vector<std::size_t> bstart;
  std::vector<std::size_t> epair;
  std::vector<std::size_t> eoff;
  std::unique_ptr<double[]> data;
  std::size_t ndata = 0;      // doubles in data
  std::size_t requested = 0;  // entries the factor hint selected (before the budget)

  Impl(std::shared_ptr<const PointPotentialPlan::Impl> sp, std::size_t n, const double* points, const double* hint,
       const ExecOptions& opt, std::size_t budget_bytes);
  std::size_t nblocks() const noexcept { return bstart.empty() ? 0 : bstart.size() - 1; }
};

namespace drv::pp {
/// grid_count's result: per point block the packed indices of the (pair, block)s to cache (unsorted; the tasks of
/// one block append under its mutex).
struct GridCount {
  std::vector<std::vector<std::size_t>> blk;
  std::unique_ptr<std::mutex[]> m;
};
}  // namespace drv::pp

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
/// contract_point_potential (ndens >= 1 densities) on the grid's points with its plan, taking the cached potentials
/// of the grid where it holds them (bit-identical to the call without the grid)
void potential_grid(const PointPotentialGrid::Impl& grid, const double* F, double* out, const ExecOptions& opt,
                    std::size_t ndens);
/// the (pair, block)s of the grid's points a contract call with the factors F (npts x nbf) would evaluate at one
/// point or more, those of the small-product (tgemm) path only (the run() code with every output step left out)
void grid_count(const PointPotentialGrid::Impl& grid, const double* F, const ExecOptions& opt, GridCount& gc);
/// evaluates the grid's entries (bstart, epair, eoff and data set up): At of every point of the block, by the code of
/// run() (the same Hermite and product calls)
void grid_fill(PointPotentialGrid::Impl& grid, const ExecOptions& opt);
BITE_ISA_END
}  // namespace drv::pp

}  // namespace bite
