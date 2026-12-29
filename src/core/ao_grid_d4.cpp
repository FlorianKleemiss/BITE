// ao_values at deriv 4 (bite/grid.hpp): fourth derivatives, for analytic Hessians of Laplacian meta-GGAs (issue #48).
// The kernels are those of deriv 0..3 (ao_grid_kernels.hpp, the deriv-4 branches; components 0..19 are computed by
// the deriv-3 code, so they equal deriv 3 bit for bit); the per-thread buffers come from ao_grid.cpp
// (ao_detail::prepare). A translation unit of its own, as ao_grid_d3.cpp, so that the d0-d3 objects keep their code.
#include "core/ao_grid_kernels.hpp"

namespace bite {

void ao_detail::eval_d4(const Basis& basis, const std::size_t* shells, std::size_t nsh, std::size_t nbf_out,
                        std::size_t npts, const double* pts, double* out) {
  drv::detail::StateLease lease;  // the calling thread's kept state (a fresh one inside a driver task)
  drv::ThreadState& st = lease.get();
  Work work = prepare(st, basis, shells, nsh, nbf_out, ao_ncomp(4), kNr<4>);
  if (work.nslot > 0) batch_loop<4, true>(basis, shells, nsh, nbf_out, npts, pts, out, work);
  else batch_loop<4, false>(basis, shells, nsh, nbf_out, npts, pts, out, work);
}

}  // namespace bite
