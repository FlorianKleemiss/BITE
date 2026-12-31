// coulomb_2c_hessian (bite/hessians.hpp): sum_PQ c_P c2_Q d^2 (P|Q) / dR_A dR_B, and coulomb_2c_hessian_general:
// sum_PQ G_PQ d^2 (P|Q) / dR_A dR_B (one body, the pair weight w_PQ a template argument: c_P c2_Q + c_Q c2_P or
// G_PQ + G_QP; with G = c c2^T both are the same doubles, hence the same result bit for bit).
//
// Work: shell pairs (i, j < i) on two different atoms (pairs on one atom, the diagonal pairs included, have zero
// total second derivative: d/dB = -d/dA); accumulator items are the rows i, cut into fixed chunks of about equal
// estimated cost. Per pair one kernel call gives
// h = sum_{P in i, Q in j} (c_P c2_Q + c_Q c2_P) d^2 (P|Q) / dA dA (six components), which enters the Hessian
// as H_AA += h, H_BB += h, H_AB = H_BA^T -= h (translational invariance). Accumulation: fixed chunks of
// drv::HessianAccumulator, bit-identical for every thread count.
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "integrals/hess_2c.hpp"
#include "integrals/pair_data.hpp"

namespace bite {

using std::size_t;

namespace {

// Body of both drivers (arguments checked by the caller). weight(P, Q): symmetrised weight of the function pair
// (P in shell i, Q in shell j < i).
template <class Weight>
void coulomb_2c_hessian_body(const Basis& aux, const Weight& weight, int natom, double* out, const ExecOptions& opt) {
  const size_t ns = aux.nshell();
  const Angular ang = aux.angular();
  std::vector<ShellView> v(ns);
  std::vector<size_t> dim(ns);
  for (size_t k = 0; k < ns; ++k) {
    v[k] = aux.shell(k);
    dim[k] = static_cast<size_t>(v[k].nfunc);
  }
  // items: rows i (shell i with every partner j < i on another atom), estimated cost c_i sum_j c_j
  std::vector<double> sc(ns), cost(ns, 0.0);
  for (size_t k = 0; k < ns; ++k) sc[k] = drv::shell_cost(v[k]);
  for (size_t i = 0; i < ns; ++i) {
    double s = 0.0;
    for (size_t j = 0; j < i; ++j)
      if (v[i].atom != v[j].atom) s += sc[j];
    cost[i] = sc[i] * s;
  }
  drv::HessianAccumulator acc(natom, cost);
  if (acc.nchunk() > 0) {
    // one-centre data of every shell (one arena per build chunk; thread-count independent content)
    const size_t nbuild = std::min<size_t>(ns, 64);
    std::vector<drv::PooledArena> arena(nbuild);
    std::vector<kernel::ShellPairData> one(ns);
    drv::parallel_tasks(nbuild, opt.nthreads, [&](size_t t, drv::ThreadState&) {
      for (size_t k = t; k < ns; k += nbuild) one[k] = kernel::make_one_centre_data(v[k], ang, *arena[t]);
    });
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
      const size_t k = acc.chunk(t);  // largest estimated chunk first (hessian_accum.hpp)
      double* slot = acc.slot(k);
      for (size_t i = acc.begin(k); i < acc.end(k); ++i)
        for (size_t j = 0; j < i; ++j) {
          if (v[i].atom == v[j].atom) continue;
          const size_t di = dim[i], dj = dim[j], blk = di * dj, oi = v[i].offset, oj = v[j].offset;
          // symmetrised weights of the block; an all-zero block contributes nothing
          st.fit(st.w, blk);
          bool any = false;
          for (size_t p = 0; p < di; ++p)
            for (size_t q = 0; q < dj; ++q) {
              const double w = weight(oi + p, oj + q);
              st.w[p * dj + q] = w;
              any = any || w != 0.0;
            }
          if (!any) continue;
          st.fit(st.blk, 6 * blk);
          kernel::coulomb_2c_hess(one[i], one[j], opt.omega, st.ws, st.blk.data());
          double h[6];
          for (size_t e = 0; e < 6; ++e) {
            const double* g = st.blk.data() + e * blk;
            double s = 0.0;
            for (size_t x = 0; x < blk; ++x) s += st.w[x] * g[x];
            h[e] = s;
          }
          const double H[9] = {h[0], h[1], h[2], h[1], h[3], h[4], h[2], h[4], h[5]};
          const double mH[9] = {-h[0], -h[1], -h[2], -h[1], -h[3], -h[4], -h[2], -h[4], -h[5]};
          acc.add_self(slot, v[i].atom, H);
          acc.add_self(slot, v[j].atom, H);
          acc.add_pair(slot, v[i].atom, v[j].atom, mH);
        }
    });
  }
  acc.finish(out, opt.nthreads);
}

}  // namespace

void coulomb_2c_hessian(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                        const ExecOptions& opt) {
  const char* what = "coulomb_2c_hessian";
  drv::check_omega(opt.omega, "bite::coulomb_2c_hessian");
  drv::check_hessian_shells(aux, natom, what);
  const size_t m = aux.nbf(), n3 = 3 * static_cast<size_t>(natom);
  drv::require_hessian_ptr(c, m, what, "c");
  drv::require_hessian_ptr(c2, m, what, "c2");
  drv::require_hessian_ptr(out, n3 * n3, what, "out");
  coulomb_2c_hessian_body(
      aux, [c, c2](size_t P, size_t Q) { return c[P] * c2[Q] + c[Q] * c2[P]; }, natom, out, opt);
}

void coulomb_2c_hessian_general(const Basis& aux, const double* G, int natom, double* out, const ExecOptions& opt) {
  const char* what = "coulomb_2c_hessian_general";
  drv::check_omega(opt.omega, "bite::coulomb_2c_hessian_general");
  drv::check_hessian_shells(aux, natom, what);
  const size_t m = aux.nbf(), n3 = 3 * static_cast<size_t>(natom);
  drv::require_hessian_ptr(G, m * m, what, "G");
  drv::require_hessian_ptr(out, n3 * n3, what, "out");
  const drv::WorkspaceBudget budget(opt, "bite::coulomb_2c_hessian_general", [&] {
    WorkspaceArgs wa;  // no auxiliary basis: aux itself is the basis of the estimate
    wa.natoms = static_cast<size_t>(natom);
    return drv::thread_need(Workload::HessianGeneral, aux, opt, wa);
  });
  coulomb_2c_hessian_body(
      aux, [G, m](size_t P, size_t Q) { return G[P * m + Q] + G[Q * m + P]; }, natom, out, opt);
}

std::vector<double> coulomb_2c_hessian_general(const Basis& aux, std::span<const double> G, const ExecOptions& opt) {
  drv::check_omega(opt.omega, "bite::coulomb_2c_hessian_general");
  if (G.size() != aux.nbf() * aux.nbf()) drv::hessian_arg_error("coulomb_2c_hessian_general", "G has the wrong size");
  const int na = drv::hessian_natom({&aux}, "coulomb_2c_hessian_general");
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_2c_hessian_general(aux, G.data(), na, r.data(), opt);
  return r;
}

std::vector<double> coulomb_2c_hessian(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                       const ExecOptions& opt) {
  drv::check_omega(opt.omega, "bite::coulomb_2c_hessian");
  if (c.size() != aux.nbf() || c2.size() != aux.nbf())
    drv::hessian_arg_error("coulomb_2c_hessian", "c / c2 has the wrong size");
  const int na = drv::hessian_natom({&aux}, "coulomb_2c_hessian");
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_2c_hessian(aux, c.data(), c2.data(), na, r.data(), opt);
  return r;
}

}  // namespace bite
