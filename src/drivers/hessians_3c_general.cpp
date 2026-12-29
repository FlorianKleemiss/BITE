// coulomb_3c_hessian_general (bite/hessians.hpp, BITE #50): sum_{mn P} Gamma_mn^P d^2 (mn|P) / dR_A dR_B with a
// general (non-factorised) three-index weight, dense or from a callback per orbital shell pair.
//
// Work: as coulomb_3c_hessian (hessians_3c.cpp): orbital shell pairs (i, j <= i), rows i cut into fixed chunks of the
// drv::HessianAccumulator, bit-identical for every thread count. Per pair the symmetrised weight block
//     W[r][P] = Gamma_mn^P + Gamma_nm^P   (i != j),   Gamma_mn^P   (i == j),     r = x nfunc(j) + y
// over every auxiliary function P is formed once (dense: from the tensor; callback: block(i, j) and, unless the
// weights are symmetric, block(j, i) transposed), then the second-derivative views of the pair (A, AA and the plain
// E; kernel::make_hess_pair) are built once, and per auxiliary shell kernel::coulomb_3c_hess_general contracts the
// block [col][r] between the ket and the bra (AA, AC, CC; AB, BB, BC by translational invariance as in
// coulomb_3c_hessian). Triples with all three centres on one atom contribute nothing and are skipped.
//
// Screening (opt.screening; Estimate is treated as Rigorous; docs/implementation.md part 2, section 5.5): the triple
// (pair, auxiliary shell k) is skipped if
//     (Qdd_ab Q_P + 2 Qd_ab Qd_P + Q_ab Qdd_P) s_k < tau,     s_k = sum_{r, f in k} |W[r][f]|,
// the bound of coulomb_3c_hessian with sum_r |w_r| sum_f |c_f| (= s_k for W = w c^T) replaced by the exact s_k of
// the block: every element of a computed centre block is at most the Schwarz factor product times the largest
// |integral derivative|, so a triple changes each Hessian element by less than tau whatever Gamma is. A pair whose
// triples are all skipped does not build its views. Before the block exists (callback with a bound B_ij >= |Gamma|
// over the pair, both orders): s_k <= f B_ij nfunc(i) nfunc(j) nfunc(k) (f = 2 off the diagonal, else 1), so the
// pair is skipped without calling block if f B_ij nfunc(i) nfunc(j) (Qdd_ab M0 + Qd_ab M1 + Q_ab M2) < tau with
// M0 = max_k nfunc(k) Q_P etc. Work split: dense: the kept pairs (a pass over the blocks before the main loop);
// callback: the pairs kept by the bound, or every pair without one; screening off: the unscreened cost model.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/hessian_bounds.hpp"
#include "drivers/hessians_3c_detail.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "drivers/screening.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/pair_data.hpp"

namespace bite {

using std::size_t;

using namespace drv::hbound;  // DerivShells2, DerivEnv2, env_schwarz (drivers/hessian_bounds.hpp)

namespace {

// Gamma either as a dense tensor [mu][nu][P] or from a callback per ordered shell pair
struct GammaSource {
  const double* dense = nullptr;
  const Coulomb3cWeights* cb = nullptr;
};

void coulomb_3c_hessian_general_impl(const Basis& orb, const Basis& aux, const GammaSource& src, int natom,
                                     double* out, const ExecOptions& opt, detail::Hess3cCount* count) {
  const char* what = "coulomb_3c_hessian_general";
  drv::check_exec(opt, "bite::coulomb_3c_hessian_general");
  if (orb.angular() != aux.angular()) drv::hessian_arg_error(what, "orb and aux must have the same Angular type");
  drv::check_hessian_shells(orb, natom, what, "orbital ");
  drv::check_hessian_shells(aux, natom, what, "auxiliary ");
  const size_t n = orb.nbf(), m = aux.nbf(), no = orb.nshell(), nx = aux.nshell(), n3 = 3 * static_cast<size_t>(natom);
  if (src.cb == nullptr) drv::require_hessian_ptr(src.dense, n * n * m, what, "Gamma");
  drv::require_hessian_ptr(out, n3 * n3, what, "out");
  const drv::WorkspaceBudget budget(opt, "bite::coulomb_3c_hessian_general", [&] {
    WorkspaceArgs wa;
    wa.aux = &aux;
    wa.natoms = static_cast<size_t>(natom);
    return drv::thread_need(Workload::HessianGeneral, orb, opt, wa);
  });
  if (src.cb != nullptr && !src.cb->block && no > 0 && nx > 0)
    drv::hessian_arg_error(what, "Coulomb3cWeights::block is empty");
  const Angular ang = orb.angular();
  const Screening& scr = opt.screening;
  const double tau = (scr.enabled && scr.threshold > 0.0 && std::isfinite(scr.threshold)) ? scr.threshold : 0.0;
  const bool use_bound = src.cb != nullptr && static_cast<bool>(src.cb->bound) && tau > 0.0;
  std::vector<ShellView> vo(no), vx(nx);
  for (size_t k = 0; k < no; ++k) vo[k] = orb.shell(k);
  for (size_t k = 0; k < nx; ++k) vx[k] = aux.shell(k);

  // one-centre data of every auxiliary shell (one arena per build chunk; thread-count independent content)
  const size_t nbuild = std::min<size_t>(nx, 64);
  std::vector<drv::PooledArena> arena(nbuild);
  std::vector<kernel::ShellPairData> one(nx);
  if (nx > 0 && no > 0)
    drv::parallel_tasks(nbuild, opt.nthreads, [&](size_t t, drv::ThreadState&) {
      for (size_t k = t; k < nx; k += nbuild) one[k] = kernel::make_one_centre_data(vx[k], ang, *arena[t]);
    });

  // screening factors: per auxiliary shell a0 = Q_P, a1 = 2 Qd_P, a2 = Qdd_P (as coulomb_3c_hessian without |c|_1),
  // their maxima weighted by the shell's function count (pair pre-screening with a bound), per orbital shell the
  // envelopes of the shell and of its derivatives
  std::vector<double> a0, a1, a2;
  double M0 = 0.0, M1 = 0.0, M2 = 0.0;
  std::vector<drv::Envelope> envO;
  std::vector<DerivEnv2> denvO;
  if (tau > 0.0 && nx > 0 && no > 0) {
    a0.resize(nx);
    a1.resize(nx);
    a2.resize(nx);
    drv::parallel_tasks(nx, opt.nthreads, [&](size_t k, drv::ThreadState& st) {
      kernel::Workspace::Scope sc(st.ws);
      auto q = [&](const ShellView& s) {
        return drv::schwarz_aux(kernel::make_one_centre_data(s, Angular::Cartesian, st.ws), opt.omega, st.ws);
      };
      const DerivShells2 d = deriv_shells2(vx[k], ang, st.ws);
      a0[k] = drv::schwarz_aux(one[k], opt.omega, st.ws);
      a1[k] = 2.0 * d.rs * (q(d.p) + (d.l1 > 0.0 ? d.l1 * q(d.m) : 0.0));
      a2[k] = d.rs * (q(d.pp) + d.w2 * q(d.pm) + (d.l2 > 0.0 ? d.l2 * q(d.mm) : 0.0));
    });
    for (size_t k = 0; k < nx; ++k) {
      const double f = static_cast<double>(vx[k].nfunc);
      M0 = std::max(M0, f * a0[k]);
      M1 = std::max(M1, f * a1[k]);
      M2 = std::max(M2, f * a2[k]);
    }
    envO.resize(no);
    denvO.resize(no);
    drv::parallel_tasks(no, opt.nthreads, [&](size_t i, drv::ThreadState& st) {
      envO[i] = drv::shell_envelope(vo[i], ang);
      denvO[i] = deriv_env2(vo[i], ang, st.ws);
    });
  }
  // pair factors q0 = Q_ab, q1 = Qd_ab, q2 = Qdd_ab (envelopes, derivatives w.r.t. A = shell i)
  struct PairQ {
    double q0, q1, q2;
  };
  auto pair_q = [&](size_t i, size_t j) {
    const DerivEnv2& e = denvO[i];
    const drv::Envelope& b = envO[j];
    PairQ q;
    q.q0 = env_schwarz(envO[i], b);
    q.q1 = e.rs * (env_schwarz(e.p, b) + (e.l1 > 0.0 ? e.l1 * env_schwarz(e.m, b) : 0.0));
    q.q2 = e.rs * (env_schwarz(e.pp, b) + e.w2 * env_schwarz(e.pm, b) + (e.l2 > 0.0 ? e.l2 * env_schwarz(e.mm, b) : 0.0));
    return q;
  };
  // pair pre-screening with the caller's bound (kept unless the bound is below tau; NaN keeps the pair)
  auto bound_kept = [&](size_t i, size_t j, const PairQ& q) {
    const double B = src.cb->bound(i, j);
    const double f = (i == j ? 1.0 : 2.0) * static_cast<double>(vo[i].nfunc) * static_cast<double>(vo[j].nfunc);
    return !(f * B * (q.q2 * M0 + q.q1 * M1 + q.q0 * M2) < tau);
  };
  // symmetrised weight block of pair (i, j) into W[r][P] (nfunc(i) nfunc(j) x m)
  auto fill = [&](size_t i, size_t j, drv::ThreadState& st, std::vector<double>& W, std::vector<double>& tmp) {
    const size_t di = static_cast<size_t>(vo[i].nfunc), dj = static_cast<size_t>(vo[j].nfunc);
    const size_t oi = vo[i].offset, oj = vo[j].offset;
    st.fit(W, di * dj * m);
    if (src.cb == nullptr) {
      const double* G = src.dense;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          double* w = W.data() + (x * dj + y) * m;
          const double* g1 = G + ((oi + x) * n + oj + y) * m;
          if (i == j) {
            std::copy(g1, g1 + m, w);
          } else {
            const double* g2 = G + ((oj + y) * n + oi + x) * m;
            for (size_t P = 0; P < m; ++P) w[P] = g1[P] + g2[P];
          }
        }
      return;
    }
    const Coulomb3cWeights& cb = *src.cb;
    cb.block(i, j, W.data());
    if (i == j) return;
    if (cb.symmetric) {
      for (double& v : W) v *= 2.0;
      return;
    }
    st.fit(tmp, di * dj * m);
    cb.block(j, i, tmp.data());  // tmp[y][x][P]
    for (size_t x = 0; x < di; ++x)
      for (size_t y = 0; y < dj; ++y) {
        double* w = W.data() + (x * dj + y) * m;
        const double* t = tmp.data() + (y * di + x) * m;
        for (size_t P = 0; P < m; ++P) w[P] += t[P];
      }
  };
  // s[k] = sum_{r, f in k} |W[r][f]|; returns false for an all-zero block
  auto block_sums = [&](size_t i, size_t j, drv::ThreadState& st, const std::vector<double>& W, std::vector<double>& s) {
    const size_t nr = static_cast<size_t>(vo[i].nfunc) * static_cast<size_t>(vo[j].nfunc);
    st.fit_zero(s, nx);
    bool any = false;
    for (size_t k = 0; k < nx; ++k) {
      const size_t o = vx[k].offset, nf = static_cast<size_t>(vx[k].nfunc);
      double t = 0.0;
      for (size_t r = 0; r < nr; ++r) {
        const double* w = W.data() + r * m + o;
        for (size_t f = 0; f < nf; ++f) t += std::fabs(w[f]);
      }
      s[k] = t;
      any = any || t != 0.0;
    }
    return any;
  };
  // triple kept (a NaN bound keeps it, as in coulomb_3c_hessian)
  auto triple_kept = [&](const PairQ& q, size_t k, double sk) {
    return !(sk * (q.q2 * a0[k] + q.q1 * a1[k] + q.q0 * a2[k]) < tau);
  };
  auto any_triple_kept = [&](size_t i, size_t j, const PairQ& q, const std::vector<double>& s) {
    const bool same = vo[i].atom == vo[j].atom;
    for (size_t k = 0; k < nx; ++k)
      if (s[k] != 0.0 && !(same && vx[k].atom == vo[i].atom) && triple_kept(q, k, s[k])) return true;
    return false;
  };

  // items: rows i (shell i with every partner j <= i), estimated cost c_i sum_{j <= i} c_j (the aux sum is common);
  // with screening only the kept pairs are counted (dense: exact decisions; callback: the bound's decisions)
  std::vector<double> cost(no, 0.0);
  if (tau > 0.0 && nx > 0 && (src.cb == nullptr || use_bound)) {
    drv::parallel_tasks(no, opt.nthreads, [&](size_t i, drv::ThreadState& st) {
      double s = 0.0;
      for (size_t j = 0; j <= i; ++j) {
        const PairQ q = pair_q(i, j);
        bool kept;
        if (src.cb == nullptr) {
          fill(i, j, st, st.buf, st.tmp);
          kept = block_sums(i, j, st, st.buf, st.w) && any_triple_kept(i, j, q, st.w);
        } else {
          kept = bound_kept(i, j, q);
        }
        if (kept) s += drv::shell_cost(vo[j]);
      }
      cost[i] = drv::shell_cost(vo[i]) * s;
    });
  } else {
    double s = 0.0;
    for (size_t i = 0; i < no; ++i) {
      const double ci = drv::shell_cost(vo[i]);
      s += ci;
      cost[i] = ci * s;
    }
  }
  // auxiliary shells per atom (for the visited-triple count only)
  std::vector<size_t> nx_atom;
  if (count) {
    nx_atom.assign(static_cast<size_t>(natom), 0);
    for (size_t k = 0; k < nx; ++k) ++nx_atom[static_cast<size_t>(vx[k].atom)];
  }
  std::vector<double> xmax(static_cast<size_t>(natom), 0.0);  // largest auxiliary exponent per atom
  for (size_t k = 0; k < nx; ++k) {
    double& m = xmax[static_cast<size_t>(vx[k].atom)];
    m = std::max(m, detail::max_exponent(vx[k]));
  }
  drv::HessianAccumulator acc(natom, cost);
  std::vector<detail::Hess3cCount> cnt(count ? acc.nchunk() : 0);
  if (acc.nchunk() > 0 && nx > 0) {
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
      const size_t ck = acc.chunk(t);  // largest estimated chunk first (hessian_accum.hpp)
      double* slot = acc.slot(ck);
      detail::Hess3cCount* cc = count ? &cnt[ck] : nullptr;
      for (size_t i = acc.begin(ck); i < acc.end(ck); ++i) {
        const ShellView& sa = vo[i];
        for (size_t j = 0; j <= i; ++j) {
          const ShellView& sb = vo[j];
          const int A = sa.atom, B = sb.atom;
          PairQ q{0.0, 0.0, 0.0};
          if (tau > 0.0) q = pair_q(i, j);
          if (use_bound && !bound_kept(i, j, q)) continue;
          fill(i, j, st, st.buf, st.tmp);
          if (!block_sums(i, j, st, st.buf, st.w)) continue;  // all-zero block: nothing to add
          if (cc) cc->visited += A == B ? nx - nx_atom[static_cast<size_t>(A)] : nx;
          if (tau > 0.0 && !any_triple_kept(i, j, q, st.w)) continue;
          const size_t nr = static_cast<size_t>(sa.nfunc) * static_cast<size_t>(sb.nfunc);
          kernel::Workspace::Scope scope(st.pair_ws);
          // a, c on atom A and b elsewhere needs d^2 / dB^2 (kLoneBExponent)
          const bool tight = A != B && std::max(detail::max_exponent(sa), xmax[static_cast<size_t>(A)]) > detail::kLoneBExponent;
          const kernel::HessPair hp = kernel::make_hess_pair(
              sa, sb, ang, kernel::kHessNeedA | kernel::kHessNeedAA | (tight ? kernel::kHessNeedBB : 0u), st.pair_ws);
          kernel::HessPair hp_b = hp;  // with daa = dbb the kernel returns d^2 / dB^2 as aa
          hp_b.daa = hp.dbb;
          for (size_t k = 0; k < nx; ++k) {
            const int C = vx[k].atom;
            if (A == B && B == C) continue;  // all centres on one atom: zero by translational invariance
            const double sk = st.w[k];
            if (sk == 0.0) continue;  // zero weights: no contribution
            if (tau > 0.0 && !triple_kept(q, k, sk)) continue;
            if (cc) ++cc->computed;
            // weight block of the triple, [col][r]
            const size_t ncol = static_cast<size_t>(vx[k].nfunc), o = vx[k].offset;
            st.fit(st.blk, ncol * nr);
            for (size_t r = 0; r < nr; ++r) {
              const double* w = st.buf.data() + r * m + o;
              for (size_t f = 0; f < ncol; ++f) st.blk[f * nr + r] = w[f];
            }
            double aa[6] = {0, 0, 0, 0, 0, 0}, ac[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, cc6[6] = {0, 0, 0, 0, 0, 0};
            const bool lone_b = tight && C == A;
            kernel::coulomb_3c_hess_general(lone_b ? hp_b : hp, one[k], st.blk.data(), opt.omega, st.ws, aa, ac, cc6);
            if (A == B) {  // two atoms: the lone centre's own block (detail::add_two_atoms)
              detail::add_two_atoms(acc, slot, C, A, cc6);
              continue;
            }
            if (B == C) {
              detail::add_two_atoms(acc, slot, A, B, aa);
              continue;
            }
            if (lone_b) {  // aa is d^2 / dB^2
              detail::add_two_atoms(acc, slot, B, A, aa);
              continue;
            }
            const double AA[9] = {aa[0], aa[1], aa[2], aa[1], aa[3], aa[4], aa[2], aa[4], aa[5]};
            const double CC[9] = {cc6[0], cc6[1], cc6[2], cc6[1], cc6[3], cc6[4], cc6[2], cc6[4], cc6[5]};
            double AB[9], BC[9], BB[9];
            for (int x = 0; x < 3; ++x)
              for (int y = 0; y < 3; ++y) {
                const int e = 3 * x + y;
                AB[e] = -(AA[e] + ac[e]);
                BC[e] = -(ac[e] + CC[e]);
                BB[e] = AA[e] + ac[e] + ac[3 * y + x] + CC[e];
              }
            acc.add_self(slot, A, AA);
            acc.add_self(slot, B, BB);
            acc.add_self(slot, C, CC);
            acc.add_pair(slot, A, B, AB);
            acc.add_pair(slot, A, C, ac);
            acc.add_pair(slot, B, C, BC);
          }
        }
      }
    });
  } else if (acc.nchunk() > 0) {
    drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ck, drv::ThreadState&) { (void)acc.slot(ck); });
  }
  acc.finish(out, opt.nthreads);
  if (count) {
    *count = {};
    for (const detail::Hess3cCount& x : cnt) {
      count->visited += x.visited;
      count->computed += x.computed;
    }
  }
}

}  // namespace

void coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const double* Gamma, int natom, double* out,
                                const ExecOptions& opt) {
  GammaSource s;
  s.dense = Gamma;
  coulomb_3c_hessian_general_impl(orb, aux, s, natom, out, opt, nullptr);
}

std::vector<double> coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, std::span<const double> Gamma,
                                               const ExecOptions& opt) {
  drv::check_omega(opt.omega, "bite::coulomb_3c_hessian_general");
  if (Gamma.size() != orb.nbf() * orb.nbf() * aux.nbf())
    drv::hessian_arg_error("coulomb_3c_hessian_general", "Gamma has the wrong size");
  const int na = drv::hessian_natom({&orb, &aux}, "coulomb_3c_hessian_general");
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_3c_hessian_general(orb, aux, Gamma.data(), na, r.data(), opt);
  return r;
}

void coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const Coulomb3cWeights& w, int natom, double* out,
                                const ExecOptions& opt) {
  GammaSource s;
  s.cb = &w;
  coulomb_3c_hessian_general_impl(orb, aux, s, natom, out, opt, nullptr);
}

std::vector<double> coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const Coulomb3cWeights& w,
                                               const ExecOptions& opt) {
  drv::check_omega(opt.omega, "bite::coulomb_3c_hessian_general");
  const int na = drv::hessian_natom({&orb, &aux}, "coulomb_3c_hessian_general");
  const size_t n3 = 3 * static_cast<size_t>(na);
  auto r = detail::result_buffer({n3, n3});
  coulomb_3c_hessian_general(orb, aux, w, na, r.data(), opt);
  return r;
}

detail::Hess3cCount detail::coulomb_3c_hessian_general_counted(const Basis& orb, const Basis& aux,
                                                               const double* Gamma, int natom, double* out,
                                                               const ExecOptions& opt) {
  Hess3cCount r;
  GammaSource s;
  s.dense = Gamma;
  coulomb_3c_hessian_general_impl(orb, aux, s, natom, out, opt, &r);
  return r;
}

}  // namespace bite
