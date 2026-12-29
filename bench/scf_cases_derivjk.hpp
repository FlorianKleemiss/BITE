// scf cases for coulomb_4c_deriv_jk (BITE #49): the restricted derivative Fock matrices F^{A x} = J^{A x}[D] -
// 1/2 K^{A x}[D] of every atom (core-Hamiltonian density, default screening 1e-14), against
//   * "dusk-loop": DUSK's add_jk_deriv_exact (consumers/dusk src/hessian/analytic.cpp at 8ea8a18) - unique shell
//     quartets, the twelve blocks of DerivEngine::coulomb per quartet, a quartet skipped when
//     4 max(Qd_ab Q_cd, Q_ab Qd_cd) max|D| < threshold, one 3N n^2 accumulator per thread - same result checked;
//   * "gradient": one coulomb_4c_gradient call of the same RHF term (cj = 1/2, ck = -1/4; a different, contracted
//     quantity: pure cost comparison).
// alanine/def2-SVP (13 atoms) at 1 and 8 threads. Included by bench/suite_scf.hpp (helpers of main.cpp visible).
#pragma once

#include "bite/hessians.hpp"

/// G[3 A + x][mu][nu] = cj dJ[P]/dR_{A,x} + ck dK[P]/dR_{A,x} (restricted, one density; ported from DUSK).
void dusk_jk_deriv_exact(const Basis& basis, const std::vector<double>& P, double cj, double ck, double omega,
                         double threshold, int threads, int natom, double* Gout) {
  const std::size_t n = basis.nbf(), nsh = basis.nshell(), n3 = 3 * static_cast<std::size_t>(natom);
  ExecOptions e;
  e.nthreads = threads, e.omega = omega;
  std::vector<ShellPair> all;
  for (std::uint32_t i = 0; i < nsh; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const Coulomb3cDerivBounds bnd = coulomb_3c_deriv_bounds(basis, all, basis, e);
  double pmax = 0, qmax = 0, qdmax = 0;
  for (double v : P) pmax = std::max(pmax, std::abs(v));
  for (std::size_t k = 0; k < all.size(); ++k) qmax = std::max(qmax, bnd.pair_q[k]), qdmax = std::max(qdmax, bnd.pair_qd[k]);
  const double thr = std::isfinite(threshold) && threshold > 0 ? threshold : 0.0;
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < all.size(); ++k)
    if (thr == 0 || 4 * pmax * std::max(bnd.pair_qd[k] * qmax, bnd.pair_q[k] * qdmax) >= thr) kept.push_back(k);
  int nt = std::max(1, threads);
  std::vector<std::vector<double>> acc(static_cast<std::size_t>(nt));
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt)
#endif
  {
    int tid = 0;
#if BITE_HAVE_OPENMP
    tid = omp_get_thread_num();
#endif
    std::vector<double>& A = acc[static_cast<std::size_t>(tid)];
    A.assign(n3 * n * n, 0.0);
    DerivEngine eng(basis.angular());
    std::vector<double> sum;
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static, 1)
#endif
    for (std::ptrdiff_t ib = static_cast<std::ptrdiff_t>(kept.size()) - 1; ib >= 0; --ib) {
      const std::size_t kb = kept[static_cast<std::size_t>(ib)];
      const ShellView sa = basis.shell(all[kb].i), sb = basis.shell(all[kb].j);
      const std::size_t na = static_cast<std::size_t>(sa.nfunc), nb = static_cast<std::size_t>(sb.nfunc), oa = sa.offset,
                        ob = sb.offset;
      for (std::size_t ik = 0; ik <= static_cast<std::size_t>(ib); ++ik) {
        const std::size_t kk = kept[ik];
        if (thr != 0 && 4 * pmax * std::max(bnd.pair_qd[kb] * bnd.pair_q[kk], bnd.pair_q[kb] * bnd.pair_qd[kk]) < thr) continue;
        const ShellView sc = basis.shell(all[kk].i), sd = basis.shell(all[kk].j);
        const int atom[4] = {sa.atom, sb.atom, sc.atom, sd.atom};
        if (atom[0] == atom[1] && atom[0] == atom[2] && atom[0] == atom[3]) continue;
        const std::size_t nc = static_cast<std::size_t>(sc.nfunc), nd = static_cast<std::size_t>(sd.nfunc), oc = sc.offset,
                          od = sd.offset, nq = na * nb * nc * nd;
        const std::span<const double> d = eng.coulomb(sa, sb, sc, sd, omega);
        const double s = (all[kb].i == all[kb].j ? 0.5 : 1.0) * (all[kk].i == all[kk].j ? 0.5 : 1.0) * (kb == kk ? 0.5 : 1.0);
        for (int cen = 0; cen < 4; ++cen) {
          bool first = true;
          int same = 0;
          for (int c2 = 0; c2 < 4; ++c2) {
            if (atom[c2] != atom[cen]) continue;
            if (c2 < cen) first = false;
            ++same;
          }
          if (!first) continue;
          for (int x = 0; x < 3; ++x) {
            const double* g = d.data() + static_cast<std::size_t>(cen * 3 + x) * nq;
            if (same > 1) {
              sum.assign(g, g + nq);
              for (int c2 = cen + 1; c2 < 4; ++c2)
                if (atom[c2] == atom[cen]) {
                  const double* g2 = d.data() + static_cast<std::size_t>(c2 * 3 + x) * nq;
                  for (std::size_t q = 0; q < nq; ++q) sum[q] += g2[q];
                }
              g = sum.data();
            }
            double* F = A.data() + (3 * static_cast<std::size_t>(atom[cen]) + static_cast<std::size_t>(x)) * n * n;
            const double* p = P.data();
            for (std::size_t a = 0; a < na; ++a)
              for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t mu = oa + a, nu = ob + b;
                double jab = 0;
                for (std::size_t c = 0; c < nc; ++c)
                  for (std::size_t dd = 0; dd < nd; ++dd) {
                    const std::size_t la = oc + c, si = od + dd;
                    const double v = s * g[((a * nb + b) * nc + c) * nd + dd];
                    jab += v * p[la * n + si];
                    F[la * n + si] += 2 * cj * v * p[mu * n + nu];
                    const double kv = ck * v;
                    F[mu * n + la] += kv * p[nu * n + si];
                    F[nu * n + la] += kv * p[mu * n + si];
                    F[mu * n + si] += kv * p[nu * n + la];
                    F[nu * n + si] += kv * p[mu * n + la];
                  }
                F[mu * n + nu] += 2 * cj * jab;
              }
          }
        }
      }
    }
  }
  std::fill(Gout, Gout + n3 * n * n, 0.0);
  for (std::size_t k = 0; k < n3; ++k)
    for (int t = 0; t < nt; ++t) {
      const double* F = acc[static_cast<std::size_t>(t)].data() + k * n * n;
      double* g = Gout + k * n * n;
      for (std::size_t m = 0; m < n; ++m)
        for (std::size_t l = 0; l < n; ++l) g[m * n + l] += F[m * n + l] + F[l * n + m];
    }
}

void scf_cases_derivjk(Ctx& c) {
  const std::string label = "alanine/def2-SVP";
  const std::string name = "derivjk coulomb_4c_deriv_jk J-K/2 all atoms " + label;
  if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) return;
  const auto atoms = testing::alanine();
  const Basis orb = load_basis(atoms, "def2-svp");
  const int natom = static_cast<int>(atoms.size());
  const std::size_t n = orb.nbf(), n2 = n * n, n3 = 3 * static_cast<std::size_t>(natom);
  const std::vector<double> D = testing::core_density(orb, atoms);
  std::vector<int> all(atoms.size());
  for (int a = 0; a < natom; ++a) all[static_cast<std::size_t>(a)] = a;
  const double cj = 0.5, ck = -0.25;
  const double np = 0.5 * static_cast<double>(orb.nshell()) * static_cast<double>(orb.nshell() + 1);
  std::vector<ScfAlt> alts;
  alts.push_back({"dusk-loop", [&](int nt, double* out) { dusk_jk_deriv_exact(orb, D, 1.0, -0.5, 0.0, 1e-14, nt, natom, out); },
                  1e-12});
  alts.push_back({"gradient", [&](int nt, double* out) {
                    ExecOptions o;
                    o.nthreads = nt;
                    coulomb_4c_gradient(orb, 1, D.data(), D.data(), &cj, &ck, natom, out, o);
                  },
                  -1.0});
  std::vector<double> J(n3 * n2), K(n3 * n2);
  scf_case(c, name, n3 * n2, 0.5 * np * (np + 1.0), "quartet", {1, 8},
           [&](int nt, double* out) {
             ExecOptions o;
             o.nthreads = nt;
             coulomb_4c_deriv_jk(orb, 1, D.data(), all, J.data(), K.data(), o);
             for (std::size_t e = 0; e < n3 * n2; ++e) out[e] = J[e] - 0.5 * K[e];
           },
           alts);
}
