// scf cases for coulomb_3c_hessian (S6-8 screening): the RI-J three-index Hessian term with the core-Hamiltonian
// density and its Coulomb-metric fit coefficients, default screening, decane (32 atoms) and eicosane (62 atoms)
// def2-SVP + def2-universal-jkfit, 1 and 8 threads; "screening off" (decane) prints a hash of the result bits
// (FNV-1a over the doubles) so that two trees can be compared bit for bit from their logs.
// Included by bench/suite_scf.hpp (helpers of main.cpp visible).
#pragma once

#include <cstdint>
#include <cstring>

#include "bite/hessians.hpp"

#ifndef BITE_BENCH_RIK_ROUTE
#define BITE_BENCH_RIK_ROUTE 0
#endif

void scf_cases_hess3c(Ctx& c) {
  auto wanted = [&](const std::string& n) { return c.opt.filter.empty() || ("scf/" + n).find(c.opt.filter) != std::string::npos; };
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    bool off;
  };
  for (const Sys& s : {Sys{"decane", testing::decane(), false}, Sys{"eicosane", testing::alkane(20), false},
                       Sys{"decane", testing::decane(), true}}) {
    const std::string name = std::string("hess3c coulomb_3c_hessian ") + s.label + "/def2-SVP+jkfit" +
                             (s.off ? " screening off" : "");
    if (!wanted(name)) continue;
    const Basis orb = load_basis(s.atoms, "def2-svp");
    const Basis aux = load_basis(s.atoms, "def2-universal-jkfit");
    const int natom = static_cast<int>(s.atoms.size());
    const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
    const std::vector<double> D = testing::core_density(orb, s.atoms);
    const std::vector<double> cf = fit_density(orb, aux, D);
    const double triples = 0.5 * static_cast<double>(orb.nshell()) * static_cast<double>(orb.nshell() + 1) *
                           static_cast<double>(aux.nshell());
    std::printf("[scf  ] %s: %zu functions, %zu auxiliary\n", name.c_str(), orb.nbf(), aux.nbf());
    bool hashed[2] = {false, false};
    scf_case(c, name, n3 * n3, triples, "triple", {1, 8},
             [&](int nt, double* out) {
               ExecOptions o;
               o.nthreads = nt;
               if (s.off) o.screening = Screening::off();
               coulomb_3c_hessian(orb, aux, D.data(), cf.data(), natom, out, o);
               bool& h = hashed[nt == 1 ? 0 : 1];
               if (s.off && !h) {
                 h = true;
                 std::uint64_t f = 1469598103934665603ull;
                 for (std::size_t i = 0; i < n3 * n3; ++i) {
                   std::uint64_t b;
                   std::memcpy(&b, out + i, sizeof b);
                   for (int k = 0; k < 8; ++k) f = (f ^ ((b >> (8 * k)) & 0xffu)) * 1099511628211ull;
                 }
                 std::printf("[scf  ] %s %d thr: result hash %016llx\n", name.c_str(), nt, static_cast<unsigned long long>(f));
               }
             },
             {});
  }

  // RI-K three-index Hessian term of the first nocc core-guess orbitals of (H2O)6 def2-SVP / def2-universal-jkfit:
  // Gamma_mn^P = sum_{ij < nocc} C_mi C_nj d_ij^P as rank nocc (nocc + 1) / 2 factors (a = C_i, b = C_j, c = fitted
  // pair coefficients, doubled for i < j), default screening. Route (compile-time constant, BITE_BENCH_RIK_ROUTE):
  // 0 coulomb_3c_hessian_lowrank, 1 coulomb_3c_hessian_general with the dense Gamma (built outside the timing),
  // 2 the factorised loop of nocc (nocc + 1) / 2 coulomb_3c_hessian calls. Same case names for every route so that
  // ab.sh compares trees that differ in the route.
  {
    std::vector<Atom> atoms;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 2; ++j)
        for (Atom a : testing::water()) {
          a.position[0] += 3.0 * 1.8897261246 * i;
          a.position[1] += 3.0 * 1.8897261246 * j;
          atoms.push_back(a);
        }
    const int natom = static_cast<int>(atoms.size());
    const std::size_t n3 = 3 * static_cast<std::size_t>(natom);
    bool any = false;
    for (std::size_t k : {1, 2, 3, 5, 10})
      any = any || wanted("hess3c rik nocc=" + std::to_string(k) + " (H2O)6/def2-SVP+jkfit");
    if (any) {
      const Basis orb = load_basis(atoms, "def2-svp");
      const Basis aux = load_basis(atoms, "def2-universal-jkfit");
      const std::size_t n = orb.nbf(), m = aux.nbf();
      std::size_t nocc_all = 0;
      const std::vector<double> Cf = testing::core_orbitals(orb, atoms, nocc_all);
      for (std::size_t k : {1, 2, 3, 5, 10}) {
        const std::string name = "hess3c rik nocc=" + std::to_string(k) + " (H2O)6/def2-SVP+jkfit";
        if (!wanted(name)) continue;
        const std::size_t rank = k * (k + 1) / 2;
        std::vector<double> fa(n * rank), fb(n * rank), fc(m * rank), D(n * n);
        std::size_t t = 0;
        for (std::size_t i = 0; i < k; ++i)
          for (std::size_t j = 0; j <= i; ++j, ++t) {
            for (std::size_t mu = 0; mu < n; ++mu) {
              fa[mu * rank + t] = Cf[mu * n + i];
              fb[mu * rank + t] = Cf[mu * n + j];
            }
            for (std::size_t mu = 0; mu < n; ++mu)
              for (std::size_t nu = 0; nu < n; ++nu) {
                const double v = Cf[mu * n + i] * Cf[nu * n + j];
                D[mu * n + nu] = i == j ? v : v + Cf[mu * n + j] * Cf[nu * n + i];
              }
            const std::vector<double> ct = fit_density(orb, aux, D);
            for (std::size_t P = 0; P < m; ++P) fc[P * rank + t] = ct[P];
          }
        std::vector<double> Gamma;
#if BITE_BENCH_RIK_ROUTE == 1
        Gamma.assign(n * n * m, 0.0);
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu)
            for (std::size_t q = 0; q < rank; ++q) {
              const double ab = fa[mu * rank + q] * fb[nu * rank + q];
              for (std::size_t P = 0; P < m; ++P) Gamma[(mu * n + nu) * m + P] += ab * fc[P * rank + q];
            }
#endif
        std::printf("[scf  ] %s: %zu functions, %zu auxiliary, rank %zu, route %d\n", name.c_str(), n, m, rank,
                    BITE_BENCH_RIK_ROUTE);
        scf_case(c, name, n3 * n3, static_cast<double>(rank), "rank", {8},
                 [&](int nt, double* out) {
                   ExecOptions o;
                   o.nthreads = nt;
#if BITE_BENCH_RIK_ROUTE == 0
                   coulomb_3c_hessian_lowrank(orb, aux, fa.data(), fb.data(), fc.data(), rank, natom, out, o);
#elif BITE_BENCH_RIK_ROUTE == 1
                   coulomb_3c_hessian_general(orb, aux, Gamma.data(), natom, out, o);
#else
                   std::vector<double> h(n3 * n3), Dq(n * n), cq(m);
                   std::fill(out, out + n3 * n3, 0.0);
                   for (std::size_t q = 0; q < rank; ++q) {
                     for (std::size_t mu = 0; mu < n; ++mu)
                       for (std::size_t nu = 0; nu < n; ++nu) Dq[mu * n + nu] = fa[mu * rank + q] * fb[nu * rank + q];
                     for (std::size_t P = 0; P < m; ++P) cq[P] = fc[P * rank + q];
                     coulomb_3c_hessian(orb, aux, Dq.data(), cq.data(), natom, h.data(), o);
                     for (std::size_t e = 0; e < n3 * n3; ++e) out[e] += h[e];
                   }
#endif
                 },
                 {});
      }
    }
  }
}
