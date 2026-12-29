// scf cases for multipole_hessian and multipole_deriv_atoms (BITE #43, parallel distribution): orders 1 and 2 about the
// origin, water / def2-TZVP, C15H32 (47 atoms) and C33H68 (101 atoms) / def2-SVP, 16 and 48 threads. The derivative form
// lists 3 atoms (water) or 4 atoms (alkanes). Included by bench/suite_scf.hpp (helpers of main.cpp visible).
#pragma once

#include "bite/hessians.hpp"

void scf_cases_mphess(Ctx& c) {
  struct Sys {
    const char* label;
    const char* bas;
    std::vector<Atom> atoms;
  };
  for (const Sys& s : {Sys{"water", "def2-tzvp", testing::water()}, Sys{"C15H32", "def2-svp", testing::alkane(15)},
                       Sys{"C33H68", "def2-svp", testing::alkane(33)}}) {
    for (int order : {1, 2}) {
      const std::string base = std::string(s.label) + "/" + s.bas + " order " + std::to_string(order);
      const std::string n1 = "mphess multipole_hessian " + base, n2 = "mphess multipole_deriv_atoms " + base;
      if (!c.opt.filter.empty() && ("scf/" + n1).find(c.opt.filter) == std::string::npos &&
          ("scf/" + n2).find(c.opt.filter) == std::string::npos)
        continue;
      const Basis orb = load_basis(s.atoms, s.bas);
      const int natom = static_cast<int>(s.atoms.size());
      const std::size_t n3 = 3 * static_cast<std::size_t>(natom), nmp = static_cast<std::size_t>((order + 1) * (order + 2) / 2);
      const std::vector<double> D = testing::core_density(orb, s.atoms);
      const std::array<double, 3> origin{0.3, -0.2, 0.1};
      const double pairs = 0.5 * static_cast<double>(orb.nshell()) * static_cast<double>(orb.nshell() + 1);
      scf_case(c, n1, nmp * n3 * n3, pairs, "pair", {16, 48},
               [&](int nt, double* out) {
                 ExecOptions o;
                 o.nthreads = nt;
                 multipole_hessian(orb, origin, order, D.data(), natom, out, o);
               },
               {});
      const std::vector<int> atoms = natom == 3 ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 1, natom / 2, natom - 1};
      scf_case(c, n2, atoms.size() * 3 * nmp * orb.nbf() * orb.nbf(), pairs, "pair", {16, 48},
               [&](int nt, double* out) {
                 ExecOptions o;
                 o.nthreads = nt;
                 multipole_deriv_atoms(orb, origin, order, atoms, out, o);
               },
               {});
    }
  }
}
