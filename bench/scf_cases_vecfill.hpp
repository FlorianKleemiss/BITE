// scf cases for the vector-returning overloads (included by bench/suite_scf.hpp): result allocation + zero fill + kernel
// for the dense coulomb_4c, coulomb_3c and multipole vector calls on alanine (BITE W52 Q21: the serial value-initialisation
// of the result vector) and, for coulomb_4c / coulomb_3c, the pointer overload on a make_buffer() result (parallel first touch). Runs only with --filter vecfill. The output size argument is 1: the callable ignores the harness buffer.
#pragma once

void scf_cases_vecfill(Ctx& c) {
  if (c.opt.filter.find("vecfill") == std::string::npos) return;  // only on request: 19 GB case
  const auto ala = testing::alanine();
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  volatile double sink = 0.0;
  const Basis svp = load_basis(ala, "def2-svp"), jk = load_basis(ala, "def2-universal-jkfit");
  scf_case(c, "vecfill coulomb_4c vector alanine/def2-SVP", 1, 1.0, "call", {1, 16},
           [&](int nt, double*) { auto r = coulomb_4c(svp, opt_nt(nt)); sink = r[r.size() / 2]; }, {});
  scf_case(c, "vecfill coulomb_3c vector alanine/def2-SVP", 1, 1.0, "call", {1, 16},
           [&](int nt, double*) { auto r = coulomb_3c(svp, jk, opt_nt(nt)); sink = r[r.size() / 2]; }, {});
  scf_case(c, "vecfill coulomb_4c make_buffer alanine/def2-SVP", 1, 1.0, "call", {1, 16},
           [&](int nt, double*) { auto b = make_buffer(svp.nbf() * svp.nbf() * svp.nbf() * svp.nbf(), nt);
                                  coulomb_4c(svp, b.get(), opt_nt(nt)); sink = b[b.get() ? svp.nbf() : 0]; }, {});
  scf_case(c, "vecfill coulomb_3c make_buffer alanine/def2-SVP", 1, 1.0, "call", {1, 16},
           [&](int nt, double*) { auto b = make_buffer(svp.nbf() * svp.nbf() * jk.nbf(), nt);
                                  coulomb_3c(svp, jk, b.get(), opt_nt(nt)); sink = b[0]; }, {});
  scf_case(c, "vecfill multipole2 vector alanine/def2-SVP", 1, 1.0, "call", {1, 16},
           [&](int nt, double*) { auto r = multipole(svp, {0.0, 0.0, 0.0}, 2, opt_nt(nt)); sink = r[r.size() / 2]; }, {});
  const Basis tz = load_basis(ala, "def2-tzvp");  // nbf ~ 220: 19 GB dense ERI, the alanine MP2 size
  scf_case(c, "vecfill coulomb_4c vector alanine/def2-TZVP", 1, 1.0, "call", {16},
           [&](int nt, double*) { auto r = coulomb_4c(tz, opt_nt(nt)); sink = r[r.size() / 2]; }, {});
  scf_case(c, "vecfill coulomb_4c make_buffer alanine/def2-TZVP", 1, 1.0, "call", {16},
           [&](int nt, double*) { const std::size_t n = tz.nbf();
                                  auto b = make_buffer(n * n * n * n, nt);
                                  coulomb_4c(tz, b.get(), opt_nt(nt)); sink = b[0]; }, {});
}
