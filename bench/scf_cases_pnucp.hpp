// scf cases for pnucp (included by bench/suite_scf.hpp): the fused pnucp (integrals/pnucp_kernel.cpp) against
// nuclear() on the same basis (cost reference), same binary, interleaved, 1 and 8 threads; pnucp_gradient and
// pnucp_deriv_atoms (all atoms) against pnucp. Molecules and bases as the "pnucp benzene" case of suite_scf_threaded.
#pragma once

void scf_cases_pnucp(Ctx& c) {
  const auto benz = testing::benzene();
  std::vector<PointCharge> q;
  for (const Atom& a : benz) q.push_back(PointCharge{static_cast<double>(a.Z), a.position});
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  for (const char* orb : {"def2-svp", "def2-tzvp"}) {
    const Basis o = load_basis(benz, orb);
    const std::size_t nb2 = o.nbf() * o.nbf();
    scf_case(c, std::string("pnucp A/B benzene/") + orb, nb2, static_cast<double>(nb2), "elem", {1, 8},
             [&](int nt, double* out) { pnucp(o, q, out, opt_nt(nt)); },
             {{"nuclear", [&](int nt, double* out) { nuclear(o, q, out, opt_nt(nt)); }, -1.0}});
    // first derivatives (BITE #45) against pnucp itself: gradient (fixed non-symmetric D) and all 12 atoms
    const std::size_t na = benz.size();
    std::vector<double> D(nb2);
    for (std::size_t e = 0; e < nb2; ++e) D[e] = std::sin(0.37 * static_cast<double>(e) + 0.1);
    std::vector<int> atoms(na);
    for (std::size_t a = 0; a < na; ++a) atoms[a] = static_cast<int>(a);
    scf_case(c, std::string("pnucp_gradient benzene/") + orb, nb2, static_cast<double>(nb2), "elem", {1, 8},
             [&, D](int nt, double* out) { pnucp_gradient(o, q, D.data(), {}, static_cast<int>(na), out, opt_nt(nt)); },
             {{"pnucp", [&](int nt, double* out) { pnucp(o, q, out, opt_nt(nt)); }, -1.0}});
    scf_case(c, std::string("pnucp_deriv_atoms benzene/") + orb, 3 * na * nb2, static_cast<double>(3 * na * nb2),
             "elem", {1, 8}, [&, atoms](int nt, double* out) { pnucp_deriv_atoms(o, q, {}, atoms, out, opt_nt(nt)); },
             {{"pnucp", [&](int nt, double* out) { pnucp(o, q, out, opt_nt(nt)); }, -1.0}});
  }
}
