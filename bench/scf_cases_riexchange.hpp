// scf cases of RiExchange (included by bench/suite_scf.hpp): one RI-K build from a stored B tensor (b_tensor_pairs over
// the significant pairs, built outside the timed run) with orbital-like columns that decay with the distance from a
// chain of centres, screened at the default threshold against the unscreened path of the same object type. tetracontane
// (extended: the screened path runs) and sucrose (compact: both take the unscreened path), def2-SVP + jkfit.
// Response: exchange_response() of 12 perturbations with the same columns.
// Run: bite_bench --suite scf --filter "ri_exchange"
void scf_cases_riexchange(Ctx& c) {
  for (const auto& [label, atoms] : {std::pair<const char*, std::vector<Atom>>{"tetracontane", testing::alkane(40)},
                                     std::pair<const char*, std::vector<Atom>>{"sucrose", bench_sucrose()}}) {
    const std::string name = std::string("ri_exchange ") + label + "/def2-SVP+jkfit";
    if (!c.opt.filter.empty() && ("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
    const Basis b = load_basis(atoms, "def2-svp"), aux = load_basis(atoms, "def2-universal-jkfit");
    const DensityFitter fit(aux);
    const auto pairs = coulomb_3c_significant_pairs(b, aux, {});
    std::vector<double> B(pair_blocks_size(b, aux, pairs));
    fit.b_tensor_pairs(b, pairs, B.data());
    std::size_t ne = 0;
    for (const Atom& a : atoms) ne += static_cast<std::size_t>(a.Z);
    const std::size_t n = b.nbf(), o = ne / 2;
    std::vector<double> C(n * o);
    for (std::size_t s = 0; s < b.nshell(); ++s)
      for (std::size_t f = 0; f < static_cast<std::size_t>(b.shell(s).nfunc); ++f)
        for (std::size_t i = 0; i < o; ++i) {
          const auto& x = b.shell(s).center;
          const auto& y = atoms[i * atoms.size() / o].position;
          const double r = std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]));
          const std::size_t mu = b.shell(s).offset + f;
          C[mu * o + i] = 0.5 * std::exp(-1.2 * r) * std::cos(0.37 * static_cast<double>(mu) + 1.3 * static_cast<double>(i));
        }
    auto run = [&](double tau) {
      return [&, tau](int nt, double* out) {
        RiExchangeOptions op;
        op.nthreads = nt;
        op.threshold = tau;
        RiExchange x(b, fit, pairs, B.data(), op);
        x.exchange(1, &o, C.data(), out);
      };
    };
    scf_case(c, name, n * n, static_cast<double>(n * n), "elem", {1, 16}, run(1e-10), {{"unscreened", run(0.0), 1e-7}});

    // response densities of 12 perturbations: one call for all against one call each
    const std::size_t np = 12;
    std::vector<double> Y(np * n * o);
    for (std::size_t i = 0; i < Y.size(); ++i) Y[i] = 0.1 * std::sin(0.7 * static_cast<double>(i));
    auto response = [&](std::size_t per) {
      return [&, per](int nt, double* out) {
        RiExchangeOptions op;
        op.nthreads = nt;
        op.threshold = 0.0;
        RiExchange x(b, fit, pairs, B.data(), op);
        std::vector<const double*> y;
        std::vector<double*> v;
        for (std::size_t p = 0; p < np; ++p) y.push_back(&Y[p * n * o]), v.push_back(out + p * n * o);
        for (std::size_t p = 0; p < np; p += per) x.exchange_response(1, &o, C.data(), per, &y[p], &v[p]);
      };
    };
    scf_case(c, name + " response", np * n * o, static_cast<double>(np * n * o),
             "elem", {1, 16}, response(np), {{"one by one", response(1), 1e-7}});
  }
}
