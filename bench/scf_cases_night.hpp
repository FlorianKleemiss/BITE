// Cases for the quiet timing run ("night "): ECP screening on 12 CH3I, B tensor on sucrose, B tensor on eicosane at 32 threads.
// Also the DensityFitter set-up on sucrose ("fitter_setup", not part of the night run; it uses the sucrose geometry).
// Included by bench/suite_scf.hpp after the other case files (their helpers are visible).
// Memory: scf_case holds two output buffers of the case size. sucrose packed: np*m doubles each (np = 93528 pairs of
// 432 functions, m = aux functions printed at run time, about 2 GB per buffer); sucrose pairs: the significant-pair
// blocks, no larger; eicosane packed: np*m with 490 functions, the same size as the existing eicosane case (below 8 GB
// for both buffers); ECP cases: n^2 doubles (a few MB).
// Run: tools\run_bench.ps1 -Suite scf -Filter "night" ...
#pragma once

void scf_cases_night(Ctx& c) {
  auto wanted = [&](const std::string& n) { return c.opt.filter.empty() || ("scf/" + n).find(c.opt.filter) != std::string::npos; };
  const double A = bohr_per_angstrom;

  // 1. ECP screening, 12 CH3I in a row (6 A apart along x), basis and ECP as in scf_cases_ecp.
  if (wanted("night ecp") || wanted("night ecp_gradient")) {
    const std::string root = BITE_SOURCE_DIR;
    const std::string heavy_file = root + "/tests/unit/data/def2_svp_ecp_I_Rb.gbs";
    BasisSet set = load_gaussian94(root + "/data/basis/def2-svp.gbs");
    const BasisSet heavy = load_gaussian94(heavy_file);
    for (int z : heavy.elements()) {
      const auto s = heavy.shells(z);
      set.set_element(z, std::vector<ElementShell>(s.begin(), s.end()));
    }
    const EcpSet ecps = load_gaussian94_ecp(heavy_file);
    std::vector<Atom> ch3i = {{6, {0, 0, 0}}, {53, {0, 0, 2.14 * A}}};
    for (int k = 0; k < 3; ++k) {
      const double th = 108.0 * 3.14159265358979323846 / 180.0, ph = 2.0 * 3.14159265358979323846 * k / 3.0;
      ch3i.push_back({1, {1.09 * A * std::sin(th) * std::cos(ph), 1.09 * A * std::sin(th) * std::sin(ph), 1.09 * A * std::cos(th)}});
    }
    std::vector<Atom> atoms;
    for (int m = 0; m < 12; ++m)
      for (Atom a : ch3i) {
        a.position[0] += 6.0 * A * m;
        atoms.push_back(a);
      }
    const Basis b = make_basis(atoms, set, Angular::Spherical);
    const std::vector<EcpCenter> cs = make_ecp(atoms, ecps);
    const std::size_t n = b.nbf(), n2 = n * n;
    const int natom = static_cast<int>(atoms.size());
    std::vector<double> D(n2);
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<double> ud(-1.0, 1.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) D[i * n + j] = D[j * n + i] = ud(rng);
    auto opt = [](int nt, bool screen) {
      ExecOptions o;
      o.nthreads = nt;
      if (!screen) o.screening = Screening::off();
      return o;
    };
    const std::string tag = "12xCH3I/def2-SVP+ECP (" + std::to_string(n) + " bf)";
    const double npairs = 0.5 * static_cast<double>(b.nshell() * (b.nshell() + 1));
    scf_case(c, "night ecp " + tag, n2, static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp(b, cs, out, opt(nt, true)); },
             {{"noscreen", [&](int nt, double* out) { ecp(b, cs, out, opt(nt, false)); }, 1e-14}});
    scf_case(c, "night ecp_gradient " + tag, 3 * static_cast<std::size_t>(natom), static_cast<double>(n2), "elem", {1, 8},
             [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, true)); },
             {{"noscreen", [&](int nt, double* out) { ecp_gradient(b, cs, D.data(), natom, out, opt(nt, false)); }, npairs * 1e-14}});
  }

  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };

  // 2. sucrose (45 atoms, bench_sucrose() in scf_cases_pointpot.hpp), 3. eicosane at 32 threads
  const std::vector<Atom> sucrose = bench_sucrose();

  // DensityFitter set-up on sucrose/def2-universal-jkfit (issue #41: DUSK's ri_fitter section). "construct" is the
  // constructor alone (metric, Cholesky, condition estimate; out[0] = the estimate), "inverse_root" adds X = L^-T.
  // Meant for builds without BLAS as well (BITE_BLAS=NONE), where these are BITE's own loops.
  if (wanted("fitter_setup construct sucrose") || wanted("fitter_setup inverse_root sucrose")) {
    const Basis jk = load_basis(sucrose, "def2-universal-jkfit");
    const std::size_t m = jk.nbf();
    const double flops = static_cast<double>(m) * static_cast<double>(m) * static_cast<double>(m) / 3.0;
    std::printf("[scf  ] fitter_setup sucrose/def2-universal-jkfit: %zu aux functions\n", m);
    auto fo_nt = [](int nt) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      return fo;
    };
    scf_case(c, "fitter_setup construct sucrose/def2-universal-jkfit", 1, flops, "flop", {1, 4, 8},
             [&](int nt, double* out) { out[0] = DensityFitter(jk, fo_nt(nt)).info().condition; }, {});
    scf_case(c, "fitter_setup inverse_root sucrose/def2-universal-jkfit", m * m, 2.0 * flops, "flop", {1, 4, 8},
             [&](int nt, double* out) {
               const DensityFitter df(jk, fo_nt(nt));
               const std::span<const double> X = df.inverse_root();
               std::copy(X.begin(), X.end(), out);
             },
             {});
  }

  auto btensor = [&](const char* label, const std::vector<Atom>& atoms, std::initializer_list<int> nts, bool with_pairs) {
    const std::string tag = std::string(label) + "/def2-SVP+jkfit";
    const std::string npk = "night b_tensor_packed A/B " + tag, npr = "night b_tensor_pairs A/B " + tag;
    if (!wanted(npk) && !(with_pairs && wanted(npr))) return;
    const Basis o = load_basis(atoms, "def2-svp"), jk = load_basis(atoms, "def2-universal-jkfit");
    const std::size_t n = o.nbf(), m = jk.nbf(), np = n * (n + 1) / 2;
    std::vector<std::unique_ptr<DensityFitter>> fit(33);
    for (int nt : nts) {
      FitOptions fo;
      fo.exec.nthreads = nt;
      fit[static_cast<std::size_t>(nt)] = std::make_unique<DensityFitter>(jk, fo);
      (void)fit[static_cast<std::size_t>(nt)]->inverse_root();  // X computed outside the timing
    }
    auto fi = [&](int nt) -> DensityFitter& { return *fit[static_cast<std::size_t>(nt)]; };
    std::printf("[scf  ] night %s: %zu atoms, %zu functions, %zu aux functions, packed output %.2f GB\n", tag.c_str(),
                atoms.size(), n, m, 8.0 * static_cast<double>(np * m) / 1e9);
    scf_case(c, npk, np * m, static_cast<double>(np * m), "elem", nts,
             [&](int nt, double* out) { fi(nt).b_tensor_packed(o, out); },
             {{"coulomb_3c_packed", [&](int nt, double* out) { coulomb_3c_packed(o, jk, out, opt_nt(nt)); }, -1.0}});
    if (!with_pairs || !wanted(npr)) return;
    const std::vector<ShellPair> pairs = coulomb_3c_significant_pairs(o, jk, opt_nt(8));
    const std::size_t plen = pair_blocks_size(o, jk, pairs);
    std::printf("[scf  ] night %s: %zu significant shell pairs, pair-block output %.2f GB\n", tag.c_str(), pairs.size(),
                8.0 * static_cast<double>(plen) / 1e9);
    scf_case(c, npr, plen, static_cast<double>(plen), "elem", nts,
             [&](int nt, double* out) { fi(nt).b_tensor_pairs(o, pairs, out); },
             {{"coulomb_3c_pairs", [&](int nt, double* out) { coulomb_3c_pairs(o, jk, pairs, out, opt_nt(nt)); }, -1.0}});
  };
  btensor("sucrose", sucrose, {1, 8, 16, 32}, true);
  btensor("eicosane", testing::alkane(20), {32}, false);
}
