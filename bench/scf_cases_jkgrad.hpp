// coulomb_4c_gradient on converged densities (systems and cached RHF densities of scf_cases_buildjk.hpp): the exact-K
// part alone (ck = -1/4, as a program with RI-J calls it) and J + K (cj = 1/2, ck = -1/4). Threshold 1e-12. One case
// per (thread count, system, mode), "jkgrad conv @16t sucrose/def2-SVP K"; warm-up call, then best / median of up to 5
// (at least 2; no new repetition after 20 s). Prints the FNV-1a hash of the gradient (equal hashes: identical bits) and
// with BITE_BENCH_DUMP=<dir> writes it as raw doubles. Not run without a filter that selects it.
// Included by suite_scf.hpp after scf_cases_buildjk.hpp.
void scf_cases_jkgrad_conv(Ctx& c) {
  if (c.opt.filter.empty() || c.opt.quick) return;
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
  };
  const std::vector<Sys> systems{{"alanine/def2-SVP", testing::alanine(), "def2-svp"},
                                 {"decane/def2-SVP", testing::decane(), "def2-svp"},
                                 {"decane/def2-TZVP", testing::decane(), "def2-tzvp"},
                                 {"sucrose/def2-SVP", bench_sucrose(), "def2-svp"},
                                 {"gly15/def2-SVP", bench_gly15(), "def2-svp"}};
  auto selected = [&](const std::string& name) { return ("scf/" + name).find(c.opt.filter) != std::string::npos; };
  for (const Sys& s : systems)
    for (int nt : {1, 3, 4, 8, 16, 32, 48})
      for (const char* mode : {"K", "J+K"}) {
        const std::string name = "jkgrad conv @" + std::to_string(nt) + "t " + s.label + " " + mode;
        if (!selected(name)) continue;
        const Basis o = load_basis(s.atoms, s.basis);
        const buildjk_conv::Dens dens = buildjk_conv::density(o, s.atoms, s.label);
        const int natom = static_cast<int>(s.atoms.size());
        const double cj = 0.5, ck = -0.25;
        std::vector<double> g(3 * s.atoms.size());
        ExecOptions eo;
        eo.nthreads = nt;
        eo.screening.threshold = 1e-12;
        std::vector<double> tn;
        double tsum = 0.0;
        for (int r = 0; r <= 5; ++r) {
          const double t0 = now_s();
          coulomb_4c_gradient(o, 1, dens.D.data(), dens.D.data(), mode[0] == 'J' ? &cj : nullptr, &ck, natom, g.data(), eo);
          const double t = now_s() - t0;
          if (r == 0) continue;  // warm-up
          tn.push_back(t);
          tsum += t;
          if (r >= 2 && tsum > 20.0) break;
        }
        const double tmin = *std::min_element(tn.begin(), tn.end());
        std::printf("[scf  ] %-50s %8.4f s [med %8.4f]  hash G %016llx  N=%zu\n", name.c_str(), tmin, bench::detail::median(tn),
                    static_cast<unsigned long long>(buildjk_conv::fnv(g.data(), g.size())), tn.size());
        std::fflush(stdout);
        if (const char* dump = std::getenv("BITE_BENCH_DUMP"); dump && *dump) {
          std::string tag = name;
          for (char& ch : tag)
            if (ch == '/' || ch == ' ' || ch == '@' || ch == '+') ch = '_';
          if (FILE* fp = std::fopen((std::filesystem::path(dump) / (tag + ".bin")).string().c_str(), "wb")) {
            std::fwrite(g.data(), sizeof(double), g.size(), fp);
            std::fclose(fp);
          }
        }
        Result res;
        res.suite = "scf";
        res.name = name;
        res.n_tuples = res.n_timed = 1;
        res.n_integrals = std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
        res.gt_min = tmin;
        res.gt_med = bench::detail::median(tn);
        c.results.push_back(std::move(res));
      }
}

// StoredJK::create at 1e-12 on the same systems (gly15 at 1e-8: its 1e-12 store does not fit a shared node), one case per
// (thread count, system), "storedjk create @16t sucrose/def2-SVP"; warm-up, then best of up to 5 (at least 2). Prints the
// stored bytes and the hash of J and K from the store with the converged density (equal hashes: identical bits).
void scf_cases_storedjk_create(Ctx& c) {
  if (c.opt.filter.empty() || c.opt.quick) return;
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
    double tau;
  };
  const std::vector<Sys> systems{{"decane/def2-SVP", testing::decane(), "def2-svp", 1e-12},
                                 {"decane/def2-TZVP", testing::decane(), "def2-tzvp", 1e-12},
                                 {"sucrose/def2-SVP", bench_sucrose(), "def2-svp", 1e-12},
                                 {"gly15/def2-SVP", bench_gly15(), "def2-svp", 1e-8}};
  for (const Sys& s : systems)
    for (int nt : {1, 3, 16, 48}) {
      const std::string name = "storedjk create @" + std::to_string(nt) + "t " + s.label;
      if (("scf/" + name).find(c.opt.filter) == std::string::npos) continue;
      const Basis o = load_basis(s.atoms, s.basis);
      const std::size_t nb2 = o.nbf() * o.nbf();
      ExecOptions eo;
      eo.nthreads = nt;
      eo.screening.threshold = s.tau;
      std::vector<double> tn;
      double tsum = 0.0;
      std::optional<StoredJK> st;
      for (int r = 0; r <= 5; ++r) {
        st.reset();
        const double t0 = now_s();
        st = StoredJK::create(o, eo, std::size_t{120} << 30);
        const double t = now_s() - t0;
        if (!st) break;
        if (r == 0) continue;  // warm-up
        tn.push_back(t);
        tsum += t;
        if (r >= 2 && tsum > 20.0) break;
      }
      if (!st) {
        std::printf("[scf  ] %s: over the 120 GiB budget\n", name.c_str());
        continue;
      }
      const buildjk_conv::Dens dens = buildjk_conv::density(o, s.atoms, s.label);
      std::vector<double> out(2 * nb2);
      st->contract(1, dens.D.data(), out.data(), out.data() + nb2, eo);
      const double tmin = *std::min_element(tn.begin(), tn.end());
      std::printf("[scf  ] %-50s %8.4f s [med %8.4f]  %zu bytes  hash J %016llx K %016llx  N=%zu\n", name.c_str(), tmin,
                  bench::detail::median(tn), static_cast<std::size_t>(st->bytes()),
                  static_cast<unsigned long long>(buildjk_conv::fnv(out.data(), nb2)),
                  static_cast<unsigned long long>(buildjk_conv::fnv(out.data() + nb2, nb2)), tn.size());
      std::fflush(stdout);
      Result res;
      res.suite = "scf";
      res.name = name;
      res.n_tuples = res.n_timed = 1;
      res.n_integrals = std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
      res.gt_min = tmin;
      res.gt_med = bench::detail::median(tn);
      c.results.push_back(std::move(res));
    }
}
