// build_jk with many densities in one call (the exact-K CPHF of DUSK's analytic Hessian: one call per batch of
// right-hand sides, J + K of symmetric response densities, omega 0, threshold 1e-12, 4 chunk buffers per thread
// within 0.75 x memory_mb = 6000 MB as dusk/src/integrals/jk.cpp). Systems: heptane (23 atoms, 3 x 23 = 69
// perturbations) and decane def2-SVP. Densities: vo trials X = Cv U Co^T + Co U^T Cv^T of the converged RHF orbitals
// (buildjk_conv::density) with U_ai = r / (e_a - e_i), r uniform in [-1, 1) from a fixed seed per trial, each scaled
// to max|X| = 1 as DUSK's mo_response does; cached as buildjk_multi_<system>.bin in $BITE_BENCH_CACHE.
//   "build_jk multi @<nt>t <sys> nd=<k>":   one build_jk call with the k densities (k = 1, 2, 3, 9, 24, 69)
//   "build_jk singles @<nt>t <sys> nd=<k>": k calls with one density each (the same densities)
// Warm-up call, then best / median of up to 5 (at least 2; no new repetition after 20 s). FNV-1a hashes of J and K of
// all k densities are printed (equal hashes between builds / thread counts = identical bits).
// "build_jk multi accuracy <sys>" (nd = 69, 16 threads unless stated): per density max |X_multi - X_single| for
// X = J, K at tau 1e-12; max |X - X_off| / tau against Screening::off() for the multi and the single calls at tau
// 1e-10 and 1e-12; the hashes of the multi call at 1, 7, 16 and 48 threads.
// Not run without a filter that selects it (expensive). Included by suite_scf.hpp after scf_cases_buildjk.hpp.

namespace jkmulti {

/// nd vo trial densities of the converged RHF density D (see head comment), nd * n^2 doubles
inline std::vector<double> trials(const Basis& o, const std::vector<Atom>& atoms, const std::vector<double>& D, std::size_t nd) {
  const std::size_t n = o.nbf(), n2 = n * n;
  const int ni = static_cast<int>(n);
  std::vector<PointCharge> q;
  int nel = 0;
  for (const Atom& a : atoms) {
    q.push_back({static_cast<double>(a.Z), a.position});
    nel += a.Z;
  }
  const std::size_t no = static_cast<std::size_t>(nel / 2), nv = n - no;
  std::vector<double> S = overlap(o), F = kinetic(o), V = nuclear(o, q), J(n2), K(n2);
  ExecOptions eo;
  eo.screening.threshold = 1e-12;
  build_jk(o, 1, D.data(), J.data(), K.data(), eo);
  for (std::size_t i = 0; i < n2; ++i) F[i] += V[i] + J[i] - 0.5 * K[i];
  std::vector<double> U = S, w(n), X(n2), T(n2), Fp(n2), C(n2);
  la::eigh(ni, U.data(), w.data());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < n; ++k) s += U[i * n + k] * U[j * n + k] / std::sqrt(w[k]);
      X[i * n + j] = s;
    }
  la::gemm(false, false, ni, ni, ni, 1.0, F.data(), ni, X.data(), ni, 0.0, T.data(), ni);
  la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, T.data(), ni, 0.0, Fp.data(), ni);
  la::eigh(ni, Fp.data(), w.data());
  la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, Fp.data(), ni, 0.0, C.data(), ni);  // columns = MOs
  std::vector<double> out(nd * n2), Uv(nv * no), CvU(n * no), Co(n * no), Cv(n * nv);
  for (std::size_t m = 0; m < n; ++m) {
    for (std::size_t i = 0; i < no; ++i) Co[m * no + i] = C[m * n + i];
    for (std::size_t a = 0; a < nv; ++a) Cv[m * nv + a] = C[m * n + no + a];
  }
  for (std::size_t d = 0; d < nd; ++d) {
    std::mt19937_64 rng(1000 + d);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t i = 0; i < no; ++i) Uv[a * no + i] = u(rng) / (w[no + a] - w[i]);
    la::gemm(false, false, ni, static_cast<int>(no), static_cast<int>(nv), 1.0, Cv.data(), static_cast<int>(nv), Uv.data(),
             static_cast<int>(no), 0.0, CvU.data(), static_cast<int>(no));
    la::gemm(false, true, ni, ni, static_cast<int>(no), 1.0, CvU.data(), static_cast<int>(no), Co.data(), static_cast<int>(no),
             0.0, T.data(), ni);
    double* x = out.data() + d * n2;
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        x[i * n + j] = T[i * n + j] + T[j * n + i];
        m = std::max(m, std::fabs(x[i * n + j]));
      }
    for (std::size_t i = 0; i < n2; ++i) x[i] /= m;
  }
  return out;
}

/// trials() of 69 densities, cached as buildjk_multi_<system>.bin next to the RHF density (eigh of the threaded
/// BLAS is not reproducible to the last bit, and the hashes compare outputs of the same densities between builds)
inline std::vector<double> cached_trials(const Basis& o, const std::vector<Atom>& atoms, const std::vector<double>& D,
                                         const std::string& label) {
  std::string tag = label;
  for (char& ch : tag)
    if (ch == '/') ch = '_';
  const char* env = std::getenv("BITE_BENCH_CACHE");
  const std::filesystem::path f = std::filesystem::path(env && *env ? env : ".") / ("buildjk_multi_" + tag + ".bin");
  const std::size_t len = 69 * o.nbf() * o.nbf();
  std::vector<double> X(len);
  if (FILE* fp = std::fopen(f.string().c_str(), "rb")) {
    const bool ok = std::fread(X.data(), sizeof(double), len, fp) == len && std::fgetc(fp) == EOF;
    std::fclose(fp);
    if (ok) return X;
  }
  X = trials(o, atoms, D, 69);
  const std::filesystem::path tmp = f.string() + ".tmp" + std::to_string(static_cast<long long>(now_s() * 1e6) % 1000000007);
  if (FILE* fp = std::fopen(tmp.string().c_str(), "wb")) {
    bool ok = std::fwrite(X.data(), sizeof(double), len, fp) == len;
    ok = std::fclose(fp) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, f, ec);
    if (!ok || ec) std::filesystem::remove(tmp, ec);
  }
  return X;
}

/// buffer_bytes as DUSK's DirectJK (4 buffers a thread, capped at 0.75 x 8000 MB)
inline std::size_t dusk_buffer_bytes(std::size_t nd, std::size_t n2, int nt) {
  return std::min<std::size_t>(static_cast<std::size_t>(0.75 * 8000.0 * 1048576.0),
                               std::size_t{4} * static_cast<std::size_t>(nt) * 2 * nd * n2 * sizeof(double));
}

}  // namespace jkmulti

void scf_cases_buildjk_multi(Ctx& c) {
  if (c.opt.filter.empty() || c.opt.quick) return;
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
  };
  const std::vector<Sys> systems{{"heptane/def2-SVP", testing::alkane(7)}, {"decane/def2-SVP", testing::decane()}};
  const std::size_t nds[] = {1, 2, 3, 9, 24, 69};
  const int nts[] = {1, 16, 48};
  auto selected = [&](const std::string& name) { return ("scf/" + name).find(c.opt.filter) != std::string::npos; };
  auto case_name = [](int nt, const Sys& s, std::size_t nd, bool multi) {
    return std::string(multi ? "build_jk multi @" : "build_jk singles @") + std::to_string(nt) + "t " + s.label + " nd=" + std::to_string(nd);
  };
  for (const Sys& s : systems) {
    bool any = false;
    for (int nt : nts)
      for (std::size_t nd : nds) any = any || selected(case_name(nt, s, nd, true)) || selected(case_name(nt, s, nd, false));
    const std::string acc = std::string("build_jk multi accuracy ") + s.label;
    const bool want_acc = selected(acc);
    if (!any && !want_acc) continue;
    const Basis o = load_basis(s.atoms, "def2-svp");
    const std::size_t n2 = o.nbf() * o.nbf();
    const buildjk_conv::Dens dens = buildjk_conv::density(o, s.atoms, s.label);
    const std::vector<double> X = jkmulti::cached_trials(o, s.atoms, dens.D, s.label);
    std::printf("[scf  ] build_jk multi %s: %zu functions, %zu shells, 69 trial densities\n", s.label, o.nbf(), o.nshell());
    if (want_acc) {
      const std::size_t nd = 69;
      std::vector<double> J(nd * n2), K(nd * n2), J1(nd * n2), K1(nd * n2), Jo(nd * n2), Ko(nd * n2);
      ExecOptions off;
      off.nthreads = 16;
      off.screening = Screening::off();
      off.buffer_bytes = jkmulti::dusk_buffer_bytes(nd, n2, 16);
      build_jk(o, nd, X.data(), Jo.data(), Ko.data(), off);
      double jm = 0.0, km = 0.0;
      for (std::size_t i = 0; i < nd * n2; ++i) jm = std::max(jm, std::fabs(Jo[i])), km = std::max(km, std::fabs(Ko[i]));
      auto maxdiff = [&](const std::vector<double>& a, const std::vector<double>& b) {
        double e = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i]));
        return e;
      };
      for (double tau : {1e-10, 1e-12}) {
        ExecOptions eo;
        eo.nthreads = 16;
        eo.screening.threshold = tau;
        eo.buffer_bytes = jkmulti::dusk_buffer_bytes(nd, n2, 16);
        build_jk(o, nd, X.data(), J.data(), K.data(), eo);
        eo.buffer_bytes = jkmulti::dusk_buffer_bytes(1, n2, 16);
        for (std::size_t d = 0; d < nd; ++d) build_jk(o, 1, X.data() + d * n2, J1.data() + d * n2, K1.data() + d * n2, eo);
        std::size_t same = 0;
        for (std::size_t d = 0; d < nd; ++d)
          same += std::memcmp(J.data() + d * n2, J1.data() + d * n2, n2 * sizeof(double)) == 0 &&
                  std::memcmp(K.data() + d * n2, K1.data() + d * n2, n2 * sizeof(double)) == 0;
        std::printf("[scf  ] %s tau %.0e: multi vs singles max|dJ| %.2e max|dK| %.2e (%zu of %zu densities bit-identical); "
                    "vs off: multi J %.2e K %.2e (err/tau %.1f %.1f), singles J %.2e K %.2e (err/tau %.1f %.1f); max|J| %.2e max|K| %.2e\n",
                    acc.c_str(), tau, maxdiff(J, J1), maxdiff(K, K1), same, nd, maxdiff(J, Jo), maxdiff(K, Ko),
                    maxdiff(J, Jo) / tau, maxdiff(K, Ko) / tau, maxdiff(J1, Jo), maxdiff(K1, Ko), maxdiff(J1, Jo) / tau,
                    maxdiff(K1, Ko) / tau, jm, km);
      }
      for (int nt : {1, 7, 16, 48}) {
        ExecOptions eo;
        eo.nthreads = nt;
        eo.screening.threshold = 1e-12;
        eo.buffer_bytes = jkmulti::dusk_buffer_bytes(nd, n2, nt);
        build_jk(o, nd, X.data(), J.data(), K.data(), eo);
        std::printf("[scf  ] %s nd=69 %2d threads: hash J %016llx K %016llx\n", acc.c_str(), nt,
                    static_cast<unsigned long long>(buildjk_conv::fnv(J.data(), nd * n2)),
                    static_cast<unsigned long long>(buildjk_conv::fnv(K.data(), nd * n2)));
      }
      std::fflush(stdout);
    }
    for (int nt : nts)
      for (std::size_t nd : nds)
        for (bool multi : {true, false}) {
          const std::string name = case_name(nt, s, nd, multi);
          if (!selected(name)) continue;
          std::vector<double> J(nd * n2), K(nd * n2);
          ExecOptions eo;
          eo.nthreads = nt;
          eo.screening.threshold = 1e-12;
          eo.buffer_bytes = jkmulti::dusk_buffer_bytes(multi ? nd : 1, n2, nt);
          auto run = [&] {
            if (multi)
              build_jk(o, nd, X.data(), J.data(), K.data(), eo);
            else
              for (std::size_t d = 0; d < nd; ++d) build_jk(o, 1, X.data() + d * n2, J.data() + d * n2, K.data() + d * n2, eo);
          };
          std::vector<double> tn;
          double tsum = 0.0;
          for (int r = 0; r <= 5; ++r) {
            const double t0 = now_s();
            run();
            const double t = now_s() - t0;
            if (r == 0) continue;  // warm-up
            tn.push_back(t);
            tsum += t;
            if (r >= 2 && tsum > 20.0) break;
          }
          const double tmin = *std::min_element(tn.begin(), tn.end());
          std::printf("[scf  ] %-58s %8.4f s [med %8.4f]  hash J %016llx K %016llx  N=%zu\n", name.c_str(), tmin, bench::detail::median(tn),
                      static_cast<unsigned long long>(buildjk_conv::fnv(J.data(), nd * n2)),
                      static_cast<unsigned long long>(buildjk_conv::fnv(K.data(), nd * n2)), tn.size());
#ifdef __linux__
          rusage ru{};
          getrusage(RUSAGE_SELF, &ru);
          std::printf("[scf  ] %s: process peak RSS %.1f MiB\n", name.c_str(), static_cast<double>(ru.ru_maxrss) / 1024.0);
#endif
          std::fflush(stdout);
          Result res;
          res.suite = "scf";
          res.name = name;
          res.n_tuples = res.n_timed = 1;
          res.n_integrals = static_cast<double>(nd) * std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
          res.gt_min = tmin;
          res.gt_med = bench::detail::median(tn);
          c.results.push_back(std::move(res));
        }
  }
}

// "build_jk nd <J|J+K> @<nt>t <sys> nd=<k>" (W52 R30: the J-engine rule by the number of densities): one call with the
// first k of the 69 trial densities above (k = 1, 4, 12, 69), J alone or J + K, nt = 1 or 16, decane and
// polyglycine-15 (gly15) def2-SVP, threshold 1e-12, buffers as DUSK. Warm-up, then best / median of up to 5 (at least
// 2; no new repetition after 20 s); hashes of J (and K) and the process peak RSS are printed. Not run without a filter
// that selects it.
void scf_cases_buildjk_ndscan(Ctx& c) {
  if (c.opt.filter.empty() || c.opt.quick) return;
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
  };
  const std::vector<Sys> systems{{"decane/def2-SVP", testing::decane()}, {"gly15/def2-SVP", bench_gly15()}};
  const std::size_t nds[] = {1, 4, 12, 69};
  const int nts[] = {1, 16};
  const char* modes[] = {"J", "J+K"};
  auto selected = [&](const std::string& name) { return ("scf/" + name).find(c.opt.filter) != std::string::npos; };
  auto case_name = [](const char* mode, int nt, const Sys& s, std::size_t nd) {
    return std::string("build_jk nd ") + mode + " @" + std::to_string(nt) + "t " + s.label + " nd=" + std::to_string(nd);
  };
  for (const Sys& s : systems) {
    bool any = false;
    for (const char* m : modes)
      for (int nt : nts)
        for (std::size_t nd : nds) any = any || selected(case_name(m, nt, s, nd));
    if (!any) continue;
    const Basis o = load_basis(s.atoms, "def2-svp");
    const std::size_t n2 = o.nbf() * o.nbf();
    const buildjk_conv::Dens dens = buildjk_conv::density(o, s.atoms, s.label);
    const std::vector<double> X = jkmulti::cached_trials(o, s.atoms, dens.D, s.label);
    std::printf("[scf  ] build_jk nd %s: %zu functions, %zu shells\n", s.label, o.nbf(), o.nshell());
    for (const char* m : modes)
      for (int nt : nts)
        for (std::size_t nd : nds) {
          const std::string name = case_name(m, nt, s, nd);
          if (!selected(name)) continue;
          const bool wantK = std::string(m) == "J+K";
          std::vector<double> J(nd * n2), K(wantK ? nd * n2 : 0);
          ExecOptions eo;
          eo.nthreads = nt;
          eo.screening.threshold = 1e-12;
          eo.buffer_bytes = jkmulti::dusk_buffer_bytes(nd, n2, nt);
          std::vector<double> tn;
          double tsum = 0.0;
          for (int r = 0; r <= 5; ++r) {
            const double t0 = now_s();
            build_jk(o, nd, X.data(), J.data(), wantK ? K.data() : nullptr, eo);
            const double t = now_s() - t0;
            if (r == 0) continue;  // warm-up
            tn.push_back(t);
            tsum += t;
            if (r >= 2 && tsum > 20.0) break;
          }
          const double tmin = *std::min_element(tn.begin(), tn.end());
          std::printf("[scf  ] %-58s %8.4f s [med %8.4f]  hash J %016llx K %016llx  N=%zu\n", name.c_str(), tmin, bench::detail::median(tn),
                      static_cast<unsigned long long>(buildjk_conv::fnv(J.data(), nd * n2)),
                      static_cast<unsigned long long>(wantK ? buildjk_conv::fnv(K.data(), nd * n2) : 0), tn.size());
#ifdef __linux__
          rusage ru{};
          getrusage(RUSAGE_SELF, &ru);
          std::printf("[scf  ] %s: process peak RSS %.1f MiB\n", name.c_str(), static_cast<double>(ru.ru_maxrss) / 1024.0);
#endif
          std::fflush(stdout);
          Result res;
          res.suite = "scf";
          res.name = name;
          res.n_tuples = res.n_timed = 1;
          res.n_integrals = static_cast<double>(nd) * std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
          res.gt_min = tmin;
          res.gt_med = bench::detail::median(tn);
          c.results.push_back(std::move(res));
        }
  }
}
