// build_jk on converged densities (the direct-SCF Fock builds of DUSK): alanine def2-SVP / def2-TZVP, decane
// def2-SVP / def2-TZVP, C33H68 def2-SVP. Modes: J only and J + K with the converged RHF density, and J + K with a
// small difference density (an incremental Fock build: D_i - D_(i-1) of the first SCF iteration whose change is
// <= 1e-5 in max norm). Threshold 1e-12 and 4 chunk buffers per thread as in DUSK (src/integrals/jk.cpp).
// One case per (thread count, system, mode); the thread count comes first in the name, so "build_jk conv @16t"
// selects every case at 16 threads. Warm-up call, then best / median of up to 5 (at least 2; no new repetition
// after 20 s). Not run without a filter that selects it (expensive).
// The densities come from a small RHF (core guess, DIIS on FDS - SDF, build_jk at the default thread count) and
// are cached as buildjk_conv_<system>.bin in $BITE_BENCH_CACHE (default: the working directory), so the SCF runs
// once and both sides of an A/B run contract the same densities. Per case the FNV-1a hash of the bytes of J and K is
// printed: equal hashes over thread counts and between builds mean identical bits.
// "build_jk conv accuracy" prints, per system and density, max |X - X_off| for X = J, K at tau = 1e-10 and 1e-12
// against Screening::off() (not selected by the timing filters). Linux: the process peak RSS after each case.
// Included by suite_scf.hpp (inside bench/main.cpp's anonymous namespace).

namespace buildjk_conv {

struct Dens {
  std::vector<double> D, dD;
  int iters = 0;
};

inline std::uint64_t fnv(const double* p, std::size_t n) {
  std::uint64_t h = 1469598103934665603ull;
  const auto* b = reinterpret_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n * sizeof(double); ++i) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

/// x = A^-1 b (m x m, row-major, partial pivoting); false if singular
inline bool solve_small(int m, std::vector<double> A, std::vector<double>& b) {
  for (int k = 0; k < m; ++k) {
    int piv = k;
    for (int i = k + 1; i < m; ++i)
      if (std::fabs(A[i * m + k]) > std::fabs(A[piv * m + k])) piv = i;
    if (A[piv * m + k] == 0.0) return false;
    if (piv != k) {
      for (int j = 0; j < m; ++j) std::swap(A[k * m + j], A[piv * m + j]);
      std::swap(b[k], b[piv]);
    }
    for (int i = k + 1; i < m; ++i) {
      const double f = A[i * m + k] / A[k * m + k];
      for (int j = k; j < m; ++j) A[i * m + j] -= f * A[k * m + j];
      b[i] -= f * b[k];
    }
  }
  for (int k = m - 1; k >= 0; --k) {
    double s = b[k];
    for (int j = k + 1; j < m; ++j) s -= A[k * m + j] * b[j];
    b[k] = s / A[k * m + k];
  }
  return true;
}

/// closed-shell RHF: core guess, DIIS (8 vectors), until max |FDS - SDF| < 1e-7 or 60 iterations
inline Dens rhf(const Basis& o, const std::vector<Atom>& atoms) {
  const std::size_t n = o.nbf(), n2 = n * n;
  const int ni = static_cast<int>(n);
  std::vector<PointCharge> q;
  int nel = 0;
  for (const Atom& a : atoms) {
    q.push_back({static_cast<double>(a.Z), a.position});
    nel += a.Z;
  }
  const std::size_t nocc = static_cast<std::size_t>(nel / 2);
  std::vector<double> S = overlap(o), H = kinetic(o), V = nuclear(o, q);
  for (std::size_t i = 0; i < n2; ++i) H[i] += V[i];
  std::vector<double> U = S, w(n), X(n2, 0.0);
  la::eigh(ni, U.data(), w.data());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < n; ++k) s += U[i * n + k] * U[j * n + k] / std::sqrt(w[k]);
      X[i * n + j] = s;
    }
  Dens r;
  std::vector<double> D = testing::core_density(o, atoms), J(n2), K(n2), F(n2), T(n2), E(n2), Fp(n2), C(n2), last;
  std::vector<std::vector<double>> Fs, Es;
  ExecOptions eo;
  eo.screening.threshold = 1e-12;
  for (int it = 1; it <= 60; ++it) {
    r.iters = it;
    build_jk(o, 1, D.data(), J.data(), K.data(), eo);
    for (std::size_t i = 0; i < n2; ++i) F[i] = H[i] + J[i] - 0.5 * K[i];
    la::gemm(false, false, ni, ni, ni, 1.0, F.data(), ni, D.data(), ni, 0.0, T.data(), ni);
    la::gemm(false, false, ni, ni, ni, 1.0, T.data(), ni, S.data(), ni, 0.0, E.data(), ni);  // FDS
    double emax = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j) {
        const double e = E[i * n + j] - E[j * n + i];  // (FDS - SDF)_ij, SDF = (FDS)^T
        T[i * n + j] = e;
        T[j * n + i] = -e;
        emax = std::max(emax, std::fabs(e));
      }
    for (std::size_t i = 0; i < n; ++i) T[i * n + i] = 0.0;
    if (emax < 1e-7) break;
    Fs.push_back(F);
    Es.push_back(T);
    if (Fs.size() > 8) {
      Fs.erase(Fs.begin());
      Es.erase(Es.begin());
    }
    const int m = static_cast<int>(Fs.size());
    std::vector<double> B((m + 1) * (m + 1), -1.0), cv(m + 1, 0.0);
    for (int a = 0; a < m; ++a)
      for (int b = 0; b < m; ++b) {
        double s = 0.0;
        for (std::size_t i = 0; i < n2; ++i) s += Es[a][i] * Es[b][i];
        B[a * (m + 1) + b] = s;
      }
    B[m * (m + 1) + m] = 0.0;
    cv[m] = -1.0;
    if (m > 1 && solve_small(m + 1, B, cv)) {
      std::fill(F.begin(), F.end(), 0.0);
      for (int a = 0; a < m; ++a)
        for (std::size_t i = 0; i < n2; ++i) F[i] += cv[a] * Fs[a][i];
    }
    la::gemm(false, false, ni, ni, ni, 1.0, F.data(), ni, X.data(), ni, 0.0, T.data(), ni);
    la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, T.data(), ni, 0.0, Fp.data(), ni);
    la::eigh(ni, Fp.data(), w.data());
    la::gemm(false, false, ni, ni, ni, 1.0, X.data(), ni, Fp.data(), ni, 0.0, C.data(), ni);
    std::vector<double> Dn(n2);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        double s = 0.0;
        for (std::size_t k = 0; k < nocc; ++k) s += C[i * n + k] * C[j * n + k];
        Dn[i * n + j] = Dn[j * n + i] = 2.0 * s;
      }
    double dmax = 0.0;
    last.assign(n2, 0.0);
    for (std::size_t i = 0; i < n2; ++i) {
      last[i] = Dn[i] - D[i];
      dmax = std::max(dmax, std::fabs(last[i]));
    }
    if (r.dD.empty() && dmax <= 1e-5) r.dD = last;
    D.swap(Dn);
  }
  r.D = D;
  if (r.dD.empty()) r.dD = last.empty() ? std::vector<double>(n2, 0.0) : last;
  return r;
}

inline Dens density(const Basis& o, const std::vector<Atom>& atoms, const std::string& label) {
  std::string tag = label;
  for (char& ch : tag)
    if (ch == '/') ch = '_';
  const char* env = std::getenv("BITE_BENCH_CACHE");
  const std::filesystem::path f = std::filesystem::path(env && *env ? env : ".") / ("buildjk_conv_" + tag + ".bin");
  const std::size_t n2 = o.nbf() * o.nbf();
  Dens r;
  if (FILE* fp = std::fopen(f.string().c_str(), "rb")) {
    std::uint64_t nn = 0;
    std::int32_t it = 0;
    r.D.resize(n2);
    r.dD.resize(n2);
    const bool ok = std::fread(&nn, sizeof nn, 1, fp) == 1 && nn == n2 && std::fread(&it, sizeof it, 1, fp) == 1 &&
                    std::fread(r.D.data(), sizeof(double), n2, fp) == n2 && std::fread(r.dD.data(), sizeof(double), n2, fp) == n2;
    std::fclose(fp);
    r.iters = it;
    if (ok) return r;
  }
  const double t0 = now_s();
  r = rhf(o, atoms);
  std::printf("[scf  ] build_jk conv %s: RHF %d iterations, %.1f s, written to %s\n", label.c_str(), r.iters, now_s() - t0,
              f.string().c_str());
  const std::filesystem::path tmp = f.string() + ".tmp" + std::to_string(static_cast<long long>(now_s() * 1e6) % 1000000007);
  if (FILE* fp = std::fopen(tmp.string().c_str(), "wb")) {
    const std::uint64_t nn = n2;
    const std::int32_t it = r.iters;
    bool ok = std::fwrite(&nn, sizeof nn, 1, fp) == 1 && std::fwrite(&it, sizeof it, 1, fp) == 1 &&
              std::fwrite(r.D.data(), sizeof(double), n2, fp) == n2 && std::fwrite(r.dD.data(), sizeof(double), n2, fp) == n2;
    ok = std::fclose(fp) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, f, ec);
    if (!ok || ec) std::filesystem::remove(tmp, ec);
  }
  return r;
}

}  // namespace buildjk_conv

void scf_cases_buildjk_conv(Ctx& c) {
  if (c.opt.filter.empty() || c.opt.quick) return;
  struct Sys {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
  };
  const std::vector<Sys> systems{{"alanine/def2-SVP", testing::alanine(), "def2-svp"},
                                 {"alanine/def2-TZVP", testing::alanine(), "def2-tzvp"},
                                 {"decane/def2-SVP", testing::decane(), "def2-svp"},
                                 {"decane/def2-TZVP", testing::decane(), "def2-tzvp"},
                                 {"C33H68/def2-SVP", testing::alkane(33), "def2-svp"}};
  struct Mode {
    const char* name;
    bool k, diff;
  };
  const Mode modes[] = {{"J", false, false}, {"J+K", true, false}, {"dJ+dK", true, true}};
  const int nts[] = {1, 4, 8, 16, 32, 48};
  auto selected = [&](const std::string& name) { return ("scf/" + name).find(c.opt.filter) != std::string::npos; };
  auto case_name = [](int nt, const Sys& s, const Mode& m) {
    return "build_jk conv @" + std::to_string(nt) + "t " + s.label + " " + m.name;
  };
  for (const Sys& s : systems) {
    bool any = false;
    for (int nt : nts)
      for (const Mode& m : modes) any = any || selected(case_name(nt, s, m));
    const std::string acc = std::string("build_jk conv accuracy ") + s.label;
    const bool want_acc = selected(acc);
    if (!any && !want_acc) continue;
    const Basis o = load_basis(s.atoms, s.basis);
    const std::size_t nb2 = o.nbf() * o.nbf();
    const buildjk_conv::Dens dens = buildjk_conv::density(o, s.atoms, s.label);
    double dmax = 0.0;
    for (double x : dens.dD) dmax = std::max(dmax, std::fabs(x));
    std::printf("[scf  ] build_jk conv %s: %zu functions, %zu shells, RHF %d iterations, max|dD| %.2e\n", s.label, o.nbf(),
                o.nshell(), dens.iters, dmax);
    std::vector<double> out(2 * nb2);
    if (want_acc) {
      for (const Mode& m : modes) {
        if (!m.k) continue;
        const double* Dp = m.diff ? dens.dD.data() : dens.D.data();
        ExecOptions eo;
        eo.screening = Screening::off();
        std::vector<double> ref(2 * nb2);
        build_jk(o, 1, Dp, ref.data(), ref.data() + nb2, eo);
        double jm = 0.0, km = 0.0;
        for (std::size_t i = 0; i < nb2; ++i) {
          jm = std::max(jm, std::fabs(ref[i]));
          km = std::max(km, std::fabs(ref[nb2 + i]));
        }
        for (double tau : {1e-10, 1e-12}) {
          ExecOptions e2;
          e2.screening.threshold = tau;
          build_jk(o, 1, Dp, out.data(), out.data() + nb2, e2);
          double ej = 0.0, ek = 0.0;
          for (std::size_t i = 0; i < nb2; ++i) {
            ej = std::max(ej, std::fabs(out[i] - ref[i]));
            ek = std::max(ek, std::fabs(out[nb2 + i] - ref[nb2 + i]));
          }
          std::printf("[scf  ] %s %-5s tau %.0e: max|J-J_off| %.2e (max|J| %.2e)  max|K-K_off| %.2e (max|K| %.2e)  err/tau J %.3f K %.3f\n",
                      acc.c_str(), m.name, tau, ej, jm, ek, km, ej / tau, ek / tau);
        }
      }
    }
    for (int nt : nts)
      for (const Mode& m : modes) {
        const std::string name = case_name(nt, s, m);
        if (!selected(name)) continue;
        const double* Dp = m.diff ? dens.dD.data() : dens.D.data();
        ExecOptions eo;
        eo.nthreads = nt;
        eo.screening.threshold = 1e-12;
        eo.buffer_bytes = std::size_t{4} * static_cast<std::size_t>(nt) * (m.k ? 2 : 1) * nb2 * sizeof(double);
        double* J = out.data();
        double* K = m.k ? out.data() + nb2 : nullptr;
        std::vector<double> tn;
        double tsum = 0.0;
        for (int r = 0; r <= 5; ++r) {
          const double t0 = now_s();
          build_jk(o, 1, Dp, J, K, eo);
          const double t = now_s() - t0;
          if (r == 0) continue;  // warm-up
          tn.push_back(t);
          tsum += t;
          if (r >= 2 && tsum > 20.0) break;
        }
        const double tmin = *std::min_element(tn.begin(), tn.end());
        std::printf("[scf  ] %-50s %8.4f s [med %8.4f]  hash J %016llx K %016llx  N=%zu\n", name.c_str(), tmin, detail::median(tn),
                    static_cast<unsigned long long>(buildjk_conv::fnv(J, nb2)),
                    static_cast<unsigned long long>(K ? buildjk_conv::fnv(K, nb2) : 0), tn.size());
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
        res.n_integrals = std::pow(static_cast<double>(o.nbf()), 4) / 8.0;
        res.gt_min = tmin;
        res.gt_med = detail::median(tn);
        c.results.push_back(std::move(res));
      }
  }
}
