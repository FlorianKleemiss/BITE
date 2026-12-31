// build_jk on converged densities (the direct-SCF Fock builds of DUSK): alanine def2-SVP / def2-TZVP, decane def2-SVP /
// def2-TZVP, C33H68, sucrose and polyglycine-15 (gly15) def2-SVP. Modes: J only, K only and J + K with the converged
// RHF density, and J + K with a small difference density (an incremental Fock build: D_i - D_(i-1) of the first SCF
// iteration whose change is <= 1e-5 in max norm). Threshold 1e-12 and 4 chunk buffers per thread as in DUSK
// (src/integrals/jk.cpp). One case per (thread count, system, mode); the thread count comes first in the name, so
// "build_jk conv @16t" selects every case at 16 threads. Warm-up call, then best / median of up to 5 (at least 2; no
// new repetition after 20 s). Not run without a filter that selects it (expensive).
// The densities come from a small RHF (core guess, DIIS on FDS - SDF, build_jk at the default thread count) and
// are cached as buildjk_conv_<system>.bin in $BITE_BENCH_CACHE (default: the working directory), so the SCF runs
// once and both sides of an A/B run contract the same densities. Per case the FNV-1a hash of the bytes of J and K is
// printed: equal hashes over thread counts and between builds mean identical bits.
// "build_jk conv accuracy" prints, per system and density (and for J alone), max |X - X_off| for X = J, K at tau = 1e-10 and 1e-12
// against Screening::off() (not selected by the timing filters). BITE_BENCH_DUMP=<dir>: every timed case writes J then
// K of its last call as raw doubles to <dir>/<case name, '/', ' ', '@', '+' -> '_'>.bin (cross-build comparisons). Linux: the process peak RSS after each case.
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

// polyglycine-15 (108 atoms, 1089 def2-SVP functions; the ideal geometry of DUSK's bench/geom/gly15.xyz;
// Angstrom in the text, bohr in the atoms)
std::vector<Atom> bench_gly15() {
  static const char* xyz = R"(N 0.00000000 0.00000000 0.00000000
C 1.45800000 0.00000000 0.00000000
C 2.00947747 1.42179380 0.00000000
O 1.54033824 2.27984015 -0.74768031
H 1.81341411 -0.51906921 -0.89013930
H 1.81341411 -0.51906921 0.89013930
H -0.33714493 0.47603395 -0.82451499
H -0.33714493 0.47603395 0.82451499
N 3.00779459 1.66392564 0.84319399
C 3.62474185 2.98126235 0.94200729
C 5.13999210 2.87200889 1.07506883
O 5.64797917 2.05709685 1.84528212
H 3.22723508 3.49514060 1.81723155
H 3.38704344 3.55322571 0.04509181
H 3.34788368 0.91608241 1.43070562
N 5.85642333 3.69806051 0.31968416
C 7.31406804 3.69581854 0.35179132
C 7.86868160 5.11590708 0.31467870
O 7.41804560 5.94822313 -0.47242878
H 7.68774441 3.14564004 -0.51178820
H 7.64865870 3.20739152 1.26698973
H 5.37881104 4.34405764 -0.29242221
N 8.84880023 5.38560520 1.17075778
C 9.46645793 6.70462644 1.23743574
C 10.97816628 6.59772428 1.40753802
O 11.46724517 5.80923839 2.21652061
H 9.05101467 7.24916449 2.08536569
H 9.24982472 7.24549966 0.31622664
H 9.17418751 4.65806859 1.79117185
N 11.71290739 7.39597460 0.63994898
C 13.16948683 7.39260625 0.70420610
C 13.72804659 8.80969843 0.63014028
O 13.29671574 9.61490365 -0.19506227
H 13.56076633 6.81223039 -0.13135611
H 13.48277944 6.93570417 1.64292237
H 11.25033612 8.02108488 -0.00453915
N 14.68975169 9.10742113 1.49773783
C 15.30882904 10.42701013 1.53226481
C 16.81618855 10.32374811 1.73921714
O 17.28557348 9.56304628 2.58560447
H 14.87612343 11.00127033 2.35146630
H 15.11371774 10.93593692 0.58832355
H 14.99976508 8.40134278 2.14999932
N 17.56943907 11.09376242 0.96080040
C 19.02424507 11.09038517 1.05719593
C 19.58755448 12.50319496 0.94639877
O 19.17629808 13.27995463 0.08449762
H 19.43243884 10.48077492 0.25106121
H 19.31580099 10.66583753 2.01784906
H 17.12256805 11.69685211 0.28501263
N 20.53066211 12.82935318 1.82412869
C 21.15186594 14.14839222 1.82654340
C 22.65407700 14.05005303 2.07009284
O 23.10301546 13.31844623 2.95245713
H 20.70260129 14.75138671 2.61563079
H 20.97869691 14.62457024 0.86146984
H 20.82465551 12.14584846 2.50712881
N 23.42600519 14.79144431 1.28224334
C 24.87833257 14.78917567 1.41071144
C 25.44718704 16.19642426 1.26346686
O 25.05674050 16.94345172 0.36632559
H 25.30272316 14.15134336 0.63536470
H 25.14774990 14.39775728 2.39168338
H 22.99546713 15.37141688 0.57629094
N 26.37154469 16.55138092 2.14992595
C 26.99557825 17.86875319 2.12032133
C 28.49184995 17.77661121 2.40015311
O 28.91962399 17.07536124 3.31700580
H 26.53048583 18.49944556 2.87795988
H 26.84473476 18.31143545 1.13575103
H 26.64889908 15.89152706 2.86250396
N 29.28259252 18.48904081 1.60428172
C 30.73174028 18.48899639 1.76470238
C 31.30692588 19.88941439 1.58135587
O 30.93798940 20.60547321 0.65049249
H 31.17158289 17.82400208 1.02145206
H 30.97865453 18.13142612 2.76434074
H 28.86899251 19.04483877 0.86935067
N 32.21241271 20.27348374 2.47512616
C 32.83997444 21.58807526 2.41364926
C 34.32952592 21.50339438 2.72938732
O 34.73545333 20.83371176 3.67918158
H 32.35981228 22.24538230 3.13855737
H 32.71180206 21.99657134 1.41125075
H 32.47253716 19.63831801 3.21607135
N 35.13918778 22.18657258 1.92691848
C 36.58446029 22.18986425 2.11911768
C 37.16675238 23.58219379 1.90007573
O 36.81998985 24.26609988 0.93706523
H 37.03898400 21.49881386 1.40921801
H 36.80854500 21.86680377 3.13573854
H 34.74310231 22.71717930 1.16424371
N 38.05327944 23.99564089 2.79972693
C 38.68506184 25.30634238 2.70657865
C 40.16712358 25.23037391 3.05778622
O 40.55055907 24.59341583 4.03891957
H 38.19061342 25.98913592 3.39752999
H 38.57986782 25.68001965 1.68805053
H 38.29561214 23.38615887 3.56778065
N 40.99577768 25.88406041 2.25015553
C 42.43648588 25.89179441 2.47390556
C 43.02664779 27.27479129 2.21963498
O 42.75088029 27.96050467 1.26791315
O 43.88436605 27.61683138 3.19067976
H 44.22249278 28.49942013 2.97248853
H 42.90489497 25.17583788 1.79855442
H 42.63745313 25.60384707 3.50579630
H 40.61775365 26.38850181 1.46101885
)";
  std::vector<Atom> atoms;
  std::istringstream is(xyz);
  std::string sym;
  double x, y, z;
  const double A = bohr_per_angstrom;
  while (is >> sym >> x >> y >> z) atoms.push_back({sym == "H" ? 1 : sym == "C" ? 6 : sym == "N" ? 7 : 8, {x * A, y * A, z * A}});
  return atoms;
}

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
                                 {"C33H68/def2-SVP", testing::alkane(33), "def2-svp"},
                                 {"sucrose/def2-SVP", bench_sucrose(), "def2-svp"},
                                 {"gly15/def2-SVP", bench_gly15(), "def2-svp"},
                                 {"sucrose/def2-TZVP", bench_sucrose(), "def2-tzvp"}};
  struct Mode {
    const char* name;
    bool j, k, diff;
  };
  const Mode modes[] = {
      {"J", true, false, false}, {"J+K", true, true, false}, {"dJ+dK", true, true, true}, {"K", false, true, false}};
  const int nts[] = {1, 3, 4, 8, 16, 32, 48};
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
        if (!m.j) continue;  // J, J+K, dJ+dK (J only: the J-engine path for every quartet)
        const double* Dp = m.diff ? dens.dD.data() : dens.D.data();
        ExecOptions eo;
        eo.screening = Screening::off();
        std::vector<double> ref(2 * nb2);
        build_jk(o, 1, Dp, ref.data(), m.k ? ref.data() + nb2 : nullptr, eo);
        double jm = 0.0, km = 0.0;
        for (std::size_t i = 0; i < nb2; ++i) {
          jm = std::max(jm, std::fabs(ref[i]));
          km = std::max(km, std::fabs(ref[nb2 + i]));
        }
        for (double tau : {1e-10, 1e-12}) {
          ExecOptions e2;
          e2.screening.threshold = tau;
          build_jk(o, 1, Dp, out.data(), m.k ? out.data() + nb2 : nullptr, e2);
          double ej = 0.0, ek = 0.0;
          for (std::size_t i = 0; i < nb2; ++i) {
            ej = std::max(ej, std::fabs(out[i] - ref[i]));
            if (m.k) ek = std::max(ek, std::fabs(out[nb2 + i] - ref[nb2 + i]));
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
        eo.buffer_bytes = std::size_t{4} * static_cast<std::size_t>(nt) * ((m.j ? 1 : 0) + (m.k ? 1 : 0)) * nb2 * sizeof(double);
        double* J = m.j ? out.data() : nullptr;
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
        std::printf("[scf  ] %-50s %8.4f s [med %8.4f]  hash J %016llx K %016llx  N=%zu\n", name.c_str(), tmin, bench::detail::median(tn),
                    static_cast<unsigned long long>(J ? buildjk_conv::fnv(J, nb2) : 0),
                    static_cast<unsigned long long>(K ? buildjk_conv::fnv(K, nb2) : 0), tn.size());
        if (const char* dump = std::getenv("BITE_BENCH_DUMP"); dump && *dump) {  // J then K of the last call, raw doubles
          std::string tag = name;
          for (char& ch : tag)
            if (ch == '/' || ch == ' ' || ch == '@' || ch == '+') ch = '_';
          if (FILE* fp = std::fopen((std::filesystem::path(dump) / (tag + ".bin")).string().c_str(), "wb")) {
            if (J) std::fwrite(J, sizeof(double), nb2, fp);
            if (K) std::fwrite(K, sizeof(double), nb2, fp);
            std::fclose(fp);
          }
        }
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
        res.gt_med = bench::detail::median(tn);
        c.results.push_back(std::move(res));
      }
  }
}
