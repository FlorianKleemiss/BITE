// suite "eri4c" (runs only when named): per-class profile of the four-centre kernel kernel::coulomb_4c.
//
// "eri4c classes <system>": the quartets build_jk computes for a molecule (shell pairs i >= j, pair p >= q,
// Schwarz test Q_p Q_q >= 1e-12, no density weighting) are sampled uniformly (deterministic RNG, 300000 accepted
// quartets); per class (la lb | lc ld) in the order the pair data has it, up to 3000 of the sampled quartets are timed
// (min of 3 passes of at least --min-time each, pinned, one thread). Printed per class: share of the sampled quartets,
// mean primitive quartets (nprim_ab nprim_cd), ns per quartet, quartets / s and the estimated share of the kernel time
// (share x ns / sum); the total ns per surviving quartet is the estimated kernel time of one build_jk pass divided by
// the number of surviving quartets.
// "eri4c highl": random contracted quartets of every class (la lb | lc ld) with l <= 5 (pairs (la >= lb), 1-3
// primitives) plus l = 6 classes, single and general contraction, timed the same way.
// BITE_BENCH_ERI4C_WARM=1: the quartets run in groups of 16, each group 8 times in a row, so the pair data come from
// cache as in build_jk's ket tiles (default: one pass over all quartets, pair data mostly from L3 / memory).
// BITE_BENCH_ERI4C_DUMP=<prefix>: every case writes the blocks of its timed quartets to <prefix>.<case slug>.bin
// (per quartet: int32 nab, int32 ncd, nab*ncd doubles), so two builds can be compared block by block
// (bench/eri4c_compare.py: memcmp count and max |a - b| / max |a| per block).
// Included by bench/main.cpp inside its anonymous namespace (after suite_scf.hpp: bench_gly15 / bench_sucrose).

namespace eri4c_prof {

struct Quartet {
  int p, q;
};

struct Pairs {
  kernel::Workspace ws;  // owns the pair data
  std::vector<kernel::ShellPairData> d;
  std::vector<int> la, lb;
  std::vector<double> q;
};

inline void build_pairs(const std::vector<ShellView>& v, Pairs& P, bool schwarz) {
  kernel::Workspace wsd;
  const int n = static_cast<int>(v.size());
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      P.d.push_back(kernel::make_shell_pair_data(v[static_cast<std::size_t>(i)], v[static_cast<std::size_t>(j)], kSph, P.ws));
      P.la.push_back(v[static_cast<std::size_t>(i)].l);
      P.lb.push_back(v[static_cast<std::size_t>(j)].l);
      double qq = 0.0;
      if (schwarz && P.d.back().nprim > 0) {
        std::vector<double> dg(static_cast<std::size_t>(P.d.back().nrows));
        kernel::coulomb_4c_diag(P.d.back(), 0.0, wsd, dg.data());
        for (double x : dg) qq = std::max(qq, std::fabs(x));
        qq = std::sqrt(qq);
      }
      P.q.push_back(qq);
    }
}

struct ClassRow {
  int key;
  std::vector<Quartet> qs;
  std::size_t count = 0;  // sampled quartets of this class
  double prim = 0.0;      // sum of nprim_ab * nprim_cd over the sampled quartets
  double ns = 0.0;
};

inline std::string class_name(int key) {
  const char* L = "spdfghiklm";
  std::string s = "(";
  s += L[(key >> 12) & 15];
  s += L[(key >> 8) & 15];
  s += '|';
  s += L[(key >> 4) & 15];
  s += L[key & 15];
  s += ')';
  return s;
}

inline std::string slug(const std::string& s) {
  std::string o;
  for (char ch : s)
    o += ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')) ? ch : '_';
  return o;
}

/// times kernel::coulomb_4c over the quartets (min of 3 passes, each repeated until min_time); ns per quartet
inline double time_quartets(const Pairs& P, const std::vector<Quartet>& qs, double min_time, std::vector<double>& out,
                            kernel::Workspace& ws, std::FILE* dump) {
  std::size_t maxel = 0;
  for (const Quartet& t : qs)
    maxel = std::max(maxel, static_cast<std::size_t>(P.d[static_cast<std::size_t>(t.p)].nrows) *
                                static_cast<std::size_t>(P.d[static_cast<std::size_t>(t.q)].nrows));
  out.assign(maxel, 0.0);
  double sink = 0.0;
  // BITE_BENCH_ERI4C_WARM=1: groups of 16 quartets, each group run 8 times in a row (pair data in cache, as for
  // build_jk's ket tiles); default: one pass over all quartets (pair data mostly from L3 / memory)
  static const bool warm = [] {
    const char* w = std::getenv("BITE_BENCH_ERI4C_WARM");
    return w && *w && *w != '0';
  }();
  auto pass = [&] {
    const std::size_t g = warm ? 16 : qs.size(), rep = warm ? 8 : 1;
    for (std::size_t i0 = 0; i0 < qs.size(); i0 += g)
      for (std::size_t r = 0; r < rep; ++r)
        for (std::size_t i = i0; i < std::min(qs.size(), i0 + g); ++i) {
          const Quartet& t = qs[i];
          kernel::coulomb_4c(P.d[static_cast<std::size_t>(t.p)], P.d[static_cast<std::size_t>(t.q)], 0.0, ws, out.data());
          sink += out[0];
        }
  };
  const double per = static_cast<double>(warm ? 8 : 1);
  pass();  // warm-up
  if (dump) {
    for (const Quartet& t : qs) {
      const auto& a = P.d[static_cast<std::size_t>(t.p)];
      const auto& b = P.d[static_cast<std::size_t>(t.q)];
      kernel::coulomb_4c(a, b, 0.0, ws, out.data());
      const std::int32_t h[2] = {a.nrows, b.nrows};
      std::fwrite(h, sizeof h, 1, dump);
      std::fwrite(out.data(), sizeof(double), static_cast<std::size_t>(a.nrows) * static_cast<std::size_t>(b.nrows), dump);
    }
  }
  double best = 1e300;
  for (int r = 0; r < 3; ++r) {
    std::size_t reps = 0;
    const double t0 = now_s();
    double t1 = t0;
    do {
      pass();
      ++reps;
      t1 = now_s();
    } while (t1 - t0 < min_time);
    best = std::min(best, (t1 - t0) / static_cast<double>(reps));
  }
  if (sink == 12345.678) std::printf(" ");
  return best * 1e9 / (per * static_cast<double>(std::max<std::size_t>(1, qs.size())));
}

inline std::FILE* open_dump(const std::string& name) {
  const char* pre = std::getenv("BITE_BENCH_ERI4C_DUMP");
  if (!pre || !*pre) return nullptr;
  const std::string f = std::string(pre) + "." + slug(name) + ".bin";
  std::FILE* fp = std::fopen(f.c_str(), "wb");
  if (!fp) std::printf("[eri4c] cannot write %s\n", f.c_str());
  return fp;
}

inline void print_table(const std::string& name, std::vector<ClassRow>& rows, std::size_t nsamp, double extra_total) {
  double tot = 0.0;
  for (const ClassRow& r : rows) tot += static_cast<double>(r.count) * r.ns;
  std::sort(rows.begin(), rows.end(), [](const ClassRow& a, const ClassRow& b) {
    return static_cast<double>(a.count) * a.ns > static_cast<double>(b.count) * b.ns;
  });
  std::printf("[eri4c] %s: %zu sampled quartets, %zu classes, mean %.1f ns per quartet%s\n", name.c_str(), nsamp,
              rows.size(), tot / static_cast<double>(std::max<std::size_t>(1, nsamp)), extra_total > 0 ? "" : "");
  std::printf("[eri4c]   class    quartets%%  prim-quartets   ns/quartet   quartets/s   time%%   cum%%\n");
  double cum = 0.0;
  for (const ClassRow& r : rows) {
    const double sh = static_cast<double>(r.count) * r.ns / tot;
    cum += sh;
    std::printf("[eri4c]   %-8s %8.3f %14.1f %12.1f %12.3e %7.2f %6.1f\n", class_name(r.key).c_str(),
                100.0 * static_cast<double>(r.count) / static_cast<double>(nsamp), r.prim / static_cast<double>(r.count),
                r.ns, 1e9 / r.ns, 100.0 * sh, 100.0 * cum);
  }
  std::fflush(stdout);
}

inline int key_of(const Pairs& P, int p, int q) {
  const std::size_t a = static_cast<std::size_t>(p), b = static_cast<std::size_t>(q);
  return (P.la[a] << 12) | (P.lb[a] << 8) | (P.la[b] << 4) | P.lb[b];
}

inline void classes_case(Ctx& c, const std::string& name, const std::vector<Atom>& atoms, const char* basis) {
  const Basis o = load_basis(atoms, basis);
  std::vector<ShellView> v;
  for (std::size_t i = 0; i < o.nshell(); ++i) v.push_back(o.shell(i));
  Pairs P;
  build_pairs(v, P, true);
  const double tau = 1e-12;
  double qmax = 0.0;
  for (double x : P.q) qmax = std::max(qmax, x);
  std::vector<int> kept;
  for (std::size_t p = 0; p < P.q.size(); ++p)
    if (P.d[p].nprim > 0 && P.q[p] * qmax >= tau) kept.push_back(static_cast<int>(p));
  const std::uint64_t K = kept.size(), NQ = K * (K + 1) / 2;
  std::mt19937_64 rng(20261225);
  const std::size_t want = 300000;
  std::map<int, ClassRow> cls;
  std::size_t acc = 0;
  std::uint64_t tries = 0;
  while (acc < want && tries < 200000000ull) {
    ++tries;
    const std::uint64_t idx = rng() % NQ;
    std::uint64_t pp = static_cast<std::uint64_t>((std::sqrt(8.0 * static_cast<double>(idx) + 1.0) - 1.0) / 2.0);
    while (pp * (pp + 1) / 2 > idx) --pp;
    while ((pp + 1) * (pp + 2) / 2 <= idx) ++pp;
    const std::uint64_t qq = idx - pp * (pp + 1) / 2;
    const int p = kept[pp], q = kept[qq];
    if (P.q[static_cast<std::size_t>(p)] * P.q[static_cast<std::size_t>(q)] < tau) continue;
    ++acc;
    ClassRow& r = cls[key_of(P, p, q)];
    r.key = key_of(P, p, q);
    ++r.count;
    r.prim += static_cast<double>(P.d[static_cast<std::size_t>(p)].nprim) * P.d[static_cast<std::size_t>(q)].nprim;
    if (r.qs.size() < 3000) r.qs.push_back({p, q});
  }
  std::printf("[eri4c] %s: %zu shells, %llu kept pairs, Schwarz pass rate %.3f (%llu tries)\n", name.c_str(), v.size(),
              static_cast<unsigned long long>(K), static_cast<double>(acc) / static_cast<double>(tries),
              static_cast<unsigned long long>(tries));
  std::FILE* dump = open_dump(name);
  kernel::Workspace ws;
  std::vector<double> out;
  std::vector<ClassRow> rows;
  const double t0 = now_s();
  for (auto& kv : cls) {
    kv.second.ns = time_quartets(P, kv.second.qs, c.opt.min_time > 0 ? c.opt.min_time : 0.02, out, ws, dump);
    rows.push_back(std::move(kv.second));
  }
  if (dump) std::fclose(dump);
  print_table(name, rows, acc, 0);
  std::printf("[eri4c] %s timed in %.1f s\n", name.c_str(), now_s() - t0);
}

inline void highl_case(Ctx& c) {
  const std::string name = "eri4c highl";
  std::mt19937_64 rng(4242);
  std::vector<std::unique_ptr<Basis>> keep;
  // shells: per class 6 random quartets (one basis of 4 shells each), l <= 5 all pair classes (la >= lb, lc >= ld,
  // (la lb) >= (lc ld)), and l = 6 classes (6s|ss), (66|ss), (6s|6s), (66|66), (65|43); nprim 1-3, ncontr 1 or 2
  std::vector<std::array<int, 4>> classes;
  for (int la = 0; la <= 5; ++la)
    for (int lb = 0; lb <= la; ++lb)
      for (int lc = 0; lc <= la; ++lc)
        for (int ld = 0; ld <= lc; ++ld)
          if (la * 16 + lb >= lc * 16 + ld) classes.push_back({la, lb, lc, ld});
  for (auto x : std::vector<std::array<int, 4>>{{6, 0, 0, 0}, {6, 6, 0, 0}, {6, 0, 6, 0}, {6, 6, 6, 6}, {6, 5, 4, 3}})
    classes.push_back(x);
  Pairs P;
  std::vector<ClassRow> rows;
  std::vector<ShellView> all;
  std::vector<std::array<int, 4>> qidx;
  std::vector<int> qkey;
  std::uniform_int_distribution<int> unp(1, 3), unc(1, 2);
  for (const auto& cl : classes) {
    for (int r = 0; r < 6; ++r) {
      std::vector<testing::ShellSpec> sp;
      for (int s = 0; s < 4; ++s) {
        const int np = unp(rng);
        const int nc = std::min(np, unc(rng));
        sp.push_back(testing::ShellSpec{cl[static_cast<std::size_t>(s)], np, nc});
      }
      keep.push_back(std::make_unique<Basis>(testing::random_basis(rng, sp, kSph)));
      const int b = static_cast<int>(all.size());
      for (std::size_t s = 0; s < 4; ++s) all.push_back(keep.back()->shell(s));
      qidx.push_back({b, b + 1, b + 2, b + 3});
      qkey.push_back((cl[0] << 12) | (cl[1] << 8) | (cl[2] << 4) | cl[3]);
    }
  }
  std::map<int, ClassRow> cls;
  for (std::size_t t = 0; t < qidx.size(); ++t) {
    const auto& s = qidx[t];
    const int p = static_cast<int>(P.d.size());
    P.d.push_back(kernel::make_shell_pair_data(all[static_cast<std::size_t>(s[0])], all[static_cast<std::size_t>(s[1])], kSph, P.ws));
    P.d.push_back(kernel::make_shell_pair_data(all[static_cast<std::size_t>(s[2])], all[static_cast<std::size_t>(s[3])], kSph, P.ws));
    ClassRow& r = cls[qkey[t]];
    r.key = qkey[t];
    ++r.count;
    r.prim += static_cast<double>(P.d[static_cast<std::size_t>(p)].nprim) * P.d[static_cast<std::size_t>(p + 1)].nprim;
    r.qs.push_back({p, p + 1});
  }
  std::FILE* dump = open_dump(name);
  kernel::Workspace ws;
  std::vector<double> out;
  for (auto& kv : cls) {
    kv.second.ns = time_quartets(P, kv.second.qs, c.opt.min_time > 0 ? c.opt.min_time : 0.005, out, ws, dump);
    rows.push_back(std::move(kv.second));
  }
  if (dump) std::fclose(dump);
  print_table(name, rows, qidx.size(), 0);
}

}  // namespace eri4c_prof

void suite_eri4c(Ctx& c) {
  auto sel = [&](const std::string& n) { return c.opt.filter.empty() || ("eri4c/" + n).find(c.opt.filter) != std::string::npos; };
  struct S {
    const char* label;
    std::vector<Atom> atoms;
    const char* basis;
  };
  const std::vector<S> systems{{"decane/def2-SVP", testing::decane(), "def2-svp"},
                               {"decane/def2-TZVP", testing::decane(), "def2-tzvp"},
                               {"sucrose/def2-SVP", bench_sucrose(), "def2-svp"},
                               {"sucrose/def2-TZVP", bench_sucrose(), "def2-tzvp"},
                               {"gly15/def2-SVP", bench_gly15(), "def2-svp"},
                               {"gly15/def2-TZVP", bench_gly15(), "def2-tzvp"}};
  for (const S& s : systems) {
    const std::string n = std::string("eri4c classes ") + s.label;
    if (sel(n)) eri4c_prof::classes_case(c, n, s.atoms, s.basis);
  }
  if (sel("eri4c highl")) eri4c_prof::highl_case(c);
}
