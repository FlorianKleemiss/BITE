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


// "eri4c tiles <system>": the ket queues of build_jk's full-path quartets (K, converged density, threshold 1e-12: the
// screening test, the pair order and the 32-pair ket tiles of jk_direct.cpp; chunk cuts ignored). Blocks of 8
// consecutive bra rows on one tile are drawn uniformly over the (row block, tile) pairs; printed are the distribution
// of the queue length (kets of one L per bra row and tile) and, for the quartets coulomb_4c_tile takes (both pairs
// L <= 3), the time per quartet of coulomb_4c (one call per quartet, scaled by the degeneracy as build_jk does) and
// of coulomb_4c_tile (one call per queue), warm: every block runs 4 times in a row, min of 3 passes. The quartets are
// drawn as they occur, so the means are weighted by the class counts of the system.
inline void tiles_case(Ctx& c, const std::string& name, const std::vector<Atom>& atoms, const char* basis,
                       const std::string& label) {
  (void)c;
  const Basis o = load_basis(atoms, basis);
  const std::size_t n = o.nbf(), ns = o.nshell();
  const buildjk_conv::Dens dens = buildjk_conv::density(o, atoms, label);
  std::vector<ShellView> v;
  for (std::size_t i = 0; i < ns; ++i) v.push_back(o.shell(i));
  Pairs P;
  build_pairs(v, P, true);
  std::vector<int> si, sj;
  for (int i = 0; i < static_cast<int>(ns); ++i)
    for (int j = 0; j <= i; ++j) si.push_back(i), sj.push_back(j);
  std::vector<double> Dmax(ns * ns, 0.0);
  double wglob = 0.0;
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j < ns; ++j) {
      double w = 0.0;
      for (int a = 0; a < v[i].ncontr * (2 * v[i].l + 1); ++a)
        for (int b = 0; b < v[j].ncontr * (2 * v[j].l + 1); ++b)
          w = std::max(w, std::fabs(dens.D[(v[i].offset + static_cast<std::size_t>(a)) * n + v[j].offset + static_cast<std::size_t>(b)]));
      Dmax[i * ns + j] = w;
      wglob = std::max(wglob, w);
    }
  const double tau = 1e-12;
  double qmax = 0.0;
  for (double x : P.q) qmax = std::max(qmax, x);
  std::vector<std::size_t> kept;
  for (std::size_t p = 0; p < P.q.size(); ++p)
    if (P.q[p] * qmax * std::min(1.0, wglob) >= tau) kept.push_back(p);
  const std::size_t K = kept.size(), kT = 32, kR = 8;
  struct Queue {
    std::size_t p;
    std::vector<std::size_t> q;
  };
  struct Block {
    std::vector<Queue> queues;
  };
  std::mt19937_64 rng(20261229);
  std::vector<Block> blocks;
  std::map<int, std::size_t> hist;                     // queue length -> queues
  std::size_t nq_all = 0, nq_tile = 0, nqueue = 0, prim_all = 0, prim_kept = 0, nel = 0;
  auto deg = [&](std::size_t p, std::size_t q) {
    return (si[p] != sj[p] ? 2.0 : 1.0) * (si[q] != sj[q] ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0);
  };
  std::size_t drawn = 0;
  while (nq_tile < 150000 && drawn < 4000000) {
    ++drawn;
    const std::size_t pb = rng() % ((K + kR - 1) / kR) * kR, tb = rng() % ((K + kT - 1) / kT) * kT;
    if (tb > pb + kR - 1) continue;
    Block b;
    for (std::size_t p0 = pb; p0 < std::min(K, pb + kR); ++p0) {
      const std::size_t p = kept[p0], I = static_cast<std::size_t>(si[p]), J = static_cast<std::size_t>(sj[p]);
      std::array<Queue, kernel::kTileMaxL + 1> qs;
      for (std::size_t q0 = tb; q0 < std::min({K, tb + kT, p0 + 1}); ++q0) {
        const std::size_t q = kept[q0], k = static_cast<std::size_t>(si[q]), l = static_cast<std::size_t>(sj[q]);
        const double wk = std::max(std::max(Dmax[I * ns + k], Dmax[I * ns + l]), std::max(Dmax[J * ns + k], Dmax[J * ns + l]));
        if (P.q[p] * P.q[q] * std::min(1.0, wk) < tau) continue;
        ++nq_all;
        if (!kernel::coulomb_4c_tile_takes(P.d[p]) || !kernel::coulomb_4c_tile_takes(P.d[q])) continue;
        qs[static_cast<std::size_t>(P.d[q].L)].q.push_back(q);
        nel = std::max(nel, static_cast<std::size_t>(P.d[p].nrows) * static_cast<std::size_t>(P.d[q].nrows));
        // primitive quartets that coulomb_4c's own screening keeps
        double em = 0.0;
        for (int pass = 0; pass < 2; ++pass)
          for (int x = 0; x < P.d[p].nprim; ++x)
            for (int y = 0; y < P.d[q].nprim; ++y) {
              const double e = P.d[p].bound[x] * P.d[q].bound[y] *
                               std::sqrt(P.d[p].p[x] * P.d[q].p[y] / (P.d[p].p[x] + P.d[q].p[y]));
              if (pass == 0) em = std::max(em, e), ++prim_all;
              else if (e >= kernel::kQuartetThreshold * em) ++prim_kept;
            }
      }
      for (Queue& qq : qs)
        if (!qq.q.empty()) {
          qq.p = p;
          ++nqueue;
          ++hist[static_cast<int>(qq.q.size())];
          nq_tile += qq.q.size();
          b.queues.push_back(std::move(qq));
        }
    }
    if (!b.queues.empty()) blocks.push_back(std::move(b));
  }
  std::printf("[eri4c] %s: %zu kept pairs, %zu blocks drawn, %zu full-path quartets, %.1f %% for the tile kernel; mean queue %.2f kets, "
              "%.1f primitive quartets per quartet (%.1f after the kernel's screening)\n",
              name.c_str(), K, drawn, nq_all, 100.0 * static_cast<double>(nq_tile) / static_cast<double>(nq_all),
              static_cast<double>(nq_tile) / static_cast<double>(nqueue),
              static_cast<double>(prim_all) / static_cast<double>(nq_tile), static_cast<double>(prim_kept) / static_cast<double>(nq_tile));
  {
    std::size_t cq = 0;
    const int edge[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    int lo = 0;
    for (int e : edge) {
      std::size_t h = 0, hq = 0;
      for (const auto& kv : hist)
        if (kv.first > lo && kv.first <= e) h += kv.second, hq += kv.second * static_cast<std::size_t>(kv.first);
      cq += hq;
      std::printf("[eri4c]   queue %2d-%2d kets: %5.1f %% of the queues, %5.1f %% of the quartets (cum. %5.1f %%)\n", lo + 1, e,
                  100.0 * static_cast<double>(h) / static_cast<double>(nqueue), 100.0 * static_cast<double>(hq) / static_cast<double>(nq_tile),
                  100.0 * static_cast<double>(cq) / static_cast<double>(nq_tile));
      lo = e;
    }
  }
  kernel::Workspace ws;
  std::vector<double> out((nel + 16) * 40), ref((nel + 16) * 40);
  std::vector<kernel::TileKet> tk;
  auto run_old = [&](const Queue& qq, double* dst) {
    const kernel::ShellPairData& a = P.d[qq.p];
    for (std::size_t q : qq.q) {
      const std::size_t m = static_cast<std::size_t>(a.nrows) * static_cast<std::size_t>(P.d[q].nrows);
      kernel::coulomb_4c(a, P.d[q], 0.0, ws, dst);
      const double f = deg(qq.p, q);
      if (f != 1.0)
        for (std::size_t e = 0; e < m; ++e) dst[e] *= f;
      dst += (m + 3 + 7) & ~std::size_t{7};
    }
  };
  auto run_new = [&](const Queue& qq, double* dst) {
    const kernel::ShellPairData& a = P.d[qq.p];
    tk.clear();
    for (std::size_t q : qq.q) {
      const std::size_t m = static_cast<std::size_t>(a.nrows) * static_cast<std::size_t>(P.d[q].nrows);
      tk.push_back({&P.d[q], dst, deg(qq.p, q)});
      dst += (m + 3 + 7) & ~std::size_t{7};
    }
    kernel::coulomb_4c_tile(a, tk, 0.0, ws);
  };
  // largest deviation of a block element relative to the block's Schwarz scale and to its largest element
  double dev = 0.0, devs = 0.0;
  for (const Block& b : blocks)
    for (const Queue& qq : b.queues) {
      run_old(qq, ref.data());
      run_new(qq, out.data());
      const double *r = ref.data(), *t = out.data();
      for (std::size_t q : qq.q) {
        const std::size_t m = static_cast<std::size_t>(P.d[qq.p].nrows) * static_cast<std::size_t>(P.d[q].nrows);
        double mx = 0.0, d = 0.0;
        for (std::size_t e = 0; e < m; ++e) mx = std::max(mx, std::fabs(r[e])), d = std::max(d, std::fabs(r[e] - t[e]));
        if (mx > 0.0) dev = std::max(dev, d / mx);
        devs = std::max(devs, d / (P.q[qq.p] * P.q[q]));
        r += (m + 3 + 7) & ~std::size_t{7};
        t += (m + 3 + 7) & ~std::size_t{7};
      }
    }
  std::printf("[eri4c]   largest deviation tile - coulomb_4c: %.2e of the block's largest element, %.2e of its Schwarz bound\n", dev, devs);
  // times: all, then per (bra class, ket L)
  auto time_sel = [&](auto&& run, auto&& take) {
    double best = 1e300;
    for (int r = 0; r < 3; ++r) {
      const double t0 = now_s();
      for (const Block& b : blocks)
        for (int rep = 0; rep < 4; ++rep)
          for (const Queue& qq : b.queues)
            if (take(qq)) run(qq, out.data());
      best = std::min(best, now_s() - t0);
    }
    return best * 0.25e9;
  };
  auto all = [](const Queue&) { return true; };
  run_old(blocks[0].queues[0], out.data());
  if (const char* e = std::getenv("BITE_BENCH_ERI4C_TILE_ONLY"); e && *e && *e != '0') {  // for profiles
    double t = 0.0;
    for (int r = 0; r < 20; ++r) t = time_sel(run_new, all);
    std::printf("[eri4c] %s: coulomb_4c_tile %.1f ns per quartet\n", name.c_str(), t / static_cast<double>(nq_tile));
    return;
  }
  double to = time_sel(run_old, all), tn = time_sel(run_new, all);
  to = std::min(to, time_sel(run_old, all));
  tn = std::min(tn, time_sel(run_new, all));
  std::printf("[eri4c] %s: coulomb_4c %.1f ns, coulomb_4c_tile %.1f ns per quartet, ratio %.3f\n", name.c_str(),
              to / static_cast<double>(nq_tile), tn / static_cast<double>(nq_tile), tn / to);
  std::printf("[eri4c]   bra  ket L  quartets%%  kets/queue  old ns   new ns  ratio\n");
  for (int la = 0; la <= 3; ++la)
    for (int lb = 0; la + lb <= 3; ++lb)
      for (int L = 0; L <= 3; ++L) {
        std::size_t cnt = 0, nqq = 0;
        auto take = [&](const Queue& qq) { return P.la[qq.p] == la && P.lb[qq.p] == lb && P.d[qq.q[0]].L == L; };
        for (const Block& b : blocks)
          for (const Queue& qq : b.queues)
            if (take(qq)) cnt += qq.q.size(), ++nqq;
        if (cnt == 0) continue;
        const double a = time_sel(run_old, take) / static_cast<double>(cnt), b = time_sel(run_new, take) / static_cast<double>(cnt);
        std::printf("[eri4c]   (%c%c|   %d   %8.2f %10.2f %9.1f %8.1f  %.3f\n", "spdf"[la], "spdf"[lb], L,
                    100.0 * static_cast<double>(cnt) / static_cast<double>(nq_tile), static_cast<double>(cnt) / static_cast<double>(nqq), a, b, b / a);
      }
  std::fflush(stdout);
}

#include "eri4c_gradtiles.hpp"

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
    const std::string nt = std::string("eri4c tiles ") + s.label;
    if (sel(nt)) eri4c_prof::tiles_case(c, nt, s.atoms, s.basis, s.label);
    const std::string ng = std::string("eri4c gradtiles ") + s.label;
    if (sel(ng)) eri4c_prof::gradtiles_case(ng, s.atoms, s.basis, s.label);
  }
  if (sel("eri4c highl")) eri4c_prof::highl_case(c);
}
