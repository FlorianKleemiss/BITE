// "eri4c gradtiles <system>": the ket queues of coulomb_4c_gradient (exact K only, converged density, threshold 1e-12:
// the screening test, pair order and 32-pair ket tiles of jk_gradient.cpp; chunk cuts ignored), drawn as blocks of 8 bra
// rows on one tile. For the quartets coulomb_4c_tile_grad takes: the time per quartet of the driver's per-quartet path
// (contract_coulomb_4c_deriv, one or two calls by atom coincidence) and of coulomb_4c_tile_grad (one call per queue),
// both with precomputed weights, warm: every block 4 times in a row, min of 3 passes. The quartets are drawn as they
// occur, so the means are weighted by the class counts of the system. Included by suite_eri4c.hpp (namespace eri4c_prof).
inline void gradtiles_case(const std::string& name, const std::vector<Atom>& atoms, const char* basis, const std::string& label) {
  using std::size_t;
  const Basis o = load_basis(atoms, basis);
  const size_t n = o.nbf(), ns = o.nshell();
  const buildjk_conv::Dens dens = buildjk_conv::density(o, atoms, label);
  std::vector<ShellView> v;
  for (size_t i = 0; i < ns; ++i) v.push_back(o.shell(i));
  auto dim = [&](size_t i) { return static_cast<size_t>(v[i].ncontr * (2 * v[i].l + 1)); };
  std::vector<size_t> si, sj;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) si.push_back(i), sj.push_back(j);
  const size_t np = si.size();
  kernel::Workspace wp, ws;
  std::vector<kernel::DerivPair> dp(np);
  std::vector<kernel::TileGradPair> tp(np);
  std::vector<double> q(np), qd(np);
  auto schwarz = [&](const kernel::ShellPairData& d) {
    if (d.nprim == 0) return 0.0;
    std::vector<double> dg(static_cast<size_t>(d.nrows));
    kernel::coulomb_4c_diag(d, 0.0, ws, dg.data());
    double m = 0.0;
    for (double x : dg) m = std::max(m, std::fabs(x));
    return std::sqrt(m);
  };
  double qmax = 0.0, qdmax = 0.0;
  for (size_t p = 0; p < np; ++p) {
    dp[p] = kernel::make_deriv_pair(v[si[p]], v[sj[p]], kSph, kernel::kPairNeedA | kernel::kPairNeedB, wp);
    tp[p] = kernel::make_tile_grad_pair(dp[p], wp);
    q[p] = schwarz(dp[p].base);
    qd[p] = schwarz(dp[p].dab);
    qmax = std::max(qmax, q[p]);
    qdmax = std::max(qdmax, qd[p]);
  }
  std::vector<double> Dm(ns * ns, 0.0);
  double dm = 0.0;
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j < ns; ++j)
      for (size_t a = 0; a < dim(i); ++a)
        for (size_t b = 0; b < dim(j); ++b) {
          Dm[i * ns + j] = std::max(Dm[i * ns + j], std::fabs(dens.D[(v[i].offset + a) * n + v[j].offset + b]));
          dm = std::max(dm, Dm[i * ns + j]);
        }
  const double tau = 1e-12, hk = 0.0625;
  std::vector<size_t> kept;
  for (size_t p = 0; p < np; ++p)
    if (std::max(qd[p] * qmax, q[p] * qdmax) * 4.0 * hk * dm * dm >= tau) kept.push_back(p);
  const size_t K = kept.size(), kT = 32, kR = 8;
  struct Queue {
    size_t p;
    std::vector<size_t> q;
    std::vector<std::vector<double>> wo, wn;  // [ab][cd] and [cd][ab padded]
  };
  using Block = std::vector<Queue>;
  std::vector<Block> blocks;
  std::mt19937_64 rng(20261229);
  size_t nall = 0, ntile = 0, nqueue = 0, drawn = 0, nshort = 0;
  while (ntile < 60000 && drawn < 4000000) {
    ++drawn;
    const size_t pb = rng() % ((K + kR - 1) / kR) * kR, tb = rng() % ((K + kT - 1) / kT) * kT;
    if (tb > pb + kR - 1) continue;
    Block b;
    for (size_t p0 = pb; p0 < std::min(K, pb + kR); ++p0) {
      const size_t p = kept[p0], I = si[p], J = sj[p];
      std::array<Queue, 3> qs;
      for (size_t q0 = tb; q0 < std::min({K, tb + kT, p0 + 1}); ++q0) {
        const size_t r = kept[q0], k = si[r], l = sj[r];
        const double w = 2.0 * hk * (Dm[I * ns + k] * Dm[J * ns + l] + Dm[J * ns + k] * Dm[I * ns + l]);
        if (std::max(qd[p] * q[r], q[p] * qd[r]) * w < tau) continue;
        if (v[I].atom == v[J].atom && v[I].atom == v[k].atom && v[I].atom == v[l].atom) continue;
        ++nall;
        if (!tp[p].base || !tp[r].base) continue;
        Queue& Q = qs[static_cast<size_t>(tp[r].base->L)];
        Q.q.push_back(r);
        const size_t di = dim(I), dj = dim(J), dk = dim(k), dl = dim(l), nab = di * dj, ncd = dk * dl, pad = (nab + 3) & ~size_t{3};
        std::vector<double> wo(nab * ncd), wn(pad * ncd, 0.0);
        auto D = [&](size_t s, size_t a, size_t t, size_t c) { return dens.D[(v[s].offset + a) * n + v[t].offset + c]; };
        for (size_t a = 0; a < di; ++a)
          for (size_t bb = 0; bb < dj; ++bb)
            for (size_t c = 0; c < dk; ++c)
              for (size_t d = 0; d < dl; ++d)
                wo[(a * dj + bb) * ncd + c * dl + d] = wn[(c * dl + d) * pad + a * dj + bb] =
                    -2.0 * hk * (D(I, a, k, c) * D(J, bb, l, d) + D(J, bb, k, c) * D(I, a, l, d));
        Q.wo.push_back(std::move(wo));
        Q.wn.push_back(std::move(wn));
      }
      for (Queue& Q : qs)
        if (!Q.q.empty()) {
          Q.p = p;
          ++nqueue;
          ntile += Q.q.size();
          if (Q.q.size() <= 4) nshort += Q.q.size();
          b.push_back(std::move(Q));
        }
    }
    if (!b.empty()) blocks.push_back(std::move(b));
  }
  std::printf("[eri4c] %s: %zu kept pairs, %zu computed quartets, %.1f %% with both L <= 2; mean queue %.2f kets, %.1f %% of the quartets in "
              "queues of <= 4\n", name.c_str(), K, nall, 100.0 * static_cast<double>(ntile) / static_cast<double>(nall),
              static_cast<double>(ntile) / static_cast<double>(nqueue), 100.0 * static_cast<double>(nshort) / static_cast<double>(ntile));
  auto atom = [&](size_t s) { return v[s].atom; };
  auto run_old = [&](const Queue& Q, double* out) {  // jk_gradient.cpp, one quartet at a time
    const kernel::DerivPair& ab = dp[Q.p];
    const bool bra1 = atom(si[Q.p]) == atom(sj[Q.p]);
    for (size_t j = 0; j < Q.q.size(); ++j, out += 12) {
      const kernel::DerivPair& cd = dp[Q.q[j]];
      const bool ket1 = atom(si[Q.q[j]]) == atom(sj[Q.q[j]]);
      std::fill_n(out, 12, 0.0);
      if (bra1 && !ket1) {
        kernel::contract_coulomb_4c_deriv(ab.base, cd.dab, 0.0, ws, Q.wo[j].data(), 6, false, out + 6);
      } else {
        kernel::contract_coulomb_4c_deriv(ab.dab, cd.base, 0.0, ws, Q.wo[j].data(), 6, true, out);
        if (!ket1) kernel::contract_coulomb_4c_deriv(ab.base, cd.da, 0.0, ws, Q.wo[j].data(), 3, false, out + 6);
      }
    }
  };
  std::vector<kernel::TileGradKet> tk;
  auto run_new = [&](const Queue& Q, double* out) {
    tk.clear();
    for (size_t j = 0; j < Q.q.size(); ++j)
      tk.push_back({&tp[Q.q[j]], Q.wn[j].data(), out + 12 * j, 1.0, atom(si[Q.q[j]]) != atom(sj[Q.q[j]])});
    kernel::coulomb_4c_tile_grad(tp[Q.p], tk, 0.0, ws);
  };
  std::vector<double> a(12 * 32), b(12 * 32);
  double dev = 0.0;  // of A, B, C relative to the bound sum |w| max(qd q, q qd)
  for (const Block& B : blocks)
    for (const Queue& Q : B) {
      run_old(Q, a.data());
      run_new(Q, b.data());
      for (size_t j = 0; j < Q.q.size(); ++j) {
        const bool bra1 = atom(si[Q.p]) == atom(sj[Q.p]), ket1 = atom(si[Q.q[j]]) == atom(sj[Q.q[j]]);
        double s = 0.0;
        for (double x : Q.wo[j]) s += std::fabs(x);
        s *= std::max(qd[Q.p] * q[Q.q[j]], q[Q.p] * qd[Q.q[j]]);
        if (s == 0.0) continue;
        const size_t lo = bra1 && !ket1 ? 6 : 0, hi = bra1 && !ket1 ? 12 : ket1 ? 6 : 9;
        for (size_t e = lo; e < hi; ++e) dev = std::max(dev, std::fabs(a[12 * j + e] - b[12 * j + e]) / s);
      }
    }
  std::printf("[eri4c]   largest deviation of a centre piece: %.2e of sum|w| x Schwarz bound\n", dev);
  auto time_sel = [&](auto&& run, auto&& take) {
    double best = 1e300;
    for (int r = 0; r < 3; ++r) {
      const double t0 = now_s();
      for (const Block& B : blocks)
        for (int rep = 0; rep < 4; ++rep)
          for (const Queue& Q : B)
            if (take(Q)) run(Q, a.data());
      best = std::min(best, now_s() - t0);
    }
    return best * 0.25e9;
  };
  auto all = [](const Queue&) { return true; };
  double to = time_sel(run_old, all), tn = time_sel(run_new, all);
  to = std::min(to, time_sel(run_old, all));
  tn = std::min(tn, time_sel(run_new, all));
  const double nd = static_cast<double>(ntile);
  std::printf("[eri4c] %s: contract_coulomb_4c_deriv %.1f ns, coulomb_4c_tile_grad %.1f ns per quartet, ratio %.3f\n", name.c_str(), to / nd,
              tn / nd, tn / to);
  std::printf("[eri4c]   bra  ket L  quartets%%  kets/queue  old ns   new ns  ratio\n");
  for (int la = 0; la <= 2; ++la)
    for (int lb = 0; la + lb <= 2; ++lb)
      for (int L = 0; L <= 2; ++L) {
        size_t cnt = 0, nq = 0;
        auto take = [&](const Queue& Q) { return v[si[Q.p]].l == la && v[sj[Q.p]].l == lb && tp[Q.q[0]].base->L == L; };
        for (const Block& B : blocks)
          for (const Queue& Q : B)
            if (take(Q)) cnt += Q.q.size(), ++nq;
        if (cnt == 0) continue;
        const double c = static_cast<double>(cnt), x = time_sel(run_old, take) / c, y = time_sel(run_new, take) / c;
        std::printf("[eri4c]   (%c%c|   %d   %8.2f %10.2f %9.1f %8.1f  %.3f\n", "spd"[la], "spd"[lb], L, 100.0 * c / nd,
                    c / static_cast<double>(nq), x, y, y / x);
      }
  std::fflush(stdout);
}
