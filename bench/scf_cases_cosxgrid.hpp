// scf cases of the COSX SCF pattern (W52 Q42, included by bench/suite_scf.hpp): decane / def2-SVP (the system of
// the E2E workloads D5 / D7), 700 points per atom (22400) at radii 0.1 .. 8 bohr with fuzzy atomic weights, sorted
// into spatial blocks of at most 256 points (as the sucrose K case), F = w X D (D density-like, decaying with the
// distance of the function centres), batches of 8192 points, threshold 1e-12 (DUSK's integral_threshold). One timed
// run is one K build of an SCF iteration: every batch contracted once (output per point: sum_mu X G, its term of
// tr(D K~)). BENCH_Q42_GRID 1: one PointPotentialGrid per batch, built outside the timed run from the hint 10 |F|
// (like the plan); 0 (a tree without the grid): the plan alone, so ab.sh old / new of the same case is plan / grid.
// "UHF": D_alpha, D_beta, two single calls per batch (DUSK's ktilde).
#define BENCH_Q42_GRID 1

void scf_cases_cosxgrid(Ctx& c) {
  const std::string tag = "pointpot cosx SCF iteration decane/def2-SVP 22400pt ";
  const std::string krhf = tag + "tau 1e-12", kuhf = tag + "UHF tau 1e-12";
  auto sel = [&](const std::string& s) { return c.opt.filter.empty() || ("scf/" + s).find(c.opt.filter) != std::string::npos; };
  if (!sel(krhf) && !sel(kuhf)) return;
  const auto mol = testing::decane();
  const Basis b = load_basis(mol, "def2-svp");
  const PointPotentialPlan plan(b);
  const std::size_t n = b.nbf(), per_atom = 700, natom = mol.size(), np = per_atom * natom, batch = 8192;
  std::vector<double> P0(3 * np), w0(np);
  for (std::size_t i = 0; i < np; ++i) {
    const double k = static_cast<double>(i % per_atom);
    const double u = std::fmod(k * 0.6180339887498949, 1.0), v = std::fmod(k * 0.7548776662466927, 1.0);
    const double t = std::fmod(k * 0.5698402909980532 + 0.5 / static_cast<double>(per_atom), 1.0);
    const double r = 0.1 + 7.9 * t * t;
    const double ct = 2.0 * u - 1.0, st = std::sqrt(1.0 - ct * ct), ph = 6.283185307179586 * v;
    const Atom& a = mol[i / per_atom];
    double* p = &P0[3 * i];
    p[0] = a.position[0] + r * st * std::cos(ph);
    p[1] = a.position[1] + r * st * std::sin(ph);
    p[2] = a.position[2] + r * ct;
    double own = 0.0, sum = 0.0;
    for (const Atom& o : mol) {
      const double dx = p[0] - o.position[0], dy = p[1] - o.position[1], dz = p[2] - o.position[2];
      const double e = std::exp(-2.0 * std::sqrt(dx * dx + dy * dy + dz * dz));
      sum += e;
      if (&o == &a) own = e;
    }
    w0[i] = 4.0 * 3.14159265358979323846 * r * r * 15.8 * t / static_cast<double>(per_atom) * (sum > 0.0 ? own / sum : 0.0);
  }
  std::vector<std::size_t> idx(np);
  for (std::size_t i = 0; i < np; ++i) idx[i] = i;
  std::function<void(std::size_t, std::size_t)> bisect = [&](std::size_t lo, std::size_t hi) {
    if (hi - lo <= 256) return;
    double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
    for (std::size_t i = lo; i < hi; ++i)
      for (int x = 0; x < 3; ++x) mn[x] = std::min(mn[x], P0[3 * idx[i] + x]), mx[x] = std::max(mx[x], P0[3 * idx[i] + x]);
    int ax = 0;
    for (int x = 1; x < 3; ++x)
      if (mx[x] - mn[x] > mx[ax] - mn[ax]) ax = x;
    const std::size_t mid = lo + (hi - lo) / 2;
    std::nth_element(idx.begin() + static_cast<std::ptrdiff_t>(lo), idx.begin() + static_cast<std::ptrdiff_t>(mid),
                     idx.begin() + static_cast<std::ptrdiff_t>(hi),
                     [&](std::size_t p, std::size_t q) { return P0[3 * p + ax] < P0[3 * q + ax]; });
    bisect(lo, mid);
    bisect(mid, hi);
  };
  bisect(0, np);
  std::vector<double> P(3 * np), w(np);
  for (std::size_t i = 0; i < np; ++i) {
    std::copy_n(&P0[3 * idx[i]], 3, &P[3 * i]);
    w[i] = w0[idx[i]];
  }
  std::vector<double> X(np * n);
  ao_values(b, np, P.data(), 0, X.data());
  std::vector<std::array<double, 3>> pos(n);
  for (std::size_t s = 0; s < b.nshell(); ++s)
    for (int f = 0; f < b.shell(s).nfunc; ++f)
      pos[b.shell(s).offset + static_cast<std::size_t>(f)] = {b.shell(s).center[0], b.shell(s).center[1], b.shell(s).center[2]};
  // D, and D_alpha / D_beta = D / 2 +- Sp / 10 (Sp spin-density-like)
  std::vector<std::vector<double>> M(3, std::vector<double>(n * n));
  for (std::size_t mu = 0; mu < n; ++mu)
    for (std::size_t nu = 0; nu <= mu; ++nu) {
      const double dx = pos[mu][0] - pos[nu][0], dy = pos[mu][1] - pos[nu][1], dz = pos[mu][2] - pos[nu][2];
      const double e = std::exp(-0.5 * std::sqrt(dx * dx + dy * dy + dz * dz));
      const double m = static_cast<double>(mu), q = static_cast<double>(nu);
      const double d = e * std::cos(0.37 * (m + 3.0 * q)), sp = e * std::cos(0.53 * m + 0.17 * q + 1.1);
      M[0][mu * n + nu] = M[0][nu * n + mu] = d;
      M[1][mu * n + nu] = M[1][nu * n + mu] = 0.5 * d + 0.1 * sp;
      M[2][mu * n + nu] = M[2][nu * n + mu] = 0.5 * d - 0.1 * sp;
    }
  std::vector<std::vector<double>> F(3, std::vector<double>(np * n, 0.0));
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t gi = 0; gi < static_cast<std::ptrdiff_t>(np); ++gi) {
    const std::size_t g = static_cast<std::size_t>(gi);
    for (std::size_t s = 0; s < 3; ++s) {
      double* f = &F[s][g * n];
      for (std::size_t nu = 0; nu < n; ++nu) {
        const double x = w[g] * X[g * n + nu];
        if (x == 0.0) continue;
        const double* d = &M[s][nu * n];
        for (std::size_t mu = 0; mu < n; ++mu) f[mu] += x * d[mu];
      }
    }
  }
  ExecOptions o;
  o.screening.threshold = 1e-12;
#if BENCH_Q42_GRID
  // one grid per batch from the hint 10 max_s |F_s| (all three factor matrices), outside the timed run
  std::vector<PointPotentialGrid> grids;
  {
    std::vector<double> H(batch * n);
    ExecOptions ob = o;
    ob.nthreads = 16;
    for (std::size_t g = 0; g < np; g += batch) {
      const std::size_t k = std::min(batch, np - g);
      for (std::size_t i = 0; i < k * n; ++i)
        H[i] = 10.0 * std::max({std::fabs(F[0][g * n + i]), std::fabs(F[1][g * n + i]), std::fabs(F[2][g * n + i])});
      grids.emplace_back(plan, k, P.data() + 3 * g, std::numeric_limits<std::size_t>::max(), H.data(), ob);
    }
  }
#endif
  std::vector<double> G(batch * n);
  auto kbuild = [&](std::initializer_list<std::size_t> dens, int nt, double* out) {
    ExecOptions on = o;
    on.nthreads = nt;
    std::size_t bi = 0;
    for (std::size_t g = 0; g < np; g += batch, ++bi) {
      const std::size_t k = std::min(batch, np - g);
      for (std::size_t i = 0; i < k; ++i) out[g + i] = 0.0;
      double wt = 1.0;
      for (std::size_t s : dens) {
#if BENCH_Q42_GRID
        contract_point_potential(grids[bi], &F[s][g * n], G.data(), on);
#else
        contract_point_potential(plan, k, P.data() + 3 * g, &F[s][g * n], G.data(), on);
#endif
        for (std::size_t i = 0; i < k; ++i) {
          const double *x = &X[(g + i) * n], *gr = &G[i * n];
          double t = 0.0;
          for (std::size_t mu = 0; mu < n; ++mu) t += x[mu] * gr[mu];
          out[g + i] += wt * t;
        }
        wt += 1.0;
      }
    }
  };
  if (sel(krhf))
    scf_case(c, krhf, np, static_cast<double>(np), "pt", {1, 16}, [&](int nt, double* out) { kbuild({0}, nt, out); }, {});
  if (sel(kuhf))
    scf_case(c, kuhf, np, static_cast<double>(np), "pt", {16}, [&](int nt, double* out) { kbuild({1, 2}, nt, out); }, {});
}
