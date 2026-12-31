// scf cases for point_potential / contract_point_potential (included by bench/suite_scf.hpp), 1 and 8 threads.
// Deterministic grid (golden-ratio sequence around the atoms) and deterministic F. No second side since the old
// paths were deleted on 2026-11-30: the cases stay so that a build-against-build run still times these drivers.

// sucrose (45 atoms, Angstrom in the text, bohr in the atoms); also used by scf_cases_night.hpp
std::vector<Atom> bench_sucrose() {
  static const char* xyz = R"(O -3.1626 8.1539 9.2852
O -4.3042 6.8835 11.4474
H -4.3918 7.9192 11.6658
O -3.1839 4.5303 8.9842
H -2.5519 3.8026 8.7758
O -0.3963 5.1113 8.5560
H 0.1149 4.9539 7.7278
O 0.1432 7.8342 7.7227
H 0.7896 8.4251 8.1724
O -3.1700 10.8064 7.5366
O -5.5864 9.5590 8.7496
H -4.6391 9.2100 9.0298
O -5.7480 10.7781 5.0666
H -6.5984 10.3089 5.1215
O -3.3372 8.8618 4.5119
H -3.6557 8.0936 4.9331
O -0.3537 9.5784 5.6135
H -0.2104 8.8088 6.1716
O -2.4807 8.6104 7.1080
C -3.6880 6.8245 9.0926
H -4.1357 6.6982 8.0633
C -4.7913 6.6589 10.1310
H -5.1503 5.6429 10.0673
H -5.6493 7.4134 9.9053
C -2.5820 5.7807 9.2541
H -2.1931 5.8086 10.2875
C -1.4174 6.0831 8.3136
H -1.7671 5.9743 7.2736
C -0.9259 7.4951 8.6002
H -0.5892 7.5355 9.6523
C -2.0676 8.5129 8.4660
H -1.7717 9.4891 8.8308
C -2.5414 9.9536 6.6087
C -1.1311 10.4906 6.3830
H -0.6696 10.6840 7.3308
H -1.1889 11.4515 5.8646
C -3.4577 9.9665 5.3691
H -3.1980 10.8409 4.7955
C -4.8381 10.1804 5.9792
H -5.2345 9.2275 6.3463
C -4.5372 11.0988 7.1589
H -4.5582 12.1579 6.8587
C -5.4507 10.9194 8.3564
H -6.4673 11.2770 8.0591
H -5.0746 11.5474 9.1992
)";
  std::vector<Atom> atoms;
  std::istringstream is(xyz);
  std::string sym;
  double x, y, z;
  const double A = bohr_per_angstrom;
  while (is >> sym >> x >> y >> z) atoms.push_back({sym == "H" ? 1 : sym == "C" ? 6 : 8, {x * A, y * A, z * A}});
  return atoms;
}

void scf_cases_pointpot(Ctx& c) {
  auto opt_nt = [](int nt) {
    ExecOptions o;
    o.nthreads = nt;
    return o;
  };
  // point i: atom i % natom, direction from the golden-ratio sequence on the sphere, radius 0.3 .. 3.3 bohr
  auto make_pts = [](const std::vector<Atom>& mol, std::size_t np) {
    std::vector<double> p(3 * np);
    const double phi = 0.6180339887498949;
    for (std::size_t i = 0; i < np; ++i) {
      const double u = std::fmod(static_cast<double>(i) * phi, 1.0), v = std::fmod(static_cast<double>(i) * 0.7548776662466927, 1.0);
      const double r = 0.3 + 3.0 * std::fmod(static_cast<double>(i) * 0.5698402909980532, 1.0);
      const double ct = 2.0 * u - 1.0, st = std::sqrt(1.0 - ct * ct), ph = 6.283185307179586 * v;
      const Atom& a = mol[i % mol.size()];
      p[3 * i] = a.position[0] + r * st * std::cos(ph);
      p[3 * i + 1] = a.position[1] + r * st * std::sin(ph);
      p[3 * i + 2] = a.position[2] + r * ct;
    }
    return p;
  };
  struct Mol {
    const char* name;
    std::vector<Atom> atoms;
    std::size_t np;
  };
  const std::size_t npt = c.opt.quick ? 1000 : 4000;
  for (const Mol& m : {Mol{"benzene", testing::benzene(), npt}, Mol{"decane", testing::decane(), npt}}) {
    const Basis b = load_basis(m.atoms, "def2-svp");
    const std::size_t n = b.nbf();
    const std::vector<double> P = make_pts(m.atoms, m.np);
    std::vector<double> F(m.np * n);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
    scf_case(c, std::string("pointpot contract ") + m.name + "/def2-SVP " + std::to_string(m.np) + "pt", m.np * n,
             static_cast<double>(m.np), "pt", {1, 8},
             [&](int nt, double* G) { contract_point_potential(b, m.np, P.data(), F.data(), G, opt_nt(nt)); },
             {});
  }
  {
    const auto mol = testing::benzene();
    const Basis b = load_basis(mol, "def2-svp");
    const std::size_t n = b.nbf(), np = 100;
    const std::vector<double> P = make_pts(mol, np);
    scf_case(c, "pointpot dense benzene/def2-SVP 100pt", np * n * n, static_cast<double>(np), "pt", {1, 8},
             [&](int nt, double* A) { point_potential(b, np, P.data(), A, opt_nt(nt)); },
             {});
  }
  // Two shells of one primitive each (W52 Q44): l = 2 gives 25 x 35 products, l = 1 9 x 10 (the small-product path of
  // the contracted values, tgemm), 2560 points, 1 thread: the shape of a basis of single-primitive polarisation shells.
  for (int l : {1, 2}) {
    std::vector<Shell> sh;
    for (int a = 0; a < 2; ++a) {
      Shell s;
      s.l = l;
      s.exponents = {0.3 * (1 + 0.1 * a)};
      s.coefficients = {1.0};
      s.center = {1.7 * a, 0.3 * a, -0.4 * a};
      s.atom = a;
      sh.push_back(s);
    }
    const Basis b(std::move(sh), Angular::Spherical, Normalization::Unit);
    const std::size_t n = b.nbf(), np = 2560;
    std::vector<double> P(3 * np), F(np * n);
    for (std::size_t i = 0; i < np; ++i)
      for (int k = 0; k < 3; ++k) P[3 * i + k] = -3.0 + 6.0 * std::fmod(static_cast<double>(i) * (0.61803398875 + 0.1 * k), 1.0);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
    scf_case(c, std::string("pointpot contract two ") + (l == 1 ? "p" : "d") + " shells, 1 primitive, 2560pt", np * n,
             static_cast<double>(np), "pt", {1},
             [&](int nt, double* G) { contract_point_potential(b, np, P.data(), F.data(), G, opt_nt(nt)); }, {});
  }
  // Many small calls (issue #29): 512 points per timed run in calls of k points, as a COSX build in small batches or
  // an electrostatic potential point by point. The PointPotentialPlan is built once, outside the timed run.
  {
    const auto mol = testing::benzene();
    const Basis b = load_basis(mol, "def2-svp");
    const PointPotentialPlan plan(b, /*with_gradient=*/true);
    const std::size_t n = b.nbf(), np = 512, natom = mol.size();
    const std::vector<double> P = make_pts(mol, np);
    std::vector<double> F(np * n), ga(3 * natom);
    for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
    for (std::size_t k : {1, 8, 64, 512})
      scf_case(c, "pointpot small calls contract benzene/def2-SVP 512pt in " + std::to_string(k) + "pt", np * n,
               static_cast<double>(np), "pt", {1, 8}, [&](int nt, double* G) {
                 for (std::size_t g = 0; g < np; g += k)
                   contract_point_potential(plan, k, P.data() + 3 * g, F.data() + g * n, G + g * n, opt_nt(nt));
               }, {});
    // PointPotentialPlan budget_bytes: half of the pair data (the other half is rebuilt per call) against all of them
    {
      const PointPotentialPlan full(b), none(b, false, {}, 0);
      const PointPotentialPlan half(b, false, {}, (full.memory_bytes() - none.memory_bytes()) / 2);
      for (std::size_t k : {8, 64})
        for (const auto& [label, pl] : {std::pair<const char*, const PointPotentialPlan*>{"unlimited", &full},
                                        {"half budget", &half}})
          scf_case(c, std::string("pointpot plan budget contract benzene/def2-SVP 512pt in ") + std::to_string(k) + "pt, " + label,
                   np * n, static_cast<double>(np), "pt", {1, 8}, [&, pl = pl](int nt, double* G) {
                     for (std::size_t g = 0; g < np; g += k)
                       contract_point_potential(*pl, k, P.data() + 3 * g, F.data() + g * n, G + g * n, opt_nt(nt));
                   }, {});
    }
    for (std::size_t k : {8, 64})
      scf_case(c, "pointpot small calls gradient benzene/def2-SVP 512pt in " + std::to_string(k) + "pt", 3 * np,
               static_cast<double>(np), "pt", {1, 8}, [&](int nt, double* out) {
                 for (std::size_t g = 0; g < np; g += k) {
                   const std::span<const double> f(F.data() + g * n, k * n), p(P.data() + 3 * g, 3 * k);
                   contract_point_potential_gradient(plan, p, f, f, ga, std::span<double>(out + 3 * g, 3 * k), opt_nt(nt));
                 }
               }, {});
  }
  // COSX gradient shaped like DUSK's (issue #42: sucrose / def2-SVP, 89898 points, 16 threads): eicosane / def2-SVP
  // (490 functions), points around every atom out to 8 bohr (denser near the nuclei), factors X D (AO values times a
  // density-like matrix decaying with the distance of the function centres), left = w X D, calls of 2048 points
  // with a PointPotentialPlan built outside the timed run. Threshold 1e-12 (DUSK's default integral_threshold, which
  // DUSK passes in ExecOptions::screening) and, on fewer points, Screening::off() (the unscreened path).
  // Old trees ignore opt.screening in this call (all pairs and points). The set-up (plan, factors: several seconds)
  // only runs when the filter can select one of the two cases.
  const std::size_t np_cosx = c.opt.quick ? 4000 : 24000, np_off = np_cosx / 6;
  const std::string cosx_on = "pointpot cosx gradient eicosane/def2-SVP " + std::to_string(np_cosx) + "pt tau 1e-12";
  const std::string cosx_off = "pointpot cosx gradient eicosane/def2-SVP " + std::to_string(np_off) + "pt unscreened";
  if (c.opt.filter.empty() || ("scf/" + cosx_on).find(c.opt.filter) != std::string::npos ||
      ("scf/" + cosx_off).find(c.opt.filter) != std::string::npos) {
    const auto mol = testing::alkane(20);
    const Basis b = load_basis(mol, "def2-svp");
    const PointPotentialPlan plan(b, /*with_gradient=*/true);
    const std::size_t n = b.nbf(), natom = mol.size(), np = np_cosx, batch = 2048;
    std::vector<double> P(3 * np);
    const double phi = 0.6180339887498949;
    for (std::size_t i = 0; i < np; ++i) {
      const double u = std::fmod(static_cast<double>(i) * phi, 1.0), v = std::fmod(static_cast<double>(i) * 0.7548776662466927, 1.0);
      const double t = std::fmod(static_cast<double>(i) * 0.5698402909980532, 1.0);
      const double r = 0.1 + 7.9 * t * t;
      const double ct = 2.0 * u - 1.0, st = std::sqrt(1.0 - ct * ct), ph = 6.283185307179586 * v;
      const Atom& a = mol[(i * 7) % mol.size()];
      P[3 * i] = a.position[0] + r * st * std::cos(ph);
      P[3 * i + 1] = a.position[1] + r * st * std::sin(ph);
      P[3 * i + 2] = a.position[2] + r * ct;
    }
    std::vector<double> X(np * n), D(n * n), R(np * n, 0.0), L(np * n), w(np);
    ao_values(b, np, P.data(), 0, X.data());
    std::vector<std::array<double, 3>> pos(n);
    for (std::size_t s = 0; s < b.nshell(); ++s)
      for (int f = 0; f < b.shell(s).nfunc; ++f)
        pos[b.shell(s).offset + static_cast<std::size_t>(f)] = {b.shell(s).center[0], b.shell(s).center[1], b.shell(s).center[2]};
    for (std::size_t mu = 0; mu < n; ++mu)
      for (std::size_t nu = 0; nu <= mu; ++nu) {
        const double dx = pos[mu][0] - pos[nu][0], dy = pos[mu][1] - pos[nu][1], dz = pos[mu][2] - pos[nu][2];
        D[mu * n + nu] = D[nu * n + mu] =
            std::exp(-0.5 * std::sqrt(dx * dx + dy * dy + dz * dz)) * std::cos(0.37 * static_cast<double>(mu + 3 * nu));
      }
    for (std::size_t g = 0; g < np; ++g) {
      for (std::size_t nu = 0; nu < n; ++nu) {
        const double x = X[g * n + nu];
        if (x != 0.0)
          for (std::size_t mu = 0; mu < n; ++mu) R[g * n + mu] += x * D[nu * n + mu];
      }
      w[g] = 0.05 + 0.5 * std::fmod(static_cast<double>(g) * 0.3819660112501051, 1.0);
      for (std::size_t mu = 0; mu < n; ++mu) L[g * n + mu] = w[g] * R[g * n + mu];
    }
    std::vector<double> ga(3 * natom);
    auto grad = [&](std::size_t npts, const ExecOptions& o, double* out) {
      std::fill(out, out + 3 * natom, 0.0);
      for (std::size_t g = 0; g < npts; g += batch) {
        const std::size_t k = std::min(batch, npts - g);
        contract_point_potential_gradient(plan, std::span<const double>(P.data() + 3 * g, 3 * k),
                                          std::span<const double>(L.data() + g * n, k * n),
                                          std::span<const double>(R.data() + g * n, k * n), ga,
                                          std::span<double>(out + 3 * natom + 3 * g, 3 * k), o);
        for (std::size_t i = 0; i < 3 * natom; ++i) out[i] += ga[i];
      }
    };
    ExecOptions scr = opt_nt(16);
    scr.screening.threshold = 1e-12;
    scf_case(c, cosx_on, 3 * natom + 3 * np,
             static_cast<double>(np), "pt", {16}, [&](int nt, double* out) {
               ExecOptions o = scr;
               o.nthreads = nt;
               grad(np, o, out);
             }, {});
    scf_case(c, cosx_off, 3 * natom + 3 * np_off, static_cast<double>(np_off), "pt", {1, 16}, [&](int nt, double* out) {
               ExecOptions o = opt_nt(nt);
               o.screening = Screening::off();
               grad(np_off, o, out);
             }, {});
  }
  // COSX K build shaped like DUSK's (issue #47: sucrose / def2-SVP HF, grid level 1, 97837 points, 16 threads; a full
  // build 7-8 s, an incremental one with max |dD| 1e-2 .. 6e-6 still 4.1-7.1 s): sucrose / def2-SVP (432 functions),
  // 2174 points per atom (97830) at radii 0.1 .. 8 bohr (denser near the nuclei), weights 4 pi r^2 dr / 2174 times a
  // fuzzy atomic partition, the points sorted into spatial blocks of at most 256 (recursive bisection at the median of
  // the longest axis, as DUSK's grid). F = w X D (X: AO values; D: density-like, decaying with the distance of the
  // function centres; dD: 1e-5 times another such matrix, an incremental build) in calls of 8192 points with a
  // PointPotentialPlan built outside the timed run (DUSK's batch and plan). Threshold 1e-11 (DUSK's K screening on the
  // level-1 grid: 10 x integral_threshold 1e-12). Output per point: sum_mu X[g][mu] G[g][mu] (its term of tr(D K~)),
  // so only one call's G is held. The set-up (plan, factors) only runs when the filter can select a case.
  {
    const auto mol = bench_sucrose();
    const std::size_t per_atom = c.opt.quick ? 400 : 2174, natom = mol.size(), np = per_atom * natom;
    const std::string tag = "pointpot cosx K sucrose/def2-SVP " + std::to_string(np) + "pt ";
    const std::string kfull = tag + "D tau 1e-11", kdiff = tag + "dD 1e-5 tau 1e-11";
    const std::string kuhf = tag + "UHF nd 2 tau 1e-11", knsym = tag + "nonsym UHF nd 4 tau 1e-11";
    auto sel = [&](const std::string& s) {
      return c.opt.filter.empty() || ("scf/" + s).find(c.opt.filter) != std::string::npos;
    };
    if (sel(kfull) || sel(kdiff) || sel(kuhf) || sel(knsym)) {
      const Basis b = load_basis(mol, "def2-svp");
      const PointPotentialPlan plan(b);
      const std::size_t n = b.nbf(), batch = 8192;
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
        double own = 0.0, sum = 0.0;  // fuzzy partition exp(-2 d_A) / sum_B exp(-2 d_B)
        for (const Atom& o : mol) {
          const double dx = p[0] - o.position[0], dy = p[1] - o.position[1], dz = p[2] - o.position[2];
          const double e = std::exp(-2.0 * std::sqrt(dx * dx + dy * dy + dz * dz));
          sum += e;
          if (&o == &a) own = e;
        }
        w0[i] = 4.0 * 3.14159265358979323846 * r * r * 15.8 * t / static_cast<double>(per_atom) * (sum > 0.0 ? own / sum : 0.0);
      }
      // spatial blocks of at most 256 points: split at the median of the longest bounding-box axis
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
      std::vector<double> X(np * n), D(n * n), dD(n * n), Ff(np * n, 0.0), Fd(np * n, 0.0);
      ao_values(b, np, P.data(), 0, X.data());
      std::vector<std::array<double, 3>> pos(n);
      for (std::size_t s = 0; s < b.nshell(); ++s)
        for (int f = 0; f < b.shell(s).nfunc; ++f)
          pos[b.shell(s).offset + static_cast<std::size_t>(f)] = {b.shell(s).center[0], b.shell(s).center[1], b.shell(s).center[2]};
      for (std::size_t mu = 0; mu < n; ++mu)
        for (std::size_t nu = 0; nu <= mu; ++nu) {
          const double dx = pos[mu][0] - pos[nu][0], dy = pos[mu][1] - pos[nu][1], dz = pos[mu][2] - pos[nu][2];
          const double e = std::exp(-0.5 * std::sqrt(dx * dx + dy * dy + dz * dz));
          const double m = static_cast<double>(mu), q = static_cast<double>(nu);
          D[mu * n + nu] = D[nu * n + mu] = e * std::cos(0.37 * (m + 3.0 * q));
          dD[mu * n + nu] = dD[nu * n + mu] = 1e-5 * e * std::cos(0.61 * m + 0.29 * q + 0.4);
        }
#pragma omp parallel for schedule(static)
      for (std::ptrdiff_t gi = 0; gi < static_cast<std::ptrdiff_t>(np); ++gi) {
        const std::size_t g = static_cast<std::size_t>(gi);
        double *ff = &Ff[g * n], *fd = &Fd[g * n];
        for (std::size_t nu = 0; nu < n; ++nu) {
          const double x = w[g] * X[g * n + nu];
          if (x == 0.0) continue;
          const double *d = &D[nu * n], *dd = &dD[nu * n];
          for (std::size_t mu = 0; mu < n; ++mu) {
            ff[mu] += x * d[mu];
            fd[mu] += x * dd[mu];
          }
        }
      }
      std::vector<double> G(batch * n);
      auto kbuild = [&](const std::vector<double>& F, int nt, double* out) {
        ExecOptions o = opt_nt(nt);
        o.screening.threshold = 1e-11;
        for (std::size_t g = 0; g < np; g += batch) {
          const std::size_t k = std::min(batch, np - g);
          contract_point_potential(plan, k, P.data() + 3 * g, F.data() + g * n, G.data(), o);
          for (std::size_t i = 0; i < k; ++i) {
            const double *x = &X[(g + i) * n], *gr = &G[i * n];
            double s = 0.0;
            for (std::size_t mu = 0; mu < n; ++mu) s += x[mu] * gr[mu];
            out[g + i] = s;
          }
        }
      };
      scf_case(c, kfull, np, static_cast<double>(np), "pt", {16}, [&](int nt, double* out) { kbuild(Ff, nt, out); }, {});
      scf_case(c, kdiff, np, static_cast<double>(np), "pt", {16}, [&](int nt, double* out) { kbuild(Fd, nt, out); }, {});
      // Several densities per batch (issue #46), same grid, plan and threshold: UHF (D_alpha, D_beta = D / 2 +- a
      // spin-density-like Sp / 10: nd 2) and a non-symmetric UHF build (DUSK's build_nonsymmetric: D_s + N_s and its
      // transpose per spin, N_s a non-symmetric 5e-2 pattern: nd 4). Factors per call stacked [s][point][function]
      // (F_s = w X D_s; held per 8192-point batch, batch g at nd * g * n), one call per batch for all densities (until
      // issue #46: one call per density). Output per point:
      // sum_s (s + 1) sum_mu X[g][mu] G_s[g][mu].
      if (sel(kuhf) || sel(knsym)) {
        std::vector<double> Sp(n * n), N0(n * n), N1(n * n);
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu) {
            const double dx = pos[mu][0] - pos[nu][0], dy = pos[mu][1] - pos[nu][1], dz = pos[mu][2] - pos[nu][2];
            const double e = std::exp(-0.5 * std::sqrt(dx * dx + dy * dy + dz * dz));
            const double m = static_cast<double>(std::max(mu, nu)), q = static_cast<double>(std::min(mu, nu));
            const double mm = static_cast<double>(mu), qq = static_cast<double>(nu);
            Sp[mu * n + nu] = e * std::cos(0.53 * m + 0.17 * q + 1.1);
            N0[mu * n + nu] = 5e-2 * e * std::sin(0.23 * mm - 0.41 * qq + 0.3);
            N1[mu * n + nu] = 5e-2 * e * std::sin(0.31 * mm + 0.19 * qq - 0.7);
          }
        // M[s]: the densities; F_s[g][mu] = sum_nu x_nu M_s[nu][mu] (x = w X)
        std::vector<std::vector<double>> M(6, std::vector<double>(n * n));
        for (std::size_t mu = 0; mu < n; ++mu)
          for (std::size_t nu = 0; nu < n; ++nu) {
            const std::size_t k = mu * n + nu, kt = nu * n + mu;
            const double da = 0.5 * D[k] + 0.1 * Sp[k], db = 0.5 * D[k] - 0.1 * Sp[k];
            M[0][k] = da;
            M[1][k] = db;
            M[2][k] = da + N0[k];
            M[3][kt] = da + N0[k];
            M[4][k] = db + N1[k];
            M[5][kt] = db + N1[k];
          }
        // stacked per batch: F2 densities {0, 1}, F4 densities {2, 3, 4, 5}
        std::vector<double> F2(2 * np * n, 0.0), F4(4 * np * n, 0.0);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t gi = 0; gi < static_cast<std::ptrdiff_t>(np); ++gi) {
          const std::size_t g = static_cast<std::size_t>(gi), g0 = g / batch * batch, k = std::min(batch, np - g0);
          for (std::size_t s = 0; s < 6; ++s) {
            const std::size_t nd = s < 2 ? 2 : 4, ss = s < 2 ? s : s - 2;
            double* f = (s < 2 ? F2.data() : F4.data()) + nd * g0 * n + (ss * k + (g - g0)) * n;
            for (std::size_t nu = 0; nu < n; ++nu) {
              const double x = w[g] * X[g * n + nu];
              if (x == 0.0) continue;
              const double* d = &M[s][nu * n];
              for (std::size_t mu = 0; mu < n; ++mu) f[mu] += x * d[mu];
            }
          }
        }
        std::vector<double> Gm(4 * batch * n);
        auto kmulti = [&](const std::vector<double>& Fm, std::size_t nd, int nt, double* out) {
          ExecOptions o = opt_nt(nt);
          o.screening.threshold = 1e-11;
          for (std::size_t g = 0; g < np; g += batch) {
            const std::size_t k = std::min(batch, np - g);
            const double* f = Fm.data() + nd * g * n;
            contract_point_potential(plan, k, P.data() + 3 * g, nd, f, Gm.data(), o);  // all densities in one call
            for (std::size_t i = 0; i < k; ++i) {
              const double* x = &X[(g + i) * n];
              double t = 0.0;
              for (std::size_t s = 0; s < nd; ++s) {
                const double* gr = &Gm[(s * k + i) * n];
                double u = 0.0;
                for (std::size_t mu = 0; mu < n; ++mu) u += x[mu] * gr[mu];
                t += static_cast<double>(s + 1) * u;
              }
              out[g + i] = t;
            }
          }
        };
        scf_case(c, kuhf, np, static_cast<double>(np), "pt", {16}, [&](int nt, double* out) { kmulti(F2, 2, nt, out); }, {});
        scf_case(c, knsym, np, static_cast<double>(np), "pt", {16}, [&](int nt, double* out) { kmulti(F4, 4, nt, out); }, {});
      }
    }
  }
}
