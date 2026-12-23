// scf cases for point_potential / contract_point_potential (included by bench/suite_scf.hpp), 1 and 8 threads.
// Deterministic grid (golden-ratio sequence around the atoms) and deterministic F. No second side since the old
// paths were deleted on 2026-11-30: the cases stay so that a build-against-build run still times these drivers.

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
    scf_case(c, cosx_off, 3 * natom + 3 * np_off, static_cast<double>(np_off), "pt", {16}, [&](int nt, double* out) {
               ExecOptions o = opt_nt(nt);
               o.screening = Screening::off();
               grad(np_off, o, out);
             }, {});
  }
}
