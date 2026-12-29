// Every driver covered by bite::workspace_bytes / ExecOptions::workspace_bytes_max on one random basis, each capped at
// exactly the value workspace_bytes returns (R14 F5): used by tests/unit/test_workspace_budget.cpp.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "bite/bite.hpp"
#include "bite/derivatives.hpp"
#include "bite/fock.hpp"
#include "bite/hessians.hpp"
#include "bite/point_potential.hpp"
#include "bite/relativistic.hpp"

namespace bite::testing {

struct CappedCall {
  std::string name;
  Workload w;
  const Basis* basis;
  WorkspaceArgs args;
  std::size_t nout;
  std::function<void(double*, const ExecOptions&)> run;
};

/// Random shells in random order on 2 .. 6 atoms: several primitives (exponents 0.1 .. 50, or 0.03 .. 3000 with
/// `wide`) and contractions; atoms 2, 0.3 or 0.02 bohr apart.
struct CappedDrivers {
  std::mt19937_64 g;
  int na;
  Basis orb, aux, orb4;  // orb4: of the four-centre drivers (smaller)
  std::vector<int> atoms;
  std::vector<PointCharge> q;
  std::vector<int> qa;
  std::vector<double> pts;
  std::vector<CappedCall> calls;

  int ri(int a, int b) { return a + static_cast<int>(g() % static_cast<unsigned>(b - a + 1)); }
  double u(double a, double b) { return a + (b - a) * (static_cast<double>(g() >> 11) * 0x1p-53); }
  std::vector<double> vec(std::size_t n) {
    std::vector<double> v(n);
    for (double& x : v) x = u(-0.5, 0.5);
    return v;
  }
  Basis random_basis(int ns, int lmax, double dist, bool wide, Angular ang, int maxprim, int maxcontr) {
    std::vector<Shell> s;
    for (int i = 0; i < ns; ++i) {
      Shell x;
      x.l = ri(0, lmax);
      x.ncontr = ri(1, maxcontr);
      x.atom = i < na ? i : ri(0, na - 1);
      x.center = {dist * x.atom, 0.15 * dist * (x.atom % 3), 0.2 * dist * (x.atom % 2)};
      const int np = ri(1, maxprim);
      for (int p = 0; p < np; ++p) x.exponents.push_back(wide ? std::exp(u(-3.5, 8.0)) : u(0.1, 50.0));
      for (int p = 0; p < np * x.ncontr; ++p) x.coefficients.push_back(u(0.1, 1.0));
      s.push_back(std::move(x));
    }
    return Basis(std::move(s), ang);
  }

  static double spacing(std::uint64_t seed) { return seed % 3 == 0 ? 0.02 : seed % 3 == 1 ? 2.0 : 0.3; }
  static Angular angular(std::uint64_t seed) { return seed % 2 ? Angular::Cartesian : Angular::Spherical; }

  /// big: up to 5 primitives, 3 contractions, auxiliary l = 4 (minutes per seed); else 3, 2 and l = 2
  explicit CappedDrivers(std::uint64_t seed, bool big = false)
      : g(seed),
        na(ri(2, 6)),
        orb(random_basis(ri(6, 9), big ? 3 : 2, spacing(seed), seed % 4 > 1, angular(seed), big ? 5 : 3, big ? 3 : 2)),
        aux(random_basis(ri(6, 9), big ? 4 : 2, spacing(seed), seed % 4 > 1, angular(seed), big ? 5 : 3, big ? 3 : 2)),
        orb4(random_basis(6, 2, spacing(seed), seed % 4 > 1, angular(seed), 3, 2)) {
    const std::size_t n4 = orb4.nbf();
    const std::size_t n = orb.nbf(), m = aux.nbf(), nat = static_cast<std::size_t>(na), nh = 9 * nat * nat;
    for (int a = 0; a < na; ++a) {
      atoms.push_back(a);
      qa.push_back(a);
      q.push_back({1.0 + a, {2.0 * a, 0.3 * a, 0.1}});
    }
    for (int i = 0; i < 3 * 200; ++i) pts.push_back(u(-3.0, 9.0));
    const std::size_t np = pts.size() / 3;
    auto add = [&](std::string name, Workload w, const Basis* b, WorkspaceArgs a, std::size_t nout,
                   std::function<void(double*, const ExecOptions&)> f) {
      calls.push_back({std::move(name), w, b, a, nout, std::move(f)});
    };
    auto put = [](const std::vector<double>& v, double* o) { std::copy(v.begin(), v.end(), o); };
    WorkspaceArgs wn, wx, wa, wxa;
    wx.aux = wxa.aux = &aux;
    wa.natoms = wxa.natoms = nat;
    for (std::size_t nd : {1, 3}) {
      const std::vector<double> D = vec(nd * n * n), c = vec(nd * m), F = vec(nd * np * n), D4 = vec(nd * n4 * n4);
      const std::string s = " nd" + std::to_string(nd);
      // construction with pair data the plan does not hold, then the contraction from the grid
      add("PointPotentialGrid" + s, Workload::PointPotential, &orb, [&] { WorkspaceArgs w; w.ndens = nd; return w; }(), nd * np * n,
          [=, this](double* o, const ExecOptions& x) {
            const PointPotentialPlan plan(orb, false, {}, 0);
            const PointPotentialGrid grid(plan, np, pts.data(), std::size_t{1} << 40, nullptr, x);
            contract_point_potential(grid, nd, F.data(), o, x);
          });
      WorkspaceArgs a = wn, b = wx, d = wa, e = wxa, p = wn, pg = wn;
      a.ndens = b.ndens = d.ndens = e.ndens = p.ndens = pg.ndens = nd;
      pg.gradient = true;
      add("build_jk" + s, Workload::BuildJK, &orb4, a, 2 * nd * n4 * n4,
          [=, this](double* o, const ExecOptions& x) { build_jk(orb4, nd, D4.data(), o, o + nd * n4 * n4, x); });
      add("contract_3c_density" + s, Workload::ContractThreeCenter, &orb, b, nd * m,
          [=, this](double* o, const ExecOptions& x) { put(contract_3c_density(orb, aux, FitMetric::Coulomb, D, x), o); });
      add("contract_3c_coefficients" + s, Workload::ContractThreeCenter, &orb, b, nd * n * n, [=, this](double* o, const ExecOptions& x) {
        put(contract_3c_coefficients(orb, aux, FitMetric::Coulomb, c, x), o);
      });
      add("contract_point_potential" + s, Workload::PointPotential, &orb, p, nd * np * n, [=, this](double* o, const ExecOptions& x) {
        contract_point_potential(orb, np, pts.data(), nd, F.data(), o, x);
      });
      add("contract_point_potential_gradient" + s, Workload::PointPotential, &orb, pg, nd * 3 * (nat + np), [=, this](double* o, const ExecOptions& x) {
        contract_point_potential_gradient(orb, pts, nd, F, F, {o, nd * 3 * nat}, {o + nd * 3 * nat, nd * 3 * np}, x);
      });
      add("coulomb_3c_deriv_atoms_density" + s, Workload::CoulombDerivAtoms, &orb, e, nd * nat * 3 * m,
          [=, this](double* o, const ExecOptions& x) { coulomb_3c_deriv_atoms_density(orb, aux, nd, D.data(), atoms, o, x); });
      add("coulomb_3c_deriv_atoms_coefficients" + s, Workload::CoulombDerivAtoms, &orb, e, nd * nat * 3 * n * n, [=, this](double* o, const ExecOptions& x) {
        coulomb_3c_deriv_atoms_coefficients(orb, aux, nd, c.data(), atoms, o, x);
      });
      add("coulomb_2c_deriv_atoms" + s, Workload::CoulombDerivAtoms, &aux, d, nd * nat * 3 * m,
          [=, this](double* o, const ExecOptions& x) { coulomb_2c_deriv_atoms(aux, nd, c.data(), atoms, o, x); });
      add("coulomb_4c_deriv_jk" + s, Workload::Coulomb4cDerivJK, &orb4, d, 2 * nd * nat * 3 * n4 * n4, [=, this](double* o, const ExecOptions& x) {
        coulomb_4c_deriv_jk(orb4, nd, D4.data(), atoms, o, o + nd * nat * 3 * n4 * n4, x);
      });
    }
    const std::vector<double> D = vec(n * n), G2 = vec(m * m), G3 = vec(n * n * m), D4 = vec(n4 * n4);
    add("coulomb_3c_packed", Workload::ThreeCenter, &orb, wx, n * (n + 1) / 2 * m,
        [=, this](double* o, const ExecOptions& x) { coulomb_3c_packed(orb, aux, o, x); });
    add("coulomb_4c_hessian", Workload::Coulomb4cHessian, &orb4, wn, nh, [=, this](double* o, const ExecOptions& x) {
      const double cj = 0.5, ck = -0.25;
      coulomb_4c_hessian(orb4, 1, D4.data(), D4.data(), &cj, &ck, na, o, x);
    });
    {
      const std::size_t k = 4;
      const std::vector<double> C = vec(n * k), C4 = vec(n4 * k);
      WorkspaceArgs a = wn, h = wn, e = wxa, f = wxa;
      a.nmo = {k, k, k, k};
      h.nmo = {0, k, k, k};
      e.nmo = {k, k, 0, 0};
      f.nmo = {0, k, 0, 0};
      add("mo_eri", Workload::MoEri, &orb4, a, k * k * k * k, [=, this](double* o, const ExecOptions& x) {
        const MOCoefficients c{k, C4};
        mo_eri(orb4, c, c, c, c, {o, k * k * k * k}, x);
      });
      add("mo_eri_half", Workload::MoEri, &orb4, h, 1, [=, this](double*, const ExecOptions& x) {
        const MOCoefficients c{k, C4};
        mo_eri_half(orb4, c, c, c, [](std::size_t, std::size_t, std::span<const double>) {}, x);
      });
      add("coulomb_3c_deriv_atoms_mo", Workload::CoulombDerivAtomsMo, &orb, e, 1, [=, this](double*, const ExecOptions& x) {
        const MOCoefficients c{k, C};
        coulomb_3c_deriv_atoms_mo(orb, aux, c, c, atoms, [](std::size_t, std::span<const double>) {}, x);
      });
      add("coulomb_3c_deriv_atoms_half", Workload::CoulombDerivAtomsMo, &orb, f, 1, [=, this](double*, const ExecOptions& x) {
        const MOCoefficients c{k, C};
        coulomb_3c_deriv_atoms_half(orb, aux, c, atoms, [](std::size_t, std::span<const double>) {}, x);
      });
    }
    for (int ord : {1, 3}) {
      WorkspaceArgs a = wa;
      a.order = ord;
      const std::size_t nc = static_cast<std::size_t>((ord + 1) * (ord + 2) / 2);
      const std::string s = " order " + std::to_string(ord);
      add("multipole_deriv_atoms" + s, Workload::NuclearDerivAtoms, &orb, a, nat * 3 * nc * n * n,
          [=, this](double* o, const ExecOptions& x) { multipole_deriv_atoms(orb, {0.1, 0.2, 0.3}, ord, atoms, o, x); });
      add("multipole_hessian" + s, Workload::MultipoleHessian, &orb, a, nc * nh,
          [=, this](double* o, const ExecOptions& x) { multipole_hessian(orb, {0.1, 0.2, 0.3}, ord, D.data(), na, o, x); });
    }
    add("nuclear_deriv_atoms", Workload::NuclearDerivAtoms, &orb, wa, nat * 3 * n * n,
        [=, this](double* o, const ExecOptions& x) { nuclear_deriv_atoms(orb, q, qa, atoms, o, x); });
    add("pnucp_deriv_atoms", Workload::NuclearDerivAtoms, &orb, wa, nat * 3 * n * n,
        [=, this](double* o, const ExecOptions& x) { pnucp_deriv_atoms(orb, q, qa, atoms, o, x); });
    // pnucp_gradient caps itself with the estimate for one listed atom
    add("pnucp_gradient", Workload::NuclearDerivAtoms, &orb, wn, nat * 3,
        [=, this](double* o, const ExecOptions& x) { pnucp_gradient(orb, q, D.data(), qa, na, o, x); });
    add("coulomb_2c_hessian_general", Workload::HessianGeneral, &aux, wa, nh,
        [=, this](double* o, const ExecOptions& x) { coulomb_2c_hessian_general(aux, G2.data(), na, o, x); });
    add("coulomb_3c_hessian_general", Workload::HessianGeneral, &orb, wxa, nh,
        [=, this](double* o, const ExecOptions& x) { coulomb_3c_hessian_general(orb, aux, G3.data(), na, o, x); });
    for (std::size_t rk : {1, 2, 6, 9, 10, 14}) {
      WorkspaceArgs a = wxa;
      a.ndens = rk;
      const std::vector<double> A = vec(n * rk), C = vec(m * rk);
      add("coulomb_3c_hessian_lowrank " + std::to_string(rk), Workload::HessianGeneral, &orb, a, nh, [=, this](double* o, const ExecOptions& x) {
        coulomb_3c_hessian_lowrank(orb, aux, A.data(), A.data(), C.data(), rk, na, o, x);
      });
    }
  }
  CappedDrivers(const CappedDrivers&) = delete;
};

}  // namespace bite::testing
