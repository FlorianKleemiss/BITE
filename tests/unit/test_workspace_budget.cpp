// Issue #44: bite::workspace_bytes (estimate of the per-thread scratch of an entry point), bite::retained_bytes and
// ExecOptions::workspace_bytes_max (cap on the scratch of one call summed over its threads), C++ and C.
// - the estimate is at least the measured high-water mark of a thread's scratch (water def2-SVP and cc-pVTZ; arenas
//   with peak tracking, kernel::TrackPeaks / track_kept_states);
// - with a cap the covered drivers give memcmp-identical results on fewer threads and keep at most the cap;
// - a cap below one thread's need throws workspace_limit_error (a std::bad_alloc; C: BITE_ERR_OUT_OF_MEMORY)
//   before any work, naming the entry point; a cap of 0 is no cap;
// - nested entry points (DensityFitter::b_tensor_* around coulomb_3c_*) keep the outer budget;
// - after uncapped calls (kept thread states with doubled capacities) a cap of exactly the estimate still runs;
// - a refused call leaves its output untouched;
// - Engine / DerivEngine report their held bytes and peak (C++ and C).
#include <doctest.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/fock.hpp"
#include "bite/grid.hpp"
#include "bite/hessians.hpp"
#include "bite/point_potential.hpp"
#include "bite/relativistic.hpp"
#include "common/capped_drivers.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "drivers/parallel.hpp"
#include "integrals/kernels.hpp"
#include "integrals/deriv_kernels.hpp"
#include "drivers/contracted_detail.hpp"
#include "integrals/workspace.hpp"

using namespace bite;

namespace {
using Vec = std::vector<double>;

bool same(const Vec& a, const Vec& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

struct Kept {
  std::size_t states = 0, max_peak = 0, sum = 0;  // bytes
};
Kept kept() {
  auto& r = drv::detail::slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  Kept k;
  for (auto* s : r.slots)
    if (s->st) {
      ++k.states;
      k.max_peak = std::max(k.max_peak, sizeof(double) * s->st->peak());
      k.sum += sizeof(double) * s->st->retained();
    }
  return k;
}

// High-water marks of the kept states whose arenas track them (track_kept_states before the measured call). A
// thread that had no kept state before the measured call (libgomp may run a team of 4 out of a larger pool on other
// threads than the call before) gets a fresh state whose arenas do not track: its peak() is the arenas' capacity, an
// upper bound, not the high-water mark (XREV_W8 F6: GCC + libgomp + BLAS NONE failed on such a state).
Kept kept_tracked(std::size_t* untracked) {
  auto& r = drv::detail::slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  Kept k;
  *untracked = 0;
  for (auto* s : r.slots)
    if (s->st) {
      if (!s->st->ws.tracking() || !s->st->pair_ws.tracking()) {
        ++*untracked;
        continue;
      }
      ++k.states;
      k.max_peak = std::max(k.max_peak, sizeof(double) * s->st->peak());
    }
  return k;
}

// the kept states of the latest capped call (the largest ThreadState::budget_id); states of threads it did not use
// stay as earlier calls left them
Kept kept_latest() {
  auto& r = drv::detail::slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  std::uint64_t id = 0;
  for (auto* s : r.slots)
    if (s->st) id = std::max(id, s->st->budget_id);
  Kept k;
  for (auto* s : r.slots)
    if (s->st && s->st->budget_id == id) {
      ++k.states;
      k.sum += sizeof(double) * s->st->retained();
    }
  return k;
}

// What the latest capped call keeps is at most cap. libgomp ends the threads a smaller team does not need after the
// parallel region, so on a busy machine the state of such a thread can still be there for a moment: wait for it. A state
// that is really kept too much stays and fails the check.
bool kept_within(std::size_t cap) {
  for (int k = 0; k < 1000 && kept_latest().sum > cap; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  return kept_latest().sum <= cap;
}

struct Case {
  const char* name;
  Workload w;
  WorkspaceArgs args;
  std::function<Vec(const ExecOptions&)> run;
  /// Basis the estimate is taken on (null: the orbital basis; the two-index drivers: the auxiliary basis).
  const Basis* basis = nullptr;
  /// false: the capped result differs from the uncapped one at the rounding level (blocked products of the MO-transformed
  /// derivative drivers); compared with a tolerance
  bool exact = true;
  const Basis& on(const Basis& orb) const { return basis ? *basis : orb; }
};

// same bytes, or (exact = false) the same to 1e-11 of the largest element
bool agree(const Case& c, const Vec& a, const Vec& b) {
  if (c.exact) return same(a, b);
  if (a.size() != b.size()) return false;
  double mx = 0.0, dev = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i]));
    dev = std::max(dev, std::fabs(a[i] - b[i]));
  }
  return dev <= 1e-11 * mx;
}

struct Setup {
  std::vector<Atom> at;
  Basis orb, aux;
  std::size_t n;
  Vec D, pts, F, C;
  std::size_t nmo;
  std::vector<int> atom_list{0, 1, 2};
  std::vector<PointCharge> charges;
  Vec cvec, Gamma, lr_a, lr_b, lr_c, G2;
  Setup(const char* basis)
      : at(testing::water()), orb(testing::load_basis(at, basis)),
        aux(testing::load_basis(at, "def2-universal-jkfit")), n(orb.nbf()) {
    D.resize(n * n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 0.1 / (1.0 + std::fabs(double(i) - double(j)));
    for (int i = 0; i < 300; ++i) {
      const auto& a = at[static_cast<std::size_t>(i) % at.size()].position;
      pts.insert(pts.end(), {a[0] + 0.3 * std::sin(i), a[1] + 0.4 * std::cos(1.3 * i), a[2] + 0.5 * std::sin(0.7 * i)});
    }
    F.assign(pts.size() / 3 * n, 0.01);
    nmo = std::min<std::size_t>(n, 6);
    C.resize(n * nmo);
    for (std::size_t i = 0; i < C.size(); ++i) C[i] = 0.01 * double((i * 7) % 13) - 0.05;
    for (const Atom& a : at) charges.push_back({double(a.Z), a.position});
    const std::size_t m = aux.nbf();
    cvec.resize(m);
    for (std::size_t i = 0; i < m; ++i) cvec[i] = 0.01 * double((i * 7) % 11) - 0.04;
    Gamma.resize(n * n * m);
    for (std::size_t i = 0; i < Gamma.size(); ++i) Gamma[i] = 1e-3 * double((i * 31) % 17) - 8e-3;
    lr_a.resize(n * 5);
    lr_b.resize(n * 5);
    for (std::size_t i = 0; i < lr_a.size(); ++i) {
      lr_a[i] = 0.01 * double(i % 7);
      lr_b[i] = 0.01 * double(i % 5);
    }
    lr_c.resize(m * 5);
    for (std::size_t i = 0; i < lr_c.size(); ++i) lr_c[i] = 0.01 * double(i % 3);
    G2.assign(m * m, 0.01);
  }
  std::vector<Case> cases() const {
    WorkspaceArgs none, wa, wg, wm, wd4, wg4, wat, wca, wmo, whalf, wh, wh5, wh2, wmp;
    wat.natoms = wca.natoms = wmo.natoms = whalf.natoms = wh.natoms = wh5.natoms = wh2.natoms = wmp.natoms = at.size();
    wat.order = wmp.order = 2;
    wca.aux = wmo.aux = whalf.aux = wh.aux = wh5.aux = &aux;
    wmo.nmo = {nmo, nmo, 0, 0};
    whalf.nmo = {0, nmo, 0, 0};
    wh5.ndens = 5;
    wd4.ndens = 4;
    wg4.gradient = true;
    wg4.ndens = 4;
    wa.aux = &aux;
    wg.gradient = true;
    wm.nmo = {nmo, nmo, nmo, nmo};
    const MOCoefficients m{nmo, C};
    return {
        {"build_jk", Workload::BuildJK, none,
         [this](const ExecOptions& o) {
           Vec J(n * n), K(n * n);
           build_jk(orb, 1, D.data(), J.data(), K.data(), o);
           J.insert(J.end(), K.begin(), K.end());
           return J;
         }},
        {"coulomb_3c", Workload::ThreeCenter, wa, [this](const ExecOptions& o) { return coulomb_3c(orb, aux, o); }},
        {"contract_3c_density", Workload::ContractThreeCenter, wa,
         [this](const ExecOptions& o) { return contract_3c_density(orb, aux, FitMetric::Coulomb, D, o); }},
        {"coulomb_4c_hessian", Workload::Coulomb4cHessian, none,
         [this](const ExecOptions& o) {
           const Vec cj{0.5}, ck{-0.25};
           return coulomb_4c_hessian(orb, D, D, cj, ck, o);
         }},
        {"point_potential", Workload::PointPotential, none,
         [this](const ExecOptions& o) { return point_potential(orb, pts, o); }},
        {"contract_point_potential", Workload::PointPotential, none,
         [this](const ExecOptions& o) { return contract_point_potential(orb, pts, F, o); }},
        {"contract_point_potential_gradient", Workload::PointPotential, wg,
         [this](const ExecOptions& o) {
           Vec bg(3 * at.size()), pg(pts.size());
           contract_point_potential_gradient(orb, pts, F, F, bg, pg, o);
           bg.insert(bg.end(), pg.begin(), pg.end());
           return bg;
         }},
        // four densities (issue #46)
        {"contract_point_potential", Workload::PointPotential, wd4,
         [this](const ExecOptions& o) {
           Vec F4;
           for (int d = 0; d < 4; ++d) F4.insert(F4.end(), F.begin(), F.end());
           Vec G4(4 * F.size());
           contract_point_potential(orb, pts.size() / 3, pts.data(), 4, F4.data(), G4.data(), o);
           return G4;
         }},
        {"contract_point_potential_gradient", Workload::PointPotential, wg4,
         [this](const ExecOptions& o) {
           Vec F4;
           for (int d = 0; d < 4; ++d) F4.insert(F4.end(), F.begin(), F.end());
           Vec bg(4 * 3 * at.size()), pg(4 * pts.size());
           contract_point_potential_gradient(orb, pts, 4, F4, F4, bg, pg, o);
           bg.insert(bg.end(), pg.begin(), pg.end());
           return bg;
         }},
        {"mo_eri", Workload::MoEri, wm,
         [this, m](const ExecOptions& o) {
           Vec out(nmo * nmo * nmo * nmo);
           mo_eri(orb, m, m, m, m, out, o);
           return out;
         }},
        // per-atom derivative drivers (#45, #49, #51, i51b), the general Hessians (#50), multipole_hessian
        {"nuclear_deriv_atoms", Workload::NuclearDerivAtoms, wat,
         [this](const ExecOptions& o) { return nuclear_deriv_atoms(orb, charges, {}, atom_list, o); }},
        {"multipole_deriv_atoms", Workload::NuclearDerivAtoms, wat,
         [this](const ExecOptions& o) { return multipole_deriv_atoms(orb, {0.1, 0.2, 0.3}, 2, atom_list, o); }},
        {"pnucp_deriv_atoms", Workload::NuclearDerivAtoms, wat,
         [this](const ExecOptions& o) { return pnucp_deriv_atoms(orb, charges, {}, atom_list, o); }},
        {"coulomb_3c_deriv_atoms_density", Workload::CoulombDerivAtoms, wca,
         [this](const ExecOptions& o) { return coulomb_3c_deriv_atoms_density(orb, aux, D, atom_list, o); }},
        {"coulomb_3c_deriv_atoms_coefficients", Workload::CoulombDerivAtoms, wca,
         [this](const ExecOptions& o) { return coulomb_3c_deriv_atoms_coefficients(orb, aux, cvec, atom_list, o); }},
        {"coulomb_2c_deriv_atoms", Workload::CoulombDerivAtoms, wat, [this](const ExecOptions& o) {
           return coulomb_2c_deriv_atoms(aux, cvec, atom_list, o);
         }, &aux},
        {"coulomb_3c_deriv_atoms_mo", Workload::CoulombDerivAtomsMo, wmo,
         [this, m](const ExecOptions& o) { return coulomb_3c_deriv_atoms_mo(orb, aux, m, m, atom_list, o); }, nullptr, false},
        {"coulomb_3c_deriv_atoms_half", Workload::CoulombDerivAtomsMo, whalf,
         [this, m](const ExecOptions& o) { return coulomb_3c_deriv_atoms_half(orb, aux, m, atom_list, o); }, nullptr, false},
        {"coulomb_4c_deriv_jk", Workload::Coulomb4cDerivJK, wca,
         [this](const ExecOptions& o) {
           JKResult r = coulomb_4c_deriv_jk(orb, D, atom_list, true, true, o);
           r.J.insert(r.J.end(), r.K.begin(), r.K.end());
           return r.J;
         }},
        {"coulomb_3c_hessian_general", Workload::HessianGeneral, wh,
         [this](const ExecOptions& o) { return coulomb_3c_hessian_general(orb, aux, Gamma, o); }},
        {"coulomb_3c_hessian_lowrank", Workload::HessianGeneral, wh5,
         [this](const ExecOptions& o) { return coulomb_3c_hessian_lowrank(orb, aux, lr_a, lr_b, lr_c, 5, o); }},
        {"coulomb_2c_hessian_general", Workload::HessianGeneral, wh2,
         [this](const ExecOptions& o) { return coulomb_2c_hessian_general(aux, G2, o); }, &aux},
        {"multipole_hessian", Workload::MultipoleHessian, wmp,
         [this](const ExecOptions& o) { return multipole_hessian(orb, {0.1, 0.2, 0.3}, 2, D, o); }},
    };
  }
};
}  // namespace

TEST_CASE("workspace_bytes: options default, argument checks, scaling with threads") {
  CHECK(ExecOptions{}.workspace_bytes_max == 0);
  int64_t cap_c = -1;
  REQUIRE(bite_get_workspace_bytes_max(&cap_c) == BITE_OK);
  CHECK(cap_c == 0);
  // the C option structs keep their layout (examples/python_ctypes declares 40 bytes)
  CHECK(sizeof(bite_exec_options) == 40);
  CHECK(sizeof(bite_fit_options) == 64);

  const Setup s("def2-svp");
  ExecOptions o1, o4;
  o1.nthreads = 1;
  o4.nthreads = 4;
  const std::size_t e1 = workspace_bytes(Workload::BuildJK, s.orb, o1);
  CHECK(e1 > 0);
  // the per-thread part scales with the threads, the call's fixed buffers (the J-engine's Hermite densities) not
  const drv::ThreadNeed n1 = drv::thread_need(Workload::BuildJK, s.orb, o1, {});
  CHECK(n1.shared > 0);
  CHECK(e1 == (n1.shared + n1.total) * sizeof(double));
  CHECK(workspace_bytes(Workload::BuildJK, s.orb, o4) ==
        (n1.shared + static_cast<std::size_t>(drv::resolve_threads(4)) * n1.total) * sizeof(double));
  CHECK_THROWS_AS(workspace_bytes(Workload::ThreeCenter, s.orb, o1), std::invalid_argument);  // aux required
  WorkspaceArgs a;
  a.deriv = 5;
  CHECK_THROWS_AS(workspace_bytes(Workload::AOValues, s.orb, o1, a), std::invalid_argument);
  a.deriv = -1;
  CHECK_THROWS_AS(workspace_bytes(Workload::AOValues, s.orb, o1, a), std::invalid_argument);
  // ao_values at deriv 4 (#48) is covered: an estimate, not an error, never below deriv 3
  a.deriv = 3;
  const std::size_t ao3 = workspace_bytes(Workload::AOValues, s.orb, o1, a);
  a.deriv = 4;
  std::size_t ao4 = 0;
  CHECK_NOTHROW(ao4 = workspace_bytes(Workload::AOValues, s.orb, o1, a));
  CHECK(ao4 >= ao3);
  CHECK(ao4 > 0);
  CHECK_THROWS_AS(workspace_bytes(static_cast<Workload>(99), s.orb, o1), std::invalid_argument);
}

TEST_CASE("workspace_bytes is at least the measured per-thread scratch") {
  for (const char* basis : {"def2-svp", "cc-pvtz"}) {
    const Setup s(basis);
    for (int nt : {1, 4}) {
      ExecOptions o, o1;
      o.nthreads = nt;
      o1.nthreads = 1;
      for (const Case& c : s.cases()) {
        const std::string what = std::string(basis) + " " + c.name + " nt=" + std::to_string(nt);
        CAPTURE(what);
        const std::size_t est = workspace_bytes(c.w, c.on(s.orb), o1, c.args);
        release_memory();
        (void)c.run(o);  // makes the thread states, then measured with peak tracking
        drv::detail::track_kept_states(true);
        (void)c.run(o);
        std::size_t untracked = 0;
        const Kept k = kept_tracked(&untracked);
        drv::detail::track_kept_states(false);
        CAPTURE(untracked);
        CHECK(k.states >= 1);  // at least the calling thread's state, kept from the first call
        CHECK(k.max_peak <= est);
      }
    }
    // ao_values (scratch of the calling thread)
    for (int deriv : {0, 1, 2, 3}) {
      WorkspaceArgs a;
      a.deriv = deriv;
      ExecOptions o1;
      o1.nthreads = 1;
      const std::size_t est = workspace_bytes(Workload::AOValues, s.orb, o1, a);
      release_memory();
      const std::size_t np = s.pts.size() / 3;
      Vec v(ao_ncomp(deriv) * np * s.n);
      ao_values(s.orb, np, s.pts.data(), deriv, v.data());
      drv::detail::track_kept_states(true);
      ao_values(s.orb, np, s.pts.data(), deriv, v.data());
      CHECK(kept().max_peak <= est);
      drv::detail::track_kept_states(false);
    }
    // engines: every block of the first shells
    WorkspaceArgs a;
    a.aux = &s.aux;
    ExecOptions o1;
    o1.nthreads = 1;
    const kernel::TrackPeaks track;  // the engines' arenas record their high-water marks
    Engine e(s.orb.angular());
    DerivEngine d(s.orb.angular());
    const std::size_t ns = std::min<std::size_t>(s.orb.nshell(), 10);
    for (std::size_t i = 0; i < ns; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        const ShellView A = s.orb.shell(i), B = s.orb.shell(j);
        (void)e.coulomb(A, B);
        (void)d.coulomb(A, B);
        for (std::size_t k = 0; k < s.aux.nshell(); k += 3) {
          (void)e.coulomb(A, B, s.aux.shell(k));
          (void)d.coulomb(A, B, s.aux.shell(k));
        }
        for (std::size_t k = 0; k <= i; ++k)
          for (std::size_t l = 0; l <= (k == i ? j : k); ++l) {
            (void)e.coulomb(A, B, s.orb.shell(k), s.orb.shell(l));
            (void)d.coulomb(A, B, s.orb.shell(k), s.orb.shell(l));
          }
      }
    CHECK(e.workspace_peak_bytes() > 0);
    CHECK(e.workspace_peak_bytes() <= workspace_bytes(Workload::Engine, s.orb, o1, a));
    CHECK(d.workspace_peak_bytes() <= workspace_bytes(Workload::DerivEngine, s.orb, o1, a));
    CHECK(e.workspace_bytes() >= e.workspace_peak_bytes() / 2);
  }
}

TEST_CASE("workspace_bytes_max: capped runs are memcmp-identical and stay within the cap") {
  const Setup s("cc-pvtz");
  ExecOptions o;
  o.nthreads = 8;
  for (const Case& c : s.cases()) {
    const std::string what = c.name;
    CAPTURE(what);
    release_memory();
    const Vec ref = c.run(o);
    ExecOptions o1 = o;
    o1.nthreads = 1;
    const std::size_t one = workspace_bytes(c.w, c.on(s.orb), o1, c.args);
    ExecOptions oc = o;
    oc.workspace_bytes_max = std::max(workspace_bytes(c.w, c.on(s.orb), o, c.args) / 4, one);  // two threads (1 without OpenMP)
    release_memory();
    const Vec capped = c.run(oc);
    const Kept k = kept();
    CHECK(agree(c, ref, capped));
    CHECK(k.states >= 1);
    CHECK(k.states <= 2);
    CHECK(k.sum <= oc.workspace_bytes_max);
    // one thread's need is the smallest cap that runs
    oc.workspace_bytes_max = one;
    release_memory();
    CHECK(agree(c, ref, c.run(oc)));
    CHECK(kept().sum <= oc.workspace_bytes_max);
    oc.workspace_bytes_max -= 8;
    try {
      (void)c.run(oc);
      FAIL("no workspace_limit_error");
    } catch (const workspace_limit_error& e) {
      CHECK(std::string(e.what()).find(c.name) != std::string::npos);
    }
    const std::bad_alloc* as_bad_alloc = nullptr;
    try {
      (void)c.run(oc);
    } catch (const std::bad_alloc& e) {
      as_bad_alloc = &e;
    }
    CHECK(as_bad_alloc != nullptr);
  }
}

TEST_CASE("workspace_bytes_max: DensityFitter keeps its budget around the nested three-centre driver") {
  const Setup s("cc-pvtz");
  ExecOptions o;
  o.nthreads = 8;
  FitOptions fu, fc;
  fu.exec = fc.exec = o;
  WorkspaceArgs a;
  a.aux = &s.aux;
  ExecOptions o1 = o;
  o1.nthreads = 1;
  fc.exec.workspace_bytes_max =
      std::max(workspace_bytes(Workload::ThreeCenter, s.orb, o, a) / 4, workspace_bytes(Workload::ThreeCenter, s.orb, o1, a));
  const DensityFitter u(s.aux, fu, 1), c(s.aux, fc, 1);
  release_memory();
  const Vec ref = u.b_tensor_packed(s.orb);
  release_memory();
  const Vec capped = c.b_tensor_packed(s.orb);
  CHECK(same(ref, capped));
  CHECK(kept().states <= 2);
  CHECK(kept().sum <= fc.exec.workspace_bytes_max);
  // all pairs, also as Q slices
  std::vector<ShellPair> pairs;
  for (std::uint32_t i = 0; i < s.orb.nshell(); ++i)
    for (std::uint32_t j = 0; j <= i; ++j) pairs.push_back({i, j});
  const std::size_t len = pair_blocks_size(s.orb, s.aux, pairs), naux = s.aux.nbf();
  Vec pu(len), pc(len);
  u.b_tensor_pairs(s.orb, pairs, pu.data());
  release_memory();
  c.b_tensor_pairs(s.orb, pairs, pc.data());
  CHECK(same(pu, pc));
  CHECK(kept().sum <= fc.exec.workspace_bytes_max);
  // Q slices: each thread also holds two batch buffers of at most 2^17 doubles and one pair block of naux
  const std::size_t q0 = naux / 3, q1 = naux / 2;
  Vec su(len / naux * (q1 - q0)), sc(su.size());
  u.b_tensor_pairs(s.orb, pairs, q0, q1, su.data());
  CHECK_THROWS_AS(c.b_tensor_pairs(s.orb, pairs, q0, q1, sc.data()), workspace_limit_error);
  std::size_t d = 0;
  for (std::size_t i = 0; i < s.orb.nshell(); ++i) d = std::max<std::size_t>(d, s.orb.shell(i).nfunc);
  WorkspaceArgs aq = a;
  aq.q_slice = true;
  const std::size_t one_q = workspace_bytes(Workload::ThreeCenter, s.orb, o1, aq);
  CHECK(one_q == workspace_bytes(Workload::ThreeCenter, s.orb, o1, a) + 4 * sizeof(double) * ((1u << 17) + d * d * naux));
  FitOptions fq = fu;
  fq.exec.workspace_bytes_max = std::max(workspace_bytes(Workload::ThreeCenter, s.orb, o, aq) / 4, one_q);
  const DensityFitter q(s.aux, fq, 1);
  release_memory();
  q.b_tensor_pairs(s.orb, pairs, q0, q1, sc.data());
  CHECK(same(su, sc));
  CHECK(kept().states <= 2);
}

TEST_CASE("workspace_bytes_max: after uncapped calls, a cap of exactly the estimate runs") {
  // kept thread states of uncapped calls hold doubled arenas and vector capacities; a capped call starts every thread
  // from a fresh state sized for the cap (R10 review: mo_eri threw here with the warm states)
  for (const char* basis : {"def2-svp", "cc-pvtz"}) {
    const Setup s(basis);
    for (int nt : {8, 2}) {
      ExecOptions o, o1;
      o.nthreads = nt;
      o1.nthreads = 1;
      for (const Case& c : s.cases()) {
        const std::string what = std::string(basis) + " " + c.name + " nt=" + std::to_string(nt);
        CAPTURE(what);
        release_memory();
        const Vec ref = c.run(o);
        for (const std::size_t cap : {workspace_bytes(c.w, c.on(s.orb), o, c.args), workspace_bytes(c.w, c.on(s.orb), o1, c.args)}) {
          (void)c.run(o);  // warm, uncapped
          ExecOptions oc = o;
          oc.workspace_bytes_max = cap;
          Vec capped;
          CHECK_NOTHROW(capped = c.run(oc));
          CHECK(agree(c, ref, capped));
          CHECK(kept_latest().states >= 1);
          CHECK(kept_within(cap));
          CHECK_NOTHROW(capped = c.run(oc));  // and again, with the states of the capped call
          CHECK(agree(c, ref, capped));
        }
      }
      // DensityFitter::b_tensor_packed and the Q-slice b_tensor_pairs
      WorkspaceArgs a, aq;
      a.aux = aq.aux = &s.aux;
      aq.q_slice = true;
      FitOptions fu, fc, fq;
      fu.exec = fc.exec = fq.exec = o;
      fc.exec.workspace_bytes_max = workspace_bytes(Workload::ThreeCenter, s.orb, o, a);
      fq.exec.workspace_bytes_max = workspace_bytes(Workload::ThreeCenter, s.orb, o, aq);
      const DensityFitter u(s.aux, fu, 1), c(s.aux, fc, 1), q(s.aux, fq, 1);
      const Vec ref = u.b_tensor_packed(s.orb);
      (void)u.b_tensor_packed(s.orb);
      Vec capped;
      CHECK_NOTHROW(capped = c.b_tensor_packed(s.orb));
      CHECK(same(ref, capped));
      std::vector<ShellPair> pairs;
      for (std::uint32_t i = 0; i < s.orb.nshell(); ++i)
        for (std::uint32_t j = 0; j <= i; ++j) pairs.push_back({i, j});
      const std::size_t len = pair_blocks_size(s.orb, s.aux, pairs), naux = s.aux.nbf(), q0 = naux / 4, q1 = naux / 2;
      Vec su(len / naux * (q1 - q0)), sc(su.size());
      u.b_tensor_pairs(s.orb, pairs, q0, q1, su.data());
      u.b_tensor_pairs(s.orb, pairs, q0, q1, sc.data());
      std::fill(sc.begin(), sc.end(), 0.0);
      CHECK_NOTHROW(q.b_tensor_pairs(s.orb, pairs, q0, q1, sc.data()));
      CHECK(same(su, sc));
    }
  }
}

TEST_CASE("workspace_bytes_max: every driver runs at exactly the estimate on random bases, threads 1, 3 and 16") {
  // R14 F5: pair_ws was neither reserved nor limited under a cap and grew by doubling, so what a thread held depended
  // on the order in which it met the shell pairs; calls capped at workspace_bytes() threw workspace_limit_error on bases
  // with many primitives and contractions. The estimate also took the maximum over drivers of the totals, not of the
  // parts. Caps: the estimate for the team, and for one thread with the whole team asked for.
  for (std::uint64_t seed : {3, 5, 8, 13, 16, 34}) {
    const testing::CappedDrivers d(seed);
    for (const testing::CappedCall& c : d.calls) {
      ExecOptions o;
      o.nthreads = 1;
      if (seed == 5) o.screening = Screening::off();
      Vec ref(c.nout), out(c.nout);
      c.run(ref.data(), o);
      for (int nt : {1, 3, 16})
        for (int nest : {nt, 1}) {
          const std::string what = "seed " + std::to_string(seed) + " " + c.name + " nt=" + std::to_string(nt) +
                                   " estimate for " + std::to_string(nest);
          CAPTURE(what);
          ExecOptions oc = o;
          oc.nthreads = nest;
          oc.workspace_bytes_max = workspace_bytes(c.w, *c.basis, oc, c.args);
          oc.nthreads = nt;
          CHECK_NOTHROW(c.run(out.data(), oc));
          CHECK(same(ref, out));
          CHECK(kept_within(oc.workspace_bytes_max));
        }
    }
  }
}

TEST_CASE("workspace_bytes_max: build_jk at exactly the estimate where the envelope hides the ket batches") {
  // Segmented s / p shells next to generally contracted or long shells of the same l (RM1 F1): the envelope basis of the
  // probe has none of the pairs kernel::coulomb_4c_tile takes, the call does.
  std::vector<std::pair<std::string, Basis>> cases;
  const auto diatomic = [](int Z, double r) {
    return std::vector<Atom>{testing::detail::atom_ang(Z, 0, 0, 0), testing::detail::atom_ang(1, 0, 0, r)};
  };
  cases.emplace_back("CuH cc-pVDZ", testing::load_basis(diatomic(29, 1.46), "cc-pvdz"));
  cases.emplace_back("HBr cc-pVTZ", testing::load_basis(diatomic(35, 1.41), "cc-pvtz"));
  for (unsigned seed = 0; seed < 9; ++seed) {
    std::mt19937_64 g(seed);
    const auto u = [&](double a, double b) { return a + (b - a) * (static_cast<double>(g() >> 11) * 0x1p-53); };
    const int lmax = static_cast<int>(seed % 3);
    std::vector<Shell> sh;
    for (int i = 0; i < 8; ++i) {
      Shell x;
      x.atom = i % 3;
      x.l = static_cast<int>(g() % static_cast<unsigned>(lmax + 1));
      x.ncontr = g() % 2 ? 1 : 1 + static_cast<int>(g() % 3);
      const int np = g() % 4 == 0 ? 8 + static_cast<int>(g() % 5) : 1 + static_cast<int>(g() % 4);
      for (int k = 0; k < np; ++k) x.exponents.push_back(std::exp(u(-2.0, 6.0)) * (1.0 + 1e-3 * k));
      for (int k = 0; k < np * x.ncontr; ++k) x.coefficients.push_back(u(0.1, 1.0));
      x.center = {1.5 * x.atom, 0.3 * x.atom, 0.0};
      sh.push_back(std::move(x));
    }
    cases.emplace_back("random " + std::to_string(seed), Basis(std::move(sh), Angular::Spherical));
  }
  for (const auto& [name, b] : cases) {
    CAPTURE(name);
    const bool small = name[0] == 'r';  // the molecules are slow (up to 20 primitives): one call each, for two densities
    const std::size_t n2 = b.nbf() * b.nbf();
    for (std::size_t nd = small ? 1 : 2; nd <= 2; ++nd) {
      const Vec D(nd * n2, 0.1);
      Vec J(nd * n2), K(nd * n2), J1, K1;
      for (int nt : small ? std::vector<int>{1, 3, 16} : std::vector<int>{16}) {
        CAPTURE(nd);
        CAPTURE(nt);
        ExecOptions o;
        o.nthreads = nt;
        WorkspaceArgs a;
        a.ndens = nd;
        o.workspace_bytes_max = workspace_bytes(Workload::BuildJK, b, o, a);
        if (small) CHECK_NOTHROW(build_jk(b, nd, D.data(), J.data(), nullptr, o));
        CHECK_NOTHROW(build_jk(b, nd, D.data(), J.data(), K.data(), o));
        if (nt == 1) J1 = J, K1 = K;
        if (small) CHECK(same(J1, J));
        if (small) CHECK(same(K1, K));
      }
    }
  }
}

TEST_CASE("workspace_bytes_max: many atoms, densities, charges and ranks run at exactly the estimate (grown probes)") {
  // Counts beyond those of the probes. HS-CH2-CH2-OH with the sulfur last: the largest auxiliary shells sit on an atom that
  // the short lists below leave out.
  using testing::detail::atom_ang;
  const std::vector<Atom> at{atom_ang(1, -0.9, 0.55, 0), atom_ang(8, 0, 0, 0), atom_ang(6, 1.26, 0.87, 0),
                             atom_ang(1, 1.26, 1.47, 0.89), atom_ang(1, 1.26, 1.47, -0.89), atom_ang(6, 2.52, 0, 0),
                             atom_ang(1, 2.52, -0.6, 0.89), atom_ang(1, 2.52, -0.6, -0.89), atom_ang(1, 4.9, 0.4, 0.1),
                             atom_ang(16, 3.98, 1.0, 0)};
  const Basis orb = testing::load_basis(at, "def2-svp"), aux = testing::load_basis(at, "def2-universal-jkfit");
  const std::size_t n = orb.nbf(), m = aux.nbf(), na = at.size();
  const auto fill = [](std::size_t len) {
    Vec v(len);
    for (std::size_t i = 0; i < len; ++i) v[i] = 0.02 * static_cast<double>((i * 7) % 13) - 0.11;
    return v;
  };
  const Vec D = fill(n * n), c = fill(45 * m), A = fill(64 * n), C = fill(64 * m);
  std::vector<int> all, light{0}, qa;
  std::vector<PointCharge> q;
  for (std::size_t k = 0; k < na; ++k) {
    all.push_back(static_cast<int>(k));
    qa.push_back(static_cast<int>(k));
    q.push_back({static_cast<double>(at[k].Z), at[k].position});
  }
  for (int k = 0; k < 150; ++k) {  // fixed charges
    qa.push_back(-1);
    q.push_back({0.1, {3.0 * (k % 10), 6.0 + (k / 10) % 5, 5.0 + k / 50}});
  }
  struct Call {
    std::string name;
    Workload w;
    const Basis* b;
    WorkspaceArgs a;
    std::size_t nout;
    std::function<void(double*, const ExecOptions&)> run;
  };
  std::vector<Call> calls;
  for (const std::vector<int>* list : {&light, &all}) {
    const std::size_t U = list->size();
    WorkspaceArgs a, ax;
    a.natoms = ax.natoms = U;
    ax.aux = &aux;
    for (std::size_t nd : {std::size_t{1}, std::size_t{45}}) {
      a.ndens = ax.ndens = nd;
      const std::string s = " U" + std::to_string(U) + " nd" + std::to_string(nd);
      calls.push_back({"2c" + s, Workload::CoulombDerivAtoms, &aux, a, nd * U * 3 * m,
                       [&, list, nd](double* o, const ExecOptions& x) { coulomb_2c_deriv_atoms(aux, nd, c.data(), *list, o, x); }});
      calls.push_back({"3c coefficients" + s, Workload::CoulombDerivAtoms, &orb, ax, nd * U * 3 * n * n, [&, list, nd](double* o, const ExecOptions& x) {
                         coulomb_3c_deriv_atoms_coefficients(orb, aux, nd, c.data(), *list, o, x);
                       }});
    }
    a.ndens = q.size();
    calls.push_back({"pnucp" + std::to_string(U), Workload::NuclearDerivAtoms, &orb, a, U * 3 * n * n,
                     [&, list](double* o, const ExecOptions& x) { pnucp_deriv_atoms(orb, q, qa, *list, o, x); }});
  }
  WorkspaceArgs a;
  a.natoms = na;
  a.ndens = q.size();
  calls.push_back({"pnucp_gradient", Workload::NuclearDerivAtoms, &orb, a, 3 * na, [&](double* o, const ExecOptions& x) {
                     pnucp_gradient(orb, q, D.data(), qa, static_cast<int>(na), o, x);
                   }});
  a.aux = &aux;
  a.ndens = 64;
  calls.push_back({"lowrank 64", Workload::HessianGeneral, &orb, a, 9 * na * na, [&](double* o, const ExecOptions& x) {
                     coulomb_3c_hessian_lowrank(orb, aux, A.data(), A.data(), C.data(), 64, static_cast<int>(na), o, x);
                   }});
  for (const Call& k : calls) {
    CAPTURE(k.name);
    ExecOptions o;
    o.nthreads = 1;
    Vec ref(k.nout), out(k.nout);
    k.run(ref.data(), o);
    for (int nt : {3}) {
      ExecOptions oc = o;
      oc.nthreads = nt;
      oc.workspace_bytes_max = workspace_bytes(k.w, *k.b, oc, k.a);
      CHECK_NOTHROW(k.run(out.data(), oc));
      CHECK(same(ref, out));
      CHECK(kept_within(oc.workspace_bytes_max));
    }
  }
}

namespace {
Shell even_shell(int l, int nprim, int ncontr, int atom) {
  Shell x;
  x.l = l;
  x.ncontr = ncontr;
  x.atom = atom;
  x.center = {1e-4 * atom, 2e-4 * atom * atom, 0.0};
  for (int p = 0; p < nprim; ++p) x.exponents.push_back(0.5 * std::pow(2.1, p));
  x.coefficients.assign(static_cast<std::size_t>(nprim * ncontr), 1.0);
  return x;
}
}  // namespace

TEST_CASE("workspace estimate: the probed peak of the largest pairs bounds pairs of fewer primitives (4c derivatives)") {
  // coulomb_4c takes the bra or the ket as the outer pair, by cost: (d d|d d) of 2 2 1 2 primitives held 37114 doubles
  // more than of 2 2 2 2
  for (int la : {0, 1, 2})
    for (int lc : {1, 2})
      for (unsigned mask : {1u, 4u, 3u, 12u, 7u}) {
        std::size_t top = 0;
        for (int bits = 15; bits >= 0; --bits) {  // 15: all shells with 3 primitives, the probe; then fewer
          std::vector<Shell> v;
          const int l[4] = {la, 2, lc, 2};
          for (int i = 0; i < 4; ++i) v.push_back(even_shell(l[i], (bits >> i) & 1 ? 3 : 1, 2, i));
          const Basis b(v, Angular::Spherical);
          const drv::ctr::Shells O(b);
          kernel::Workspace w0, w;
          const unsigned need = kernel::kPairNeedA | kernel::kPairNeedB;
          const auto P = kernel::make_deriv_pair(O.v[0], O.v[1], O.ang, need, w0);
          const auto Q = kernel::make_deriv_pair(O.v[2], O.v[3], O.ang, need, w0);
          Vec out(9 * O.dim[0] * O.dim[1] * O.dim[2] * O.dim[3]);
          if (bits == 15) {
            w.set_tracking(true);
          } else {
            w.set_limit(top);
            w.reserve(top);
          }
          CAPTURE(la);
          CAPTURE(lc);
          CAPTURE(mask);
          CAPTURE(bits);
          CHECK_NOTHROW(kernel::coulomb_4c_deriv(P, Q, 0.0, mask, w, out.data()));
          if (bits == 15) top = w.peak();
        }
      }
}

TEST_CASE("workspace estimate: the probed peak of the largest pair bounds every batch of auxiliary shells (3c)") {
  // batches are filled up to a lane budget, so the largest one depends on the pair's primitives and on the selection
  for (int l : {0, 1, 3})
    for (int lc : {0, 1, 2, 4}) {
      std::vector<Shell> as;
      for (int i = 0; i < 150; ++i) as.push_back(even_shell(lc, 1 + (i * 7) % 4, 1, i));
      const Basis ax(as, Angular::Spherical);
      const drv::ctr::Shells X(ax);
      kernel::Workspace wa;
      std::vector<kernel::ShellPairData> one;
      for (std::size_t i = 0; i < X.size(); ++i) one.push_back(kernel::make_one_centre_data(X.v[i], X.ang, wa));
      std::size_t top[2] = {0, 0};
      for (int np = 6; np >= 1; --np)
        for (int mode : {0, 1}) {
          const Basis b({even_shell(l, np, 1, 0), even_shell(1, np, 1, 1)}, Angular::Spherical);
          const drv::ctr::Shells O(b);
          kernel::Workspace w0, w;
          const auto P = kernel::make_shell_pair_data(O.v[0], O.v[1], O.ang, w0);
          std::vector<const kernel::ShellPairData*> cs;
          std::vector<std::size_t> off;
          std::size_t nc = 0;
          for (std::size_t i = 0; i < one.size(); ++i) {
            if (np < 6 && i % static_cast<std::size_t>(np + 2) == 0) continue;
            cs.push_back(&one[i]);
            off.push_back(nc);
            nc += X.dim[i];
          }
          const std::size_t nr = static_cast<std::size_t>(P.nrows), nh = static_cast<std::size_t>(P.nprim * P.nherm);
          const Vec dh(nh, 1.0), dp(nr, 1.0);
          Vec out(nr * nc);
          if (np == 6) {
            w.set_tracking(true);
          } else {
            w.set_limit(top[mode]);
            w.reserve(top[mode]);
          }
          CAPTURE(l);
          CAPTURE(lc);
          CAPTURE(np);
          CAPTURE(mode);
          if (mode == 0)
            CHECK_NOTHROW(kernel::coulomb_3c(P, cs, off.data(), nc, 0.0, w, out.data()));
          else
            CHECK_NOTHROW(kernel::coulomb_3c_jdens(P, 1, dh.data(), nh, dp.data(), cs, off.data(), nc, 0.0, w, out.data()));
          if (np == 6) top[mode] = w.peak();
        }
    }
}

TEST_CASE("workspace_bytes_max: capped calls of different drivers in sequence (process-wide budget ids)") {
  // XREV2_W10 F1: the budget id came from a static counter inside the WorkspaceBudget constructor template, i.e. one
  // counter per driver (per `need` type): the first capped call of every driver got id 1 and kept the thread state of
  // an earlier capped call of another driver, so contract_point_potential capped at exactly its estimate threw
  // workspace_limit_error after a capped build_jk (build_jk's blk vector was over its share). Reproducer
  // scratch/w52-xrev2/repro/budget_id.cpp (C6H5F / def2-SVP, any thread count).
  {
    ExecOptions o;
    o.nthreads = 1;
    o.workspace_bytes_max = std::size_t{1} << 30;
    std::uint64_t id1 = 0, id2 = 0;
    {
      const drv::WorkspaceBudget b(o, "test a", [] { return drv::ThreadNeed{1024, 512, 0}; });
      REQUIRE(drv::detail::current_budget() != nullptr);
      id1 = drv::detail::current_budget()->id;
    }
    {
      const drv::WorkspaceBudget b(o, "test b", [] { return drv::ThreadNeed{2048, 1024, 0}; });  // another need type
      REQUIRE(drv::detail::current_budget() != nullptr);
      id2 = drv::detail::current_budget()->id;
    }
    CHECK(id1 != 0);
    CHECK(id2 != 0);
    CHECK(id1 != id2);
  }
  std::vector<Atom> mol;
  const double ang = 1.0 / 0.52917721092;
  for (int k = 0; k < 6; ++k) {
    const double t = k * 3.14159265358979323846 / 3.0 + 0.01 * k;
    mol.push_back(Atom{6, {1.397 * std::cos(t) * ang, 1.397 * std::sin(t) * ang, 0.02 * k * ang}});
    mol.push_back(Atom{k == 2 ? 9 : 1, {2.481 * std::cos(t) * ang, 2.481 * std::sin(t) * ang, 0.0}});
  }
  const Basis bs = testing::load_basis(mol, "def2-svp");
  const std::size_t n = bs.nbf(), n2 = n * n, npt = 300;
  Vec D(n2);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 0.1 / (1.0 + double(i > j ? i - j : j - i)) + (i == j ? 0.5 : 0.0);
  Vec pts;
  for (std::size_t i = 0; i < npt; ++i) {
    const double t = 0.37 * double(i), r = 0.3 + 0.02 * double(i);
    pts.insert(pts.end(), {r * std::cos(t), r * std::sin(t), 0.5 * std::sin(1.3 * t)});
  }
  Vec F2(2 * npt * n);
  for (std::size_t i = 0; i < F2.size(); ++i) F2[i] = std::sin(0.1 * double(i));
  for (int nt : {1, 3}) {
    CAPTURE(nt);
    ExecOptions o;
    o.nthreads = nt;
    WorkspaceArgs wp;
    wp.ndens = 2;
    const std::size_t ep = workspace_bytes(Workload::PointPotential, bs, o, wp);
    const std::size_t ej = workspace_bytes(Workload::BuildJK, bs, o, {});
    ExecOptions ojk = o, opp = o;
    ojk.workspace_bytes_max = ej;
    opp.workspace_bytes_max = ep;
    Vec ref(F2.size()), G(F2.size()), JK(2 * n2), JKref(2 * n2);
    contract_point_potential(bs, npt, pts.data(), 2, F2.data(), ref.data(), o);
    build_jk(bs, 1, D.data(), JKref.data(), JKref.data() + n2, o);
    for (bool uncapped_between : {false, true}) {
      CAPTURE(uncapped_between);
      release_memory();
      CHECK_NOTHROW(build_jk(bs, 1, D.data(), JK.data(), JK.data() + n2, ojk));
      CHECK(same(JK, JKref));
      if (uncapped_between) build_jk(bs, 1, D.data(), JK.data(), JK.data() + n2, o);
      std::fill(G.begin(), G.end(), 0.0);
      CHECK_NOTHROW(contract_point_potential(bs, npt, pts.data(), 2, F2.data(), G.data(), opp));
      CHECK(same(G, ref));
      CHECK_NOTHROW(build_jk(bs, 1, D.data(), JK.data(), JK.data() + n2, ojk));  // and back
      CHECK(same(JK, JKref));
    }
  }
}

TEST_CASE("workspace_bytes_max: a refused call leaves its output untouched") {
  const Setup s("def2-svp");
  ExecOptions o, o1;
  o.nthreads = 4;
  o1.nthreads = 1;
  auto refused = [&](Workload w, const WorkspaceArgs& args) {
    ExecOptions oc = o;
    oc.workspace_bytes_max = workspace_bytes(w, s.orb, o1, args) - 8;
    return oc;
  };
  const double mark = 12345.678;
  auto untouched = [&](const Vec& v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [&](double x) { return x == mark; });
  };
  // mo_eri
  WorkspaceArgs wm;
  wm.nmo = {s.nmo, s.nmo, s.nmo, s.nmo};
  const MOCoefficients m{s.nmo, s.C};
  Vec out(s.nmo * s.nmo * s.nmo * s.nmo, mark);
  CHECK_THROWS_AS(mo_eri(s.orb, m, m, m, m, out, refused(Workload::MoEri, wm)), workspace_limit_error);
  CHECK(untouched(out));
  // coulomb_4c_hessian
  const double cj = 0.5, ck = -0.25;
  const std::size_t n3 = 3 * s.at.size();
  Vec h(n3 * n3, mark);
  CHECK_THROWS_AS(coulomb_4c_hessian(s.orb, 1, s.D.data(), s.D.data(), &cj, &ck, static_cast<int>(s.at.size()), h.data(),
                                     refused(Workload::Coulomb4cHessian, {})),
                  workspace_limit_error);
  CHECK(untouched(h));
  // contract_point_potential_gradient
  WorkspaceArgs wg;
  wg.gradient = true;
  Vec bg(n3, mark), pg(s.pts.size(), mark);
  CHECK_THROWS_AS(
      contract_point_potential_gradient(s.orb, s.pts, s.F, s.F, bg, pg, refused(Workload::PointPotential, wg)),
      workspace_limit_error);
  CHECK(untouched(bg));
  CHECK(untouched(pg));
  // build_jk
  Vec J(s.n * s.n, mark), K(s.n * s.n, mark);
  CHECK_THROWS_AS(build_jk(s.orb, 1, s.D.data(), J.data(), K.data(), refused(Workload::BuildJK, {})),
                  workspace_limit_error);
  CHECK(untouched(J));
  CHECK(untouched(K));
}

TEST_CASE("workspace_bytes_max: per-atom derivative, general Hessian and multipole_hessian drivers (#45, #49-#51, i51b)") {
  const Setup s("def2-svp");
  ExecOptions o, o1;
  o.nthreads = 4;
  o1.nthreads = 1;
  const std::size_t natom = s.at.size();
  // the estimate: fixed per-call part once, the per-thread part per thread
  for (const Case& c : s.cases()) {
    const std::string name = c.name;
    if (name.find("deriv_atoms") == std::string::npos && name.find("hessian") == std::string::npos &&
        name != "coulomb_4c_deriv_jk")
      continue;
    CAPTURE(name);
    const std::size_t e1 = workspace_bytes(c.w, c.on(s.orb), o1, c.args), e4 = workspace_bytes(c.w, c.on(s.orb), o, c.args);
    const std::size_t nt = static_cast<std::size_t>(drv::resolve_threads(4));
    CHECK(e1 > 0);
    CHECK(e4 >= e1);
    CHECK((e4 - e1) % (nt - 1 == 0 ? 1 : nt - 1) == 0);
    CHECK(e4 - e1 <= (nt - 1) * e1);  // at most nt copies of everything: the shared part is not multiplied
  }
  // a refused call leaves its output untouched (the budget is made before the output is filled or written)
  const double mark = 12345.678;
  auto refuse = [&](Workload w, const WorkspaceArgs& a, const Basis& b) {
    ExecOptions oc = o;
    oc.workspace_bytes_max = workspace_bytes(w, b, o1, a) - 8;
    return oc;
  };
  auto untouched = [&](const Vec& v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [&](double x) { return x == mark; });
  };
  const std::vector<int>& at = s.atom_list;
  const std::size_t n = s.n, m = s.aux.nbf();
  WorkspaceArgs wat, wca, wmo, wh, wmp;
  wat.natoms = wca.natoms = wmo.natoms = wh.natoms = wmp.natoms = natom;
  wca.aux = wmo.aux = wh.aux = &s.aux;
  wmo.nmo = {s.nmo, s.nmo, 0, 0};
  wat.order = wmp.order = 2;
  {
    Vec out(at.size() * 3 * n * n, mark);
    CHECK_THROWS_AS(nuclear_deriv_atoms(s.orb, s.charges, {}, at, out.data(), refuse(Workload::NuclearDerivAtoms, wat, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(out));
    CHECK_THROWS_AS(pnucp_deriv_atoms(s.orb, s.charges, {}, at, out.data(), refuse(Workload::NuclearDerivAtoms, wat, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(out));
  }
  {
    Vec out(at.size() * 3 * m, mark);
    CHECK_THROWS_AS(coulomb_3c_deriv_atoms_density(s.orb, s.aux, 1, s.D.data(), at, out.data(),
                                                    refuse(Workload::CoulombDerivAtoms, wca, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(out));
  }
  {
    Vec J(at.size() * 3 * n * n, mark), K(J.size(), mark);
    WorkspaceArgs a;
    a.natoms = natom;
    CHECK_THROWS_AS(coulomb_4c_deriv_jk(s.orb, 1, s.D.data(), at, J.data(), K.data(), refuse(Workload::Coulomb4cDerivJK, a, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(J));
    CHECK(untouched(K));
  }
  {
    const std::size_t n3 = 3 * natom;
    Vec h(n3 * n3, mark);
    CHECK_THROWS_AS(coulomb_3c_hessian_general(s.orb, s.aux, s.Gamma.data(), static_cast<int>(natom), h.data(),
                                                refuse(Workload::HessianGeneral, wh, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(h));
    Vec mp(6 * n3 * n3, mark);
    CHECK_THROWS_AS(multipole_hessian(s.orb, {0.1, 0.2, 0.3}, 2, s.D.data(), static_cast<int>(natom), mp.data(),
                                      refuse(Workload::MultipoleHessian, wmp, s.orb)),
                    workspace_limit_error);
    CHECK(untouched(mp));
  }
  // the batching drivers: a cap of the estimate (smallest batch) and a cap with room give the same bytes as no cap, and a
  // 4c derivative J/K accumulation window of one slot changes no bit
  {
    ExecOptions u = o;
    const Vec ref = coulomb_3c_deriv_atoms_density(s.orb, s.aux, s.D, at, u);
    for (std::size_t cap : {workspace_bytes(Workload::CoulombDerivAtoms, s.orb, o1, wca),
                            workspace_bytes(Workload::CoulombDerivAtoms, s.orb, o, wca) * 3}) {
      ExecOptions oc = o;
      oc.workspace_bytes_max = cap;
      CHECK(same(ref, coulomb_3c_deriv_atoms_density(s.orb, s.aux, s.D, at, oc)));
    }
    JKResult r0 = coulomb_4c_deriv_jk(s.orb, s.D, at, true, true, u);
    ExecOptions oc = o;
    WorkspaceArgs a4;
    a4.natoms = natom;
    oc.workspace_bytes_max = workspace_bytes(Workload::Coulomb4cDerivJK, s.orb, o1, a4);
    JKResult r1 = coulomb_4c_deriv_jk(s.orb, s.D, at, true, true, oc);
    CHECK(same(r0.J, r1.J));
    CHECK(same(r0.K, r1.K));
  }
}

TEST_CASE("workspace_bytes_max: i51b mo/half batches depend on the cap, not on the thread count") {
  const Setup s("def2-svp");
  ExecOptions o1, o4;
  o1.nthreads = 1;
  o4.nthreads = 4;
  for (const Case& c : s.cases()) {
    const std::string name = c.name;
    if (name != "coulomb_3c_deriv_atoms_mo" && name != "coulomb_3c_deriv_atoms_half") continue;
    CAPTURE(name);
    const std::size_t e1 = workspace_bytes(c.w, c.on(s.orb), o1, c.args), e4 = workspace_bytes(c.w, c.on(s.orb), o4, c.args);
    for (double f : {0.0, 0.1, 0.5, 1.0, 3.0}) {
      const std::size_t cap = e1 + static_cast<std::size_t>(f * static_cast<double>(std::max(e4 - e1, e1)));
      CAPTURE(cap);
      Vec first;
      for (int nt : {1, 2, 4}) {
        ExecOptions oc;
        oc.nthreads = nt;
        oc.workspace_bytes_max = cap;
        release_memory();
        const Vec v = c.run(oc);
        if (first.empty()) first = v;
        else CHECK(same(first, v));  // the same bytes at any thread count
      }
    }
  }
}

TEST_CASE("workspace_bytes_max: batched drivers give the same bytes for any environment and thread count") {
  const Setup s("def2-svp");
  ExecOptions o1;
  o1.nthreads = 1;
#ifdef _OPENMP
  const int saved = omp_get_max_threads();
  const std::vector<int> envs{4, 16, 48};
#else
  const std::vector<int> envs{1};
#endif
  const int nmax = 64;
  for (const Case& c : s.cases()) {
    const std::string name = c.name;
    if (name != "coulomb_3c_deriv_atoms_mo" && name != "coulomb_3c_deriv_atoms_half" &&
        name != "coulomb_3c_deriv_atoms_density" && name != "coulomb_4c_deriv_jk")
      continue;
    CAPTURE(name);
    const std::size_t e1 = workspace_bytes(c.w, c.on(s.orb), o1, c.args);
    for (double f : {0.5, 2.0, 6.0}) {
      const std::size_t cap = e1 + static_cast<std::size_t>(f * static_cast<double>(e1));
      CAPTURE(cap);
      Vec first;
      for ([[maybe_unused]] int env : envs)
        for (int nt : {0, 1, nmax}) {
#ifdef _OPENMP
          omp_set_num_threads(env);
#endif
          ExecOptions oc;
          oc.nthreads = nt;
          oc.workspace_bytes_max = cap;
          const Vec v = c.run(oc);
          if (first.empty()) first = v;
          else CHECK(same(first, v));
        }
    }
  }
#ifdef _OPENMP
  omp_set_num_threads(saved);
#endif
}

TEST_CASE("workspace_bytes: argument checks of the per-atom workloads (overflow, ndens, order)") {
  const Setup s("def2-svp");
  ExecOptions o;
  o.nthreads = 2;
  const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2;
  for (Workload w : {Workload::NuclearDerivAtoms, Workload::CoulombDerivAtoms, Workload::CoulombDerivAtomsMo, Workload::Coulomb4cDerivJK,
                     Workload::HessianGeneral, Workload::MultipoleHessian}) {
    CAPTURE(static_cast<int>(w));
    WorkspaceArgs a;
    a.aux = &s.aux;
    a.natoms = 1;
    const std::size_t one = workspace_bytes(w, s.orb, o, a);
    a.natoms = 100;
    const std::size_t hundred = workspace_bytes(w, s.orb, o, a);
    CHECK(hundred >= one);
    // overflow: an error, never a small number (the MO form's need is bounded by nbf, whatever natoms is)
    a.natoms = huge;
    if (w == Workload::CoulombDerivAtomsMo) a.nmo = {0, 1, 0, 0};
    if (w != Workload::CoulombDerivAtomsMo) CHECK_THROWS_AS(workspace_bytes(w, s.orb, o, a), std::length_error);
    a.natoms = std::numeric_limits<std::size_t>::max();
    if (w != Workload::CoulombDerivAtomsMo) CHECK_THROWS_AS(workspace_bytes(w, s.orb, o, a), std::length_error);
    a.natoms = 4;
    a.ndens = huge;  // the probes never scale with ndens: this must return (or report overflow) at once
    try {
      (void)workspace_bytes(w, s.orb, o, a);
    } catch (const std::length_error&) {
    }
    a.ndens = 1;
    a.natoms = 4;
    a.nmo = {huge, huge, 0, 0};  // nmo too: never a small number
    if (w == Workload::CoulombDerivAtomsMo) CHECK_THROWS_AS(workspace_bytes(w, s.orb, o, a), std::length_error);
    a.nmo = {0, 0, 0, 0};
    a.order = 5;
    CHECK_THROWS_AS(workspace_bytes(w, s.orb, o, a), std::invalid_argument);
    a.order = -3;
    CHECK_THROWS_AS(workspace_bytes(w, s.orb, o, a), std::invalid_argument);
  }
  // the estimate grows with ndens
  WorkspaceArgs a;
  a.aux = &s.aux;
  a.natoms = 3;
  a.ndens = 3;
  const std::size_t d3 = workspace_bytes(Workload::CoulombDerivAtoms, s.orb, o, a);
  a.ndens = 6;
  const std::size_t d6 = workspace_bytes(Workload::CoulombDerivAtoms, s.orb, o, a);
  a.ndens = 1;
  const std::size_t d1 = workspace_bytes(Workload::CoulombDerivAtoms, s.orb, o, a);
  CHECK(d6 > d3);
  CHECK(d3 > d1);
}

TEST_CASE("workspace_bytes_max: retained_bytes and the C ABI") {
  const Setup s("def2-svp");
  ExecOptions o;
  o.nthreads = 4;
  release_memory();
  (void)coulomb_3c(s.orb, s.aux, o);
  int64_t r = -1;
  REQUIRE(bite_retained_bytes(&r) == BITE_OK);
  CHECK(r > 0);
  CHECK(static_cast<std::size_t>(r) == retained_bytes());
  CHECK(bite_retained_bytes(nullptr) == BITE_ERR_INVALID_ARGUMENT);
  release_memory();
  REQUIRE(bite_retained_bytes(&r) == BITE_OK);
  CHECK(r == 0);

  // C handles of the C++ bases
  auto make = [](const Basis& b, bite_basis** h) {
    std::vector<int> l, np, nc;
    Vec ctr, ex, co;
    for (const Shell& sh : b.input_shells()) {
      l.push_back(sh.l);
      np.push_back(static_cast<int>(sh.exponents.size()));
      nc.push_back(sh.ncontr);
      ctr.insert(ctr.end(), sh.center.begin(), sh.center.end());
      ex.insert(ex.end(), sh.exponents.begin(), sh.exponents.end());
      co.insert(co.end(), sh.coefficients.begin(), sh.coefficients.end());
    }
    return bite_basis_create(h, static_cast<int64_t>(l.size()), l.data(), ctr.data(), np.data(), nc.data(), ex.data(),
                             static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()),
                             b.angular() == Angular::Spherical, static_cast<int>(b.normalization()));
  };
  bite_basis *orb = nullptr, *aux = nullptr;
  REQUIRE(make(s.orb, &orb) == BITE_OK);
  REQUIRE(make(s.aux, &aux) == BITE_OK);
  bite_exec_options c;
  bite_exec_options_init(&c);
  c.nthreads = 4;
  WorkspaceArgs a;
  a.aux = &s.aux;
  int64_t est = 0;
  REQUIRE(bite_workspace_bytes(BITE_WORKLOAD_THREE_CENTER, orb, aux, &c, 1, 0, 0, nullptr, &est) == BITE_OK);
  CHECK(static_cast<std::size_t>(est) == workspace_bytes(Workload::ThreeCenter, s.orb, o, a));
  int64_t other = 0;
  CHECK(bite_workspace_bytes(BITE_WORKLOAD_THREE_CENTER, orb, nullptr, &c, 1, 0, 0, nullptr, &other) ==
        BITE_ERR_INVALID_ARGUMENT);
  CHECK(bite_workspace_bytes(BITE_WORKLOAD_MO_ERI, orb, nullptr, &c, 1, 0, 0, nullptr, &other) ==
        BITE_ERR_INVALID_ARGUMENT);
  const int64_t nmo[4] = {3, 3, 2, 2};
  CHECK(bite_workspace_bytes(BITE_WORKLOAD_MO_ERI, orb, nullptr, &c, 1, 0, 0, nmo, &other) == BITE_OK);
  CHECK(other > 0);
  CHECK(bite_workspace_bytes(42, orb, nullptr, &c, 1, 0, 0, nullptr, &other) == BITE_ERR_INVALID_ARGUMENT);
  {  // the per-atom derivative drivers, the general Hessians and multipole_hessian (Q22)
    WorkspaceArgs wa;
    wa.natoms = 3;
    wa.order = 2;
    int64_t ea = 0;
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_MULTIPOLE_HESSIAN, orb, nullptr, &c, 1, 3, 2, nullptr, &ea) == BITE_OK);
    CHECK(static_cast<std::size_t>(ea) == workspace_bytes(Workload::MultipoleHessian, s.orb, o, wa));
    wa.aux = &s.aux;
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_COULOMB_4C_DERIV_JK, orb, aux, &c, 1, 3, 0, nullptr, &ea) == BITE_OK);
    CHECK(static_cast<std::size_t>(ea) == workspace_bytes(Workload::Coulomb4cDerivJK, s.orb, o, wa));
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_COULOMB_DERIV_ATOMS_MO, orb, aux, &c, 1, 3, 0, nullptr, &ea) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_MO_ERI, orb, nullptr, &c, 1, 3, 0, nullptr, &ea) == BITE_ERR_INVALID_ARGUMENT);
    // the bases made here carry no atoms: the Hessian / MO probes need them (invalid argument, not a crash)
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_HESSIAN_GENERAL, orb, aux, &c, 1, 3, 0, nullptr, &ea) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS, orb, nullptr, &c, 1, 3, 2, nullptr, nullptr) ==
          BITE_ERR_INVALID_ARGUMENT);
    // overflow, huge ndens and an order outside 0..4 are errors (the bytes are left alone)
    int64_t keep = -77;
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_MULTIPOLE_HESSIAN, orb, nullptr, &c, 1, INT64_MAX, 2, nullptr, &keep) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(keep == -77);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS, orb, nullptr, &c, 1, INT64_MAX, 2, nullptr, &keep) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(keep == -77);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_COULOMB_4C_DERIV_JK, orb, aux, &c, INT64_MAX, 3, 0, nullptr, &keep) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(keep == -77);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS, orb, nullptr, &c, 1, 3, 5, nullptr, &keep) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS, orb, nullptr, &c, 1, 3, -1, nullptr, &keep) ==
          BITE_ERR_INVALID_ARGUMENT);
    CHECK(keep == -77);
    CHECK(bite_workspace_bytes_atoms(BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS, orb, nullptr, &c, 1, 3, 4, nullptr, &keep) == BITE_OK);
    CHECK(keep > 0);
  }

  const std::size_t len = coulomb_3c(s.orb, s.aux, o).size();
  Vec ref(len), out(len);
  REQUIRE(bite_coulomb_3c(orb, aux, ref.data(), static_cast<int64_t>(len), &c) == BITE_OK);
  ExecOptions o1 = o;
  o1.nthreads = 1;
  // the cap of the C calls: bite_set_workspace_bytes_max (thread-local; bite_exec_options is unchanged)
  const int64_t cap = std::max<int64_t>(est / 4, static_cast<int64_t>(workspace_bytes(Workload::ThreeCenter, s.orb, o1, a)));
  REQUIRE(bite_set_workspace_bytes_max(cap) == BITE_OK);
  int64_t got = 0;
  REQUIRE(bite_get_workspace_bytes_max(&got) == BITE_OK);
  CHECK(got == cap);
  CHECK(bite_get_workspace_bytes_max(nullptr) == BITE_ERR_INVALID_ARGUMENT);
  release_memory();
  REQUIRE(bite_coulomb_3c(orb, aux, out.data(), static_cast<int64_t>(len), &c) == BITE_OK);
  CHECK(same(ref, out));
  CHECK(kept().sum <= static_cast<std::size_t>(cap));
  release_memory();
  REQUIRE(bite_coulomb_3c(orb, aux, out.data(), static_cast<int64_t>(len), nullptr) == BITE_OK);  // NULL options too
  CHECK(kept().sum <= static_cast<std::size_t>(cap));
  REQUIRE(bite_set_workspace_bytes_max(64) == BITE_OK);
  CHECK(bite_coulomb_3c(orb, aux, out.data(), static_cast<int64_t>(len), &c) == BITE_ERR_OUT_OF_MEMORY);
  CHECK(std::string(bite_last_error()).find("workspace_bytes_max") != std::string::npos);
  CHECK(bite_set_workspace_bytes_max(-1) == BITE_ERR_INVALID_ARGUMENT);
  REQUIRE(bite_get_workspace_bytes_max(&got) == BITE_OK);
  CHECK(got == 64);
  REQUIRE(bite_set_workspace_bytes_max(0) == BITE_OK);
  REQUIRE(bite_coulomb_3c(orb, aux, out.data(), static_cast<int64_t>(len), &c) == BITE_OK);
  CHECK(same(ref, out));
  int64_t est_q = 0;
  REQUIRE(bite_workspace_bytes(BITE_WORKLOAD_B_TENSOR_Q_SLICE, orb, aux, &c, 1, 0, 0, nullptr, &est_q) == BITE_OK);
  WorkspaceArgs aq = a;
  aq.q_slice = true;
  CHECK(static_cast<std::size_t>(est_q) == workspace_bytes(Workload::ThreeCenter, s.orb, o, aq));
  CHECK(est_q > est);

  bite_engine* e = nullptr;
  REQUIRE(bite_engine_create(&e, 1) == BITE_OK);
  int64_t held = -1, peak = -1;
  REQUIRE(bite_engine_workspace_bytes(e, &held, &peak) == BITE_OK);
  CHECK(peak == 0);
  Vec blk(1 << 16);
  int64_t nw = 0;
  const int64_t last = static_cast<int64_t>(s.orb.nshell()) - 1;
  REQUIRE(bite_engine_coulomb_4c(e, orb, last, orb, last, orb, 0, orb, last, 0.0, blk.data(),
                                 static_cast<int64_t>(blk.size()), &nw) == BITE_OK);
  REQUIRE(bite_engine_workspace_bytes(e, &held, nullptr) == BITE_OK);
  REQUIRE(bite_engine_workspace_bytes(e, nullptr, &peak) == BITE_OK);
  CHECK(peak > 0);
  CHECK(held >= peak);
  CHECK(bite_engine_workspace_bytes(nullptr, &held, &peak) == BITE_ERR_INVALID_ARGUMENT);
  bite_engine_destroy(e);
  bite_deriv_engine* de = nullptr;
  REQUIRE(bite_deriv_engine_create(&de, 1) == BITE_OK);
  REQUIRE(bite_deriv_engine_workspace_bytes(de, &held, &peak) == BITE_OK);
  CHECK(peak == 0);
  bite_deriv_engine_destroy(de);
  bite_basis_destroy(orb);
  bite_basis_destroy(aux);
}
