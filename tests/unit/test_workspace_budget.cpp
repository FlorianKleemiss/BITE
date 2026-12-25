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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/fock.hpp"
#include "bite/grid.hpp"
#include "bite/hessians.hpp"
#include "bite/point_potential.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "drivers/parallel.hpp"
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

struct Case {
  const char* name;
  Workload w;
  WorkspaceArgs args;
  std::function<Vec(const ExecOptions&)> run;
};

struct Setup {
  std::vector<Atom> at;
  Basis orb, aux;
  std::size_t n;
  Vec D, pts, F, C;
  std::size_t nmo;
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
  }
  std::vector<Case> cases() const {
    WorkspaceArgs none, wa, wg, wm, wd4, wg4;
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
  CHECK(workspace_bytes(Workload::BuildJK, s.orb, o4) == static_cast<std::size_t>(drv::resolve_threads(4)) * e1);
  CHECK_THROWS_AS(workspace_bytes(Workload::ThreeCenter, s.orb, o1), std::invalid_argument);  // aux required
  WorkspaceArgs a;
  a.deriv = 4;
  CHECK_THROWS_AS(workspace_bytes(Workload::AOValues, s.orb, o1, a), std::invalid_argument);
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
        const std::size_t est = workspace_bytes(c.w, s.orb, o1, c.args);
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
    const std::size_t one = workspace_bytes(c.w, s.orb, o1, c.args);
    ExecOptions oc = o;
    oc.workspace_bytes_max = std::max(workspace_bytes(c.w, s.orb, o, c.args) / 4, one);  // two threads (1 without OpenMP)
    release_memory();
    const Vec capped = c.run(oc);
    const Kept k = kept();
    CHECK(same(ref, capped));
    CHECK(k.states >= 1);
    CHECK(k.states <= 2);
    CHECK(k.sum <= oc.workspace_bytes_max);
    // one thread's need is the smallest cap that runs
    oc.workspace_bytes_max = one;
    release_memory();
    CHECK(same(ref, c.run(oc)));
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
        for (const std::size_t cap : {workspace_bytes(c.w, s.orb, o, c.args), workspace_bytes(c.w, s.orb, o1, c.args)}) {
          (void)c.run(o);  // warm, uncapped
          ExecOptions oc = o;
          oc.workspace_bytes_max = cap;
          Vec capped;
          CHECK_NOTHROW(capped = c.run(oc));
          CHECK(same(ref, capped));
          CHECK(kept_latest().states >= 1);
          CHECK(kept_latest().sum <= cap);
          CHECK_NOTHROW(capped = c.run(oc));  // and again, with the states of the capped call
          CHECK(same(ref, capped));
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
