// Per-thread scratch accounting (bite/drivers.hpp: workspace_bytes, retained_bytes, ExecOptions::workspace_bytes_max,
// workspace_limit_error).
//
// ESTIMATE. A thread's scratch is set by the largest shell tuple it computes (kernel workspace, block buffers) plus
// row buffers that grow with nbf / naux / nmo. thread_need() runs the entry point itself once on the calling thread,
// single-threaded, for an ENVELOPE basis -- per angular momentum l of orb one shell with the most primitives of that
// l (its exponents and coefficients) and the most contractions of that l (rows repeated), two copies on two centres
// 1.6 bohr apart (atoms 0 and 1) -- with the FULL auxiliary basis where there is one, and records the high-water mark
// of the thread state (drv::detail::ProbeRecord: arena peaks plus every buffer's capacity; one state for the whole
// probe, so buffers of successive parallel regions add up as they do in a real call). Every shell tuple class of orb
// occurs in the envelope basis with at least the primitives and contractions of any real tuple of that class, and the
// sizes of the kernels' allocations grow with both, so the envelope's need bounds the real one. Screening is kept on
// with a threshold of 1e-300 (the Schwarz passes run, nothing is skipped). The parts that grow with the size of orb
// are added from the drivers' formulas (point potential: the transposed F and G of a point block; mo_eri: the
// fourth-index scratch, slab and block; B tensor: the row block of the inverse-root transform). ao_values is probed
// with orb itself (one batch of points, cheap). The engines are probed with every class on envelope shells.
// Results are cached per workload, options and basis content (the envelope and, where used, the full bases).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/density_fitting.hpp"
#include "bite/derivatives.hpp"
#include "bite/drivers.hpp"
#include "bite/engine.hpp"
#include "bite/fock.hpp"
#include "bite/grid.hpp"
#include "bite/hessians.hpp"
#include "bite/point_potential.hpp"
#include "bite/relativistic.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/hessian_accum.hpp"
#include "integrals/deriv_kernels.hpp"
#include "drivers/mo_eri_plan.hpp"
#include "drivers/parallel.hpp"
#include "drivers/jk_rule.hpp"

namespace bite {

namespace {

std::string mb(std::size_t bytes) {
  char s[48];
  std::snprintf(s, sizeof s, "%zu bytes (%.3g MB)", bytes, static_cast<double>(bytes) * 1e-6);
  return s;
}

}  // namespace

void kernel::add_track_new_workspaces(int d) noexcept { track_new_workspaces += d; }

void kernel::workspace_limit_exceeded(std::size_t request, std::size_t held, std::size_t limit) {
  const drv::detail::Budget* b = drv::detail::current_budget();
  throw workspace_limit_error(std::string(b ? b->where : "bite") + ": a workspace request of " +
                              mb(8 * request) + " does not fit next to " + mb(8 * held) +
                              " within this thread's share " + mb(8 * limit) +
                              " of ExecOptions::workspace_bytes_max (the estimate of bite::workspace_bytes was too "
                              "low for this basis; raise the cap)");
}

void drv::detail::throw_thread_over_limit(const Budget& b, std::size_t held) {
  throw workspace_limit_error(std::string(b.where) + ": a thread holds " + mb(8 * held) + ", above its share " +
                              mb(8 * b.per_thread) + " of ExecOptions::workspace_bytes_max = " + mb(b.cap_bytes) +
                              " (the estimate of bite::workspace_bytes was too low for this basis; raise the cap)");
}

std::uint64_t drv::detail::next_budget_id() noexcept {
  static std::atomic<std::uint64_t> next{0};
  return next.fetch_add(1, std::memory_order_relaxed) + 1;
}

void drv::throw_budget_too_small(const char* where, std::size_t cap_bytes, std::size_t need_bytes) {
  throw workspace_limit_error(std::string(where) + ": ExecOptions::workspace_bytes_max = " + mb(cap_bytes) +
                              " is below the scratch of one thread, " + mb(need_bytes) +
                              " (bite::workspace_bytes with nthreads = 1)");
}

namespace drv {
namespace {

using detail::ProbeRecord;

std::size_t r8(std::size_t n) { return (n + 7) & ~std::size_t{7}; }

/// Runs f() as an estimate probe on the calling thread: no budget applies, drivers run with fresh thread states
/// (one for the whole probe) whose high-water mark is recorded.
template <class F>
ThreadNeed probe(F&& f, bool pair_cap = false) {
  ProbeRecord rec;
  const detail::Budget* b = detail::current_budget();
  ProbeRecord* p = detail::current_probe();
  detail::current_budget() = nullptr;
  detail::current_probe() = &rec;
  struct Restore {
    const detail::Budget* b;
    ProbeRecord* p;
    ~Restore() {
      detail::current_budget() = b;
      detail::current_probe() = p;
    }
  } restore{b, p};
  const kernel::TrackPeaks track;  // the probe's thread state is made during f()
  f();
  // pair_cap: the second arena (pair_ws) is neither reserved nor limited under a cap, it grows on its own to at least a
  // minimum block, so its capacity comes on top of the estimated arena (used by the probes of the newer workloads)
  const std::size_t pc = pair_cap && rec.st ? rec.st->pair_ws.capacity() : 0;
  return {rec.total + pc, rec.arena};
}

/// Options of a probe: one thread, no cap, screening on with a threshold that skips nothing (or off).
ExecOptions probe_options(const ExecOptions& opt) {
  ExecOptions o = opt;
  o.nthreads = 1;
  o.workspace_bytes_max = 0;
  if (o.screening.enabled && o.screening.threshold > 0.0 && std::isfinite(o.screening.threshold)) {
    o.screening.threshold = 1e-300;
  } else {
    o.screening = Screening::off();
  }
  return o;
}

}  // namespace

/// Per l of b: one shell with the most primitives of that l and the most contractions of that l, twice (atoms 0, 1).
Basis envelope_basis(const Basis& b) { return envelope_basis(b, 2); }

/// ncentre (2..4) copies on distinct centres (atoms 0 .. ncentre - 1): the four-centre derivative drivers see up to four
/// different atoms in one quartet.
Basis envelope_basis(const Basis& b, int ncentre) {
  const std::span<const Shell> in = b.input_shells();
  std::vector<Shell> one;
  for (int l = 0; l <= b.max_l(); ++l) {
    const Shell* best = nullptr;
    int ncmax = 0;
    for (const Shell& s : in) {
      if (s.l != l) continue;
      if (!best || s.exponents.size() > best->exponents.size()) best = &s;
      ncmax = std::max(ncmax, s.ncontr);
    }
    if (!best) continue;
    Shell s = *best;
    const std::size_t np = s.exponents.size();
    if (s.ncontr < ncmax) {
      std::vector<double> c(static_cast<std::size_t>(ncmax) * np);
      for (int k = 0; k < ncmax; ++k)
        for (std::size_t p = 0; p < np; ++p)
          c[static_cast<std::size_t>(k) * np + p] = best->coefficients[static_cast<std::size_t>(k % best->ncontr) * np + p];
      s.coefficients = std::move(c);
      s.ncontr = ncmax;
    }
    one.push_back(std::move(s));
  }
  std::vector<Shell> two;
  static constexpr std::array<std::array<double, 3>, 4> kCentres{
      {{0.0, 0.0, 0.0}, {0.9, 0.8, 1.1}, {-0.7, 1.3, 0.5}, {0.4, -1.1, 1.6}}};
  for (int copy = 0; copy < ncentre; ++copy)
    for (Shell s : one) {
      s.center = kCentres[static_cast<std::size_t>(copy)];
      s.atom = copy;
      two.push_back(std::move(s));
    }
  return Basis(std::move(two), b.angular(), b.normalization());
}

namespace {
Basis envelope(const Basis& b) { return envelope_basis(b); }

// ---- cache ----------------------------------------------------------------------------------------------------
struct Hash {
  std::uint64_t h = 1469598103934665603ULL;
  void bytes(const void* p, std::size_t n) {
    const auto* c = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= c[i];
      h *= 1099511628211ULL;
    }
  }
  template <class T>
  void add(const T& v) {
    bytes(&v, sizeof v);
  }
  void basis(const Basis& b) {
    add(static_cast<int>(b.angular()));
    add(static_cast<int>(b.normalization()));
    add(b.nshell());
    for (const Shell& s : b.input_shells()) {
      add(s.l);
      add(s.ncontr);
      add(s.atom);
      add(s.center);
      add(s.exponents.size());
      bytes(s.exponents.data(), s.exponents.size() * sizeof(double));
      bytes(s.coefficients.data(), s.coefficients.size() * sizeof(double));
    }
  }
};

struct CacheEntry {
  std::uint64_t key;
  ThreadNeed need;
};
std::mutex g_cache_mutex;
std::list<CacheEntry> g_cache;  // most recent first
constexpr std::size_t kCacheEntries = 64;

template <class F>
ThreadNeed cached(std::uint64_t key, F&& compute) {
  {
    std::lock_guard<std::mutex> lk(g_cache_mutex);
    for (auto it = g_cache.begin(); it != g_cache.end(); ++it)
      if (it->key == key) {
        g_cache.splice(g_cache.begin(), g_cache, it);
        return it->need;
      }
  }
  const ThreadNeed n = compute();
  std::lock_guard<std::mutex> lk(g_cache_mutex);
  g_cache.push_front({key, n});
  if (g_cache.size() > kCacheEntries) g_cache.pop_back();
  return n;
}

// ---- engines ----------------------------------------------------------------------------------------------------
/// Bra / ket pairs of the engine probe: every l pair on two centres and on one centre (shell with itself or the
/// other l of the same copy), both orders.
std::vector<std::pair<std::size_t, std::size_t>> engine_pairs(const Basis& env) {
  const std::size_t h = env.nshell() / 2;  // copy 0: [0, h), copy 1: [h, 2h)
  std::vector<std::pair<std::size_t, std::size_t>> p;
  for (std::size_t x = 0; x < h; ++x)
    for (std::size_t y = 0; y < h; ++y) {
      p.push_back({x, h + y});
      p.push_back({x, y});
    }
  return p;
}

/// Every class of the engine on the envelope pairs; (ab|P) over the full auxiliary basis (the derivative engine
/// caches the data of the auxiliary shells it sees), (P|Q) over its envelope.
template <class E>
void probe_engine(E& eng, const Basis& env, const Basis* aux, const Basis* aux_env, double omega) {
  const auto pairs = engine_pairs(env);
  const std::size_t ns = env.nshell();
  const PointCharge q[2] = {{1.0, {0.1, -0.2, 0.3}}, {2.0, {0.7, 0.5, 1.4}}};
  const std::array<double, 3> origin{0.2, 0.1, 0.4};
  for (const auto& [x, y] : pairs) {
    const ShellView a = env.shell(x), b = env.shell(y);
    (void)eng.overlap(a, b);
    (void)eng.kinetic(a, b);
    (void)eng.nuclear(a, b, q);
    (void)eng.multipole(a, b, origin, 4);
    (void)eng.coulomb(a, b, omega);
    for (std::size_t z = 0; z < ns; ++z) {
      (void)eng.coulomb(a, b, env.shell(z), omega);
      (void)eng.overlap_3c(a, b, env.shell(z));
    }
    if (aux)
      for (std::size_t z = 0; z < aux->nshell(); ++z) (void)eng.coulomb(a, b, aux->shell(z), omega);
    for (const auto& [u, v] : pairs) (void)eng.coulomb(a, b, env.shell(u), env.shell(v), omega);
  }
  if (aux_env)
    for (std::size_t u = 0; u < aux_env->nshell(); ++u)
      for (std::size_t v = 0; v < aux_env->nshell(); ++v) (void)eng.coulomb(aux_env->shell(u), aux_env->shell(v), omega);
}

ThreadNeed tmax(const ThreadNeed& x, const ThreadNeed& y) {
  ThreadNeed r;
  r.total = std::max(x.total, y.total);
  r.arena = std::max(x.arena, y.arena);
  return r;
}

/// Per-thread need of a driver whose buffers grow with the number of listed atoms U: probed at U (U <= 4) or at 2 and
/// 4 listed atoms and extended linearly (a probe with thousands of atoms would be as large as the call).
constexpr std::size_t kSat = std::numeric_limits<std::size_t>::max();
std::size_t sat_mul(std::size_t a, std::size_t b) { return b != 0 && a > kSat / b ? kSat : a * b; }
std::size_t sat_add(std::size_t a, std::size_t b) { return a > kSat - b ? kSat : a + b; }
template <class... R>
std::size_t sat_mul(std::size_t a, std::size_t b, std::size_t c, R... r) {
  return sat_mul(sat_mul(a, b), c, static_cast<std::size_t>(r)...);
}
template <class... R>
std::size_t sat_add(std::size_t a, std::size_t b, std::size_t c, R... r) {
  return sat_add(sat_add(a, b), c, static_cast<std::size_t>(r)...);
}

/// f(up) -> ThreadNeed runs the probe for `up` listed atoms.
template <class F>
ThreadNeed per_atoms(std::uint64_t key, std::size_t U, F&& f) {
  U = std::max<std::size_t>(U, 1);
  auto at = [&](std::size_t up) { return cached(key * 1000003ULL + up, [&] { return f(up); }); };
  if (U <= 4) return at(U);
  const ThreadNeed lo = at(2);
  ThreadNeed t = at(4);
  const std::size_t slope = t.total > lo.total ? (t.total - lo.total + 1) / 2 : 0;
  t.total = sat_add(t.total, sat_mul(U - 4, slope));
  return t;
}

/// The same for the number of densities (or the rank): probes never use more than two; the need is taken linear in it
/// beyond. f(nd) -> ThreadNeed runs the probe for nd densities.
template <class F>
ThreadNeed per_dens(std::uint64_t key, std::size_t nd, F&& f) {
  nd = std::max<std::size_t>(nd, 1);
  auto at = [&](std::size_t k) { return cached(key * 1000033ULL + k, [&] { return f(k); }); };
  if (nd <= 2) return at(nd);
  const ThreadNeed lo = at(1);
  ThreadNeed t = at(2);
  const std::size_t slope = t.total > lo.total ? t.total - lo.total : 0;
  t.total = sat_add(t.total, sat_mul(nd - 2, slope));
  return t;
}

/// Doubles of the HessianAccumulator of natom atoms, nitem work items, nmat matrices (hessian_accum.hpp).
std::size_t accumulator_doubles(std::size_t natom, std::size_t nitem, std::size_t nmat) {
  if (natom > (std::size_t{1} << 24)) return kSat;  // 3 natom (3 natom + 1) / 2 x nchunk x nmat would overflow
  const std::size_t n3 = 3 * natom, tri = n3 * (n3 + 1) / 2;
  if (nitem == 0 || tri == 0) return 0;
  const std::size_t nchunk = std::min({nitem, HessianAccumulator::kMaxChunks,
                                       std::max<std::size_t>(1, HessianAccumulator::kBudgetDoubles / (nmat * tri))});
  return sat_mul(nchunk, nmat, tri);
}

std::size_t max_nfunc(const Basis& b) {
  std::size_t d = 0;
  for (std::size_t s = 0; s < b.nshell(); ++s) d = std::max<std::size_t>(d, static_cast<std::size_t>(b.shell(s).nfunc));
  return d;
}

// Doubles of the derivative pair data (base, dA, dB, dAB) of every shell pair of orb, which coulomb_4c_deriv_jk
// builds once per call and holds to the end. A pair's size depends only on the shells' classes (l, primitives,
// contractions), so one pair per class combination is built and measured (arena depth) and multiplied by the
// number of pairs of that combination; the primitive screening only shrinks a real pair below it.
std::size_t deriv_pair_doubles(const Basis& orb) {
  const ctr::Shells O(orb);
  std::map<std::array<int, 3>, std::vector<std::size_t>> cls;
  for (std::size_t i = 0; i < O.size(); ++i)
    cls[{O.v[i].l, static_cast<int>(O.v[i].nprim), static_cast<int>(O.v[i].ncontr)}].push_back(i);
  std::size_t total = 0;
  for (auto a = cls.begin(); a != cls.end(); ++a)
    for (auto b = a; b != cls.end(); ++b) {
      const auto& ia = a->second;
      const auto& ib = b->second;
      const std::size_t cnt = a == b ? ia.size() * (ia.size() + 1) / 2 : ia.size() * ib.size();
      const std::size_t i = ia.back(), j = (a == b && ib.size() > 1) ? ib.front() : ib.back();
      kernel::Workspace ws;
      ws.set_tracking(true);
      (void)kernel::make_deriv_pair(O.v[i], O.v[j], O.ang, kernel::kPairNeedA | kernel::kPairNeedB, ws);
      total += cnt * ws.peak();
    }
  // the driver builds the pairs into 64 growing arenas, whose capacity exceeds their content by 1.0 to 2.0 (1.44
  // measured, decane / def2-SVP): counted at 1.5
  return total + total / 2;
}

void require_aux(const WorkspaceArgs& a, const char* what) {
  if (!a.aux) throw std::invalid_argument(std::string("bite::workspace_bytes: ") + what + " needs args.aux");
}

}  // namespace

ThreadNeed thread_need(Workload what, const Basis& orb, const ExecOptions& opt, const WorkspaceArgs& a) {
  check_exec(opt, "bite::workspace_bytes");
  if (a.order < 0 || a.order > 4)
    throw std::invalid_argument("bite::workspace_bytes: args.order must be in 0..4, got " + std::to_string(a.order));
  const ExecOptions o = probe_options(opt);
  if (orb.nshell() == 0) return {};
  // key: workload, arguments, options, the envelope's content (and the full bases a probe uses)
  const Basis env = envelope(orb);
  Hash h;
  h.add(static_cast<int>(what));
  h.add(a.ndens);
  h.add(a.deriv);
  h.add(a.gradient);
  h.add(o.omega);
  h.add(o.screening.enabled);
  h.add(o.screening.mode);
  h.add(opt.nonsymmetric_k);
  h.add(a.order);
  h.basis(env);
  if (a.aux) h.basis(*a.aux);
  if (what == Workload::AOValues) h.basis(orb);
  const std::size_t n = orb.nbf(), ne = env.nbf();
  switch (what) {
    case Workload::Engine:
    case Workload::DerivEngine: {
      const std::optional<Basis> aux_env = a.aux ? std::optional<Basis>(envelope(*a.aux)) : std::nullopt;
      const ThreadNeed e = cached(h.h, [&] {
        const kernel::TrackPeaks track;
        std::size_t peak = 0;
        if (what == Workload::Engine) {
          Engine eng(orb.angular());
          probe_engine(eng, env, a.aux, aux_env ? &*aux_env : nullptr, opt.omega);
          peak = eng.workspace_peak_bytes();
        } else {
          DerivEngine eng(orb.angular());
          probe_engine(eng, env, a.aux, aux_env ? &*aux_env : nullptr, opt.omega);
          peak = eng.workspace_peak_bytes();
        }
        const std::size_t d = (peak + 7) / 8;
        return ThreadNeed{d, d};
      });
      return e;
    }
    case Workload::BuildJK: {
      const std::size_t nd = std::max<std::size_t>(a.ndens, 1);
      const bool je = nd <= kJEngineMaxDensities;  // the J-engine is possible (jk_rule.hpp)
      ThreadNeed t = cached(h.h, [&] {
        const std::vector<double> D(nd * ne * ne, 1.0);
        std::vector<double> J(D.size()), K(D.size());
        // J + K (every quartet on the full path: with D = 1 no quartet is J-only) and, if the J-engine is possible,
        // J alone (every quartet on the J-engine path). A real J + K call can use both paths on one thread: the
        // vectors of both plus the larger arena peak.
        const ThreadNeed full = probe([&] { build_jk(env, nd, D.data(), J.data(), K.data(), o); });
        if (!je) return full;
        const ThreadNeed jeng = probe([&] { build_jk(env, nd, D.data(), J.data(), nullptr, o); });
        const std::size_t arena = std::max(full.arena, jeng.arena);
        return ThreadNeed{(full.total - full.arena) + (jeng.total - jeng.arena) + arena, arena};
      });
      // the Hermite densities of the J-engine, held once for the call (at most kJEngineMaxHermite, else not used)
      if (je) t.shared = nd * std::min(jengine_hermite_bound(orb), kJEngineMaxHermite / nd);
      return t;
    }
    case Workload::ThreeCenter: {
      require_aux(a, "ThreeCenter");
      ThreadNeed t = cached(h.h, [&] { return probe([&] { (void)coulomb_3c_packed(env, *a.aux, o); }); });
      // DensityFitter::apply_inverse_root (src/drivers/density_fit.cpp): a block of bs rows of naux in the thread's
      // buffer, and as much again outside it on the eigen path
      const std::size_t naux = a.aux->nbf(), bs = naux > 2048 ? 128 : 64;
      t.total += 2 * bs * naux;
      if (a.q_slice) {
        // the Q-slice b_tensor_pairs: two batch buffers per thread (integrals and transform), each at most
        // kBatchDoubles = 2^17 doubles plus one pair block (largest nfunc^2 x naux), up to twice that after a resize
        std::size_t d = 0;
        for (std::size_t s = 0; s < orb.nshell(); ++s) d = std::max<std::size_t>(d, orb.shell(s).nfunc);
        t.total += 4 * ((std::size_t{1} << 17) + d * d * naux);
      }
      return t;
    }
    case Workload::ContractThreeCenter:
      require_aux(a, "ContractThreeCenter");
      return cached(h.h, [&] {
        const std::size_t nd = std::max<std::size_t>(a.ndens, 1), naux = a.aux->nbf();
        const std::vector<double> D(nd * ne * ne, 1.0), c(nd * naux, 1.0);
        const ThreadNeed g =
            probe([&] { (void)contract_3c_density(env, *a.aux, FitMetric::Coulomb, D, o); });
        const ThreadNeed j =
            probe([&] { (void)contract_3c_coefficients(env, *a.aux, FitMetric::Coulomb, c, o); });
        return ThreadNeed{std::max(g.total, j.total), std::max(g.arena, j.arena)};
      });
    case Workload::Coulomb4cHessian:
      return cached(h.h, [&] {
        const std::vector<double> D(ne * ne, 1.0), cj{0.5}, ck{-0.25};
        ExecOptions oh = o;
        oh.buffer_bytes = std::numeric_limits<std::size_t>::max();  // views resident (not thread scratch)
        return probe([&] { (void)coulomb_4c_hessian(env, D, D, cj, ck, oh); });
      });
    case Workload::PointPotential: {
      ThreadNeed t = cached(h.h, [&] {
        constexpr std::size_t np = kPointPotentialBlock;
        std::vector<double> pts(3 * np);
        for (std::size_t g = 0; g < np; ++g) {  // around and between the two centres
          const double s = static_cast<double>(g) / static_cast<double>(np);
          pts[3 * g] = 0.9 * s + 0.3 * std::sin(7.0 * s);
          pts[3 * g + 1] = 0.8 * s + 0.3 * std::cos(5.0 * s);
          pts[3 * g + 2] = 1.1 * s - 0.2;
        }
        const std::vector<double> F(np * ne, 1.0);
        ThreadNeed r = probe([&] {
          (void)point_potential(env, pts, o);
          (void)contract_point_potential(env, pts, F, o);
          if (a.gradient) {
            std::vector<double> bg(6), pg(3 * np);
            contract_point_potential_gradient(env, pts, F, F, bg, pg, o);
          }
        });
        return r;
      });
      // contract_point_potential: F and G of a block transposed (n x block each) and max |F| per point and shell,
      // in the workspace (src/drivers/point_potential.cpp)
      // plus (issue #47) the block-test extremes (2 per shell) and the per-point coordinates and ones (4 per point)
      const std::size_t extra = 2 * r8(n * kPointPotentialBlock) + r8(kPointPotentialBlock * orb.nshell()) +
                                r8(2 * orb.nshell()) + r8(4 * kPointPotentialBlock) +
                                kPointPotentialGridPad;  // PointPotentialGrid construction
      // several densities (issue #46): F^T and G^T of every density; the gradient driver also holds the factor
      // maxima per density (2 per shell and point, 2 per shell); the probe above ran with one density
      std::size_t more = 0;
      if (a.ndens > 1) {
        more = (a.ndens - 1) * 2 * r8(n * kPointPotentialBlock);
        if (a.gradient) more += (a.ndens - 1) * (r8(2 * orb.nshell() * kPointPotentialBlock) + r8(2 * orb.nshell()));
      }
      t.total += extra + more;
      t.arena += extra + more;
      return t;
    }
    case Workload::NuclearDerivAtoms: {
      const int ord = a.order;
      return per_atoms(h.h, a.natoms, [&](std::size_t up) {
        std::vector<int> at(up);
        for (std::size_t k = 0; k < up; ++k) at[k] = static_cast<int>(k);
        // a charge on every listed atom (one charge group each: the group buffers grow with them)
        std::vector<PointCharge> q;
        std::vector<int> qa;
        for (std::size_t k = 0; k < up; ++k) {
          q.push_back({1.0 + static_cast<double>(k), {0.1 + 0.6 * static_cast<double>(k), -0.2 + 0.3 * static_cast<double>(k), 0.3 + 1.1 * static_cast<double>(k)}});
          qa.push_back(static_cast<int>(k));
        }
        const std::size_t ncomp = static_cast<std::size_t>((ord + 1) * (ord + 2) / 2);
        std::vector<double> out(up * 3 * ncomp * ne * ne), D(ne * ne, 1.0), g(3 * std::max<std::size_t>(up, 2));
        ThreadNeed r = probe([&] { nuclear_deriv_atoms(env, q, qa, at, out.data(), o); }, true);
        r = tmax(r, probe([&] { multipole_deriv_atoms(env, {0.2, 0.1, 0.4}, ord, at, out.data(), o); }, true));
        if (env.max_l() <= 8) {
          r = tmax(r, probe([&] { pnucp_deriv_atoms(env, q, qa, at, out.data(), o); }, true));
          r = tmax(r, probe([&] { pnucp_gradient(env, q, D.data(), qa, static_cast<int>(std::max<std::size_t>(up, 2)), g.data(), o); }, true));
        }
        return r;
      });
    }
    case Workload::CoulombDerivAtoms: {
      // without args.aux: coulomb_2c_deriv_atoms of orb as the auxiliary basis
      const bool only2c = a.aux == nullptr;
      const std::size_t nd = std::max<std::size_t>(a.ndens, 1);
      ThreadNeed t = per_atoms(h.h, a.natoms, [&](std::size_t up) { return per_dens(h.h * 31ULL + up, nd, [&](std::size_t pd) {
        std::vector<int> at(up);
        for (std::size_t k = 0; k < up; ++k) at[k] = static_cast<int>(k);
        const std::size_t naux = only2c ? ne : a.aux->nbf();
        const std::vector<double> D(pd * ne * ne, 1.0), c(pd * naux, 1.0);
        std::vector<double> out(pd * up * 3 * std::max(naux, ne * ne));
        ThreadNeed r = probe([&] { coulomb_2c_deriv_atoms(only2c ? env : *a.aux, pd, c.data(), at, out.data(), o); }, true);
        if (only2c) return r;
        r = tmax(r, probe([&] { coulomb_3c_deriv_atoms_density(env, *a.aux, pd, D.data(), at, out.data(), o); }, true));
        r = tmax(r, probe([&] { coulomb_3c_deriv_atoms_coefficients(env, *a.aux, pd, c.data(), at, out.data(), o); }, true));
        return r;
      }); });
      if (only2c) return t;
      // the pair weights of the density form (ndens x the lower triangle of the n x n blocks), held for the call
      const std::size_t dm = max_nfunc(orb);
      t.shared = sat_add(sat_mul(nd, n * n + n * dm) / 2, sat_mul(2 * nd, orb.nshell(), orb.nshell() + 1) / 2);
      return t;
    }
    case Workload::CoulombDerivAtomsMo: {
      require_aux(a, "CoulombDerivAtomsMo");
      ThreadNeed t = cached(h.h, [&] {
        // the per-thread scratch does not depend on the number of MOs: two of each
        const std::vector<double> C(ne * 2, 1.0);
        const MOCoefficients c{2, C};
        const std::vector<int> at{0, 1};
        const auto sink = [](std::size_t, std::span<const double>) {};
        ThreadNeed r = probe([&] { coulomb_3c_deriv_atoms_mo(env, *a.aux, c, c, at, sink, o); }, true);
        r = tmax(r, probe([&] { coulomb_3c_deriv_atoms_half(env, *a.aux, c, at, sink, o); }, true));
        return r;
      });
      // smallest working set of the per-call blocks: one auxiliary shell of the largest width against the rows of
      // the listed atoms (src/drivers/coulomb_deriv_atoms.cpp colbytes: R, T1, T2, Y, W)
      std::map<int, std::size_t> rows;
      for (std::size_t s = 0; s < orb.nshell(); ++s) rows[orb.shell(s).atom] += static_cast<std::size_t>(orb.shell(s).nfunc);
      std::size_t rmax = 0;
      for (const auto& kv : rows) rmax = std::max(rmax, kv.second);
      const std::size_t nS = std::min(n, sat_mul(std::max<std::size_t>(a.natoms, 1), rmax));
      const std::size_t n1 = a.nmo[0] == 0 ? n : a.nmo[0], n2 = a.nmo[1], e1 = a.nmo[0] == 0 ? 0 : n1;
      const std::size_t dk = max_nfunc(*a.aux);
      // 24 / 8 = 3 (saturating: nmo comes from the caller)
      t.shared = sat_add(sat_mul(3, dk, nS, sat_add(n, e1, n2)), sat_mul(3, dk, n, sat_add(n, n2)),
                         sat_mul(n, sat_add(n2, a.nmo[0] == 0 ? 0 : n1)), 1);
      return t;
    }
    case Workload::Coulomb4cDerivJK: {
      ThreadNeed t = per_dens(h.h, a.ndens, [&](std::size_t nd) {
        // four atoms, all listed: a quartet on four different atoms needs the three-centre kernel set
        const Basis env4 = envelope_basis(orb, 4);
        const std::size_t n4 = env4.nbf();
        const std::vector<double> D(nd * n4 * n4, 1.0);
        const std::vector<int> at{0, 1, 2, 3};
        std::vector<double> J(nd * 4 * 3 * n4 * n4), K(J.size());
        return probe([&] { coulomb_4c_deriv_jk(env4, nd, D.data(), at, J.data(), K.data(), o); }, true);
      });
      // the reduction buffer and the smallest accumulation window: one slot each of J and K for ndens x U atoms
      const std::size_t len = sat_mul(2 * std::max<std::size_t>(a.ndens, 1), std::max<std::size_t>(a.natoms, 1), 3 * n, n);
      // plus the shell-pair data, built once and held (np pairs: the pair table, the Schwarz factors, the pair data)
      const std::size_t npair = orb.nshell() * (orb.nshell() + 1) / 2;
      t.shared = sat_add(sat_mul(2, len), deriv_pair_doubles(orb), npair * (sizeof(kernel::DerivPair) / sizeof(double) + 4));
      return t;
    }
    case Workload::HessianGeneral: {
      // without args.aux: coulomb_2c_hessian_general of orb taken as the auxiliary basis
      const bool only2c = a.aux == nullptr;
      const std::size_t rank = std::max<std::size_t>(a.ndens, 1);
      ThreadNeed t = cached(h.h * 7ULL + 1, [&] {
        // natom of the probe: the full auxiliary basis may sit on more atoms than the two of the envelope
        int natp = 2;
        if (!only2c)
          for (std::size_t k = 0; k < a.aux->nshell(); ++k) natp = std::max(natp, a.aux->shell(k).atom + 1);
        std::vector<double> out(9 * static_cast<std::size_t>(natp) * static_cast<std::size_t>(natp));
        const Basis aux_env = only2c ? env : envelope(*a.aux);
        const std::vector<double> G(aux_env.nbf() * aux_env.nbf(), 1.0);
        ThreadNeed r = probe([&] { coulomb_2c_hessian_general(aux_env, G.data(), 2, out.data(), o); }, true);
        if (only2c) return r;
        const std::size_t m = a.aux->nbf();
        Coulomb3cWeights w;
        w.block = [&](std::size_t i, std::size_t j, double* buf) {
          const std::size_t len =
              static_cast<std::size_t>(env.shell(i).nfunc) * static_cast<std::size_t>(env.shell(j).nfunc) * m;
          std::fill(buf, buf + len, 1.0);
        };
        r = tmax(r, probe([&] { coulomb_3c_hessian_general(env, *a.aux, w, natp, out.data(), o); }, true));
        // the routes of coulomb_3c_hessian_lowrank: rank 1 (factorised), 2..9 (fused), above (general)
        for (const std::size_t rk : {std::size_t{1}, std::size_t{2}, std::size_t{10}}) {
          const std::vector<double> A(ne * rk, 1.0), C(m * rk, 1.0);
          r = tmax(r, probe([&] {
                     coulomb_3c_hessian_lowrank(env, *a.aux, A.data(), A.data(), C.data(), rk, natp, out.data(), o);
                   }, true));
        }
        return r;
      });
      if (!only2c && rank > 2 && rank != 10) {
        // the rank asked (probed up to 11; linear in it beyond, from ranks 10 and 11)
        auto lr = [&](std::size_t rk) {
          return cached(h.h * 7ULL + 100 + rk, [&] {
            int natp3 = 2;
            for (std::size_t k = 0; k < a.aux->nshell(); ++k) natp3 = std::max(natp3, a.aux->shell(k).atom + 1);
            const std::size_t m = a.aux->nbf();
            std::vector<double> out(9 * static_cast<std::size_t>(natp3) * static_cast<std::size_t>(natp3));
            const std::vector<double> A(ne * rk, 1.0), C(m * rk, 1.0);
            return probe([&] {
              coulomb_3c_hessian_lowrank(env, *a.aux, A.data(), A.data(), C.data(), rk, natp3, out.data(), o);
            }, true);
          });
        };
        ThreadNeed r = lr(std::min<std::size_t>(rank, 11));
        if (rank > 11) {
          const ThreadNeed r10 = lr(10);
          const std::size_t slope = r.total > r10.total ? r.total - r10.total : 0;
          r.total = sat_add(r.total, sat_mul(rank - 11, slope));
        }
        t = tmax(t, r);
      }
      if (only2c) {
        t.shared = accumulator_doubles(a.natoms, orb.nshell(), 1);
      } else {
        // chunk accumulators, the transposed c (rank x naux) and, for rank 1, the density matrix and the second term
        t.shared = sat_add(accumulator_doubles(a.natoms, std::max(orb.nshell(), a.aux->nshell()), 1), sat_mul(rank, a.aux->nbf()),
                    rank == 1 ? sat_add(n * n, sat_mul(9, a.natoms, a.natoms)) : 0);
      }
      return t;
    }
    case Workload::MultipoleHessian: {
      const int ord = a.order;
      ThreadNeed t = cached(h.h, [&] {
        const std::vector<double> D(ne * ne, 1.0);
        std::vector<double> out(static_cast<std::size_t>((ord + 1) * (ord + 2) / 2) * 36);
        return probe([&] { multipole_hessian(env, {0.2, 0.1, 0.4}, ord, D.data(), 2, out.data(), o); }, true);
      });
      const std::size_t nmp = static_cast<std::size_t>((ord + 1) * (ord + 2) / 2), ns = orb.nshell();
      const std::size_t nkey = sat_mul(a.natoms, a.natoms + 1) / 2;
      const std::size_t slots =
          a.natoms <= 400 ? std::min(kMultipoleSlotBudget, (kMultipoleTaskTarget + nkey) * nmp * 21) : 0;
      t.shared = std::max(slots, accumulator_doubles(a.natoms, ns * (ns + 1) / 2, nmp));
      return t;
    }
    case Workload::AOValues:
      if (a.deriv < 0 || a.deriv > 4) throw std::invalid_argument("bite::workspace_bytes: AOValues needs deriv 0..4");
      return cached(h.h, [&] {
        const std::size_t np = 8;
        std::vector<double> pts(3 * np), v(static_cast<std::size_t>(ao_ncomp(a.deriv)) * np * n);
        for (std::size_t g = 0; g < 3 * np; ++g) pts[g] = 0.37 * static_cast<double>(g % 5) - 0.6;
        return probe([&] { ao_values(orb, np, pts.data(), a.deriv, v.data()); });
      });
    case Workload::MoEri: {
      ThreadNeed t = cached(h.h, [&] {
        const std::vector<double> c(ne, 1.0);
        const MOCoefficients m{1, c};
        std::vector<double> out(1);
        return probe([&] { mo_eri(env, m, m, m, m, out, o); });
      });
      // transform_fourth (src/drivers/mo_eri.cpp): T = maxdim^2 nbf nmo4, the slab and one quartet block
      std::size_t d = 0;
      for (std::size_t s = 0; s < orb.nshell(); ++s) d = std::max<std::size_t>(d, orb.shell(s).nfunc);
      const std::size_t n4 = a.nmo[3];
      t.total += d * d * n * n4 + mo_eri_slab_bound(d, n, n4) + d * d * d * d;
      return t;
    }
  }
  throw std::invalid_argument("bite::workspace_bytes: unknown workload");
}

}  // namespace drv

std::size_t workspace_bytes(Workload what, const Basis& orb, const ExecOptions& opt, const WorkspaceArgs& args) {
  const drv::ThreadNeed n = drv::thread_need(what, orb, opt, args);
  const std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const std::size_t nt = static_cast<std::size_t>(drv::resolve_threads(opt.nthreads));
  if (n.shared > kMax / sizeof(double) || (nt != 0 && n.total > (kMax / sizeof(double)) / nt) ||
      n.shared + n.total * nt > kMax / sizeof(double))
    throw std::length_error("bite::workspace_bytes: the estimate does not fit in size_t (natoms / ndens too large)");
  return (n.shared + n.total * nt) * sizeof(double);
}

}  // namespace bite
