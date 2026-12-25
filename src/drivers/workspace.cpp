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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <list>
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
ThreadNeed probe(F&& f) {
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
  return {rec.total, rec.arena};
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
Basis envelope_basis(const Basis& b) {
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
  for (int copy = 0; copy < 2; ++copy)
    for (Shell s : one) {
      s.center = copy == 0 ? std::array<double, 3>{0.0, 0.0, 0.0} : std::array<double, 3>{0.9, 0.8, 1.1};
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

void require_aux(const WorkspaceArgs& a, const char* what) {
  if (!a.aux) throw std::invalid_argument(std::string("bite::workspace_bytes: ") + what + " needs args.aux");
}

}  // namespace

ThreadNeed thread_need(Workload what, const Basis& orb, const ExecOptions& opt, const WorkspaceArgs& a) {
  check_exec(opt, "bite::workspace_bytes");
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
                                r8(2 * orb.nshell()) + r8(4 * kPointPotentialBlock);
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
    case Workload::AOValues:
      if (a.deriv < 0 || a.deriv > 3) throw std::invalid_argument("bite::workspace_bytes: AOValues needs deriv 0..3");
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
