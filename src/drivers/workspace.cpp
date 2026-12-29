// Per-thread scratch accounting (bite/drivers.hpp: workspace_bytes, retained_bytes, ExecOptions::workspace_bytes_max,
// workspace_limit_error).
//
// ESTIMATE. A thread's scratch is set by the largest shell tuple it computes (kernel workspace, block buffers) plus
// row buffers that grow with nbf / naux / nmo. thread_need() runs the entry point itself once on the calling thread,
// single-threaded, for an ENVELOPE basis -- per angular momentum l of orb one shell with the most primitives of that
// l (its exponents, coefficients 1) and the most contractions of that l, two copies on two centres 1e-4 bohr apart
// (atoms 0 and 1; no primitive pair is dropped) -- with the FULL auxiliary basis where there is one, and records the high-water mark
// of the thread state (drv::detail::ProbeRecord: arena peaks plus every buffer's capacity; one state for the whole
// probe, so buffers of successive parallel regions add up as they do in a real call). Every shell tuple class of orb
// occurs in the envelope basis with at least the primitives and contractions of any real tuple of that class, and the
// sizes of the kernels' allocations grow with both, so the envelope's need bounds the real one (exception: a kernel that
// takes only segmented or short shells, see ket_batch_need). Screening is kept on
// with a threshold of 1e-300 (the Schwarz passes run, nothing is skipped). The parts that grow with the size of orb
// are added from the drivers' formulas (point potential: the transposed F and G of a point block; mo_eri: the
// fourth-index scratch, slab and block; B tensor: the row block of the inverse-root transform). Buffers that grow with
// a count (listed atoms, densities, charges, rank) are probed at a small count and grown by their size formulas (grown()). ao_values is probed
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
#include "drivers/hessians_3c_detail.hpp"
#include "integrals/deriv_kernels.hpp"
#include "drivers/mo_eri_plan.hpp"
#include "drivers/parallel.hpp"
#include "drivers/jk_rule.hpp"
#include "md/hermite_point_batch.hpp"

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
  return {rec.arena + rec.pair + rec.rest, rec.arena, 0, rec.pair};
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
/// different atoms in one quartet. The centres are 1e-4 bohr apart and every coefficient is 1: the builders drop no
/// primitive (pair), whatever a real pair of the class keeps (with centres 1.6 bohr apart they dropped tight ones, and
/// atoms close together exceeded the estimate).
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
    s.ncontr = ncmax;
    s.coefficients.assign(static_cast<std::size_t>(ncmax) * s.exponents.size(), 1.0);
    one.push_back(std::move(s));
  }
  std::vector<Shell> two;
  static constexpr std::array<std::array<double, 3>, 4> kCentres{
      {{0.0, 0.0, 0.0}, {0.9e-4, 0.8e-4, 1.1e-4}, {-0.7e-4, 1.3e-4, 0.5e-4}, {0.4e-4, -1.1e-4, 1.6e-4}}};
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

/// Charges of the NuclearDerivAtoms probe: a full batch of the pnucp kernels (kChargeChunk), whose R buffer no longer grows.
constexpr std::size_t kProbeCharges = 64;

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

/// Doubles of a need outside the two arenas.
std::size_t rest_of(const ThreadNeed& x) { return x.total - x.arena - x.pair; }

/// Covers both needs. A capped call reserves both arenas at their estimate, so the maximum is taken part by part: with
/// the maximum of the totals, a driver with small arenas and large vectors would find its share taken by the arenas
/// of the other one.
ThreadNeed tmax(const ThreadNeed& x, const ThreadNeed& y) {
  ThreadNeed r;
  r.arena = std::max(x.arena, y.arena);
  r.pair = std::max(x.pair, y.pair);
  r.total = sat_add(r.arena, r.pair, std::max(rest_of(x), rest_of(y)));
  return r;
}

std::size_t sat_r8(std::size_t n) { return n > kSat - 7 ? kSat : (n + 7) & ~std::size_t{7}; }

/// Need at large counts (listed atoms, densities, charges) from the probe p at small ones: an upper bound by construction.
/// Buffer i of a thread has b_i(n, s) doubles for the counts n and the shell tuple s, and with the probe's counts n0
///   max_s sum_i b_i(n, s) <= max_s sum_i b_i(n0, s) + sum_i max_s [b_i(n, s) - b_i(n0, s)],
/// i.e. the probe plus the growth of every count-dependent buffer at the largest shells. (A line through two probes is
/// no bound: the maximum over s is convex in n.) arena: that growth in ws, each buffer rounded up to 8 (r8(x + y) <=
/// r8(x) + r8(y)); v0, v: doubles of the count-dependent vectors at the largest shells at n0 (which the probe holds, as
/// the envelope has those shells) and at n.
ThreadNeed grown(const ThreadNeed& p, std::size_t arena, std::size_t v0, std::size_t v) {
  const std::size_t rest = rest_of(p);
  ThreadNeed r;
  r.arena = sat_add(p.arena, arena);
  r.pair = p.pair;
  r.total = sat_add(r.arena, r.pair, sat_add(rest - std::min(rest, v0), v));
  return r;
}

/// max over the shell pairs (a, b) of env of f(a, b) -> doubles
template <class F>
std::size_t max_pair(const Basis& env, F&& f) {
  std::size_t m = 0;
  for (std::size_t i = 0; i < env.nshell(); ++i)
    for (std::size_t j = 0; j < env.nshell(); ++j) m = std::max<std::size_t>(m, f(env.shell(i), env.shell(j)));
  return m;
}
std::size_t pad4(std::size_t n) { return (n + 3) & ~std::size_t{3}; }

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

/// Upper bounds (doubles) of what one pair takes in the thread's workspace in the point-potential drivers, the largest
/// over the pairs of shell classes (l, primitives, contractions) of the real basis: the envelope basis does not hold
/// every class pair, and its points do not reach every path. Every term is one allocation of
/// src/drivers/point_potential.cpp, for a block of kPointPotentialBlock points.
struct PointPairNeed {
  std::size_t call = 0;  ///< run(), values: on top of the block's own buffers
  std::size_t grid = 0;  ///< grid_fill, with the block's coordinates and pair data the plan does not hold
};
PointPairNeed point_potential_pair_need(const Basis& orb) {
  constexpr std::size_t np = kPointPotentialBlock;
  const auto r8 = [](std::size_t x) { return std::max<std::size_t>((x + 7) & ~std::size_t{7}, 8); };
  const auto pad4 = [](std::size_t x) { return (x + 3) & ~std::size_t{3}; };
  const auto z = [](auto x) { return static_cast<std::size_t>(x); };
  std::map<std::array<int, 3>, std::vector<std::size_t>> cls;  // the keys count (a type already used in this file)
  for (std::size_t i = 0; i < orb.nshell(); ++i)
    cls[{orb.shell(i).l, static_cast<int>(orb.shell(i).nprim), static_cast<int>(orb.shell(i).ncontr)}];
  PointPairNeed r;
  for (const auto& ka : cls)
    for (const auto& kb : cls) {
      const std::array<int, 3>&a = ka.first, &b = kb.first;
      const auto nf = [&](int l) { return z(orb.angular() == Angular::Spherical ? 2 * l + 1 : (l + 1) * (l + 2) / 2); };
      const std::size_t nfa = nf(a[0]), nfb = nf(b[0]), da = nfa * z(a[2]), db = nfb * z(b[2]), nrows = da * db;
      const std::size_t nc = z(a[1]) * z(b[1]), nh = z(md::nherm(a[0] + b[0])), K = nc * nh;
      const std::size_t scr = r8(md::hermite_r_point_box_scratch(a[0] + b[0], np)), xyz = r8(3 * np);
      // Hermite rows (one cache line longer for a small product; dropped primitives can make a pair small), scratch,
      // coordinates of the kept points, A and its spread copy, gathered F rows and G row
      r.call = std::max(r.call, r8(K * np + 8 * std::min(K, kPointPotentialSmallK)) + scr + xyz + 2 * r8(nrows * np) +
                                    r8((da + db) * np) + r8(np));
      // kept primitive pairs of an entry
      const std::size_t m = std::min({nc, kPointPotentialSmallK / nh, kPointPotentialSmallWork / (nrows * nh)});
      if (m == 0) continue;
      // make_shell_pair_data: indices, candidates, 1-D factors, E and for general contractions Eu, weights
      std::size_t pd = r8((z(a[1] + b[1]) + 1) / 2) + r8(7 * nc) + r8(nc) + r8(3 * nc * md::e_size(a[0], b[0])) +
                       r8(m * nh * pad4(nrows));
      if (a[2] * b[2] > 1) pd += r8(m * nh * pad4(nfa * nfb)) + r8(m * z(a[2] * b[2]));
      r.grid = std::max(r.grid, xyz + pd + r8(m * nh * (np + 8)) + scr);
    }
  return r;
}

void require_aux(const WorkspaceArgs& a, const char* what) {
  if (!a.aux) throw std::invalid_argument(std::string("bite::workspace_bytes: ") + what + " needs args.aux");
}

}  // namespace

/// Arena of the ket batches of build_jk (kernel::coulomb_4c_tile), which the envelope can hide: it takes segmented
/// spherical pairs with la + lb <= kTileMaxL, and in the envelope a generally contracted or a long shell of the same l
/// makes these pairs go to coulomb_4c. A thread holds `held` for a whole chunk and allocates on top of it either what
/// the envelope's calls need (coulomb_4c, J-engine) or `kernel`, so arena <= held + max(envelope arena, kernel). Both
/// depend on the l of the two shells only. The number of primitives is no condition here: primitive screening can
/// bring any pair below the kernel's limit.
struct KetBatchNeed {
  std::size_t held = 0, kernel = 0;
};
static KetBatchNeed ket_batch_need(const Basis& orb) {
  std::array<bool, kernel::kTileMaxL + 1> seg{};  // l with a segmented shell
  if (orb.angular() == Angular::Spherical)
    for (std::size_t i = 0; i < orb.nshell(); ++i)
      if (const ShellView s = orb.shell(i); s.l <= kernel::kTileMaxL && s.ncontr == 1) seg[static_cast<std::size_t>(s.l)] = true;
  KetBatchNeed r;
  int lk = -1;  // largest L of a pair
  for (int la = 0; la <= kernel::kTileMaxL; ++la)
    for (int lb = 0; la + lb <= kernel::kTileMaxL; ++lb)
      if (seg[static_cast<std::size_t>(la)] && seg[static_cast<std::size_t>(lb)]) lk = std::max(lk, la + lb);
  if (lk < 0) return r;
  r.held = kJKTile * kJKTileBlock;
  for (int la = 0; la <= kernel::kTileMaxL; ++la)
    for (int lb = 0; la + lb <= kernel::kTileMaxL; ++lb)
      if (seg[static_cast<std::size_t>(la)] && seg[static_cast<std::size_t>(lb)])
        r.kernel = std::max(r.kernel, kernel::coulomb_4c_tile_workspace(la, lb, lk));  // grows with L_cd
  return r;
}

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
        // J alone (the quartets that the ket batches take do not reach the J-engine). The bound still holds: the
        // J-engine vectors are sized over all kept pairs, batched or not, and a real pair that the batches refuse
        // has an envelope pair of its class that they refuse too. Keep this if those vectors are ever sized by the
        // refused pairs only. A real J + K call can use both paths on one thread: the vectors of both plus the
        // larger arena peak.
        const ThreadNeed full = probe([&] { build_jk(env, nd, D.data(), J.data(), K.data(), o); });
        if (!je) return full;
        const ThreadNeed jeng = probe([&] { build_jk(env, nd, D.data(), J.data(), nullptr, o); });
        const std::size_t arena = std::max(full.arena, jeng.arena);
        return ThreadNeed{(full.total - full.arena) + (jeng.total - jeng.arena) + arena, arena};
      });
      // The ket batches of orb. Where the envelope has such pairs too, `held` is counted twice (22.5 KB per thread).
      const KetBatchNeed kb = ket_batch_need(orb);
      const std::size_t arena = kb.held + std::max(t.arena, kb.kernel);
      t.total += arena - t.arena;
      t.arena = arena;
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
        return tmax(g, j);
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
      const PointPairNeed pn = point_potential_pair_need(orb);
      const std::size_t arena = std::max(pn.call + extra + more, pn.grid);  // PointPotentialGrid construction: grid
      return tmax(t, ThreadNeed{arena, arena, 0, 0});
    }
    case Workload::NuclearDerivAtoms: {
      const int ord = a.order;
      // charges: one per listed atom or per atom of orb, or args.ndens if that is more
      std::vector<int> oat;
      for (std::size_t s = 0; s < orb.nshell(); ++s) oat.push_back(orb.shell(s).atom);
      std::sort(oat.begin(), oat.end());
      oat.erase(std::unique(oat.begin(), oat.end()), oat.end());
      const std::size_t U = std::max<std::size_t>(a.natoms, 1), nq = std::max({U, oat.size(), a.ndens});
      // the probe: at most two listed atoms (the envelope's) and kProbeCharges charges, one group per listed atom
      const std::size_t U0 = std::min<std::size_t>(U, 2), nq0 = std::min(nq, kProbeCharges), dU = U - U0, dq = nq - nq0;
      const std::size_t ncomp = static_cast<std::size_t>((ord + 1) * (ord + 2) / 2);
      const auto drv_need = [&](std::uint64_t k) { return cached((h.h * 37ULL + k) * 1000003ULL + 8 * nq0 + U0, [&] {
        std::vector<int> at(U0);
        for (std::size_t c = 0; c < U0; ++c) at[c] = static_cast<int>(c);
        std::vector<PointCharge> q;
        std::vector<int> qa;
        for (std::size_t c = 0; c < nq0; ++c) {
          const double x = static_cast<double>(c);
          q.push_back({1.0 + x, {0.1 + 0.6 * x, -0.2 + 0.3 * x, 0.3 + 1.1 * x}});
          qa.push_back(static_cast<int>(c));
        }
        const int nat = static_cast<int>(std::max<std::size_t>(nq0, 2));
        std::vector<double> out(U0 * 3 * ncomp * ne * ne), D(ne * ne, 1.0), g(3 * static_cast<std::size_t>(nat));
        if (k == 0) return probe([&] { nuclear_deriv_atoms(env, q, qa, at, out.data(), o); });
        if (k == 1) return probe([&] { multipole_deriv_atoms(env, {0.2, 0.1, 0.4}, ord, at, out.data(), o); });
        if (k == 2) return probe([&] { pnucp_deriv_atoms(env, q, qa, at, out.data(), o); });
        return probe([&] { pnucp_gradient(env, q, D.data(), qa, nat, g.data(), o); });
      }); };
      const auto z = [](auto x) { return static_cast<std::size_t>(x); };
      const std::size_t d = max_nfunc(env), b3 = 3 * d * d;
      // vectors of the matrix drivers: X[U][3 blk], and dA with dC of every group and of all charges [2 + groups][3 blk]
      const auto vec = [&](std::size_t u) { return sat_add(sat_mul(u, b3), sat_mul(sat_add(u, 2), b3)); };
      // nuclear_deriv_groups: W [groups + 1][primitive pairs][nherm(L + 1)], XC [3][groups + 1][padded rows]
      const std::size_t gw = max_pair(env, [&](const ShellView& x, const ShellView& y) { return z(x.nprim) * z(y.nprim) * z(md::nherm(x.l + y.l + 1)); });
      ThreadNeed t = grown(drv_need(0), sat_add(sat_r8(sat_mul(dU, gw)), sat_r8(sat_mul(dU, 3 * pad4(d * d)))), vec(U0), vec(U));
      // multipole_deriv_atoms: X[U][3 ncomp blk]
      t = tmax(t, grown(drv_need(1), 0, sat_mul(U0, ncomp * b3), sat_mul(U, ncomp * b3)));
      if (env.max_l() <= 8) {
        // pnucp_deriv_blocks: acc [3 groups + 6][cartesian block], Rg [groups][nherm(L + 3)], position and charge of
        // every charge; pnucp_deriv_contracted: the same and one more per charge, and the vector gq[3 charges]
        const std::size_t ga = max_pair(env, [&](const ShellView& x, const ShellView& y) { return z(kernel::cart_block_dim(x)) * z(kernel::cart_block_dim(y)); });
        const std::size_t gr = z(md::nherm(2 * env.max_l() + 3));
        const std::size_t ab = sat_add(sat_r8(sat_mul(dU, 3 * ga)), sat_r8(sat_mul(dU, gr)), sat_mul(4, sat_r8(dq)));
        t = tmax(t, grown(drv_need(2), ab, vec(U0), vec(U)));
        t = tmax(t, grown(drv_need(3), sat_mul(5, sat_r8(dq)), 3 * nq0, sat_mul(3, nq)));
      }
      return t;
    }
    case Workload::CoulombDerivAtoms: {
      // without args.aux: coulomb_2c_deriv_atoms of orb as the auxiliary basis
      const bool only2c = a.aux == nullptr;
      const std::size_t nd = std::max<std::size_t>(a.ndens, 1);
      const std::size_t U = std::max<std::size_t>(a.natoms, 1), U0 = std::min<std::size_t>(U, 2);
      // the probe: one density / vector, at most two listed atoms (the envelope's). Every pair on two atoms then takes
      // the A and the C derivative of every auxiliary shell, the largest set of the drivers. The two-index form runs on the
      // envelope of the auxiliary basis: of the full one it would skip the shells of the atoms not listed.
      const Basis env2 = only2c ? env : envelope(*a.aux);
      const auto drv_need = [&](std::uint64_t k) { return cached((h.h * 41ULL + k) * 1000003ULL + U0, [&] {
        std::vector<int> at(U0);
        for (std::size_t c = 0; c < U0; ++c) at[c] = static_cast<int>(c);
        const std::size_t naux = only2c ? ne : std::max(env2.nbf(), a.aux->nbf());
        const std::vector<double> D(ne * ne, 1.0), c(naux, 1.0);
        std::vector<double> out(U0 * 3 * std::max(naux, ne * ne));
        if (k == 0) return probe([&] { coulomb_2c_deriv_atoms(env2, 1, c.data(), at, out.data(), o); });
        if (k == 1) return probe([&] { coulomb_3c_deriv_atoms_density(env, *a.aux, 1, D.data(), at, out.data(), o); });
        return probe([&] { coulomb_3c_deriv_atoms_coefficients(env, *a.aux, 1, c.data(), at, out.data(), o); });
      }); };
      // two-index form, vectors: X[nd][U][3][d], s[nd][3][d]
      const std::size_t d2 = 3 * max_nfunc(env2);
      ThreadNeed t = grown(drv_need(0), 0, (U0 + 1) * d2, sat_mul(nd, sat_add(U, 1), d2));
      if (only2c) return t;
      // density form: the contracted pair has nd rows instead of the block's: core3's product [3][d aux][padded nd];
      // vectors: the blocks of A and C [2][3][nd][d aux], keep[nd] (32 bit)
      const auto pad = [](std::size_t x) { return sat_mul(4, x / 4 + (x % 4 != 0)); };
      t = tmax(t, grown(drv_need(1), sat_r8(sat_mul(d2, pad(nd) - pad(1))), 2 * d2, sat_add(sat_mul(2 * d2, nd), nd / 2)));
      // coefficient form (coulomb_3c_deriv_ket_contracted): Wc[nd][primitive pairs][nherm(L + 1)] and the product
      // [3][nd][padded rows]; vectors: X[nd][U][3 blk], the values of A and C [2][nd][3 blk], keep[nd]
      const std::size_t d = max_nfunc(env), b3 = 3 * d * d;
      const std::size_t gw = max_pair(env, [](const ShellView& x, const ShellView& y) {
        return static_cast<std::size_t>(x.nprim) * static_cast<std::size_t>(y.nprim) * static_cast<std::size_t>(md::nherm(x.l + y.l + 1));
      });
      t = tmax(t, grown(drv_need(2), sat_add(sat_r8(sat_mul(nd - 1, gw)), sat_r8(sat_mul(nd - 1, 3 * pad4(d * d)))), (U0 + 2) * b3,
                        sat_add(sat_mul(nd, sat_add(U, 2), b3), nd / 2)));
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
        ThreadNeed r = probe([&] { coulomb_3c_deriv_atoms_mo(env, *a.aux, c, c, at, sink, o); });
        r = tmax(r, probe([&] { coulomb_3c_deriv_atoms_half(env, *a.aux, c, at, sink, o); }));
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
      // one density: J and K are accumulated from the derivative blocks, no buffer of a thread grows with ndens or natoms
      ThreadNeed t = cached(h.h, [&] {
        // four atoms, all listed: a quartet on four different atoms needs the three-centre kernel set
        const Basis env4 = envelope_basis(orb, 4);
        const std::size_t n4 = env4.nbf();
        const std::vector<double> D(n4 * n4, 1.0);
        const std::vector<int> at{0, 1, 2, 3};
        std::vector<double> J(4 * 3 * n4 * n4), K(J.size());
        return probe([&] { coulomb_4c_deriv_jk(env4, 1, D.data(), at, J.data(), K.data(), o); });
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
        ThreadNeed r = probe([&] { coulomb_2c_hessian_general(aux_env, G.data(), 2, out.data(), o); });
        if (only2c) return r;
        const std::size_t m = a.aux->nbf();
        Coulomb3cWeights w;
        w.block = [&](std::size_t i, std::size_t j, double* buf) {
          const std::size_t len =
              static_cast<std::size_t>(env.shell(i).nfunc) * static_cast<std::size_t>(env.shell(j).nfunc) * m;
          std::fill(buf, buf + len, 1.0);
        };
        r = tmax(r, probe([&] { coulomb_3c_hessian_general(env, *a.aux, w, natp, out.data(), o); }));
        // the routes of coulomb_3c_hessian_lowrank: rank 1 (factorised), up to kLowRankFusedMaxRank (fused), above (general)
        for (const std::size_t rk : {std::size_t{1}, std::size_t{2}, bite::detail::kLowRankFusedMaxRank + 1}) {
          const std::vector<double> A(ne * rk, 1.0), C(m * rk, 1.0);
          r = tmax(r, probe([&] {
                     coulomb_3c_hessian_lowrank(env, *a.aux, A.data(), A.data(), C.data(), rk, natp, out.data(), o);
                   }));
        }
        return r;
      });
      if (!only2c && rank > 2 && rank <= bite::detail::kLowRankFusedMaxRank) {  // fused: probed at the rank itself
        t = tmax(t, cached(h.h * 7ULL + 100 + rank, [&] {
          int natp3 = 2;
          for (std::size_t k = 0; k < a.aux->nshell(); ++k) natp3 = std::max(natp3, a.aux->shell(k).atom + 1);
          const std::size_t m = a.aux->nbf();
          std::vector<double> out(9 * static_cast<std::size_t>(natp3) * static_cast<std::size_t>(natp3));
          const std::vector<double> A(ne * rank, 1.0), C(m * rank, 1.0);
          return probe([&] { coulomb_3c_hessian_lowrank(env, *a.aux, A.data(), A.data(), C.data(), rank, natp3, out.data(), o); });
        }));
      } else if (!only2c && rank > bite::detail::kLowRankFusedMaxRank) {
        // general: the weight blocks of coulomb_3c_hessian_general do not depend on the rank, only the coefficients of four
        // rows [4][rank] (lowrank_general) do
        t.total = sat_add(t.total, sat_mul(4, rank));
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
        return probe([&] { multipole_hessian(env, {0.2, 0.1, 0.4}, ord, D.data(), 2, out.data(), o); });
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
