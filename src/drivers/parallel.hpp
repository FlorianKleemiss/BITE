// Parallel task loop and task planner shared by the whole-tensor drivers (internal header).
//
// parallel_tasks(n, nthreads, f): tasks 0..n-1 are handed out dynamically (one atomic counter) to an
// OpenMP team of nthreads threads (<= 0: omp_get_max_threads(); never more threads than tasks); every
// thread owns one ThreadState (kernel workspace + scratch vectors) for the whole loop. The library never
// changes global OpenMP state. Exceptions thrown by a task stop the loop and are rethrown in the caller.
// Without OpenMP the loop runs serially.
//
// plan_tasks(...): splits "rows" of items (a bra pair and its ket pairs / auxiliary shells, ...) into
// contiguous item ranges of roughly equal estimated cost and returns them largest first, so that a
// dynamic schedule keeps fast and slow cores (hybrid P/E CPUs) busy until the very end. The planning
// itself runs in parallel. Tasks only decide WHO computes a block, never HOW: every output element is
// produced by one kernel call whose arguments do not depend on the plan, so results are bit-identical
// for every thread count.
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "bite/basis.hpp"
#include "bite/config.hpp"
#include "core/portability.hpp"
#include "drivers/options_check.hpp"
#include "integrals/workspace.hpp"

#if BITE_HAVE_OPENMP
#include <omp.h>
#endif

// an AVX2 copy must not emit ThreadState::fit as a weak symbol of its own (-O1); baseline code is left as it is
#if defined(BITE_ISA_AVX2_TU)
#define BITE_FIT_INLINE BITE_ALWAYS_INLINE
#else
#define BITE_FIT_INLINE
#endif

namespace bite::drv {

/// Per-thread scratch of one source file (ecp.cpp, ao_grid.cpp), held in the ThreadState. That of ao_grid.cpp is kept
/// between calls (release_memory() frees it, retained_bytes() counts it), that of ecp.cpp is freed after every call.
struct Retained {
  virtual ~Retained() = default;
  virtual std::size_t doubles() const noexcept = 0;
};

struct ThreadState {
  int tid = 0;  ///< 0 .. team size - 1, unique within one parallel_tasks call
  kernel::Workspace ws, pair_ws;
  std::vector<double> blk, tmp, buf, w;
  std::vector<std::uint32_t> ibuf;
  std::unique_ptr<Retained> ecp, ao;  ///< scratch of ecp.cpp and of ao_grid.cpp; freed with the state
  /// Doubles this thread may hold in a call under ExecOptions::workspace_bytes_max (0: no limit); set by
  /// parallel_tasks for the duration of one call only.
  std::size_t limit = 0;
  /// Budget::id of the capped call this state was created for (0: none); BudgetedState replaces states of others.
  std::uint64_t budget_id = 0;

  /// v.resize(n); under a limit the capacity grows to exactly n (no doubling), so that what is held stays what was
  /// needed. Without a limit exactly v.resize(n).
  template <class T>
  BITE_FIT_INLINE void fit(std::vector<T>& v, std::size_t n) {
    if (limit != 0 && v.capacity() < n) v.reserve(n);
    v.resize(n);
  }
  /// v.assign(n, T{}) with the same exact-capacity rule as fit().
  template <class T>
  void fit_zero(std::vector<T>& v, std::size_t n) {
    if (limit != 0 && v.capacity() < n) v.reserve(n);
    v.assign(n, T{});
  }

  /// High-water mark in doubles: the arenas' peaks (exact if they track it, else their capacity) plus every vector
  /// and the ecp / ao scratch (which only grow).
  std::size_t peak() const noexcept { return ws.peak() + pair_ws.peak() + (retained() - ws.capacity() - pair_ws.capacity()); }
  void reset_peak() noexcept {
    ws.reset_peak();
    pair_ws.reset_peak();
  }

  /// held() plus the scratch of ecp.cpp (during a call only) and ao_grid.cpp. held() decides whether a state is kept.
  std::size_t retained() const noexcept { return held() + (ecp ? ecp->doubles() : 0) + (ao ? ao->doubles() : 0); }

  /// doubles held (workspaces + vectors)
  std::size_t held() const noexcept {
    return ws.capacity() + pair_ws.capacity() + blk.capacity() + tmp.capacity() + buf.capacity() + w.capacity() +
           ibuf.capacity() / 2;
  }
};

namespace detail {
/// Scratch limit of the drivers running on this (calling) thread: installed by WorkspaceBudget for one driver call
/// (ExecOptions::workspace_bytes_max), read by resolve_threads and parallel_tasks.
struct Budget {
  int threads = 1;              ///< team size at most
  std::size_t per_thread = 0;   ///< doubles each thread may hold (its ThreadState::retained())
  std::size_t arena = 0;        ///< doubles reserved up front in the thread's workspace ws (the estimated need)
  std::size_t pair = 0;         ///< the same for its second arena pair_ws
  std::size_t arena_limit = 0;  ///< cap on the workspace capacity (per_thread minus the estimated rest)
  std::size_t shared = 0;       ///< doubles of the call's fixed buffers (ThreadNeed::shared)
  std::size_t spare = 0;        ///< doubles of the cap beyond the estimate of ONE thread (shared + total): batch buffers
  int nt_req = 1;               ///< the team asked for (before the cap cut it)
  std::size_t rest_cap = 0;     ///< doubles of the cap after `shared`
  std::size_t total = 0;        ///< ThreadNeed::total
  std::size_t rest = 0;         ///< total minus arena
  const char* where = "";
  std::size_t cap_bytes = 0;
  std::uint64_t id = 0;  ///< unique per WorkspaceBudget (ThreadState::budget_id)
};
inline const Budget*& current_budget() noexcept {
  thread_local const Budget* b = nullptr;
  return b;
}
/// Estimate probe (src/drivers/workspace.cpp): drivers run on the calling thread with fresh thread states whose
/// high-water marks are recorded here; budgets are not applied while a probe runs.
struct ProbeRecord {
  std::size_t rest = 0;   ///< largest ThreadState::peak() without the arenas (vectors, ecp / ao scratch)
  std::size_t arena = 0;  ///< largest ws.peak()
  std::size_t pair = 0;   ///< largest pair_ws.peak()
  std::unique_ptr<ThreadState> st;  ///< the state of every parallel region of the probe (as a real thread keeps it)
  bool busy = false;                ///< st lent out (a nested region gets a fresh state)
};
inline ProbeRecord*& current_probe() noexcept {
  thread_local ProbeRecord* p = nullptr;
  return p;
}

// One ThreadState per OS thread is kept between parallel_tasks calls (OpenMP keeps its threads), so that
// workspaces and block buffers are not allocated -- and their fresh pages not faulted in, which serialises
// in the OS when many threads do it at once -- in every driver call. A state is lent to one parallel_tasks
// call at a time (a nested call on the same thread gets a fresh one); states holding more than kKeepDoubles
// after a call are released. Every slot is registered process-wide so that release_thread_states() (from
// bite::release_memory, any thread) can free the states of all threads; the busy flag is taken atomically
// by both sides, so a state is never freed while a driver uses it (a lease that finds its slot taken by a
// concurrent release just uses a fresh state).
inline constexpr std::size_t kKeepDoubles = std::size_t{1} << 23;  // 64 MiB per thread
struct StateSlot;
struct SlotRegistry {
  std::mutex m;
  std::vector<StateSlot*> slots;
};
/// Never destroyed (thread-local slots of threads that exit late unregister themselves from it). Defined in
/// drivers.cpp: inline, a program using bite.dll (the unit tests) would have a registry of its own.
SlotRegistry& slot_registry();
struct StateSlot {
  std::unique_ptr<ThreadState> st;
  std::atomic<bool> busy{false};
  StateSlot() {
    SlotRegistry& r = slot_registry();
    std::lock_guard<std::mutex> lk(r.m);
    r.slots.push_back(this);
  }
  ~StateSlot() {
    SlotRegistry& r = slot_registry();
    std::lock_guard<std::mutex> lk(r.m);
    r.slots.erase(std::remove(r.slots.begin(), r.slots.end(), this), r.slots.end());
  }
  StateSlot(const StateSlot&) = delete;
  StateSlot& operator=(const StateSlot&) = delete;
};
inline StateSlot& state_slot() {
  thread_local StateSlot slot;
  return slot;
}
class StateLease {
 public:
  StateLease() : StateLease(current_probe()) {}
  /// probe: an estimate probe of the calling thread (parallel_tasks passes its caller's): the probe's own state is
  /// used and measured instead of the kept one.
  explicit StateLease(ProbeRecord* probe) : probe_(probe) {
    StateSlot& s = state_slot();
    if (probe) {
      if (!probe->busy) {
        if (!probe->st) probe->st = std::make_unique<ThreadState>();
        probe->busy = true;
        p_ = probe->st.get();
      } else {
        own_ = std::make_unique<ThreadState>();
        p_ = own_.get();
      }
    } else if (!s.busy.exchange(true, std::memory_order_acquire)) {
      if (!s.st) s.st = std::make_unique<ThreadState>();
      pooled_ = true;
      p_ = s.st.get();
    } else {
      own_ = std::make_unique<ThreadState>();
      p_ = own_.get();
    }
  }
  ~StateLease() {
    if (probe_) {
      const std::size_t a = p_->ws.peak(), b = p_->pair_ws.peak();
      probe_->rest = std::max(probe_->rest, p_->peak() - a - b);
      probe_->arena = std::max(probe_->arena, a);
      probe_->pair = std::max(probe_->pair, b);
      if (!own_) probe_->busy = false;
    }
    if (!pooled_) return;
    StateSlot& s = state_slot();
    s.st->ecp.reset();  // its angular tables belong to one geometry and are large (tens of MB): never kept (W53 Q54)
    if (p_->held() > kKeepDoubles) s.st.reset();
    s.busy.store(false, std::memory_order_release);
  }
  StateLease(const StateLease&) = delete;
  StateLease& operator=(const StateLease&) = delete;
  ThreadState& get() noexcept { return *p_; }

 private:
  ThreadState* p_ = nullptr;
  std::unique_ptr<ThreadState> own_;
  bool pooled_ = false;
  ProbeRecord* probe_ = nullptr;
};

[[noreturn]] void throw_thread_over_limit(const Budget& b, std::size_t held);

/// A new Budget::id, unique in the process (one atomic counter in src/drivers/workspace.cpp). Not a static inside
/// the WorkspaceBudget constructor: that is a template (one counter per `need` type, i.e. per driver), so the first
/// capped call of every driver got id 1 and kept the thread state of another driver's capped call (XREV2 F1).
std::uint64_t next_budget_id() noexcept;

/// Applies a budget to the leased state for one parallel_tasks call: a kept state holding more than the allotment is
/// replaced by a fresh one, both arenas get their limit and their estimated need in one block each, and the limits are
/// removed again when the call ends (the state is kept for uncapped calls as usual). Nothing then grows by doubling, so
/// what a thread holds does not depend on the order in which it meets the shell tuples (R14 F5).
class BudgetedState {
 public:
  BudgetedState(ThreadState& st, const Budget* b) : st_(st), b_(b) {
    if (!b) return;
    // every thread of a capped call starts from a fresh state shaped for the cap: a kept state from an uncapped
    // call (or another budget) may hold less than the share but carry a doubled arena or vector capacities, so its
    // buffers could pass the share once they grow to their real sizes (R10 review, mo_eri). Later parallel regions
    // of the same call keep the state shaped here.
    if (st.budget_id != b->id || st.retained() > b->per_thread) {
      const int tid = st.tid;
      st = ThreadState{};
      st.tid = tid;
      st.budget_id = b->id;
    }
    st.limit = b->per_thread;
    st.ws.reserve(std::min(b->arena, b->arena_limit));
    st.pair_ws.reserve(std::min(b->pair, b->per_thread));
    limit_arena();
  }
  ~BudgetedState() {
    if (!b_) return;
    st_.limit = 0;
    st_.ws.set_limit(0);
    st_.pair_ws.set_limit(0);
  }
  /// After each task: the state must hold at most the allotment.
  void check() const {
    if (!b_) return;
    if (st_.retained() > b_->per_thread) throw_thread_over_limit(*b_, st_.retained());
    limit_arena();
  }
  BudgetedState(const BudgetedState&) = delete;
  BudgetedState& operator=(const BudgetedState&) = delete;

 private:
  // an arena may grow into what the thread's other buffers leave of its share (the estimate splits the share
  // between them, but the arena of the real basis may need more and the buffers less than in the probe)
  void limit_arena() const {
    const std::size_t held = st_.retained();
    for (kernel::Workspace* w : {&st_.ws, &st_.pair_ws}) {
      const std::size_t other = held - w->capacity();
      w->set_limit(b_->per_thread > other ? b_->per_thread - other : 1);
    }
  }
  ThreadState& st_;
  const Budget* b_;
};

// Arenas of the per-call shell-pair / one-centre tables (their data must live for a whole driver call, across
// several parallel regions) are recycled between calls through a process-wide pool, for the same reason as
// the thread states (no fresh pages per call). At most kPoolDoubles are kept.
inline constexpr std::size_t kPoolDoubles = std::size_t{1} << 25;  // 256 MiB
class ArenaPool {
 public:
  static ArenaPool& get() {
    static ArenaPool pool;
    return pool;
  }
  std::unique_ptr<kernel::Workspace> acquire() {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        std::unique_ptr<kernel::Workspace> w = std::move(free_.back());
        free_.pop_back();
        held_ -= w->capacity();
        return w;
      }
    }
    return std::make_unique<kernel::Workspace>();
  }
  /// Never throws (it runs in ~PooledArena, also while a std::bad_alloc unwinds): an arena the pool cannot take
  /// -- the pool is full, or its list cannot grow (after clear() it has no capacity, so the first arena returned
  /// allocates) -- is dropped, i.e. freed outside the lock by w's destructor.
  void release(std::unique_ptr<kernel::Workspace> w) noexcept {
    if (!w) return;
    w->release(kernel::Workspace::Mark{});
    const std::size_t c = w->capacity();
    std::lock_guard<std::mutex> lk(m_);
    if (held_ + c > kPoolDoubles) return;  // dropped
    try {
      free_.push_back(std::move(w));
    } catch (...) {  // std::bad_alloc growing free_: push_back had no effect, w still owns the arena (dropped)
      return;
    }
    held_ += c;
  }
  /// Frees every pooled arena (arenas in use stay with their owners and return later).
  void clear() {
    std::vector<std::unique_ptr<kernel::Workspace>> drop;
    {
      std::lock_guard<std::mutex> lk(m_);
      drop.swap(free_);
      held_ = 0;
    }
  }
  /// doubles held by the pool
  std::size_t held() {
    std::lock_guard<std::mutex> lk(m_);
    return held_;
  }

 private:
  std::mutex m_;
  std::vector<std::unique_ptr<kernel::Workspace>> free_;
  std::size_t held_ = 0;
};
/// Frees the kept ThreadState of every thread whose state is not in use; returns nothing.
inline void release_thread_states() {
  SlotRegistry& r = slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  for (StateSlot* s : r.slots) {
    bool expected = false;
    if (s->busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      s->st.reset();
      s->busy.store(false, std::memory_order_release);
    }
  }
}

/// Tests and measurements: peak tracking (kernel::Workspace::set_tracking) on or off for the arenas of the thread
/// states kept now (states in use are skipped), so that ThreadState::peak() of the next calls is exact.
inline void track_kept_states(bool on) {
  SlotRegistry& r = slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  for (StateSlot* s : r.slots) {
    bool expected = false;
    if (!s->busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) continue;
    if (s->st) {
      s->st->ws.set_tracking(on);
      s->st->pair_ws.set_tracking(on);
    }
    s->busy.store(false, std::memory_order_release);
  }
}

/// Doubles held by the kept ThreadStates of all threads (states in use are skipped; approximate while drivers run).
inline std::size_t thread_states_held() {
  SlotRegistry& r = slot_registry();
  std::lock_guard<std::mutex> lk(r.m);
  std::size_t n = 0;
  for (StateSlot* s : r.slots) {
    bool expected = false;
    if (s->busy.compare_exchange_strong(expected, true, std::memory_order_acquire)) {
      if (s->st) n += s->st->retained();
      s->busy.store(false, std::memory_order_release);
    }
  }
  return n;
}
}  // namespace detail

/// Bytes of memory the drivers keep between calls (thread workspaces, arena pool, 4c scratch buffer);
/// defined in drivers.cpp (for tests).
std::size_t retained_bytes();
/// Test hook (drivers.cpp): coulomb_4c behaves as if its packed scratch buffer could not be allocated and
/// takes the direct-scatter fallback. Not for production use.
void force_4c_fallback(bool on);
/// Test hook (point_potential.cpp): pair-data doubles per chunk of the point-potential drivers; 0 restores the
/// default (256 MiB). Small values force many chunks on small bases. GLOBAL, process-wide setting read at the
/// start of every point-potential call (affects calls on all threads): test-only, not for production use.
void set_point_potential_chunk_doubles(std::size_t doubles);
/// Test hook (ri_exchange.cpp): RiExchange objects made while it is on always take the screened path (threshold > 0 and
/// finite input). GLOBAL, test-only.
void set_ri_exchange_always_screen(bool on);
/// Test hook: the next RiExchange task number `task` throws std::runtime_error (once); < 0: off. GLOBAL, test-only.
void set_ri_exchange_fault(long task);
/// Test hook (point_potential.cpp): the paths of issue #47 in point_potential / contract_point_potential (block
/// tests of the screening, gathered contraction of partly kept blocks) on (default) or off. Off runs the per-point
/// rule alone and the indexed contraction; the results are bit-identical either way. GLOBAL, process-wide, test-only.
void set_point_potential_block_tests(bool on);
/// Test hook (point_potential.cpp): (pair, point block) outcomes of the value screening summed over all calls since
/// the last reset: skipped whole, kept whole, tested per point; and the (pair, point)s computed. GLOBAL, test-only.
struct PointPotentialBlockStats {
  std::size_t skip, keep, per_point, computed;
};
PointPotentialBlockStats point_potential_block_stats(bool reset = false);

/// A Workspace taken from (and returned to) detail::ArenaPool.
class PooledArena {
 public:
  PooledArena() : w_(detail::ArenaPool::get().acquire()) {}
  ~PooledArena() { detail::ArenaPool::get().release(std::move(w_)); }  // release() is noexcept
  PooledArena(PooledArena&& o) noexcept = default;
  PooledArena& operator=(PooledArena&&) = delete;
  PooledArena(const PooledArena&) = delete;
  PooledArena& operator=(const PooledArena&) = delete;
  kernel::Workspace& operator*() noexcept { return *w_; }

 private:
  std::unique_ptr<kernel::Workspace> w_;
};

/// Relative cost weight of a shell for task planning: the cost of a shell tuple (pair, triple, quartet) is
/// estimated as the product of its shells' weights. Fitted to measured times of the Hermite kernels (one
/// shell pair against a whole auxiliary basis): time ~ 1.7^(sum of l) x (product of primitives + overhead).
inline double shell_cost(const ShellView& s) {
  double w = static_cast<double>(s.nprim) + 0.5 * static_cast<double>(s.ncontr);
  for (int l = 0; l < s.l; ++l) w *= 1.7;
  return w;
}

/// Threads of the team for an ExecOptions::nthreads value (>= 1; 1 without OpenMP). Every thread count of the
/// drivers passes here, so a value above bite::max_nthreads is rejected (std::invalid_argument, in every build)
/// before a team is started; entry points that validate their options up front (check_exec) report it earlier.
/// Under a WorkspaceBudget of the calling thread (ExecOptions::workspace_bytes_max) at most its thread count.
inline int resolve_threads(int nthreads) {
  check_nthreads(nthreads, "bite");
#if BITE_HAVE_OPENMP
  int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
#else
  (void)nthreads;
  int nt = 1;
#endif
  if (nt < 1) nt = 1;
  if (const detail::Budget* b = detail::current_budget()) nt = std::min(nt, b->threads);
  return nt;
}

/// Per-thread scratch (doubles) one thread of a driver needs: everything its ThreadState holds (total) and the
/// parts of it in the arenas ws (arena) and pair_ws (pair).
struct ThreadNeed {
  std::size_t total = 0;
  std::size_t arena = 0;
  /// Doubles the call holds once, whatever the number of threads (fixed buffers of a deterministic plan: the Hessian
  /// chunk accumulators, the multipole_hessian slots; part of the smallest working set). workspace_bytes adds them
  /// once; the budget takes them off the cap before it divides the rest over the threads.
  std::size_t shared = 0;
  std::size_t pair = 0;
};

[[noreturn]] void throw_budget_too_small(const char* where, std::size_t cap_bytes, std::size_t need_bytes);

/// One thread's scratch estimate in doubles (src/drivers/workspace.cpp; bite::workspace_bytes is this times the
/// threads, in bytes).
ThreadNeed thread_need(Workload what, const Basis& orb, const ExecOptions& opt, const WorkspaceArgs& args);

/// The envelope basis of the estimate (src/drivers/workspace.cpp; exposed for tests).
Basis envelope_basis(const Basis& b);
Basis envelope_basis(const Basis& b, int ncentre);

/// Points per task of the point-potential drivers (src/drivers/point_potential.cpp; used by the estimate).
inline constexpr std::size_t kPointPotentialBlock = 128;
/// Small products of the point-potential drivers (tgemm, and the only ones PointPotentialGrid keeps): at most this many
/// Hermite rows K = nprim nherm, and nrows K at most kPointPotentialSmallWork. Used by the estimate.
inline constexpr std::size_t kPointPotentialSmallK = 256;
inline constexpr std::size_t kPointPotentialSmallWork = 1024;

/// ExecOptions::workspace_bytes_max for one driver call (RAII, on the calling thread; nests). With a limit, need()
/// (-> ThreadNeed, the estimate of bite::workspace_bytes for one thread) is evaluated and the team is cut to
/// floor(limit / need) threads (results are bit-identical for every thread count); each thread may then hold
/// limit / threads doubles, its workspace is limited to that minus the estimated rest, and a state that ends a task
/// above its allotment throws workspace_limit_error. A limit below one thread's need throws workspace_limit_error
/// here, before any work. Without a limit (0, the default) nothing happens and need() is not called.
class WorkspaceBudget {
 public:
  template <class Need>
  WorkspaceBudget(const ExecOptions& opt, const char* where, Need&& need) {
    // a budget of an enclosing entry point (whose need covers this call) stays in force
    if (opt.workspace_bytes_max == 0 || detail::current_probe() != nullptr || detail::current_budget() != nullptr)
      return;
    check_nthreads(opt.nthreads, where);
    const ThreadNeed n = need();
    const std::size_t cap = opt.workspace_bytes_max / sizeof(double);
    const int nt = resolve_threads(opt.nthreads);
    // the call's fixed buffers come off the cap first; the rest is divided over the threads
    const std::size_t rest_cap = cap > n.shared ? cap - n.shared : 0;
    const std::size_t fit = n.total == 0 ? (cap >= n.shared ? static_cast<std::size_t>(nt) : 0) : rest_cap / n.total;
    if (fit == 0) throw_budget_too_small(where, opt.workspace_bytes_max, (n.shared + n.total) * sizeof(double));
    b_.nt_req = nt;
    b_.rest_cap = rest_cap;
    b_.total = n.total;
    b_.rest = n.total > n.arena ? n.total - n.arena : 0;
    b_.arena = n.arena;
    b_.pair = n.pair;
    b_.shared = n.shared;
    // batch buffers: what the cap leaves beyond the estimate of ONE thread, a function of the cap and the problem
    // only (never of the thread count, the environment or the core count); the team is then cut to what remains
    // (reserve), which does not change the results of these drivers
    b_.spare = rest_cap - std::min(rest_cap, n.total);
    set_team(0);
    b_.where = where;
    b_.cap_bytes = opt.workspace_bytes_max;
    b_.id = detail::next_budget_id();
    prev_ = detail::current_budget();
    detail::current_budget() = &b_;
    active_ = true;
  }
  ~WorkspaceBudget() {
    if (active_) detail::current_budget() = prev_;
  }
  WorkspaceBudget(const WorkspaceBudget&) = delete;
  WorkspaceBudget& operator=(const WorkspaceBudget&) = delete;
  bool active() const noexcept { return active_; }
  /// A batched driver took `bytes` of batch buffers (budget_batch_bytes; at most the spare room, so one thread still
  /// fits): the team is cut to what the rest of the cap holds. Call before the first parallel region.
  void reserve(std::size_t bytes) const noexcept {
    if (active_) set_team(std::min((bytes + sizeof(double) - 1) / sizeof(double), b_.spare));
  }
  int threads() const noexcept { return b_.threads; }

 private:
  void set_team(std::size_t reserved) const noexcept {
    detail::Budget& b = b_;
    const std::size_t room = b.rest_cap > reserved ? b.rest_cap - reserved : 0;
    const std::size_t fit = b.total == 0 ? static_cast<std::size_t>(b.nt_req) : room / b.total;
    b.threads = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(static_cast<std::size_t>(b.nt_req), fit)));
    b.per_thread = room / static_cast<std::size_t>(b.threads);
    b.arena_limit = b.per_thread > b.rest ? b.per_thread - b.rest : 0;
  }
  mutable detail::Budget b_;
  const detail::Budget* prev_ = nullptr;
  bool active_ = false;
};

/// Bytes a batched buffer of the running driver may use under ExecOptions::workspace_bytes_max of the calling thread:
/// the driver's smallest unit (min_unit, which its estimate counts in ThreadNeed::shared) plus what the cap leaves
/// beyond the estimate, at most `wanted`. Without a budget: wanted. Batches only reorder the work: the drivers that
/// call this are those whose result does not depend on the batch size (as their buffer_bytes). frac: the share of the
/// cap's spare room this buffer may take (several batched buffers split it).
inline std::size_t budget_batch_bytes(std::size_t wanted, std::size_t min_unit, double frac = 1.0) {
  const detail::Budget* b = detail::current_budget();
  if (!b) return wanted;
  const std::size_t room = min_unit + static_cast<std::size_t>(frac * static_cast<double>(b->spare * sizeof(double)));
  return std::min(wanted, std::max(min_unit, room));
}

/// Number of distinct non-negative entries of an atom list (the U of the per-atom derivative drivers).
inline std::size_t distinct_atoms(std::span<const int> atoms) {
  std::vector<int> u(atoms.begin(), atoms.end());
  std::sort(u.begin(), u.end());
  return static_cast<std::size_t>(std::unique(u.begin(), u.end()) - u.begin());
}

template <class F>
void parallel_tasks(std::size_t ntasks, int nthreads, F&& f) {
  if (ntasks == 0) return;
  int nt = resolve_threads(nthreads);
  if (static_cast<std::size_t>(nt) > ntasks) nt = static_cast<int>(std::min<std::size_t>(ntasks, INT_MAX));

  std::atomic<std::size_t> next{0};
  std::atomic<int> next_tid{0};
  std::atomic<bool> failed{false};
  std::exception_ptr err;
  std::mutex err_mutex;
  // budget and probe of the calling thread (thread-local there, not in the team's other threads)
  const detail::Budget* budget = detail::current_budget();
  detail::ProbeRecord* probe = detail::current_probe();
  auto work = [&]() {
    try {
      detail::StateLease lease(probe);
      ThreadState& st = lease.get();
      st.tid = next_tid.fetch_add(1, std::memory_order_relaxed);
      detail::BudgetedState bs(st, budget);
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= ntasks) break;
        f(t, st);
        bs.check();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mutex);
      if (!err) err = std::current_exception();
      failed.store(true);
    }
  };
#if BITE_HAVE_OPENMP
  if (nt > 1) {
#pragma omp parallel num_threads(nt)
    work();
  } else {
    work();
  }
#else
  work();
#endif
  if (err) std::rethrow_exception(err);
}

/// f(i, st) for i in [0, n): blocks of consecutive indices as dynamic tasks (cheap per-item work).
template <class F>
void parallel_for(std::size_t n, int nthreads, F&& f) {
  if (n == 0) return;
  const std::size_t nt = static_cast<std::size_t>(resolve_threads(nthreads));
  const std::size_t nblk = std::min(n, nt == 1 ? std::size_t{1} : 16 * nt);
  const std::size_t bs = (n + nblk - 1) / nblk;
  parallel_tasks((n + bs - 1) / bs, nthreads, [&](std::size_t t, ThreadState& st) {
    const std::size_t e = std::min(n, (t + 1) * bs);
    for (std::size_t i = t * bs; i < e; ++i) f(i, st);
  });
}

struct Task {
  std::uint32_t row;
  std::uint32_t begin, end;  ///< item range [begin, end) of the row
  double cost;
};

/// range(r) -> std::pair<size_t, size_t> item range of row r; cost(r, i) -> estimated cost of item i
/// of row r (> 0 also for items that are only zero-filled). Rows are cut into tasks of about
/// total / (tasks_per_thread * nthreads); sort_by_cost: the list is sorted by decreasing cost
/// (stable), else it stays in row order.
template <class Range, class Cost>
std::vector<Task> plan_tasks(std::size_t nrows, int nthreads, Range&& range, Cost&& cost, bool sort_by_cost = true,
                             std::size_t tasks_per_thread = 16) {
  std::vector<Task> tasks;
  if (nrows == 0) return tasks;
  const int nt = resolve_threads(nthreads);
  std::vector<double> rowcost(nrows, 0.0);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    const auto [b, e] = range(r);
    double c = 0.0;
    for (std::size_t i = b; i < e; ++i) c += cost(r, i);
    rowcost[r] = c;
  });
  double total = 0.0;
  for (double c : rowcost) total += c;
  const double target = nt == 1 ? total : total / static_cast<double>(tasks_per_thread * static_cast<std::size_t>(nt));
  // walk(r, emit): cuts row r; emit(begin, end, cost) per task
  auto walk = [&](std::size_t r, auto&& emit) {
    const auto [b, e] = range(r);
    if (b >= e) return;
    if (rowcost[r] <= target) {
      emit(b, e, rowcost[r]);
      return;
    }
    std::size_t s = b;
    double acc = 0.0;
    for (std::size_t i = b; i < e; ++i) {
      acc += cost(r, i);
      if (acc >= target || i + 1 == e) {
        emit(s, i + 1, acc);
        s = i + 1;
        acc = 0.0;
      }
    }
  };
  std::vector<std::size_t> first(nrows + 1, 0);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    std::size_t c = 0;
    walk(r, [&](std::size_t, std::size_t, double) { ++c; });
    first[r + 1] = c;
  });
  for (std::size_t r = 0; r < nrows; ++r) first[r + 1] += first[r];
  tasks.resize(first[nrows]);
  parallel_for(nrows, nt, [&](std::size_t r, ThreadState&) {
    std::size_t k = first[r];
    walk(r, [&](std::size_t b, std::size_t e, double c) {
      tasks[k++] = {static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(e), c};
    });
  });
  if (sort_by_cost)
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& x, const Task& y) { return x.cost > y.cost; });
  return tasks;
}

}  // namespace bite::drv
