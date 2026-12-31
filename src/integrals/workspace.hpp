// Per-thread scratch arena for integral kernels (internal header).
//
// Stack discipline: take a mark, allocate any number of temporaries, release back to the mark.
// Pointers returned by alloc() stay valid until a release() to a mark taken before them (growth
// never moves existing allocations: new memory comes from an additional block). When the arena is
// released completely and it consists of several blocks, they are merged into one block of the
// combined size, so after a warm-up phase no heap allocation happens at all.
//
// All allocations are 64-byte aligned and sized in multiples of 8 doubles. Memory is NOT
// initialised (use alloc_zero). A Workspace is not thread-safe; use one per thread.
//
// Accounting (bite::workspace_bytes, ExecOptions::workspace_bytes_max): peak() is the high-water mark in doubles of the
// allocations alive at the same time (with the rounding to 8 doubles; not the unused tails of blocks), kept until
// reset_peak(), if the arena tracks it (set_tracking(true), or constructed under a TrackPeaks; otherwise peak() is
// capacity()). Tracking costs nothing in the fast path: a block's fast-path size is then the highest end reached in
// it, so only an allocation that raises it takes the slow path, which records the mark. alloc() and release() of an
// untracked arena do exactly what they did before (any bookkeeping there made the 3c kernels 1-2 % slower). set_limit(n) caps capacity() at n doubles: under a limit the
// arena grows by about the request (at least 2048 doubles or 1/8 of its capacity), never beyond the limit, and a
// request that does not fit throws bite::workspace_limit_error (a std::bad_alloc) without allocating. Default: no
// limit (the doubling rule above).
//
// Debug builds only: with -DBITE_POISON_WORKSPACE every alloc() fills its memory with a quiet NaN (value 1, or
// no value) or with -1.35e250 (-DBITE_POISON_WORKSPACE=2), so that a read of memory a kernel did not write (a
// stale or unset SIMD lane, a reused workspace) shows up as a wrong result instead of passing by chance.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>
#include <vector>

#include "core/cpu_features.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define BITE_WS_NOINLINE __declspec(noinline)
#else
#define BITE_WS_NOINLINE __attribute__((noinline))
#endif

namespace bite::kernel {

/// Throws bite::workspace_limit_error (src/drivers/workspace.cpp): a request of `request` doubles does not fit
/// next to `held` doubles within the arena's limit.
[[noreturn]] void workspace_limit_exceeded(std::size_t request, std::size_t held, std::size_t limit);

/// > 0: Workspaces constructed on this thread track their high-water mark (TrackPeaks; the scratch estimate's probe).
inline thread_local int track_new_workspaces = 0;
/// Adds d to the library's track_new_workspaces (src/drivers/workspace.cpp; a program using bite.dll has its own copy).
void add_track_new_workspaces(int d) noexcept;
/// RAII: Workspaces (and so ThreadStates and engines) the library constructs on this thread while it lives track their
/// peak.
struct TrackPeaks {
  TrackPeaks() noexcept { add_track_new_workspaces(1); }
  ~TrackPeaks() { add_track_new_workspaces(-1); }
  TrackPeaks(const TrackPeaks&) = delete;
  TrackPeaks& operator=(const TrackPeaks&) = delete;
};

class Workspace {
 public:
  struct Mark {
    std::size_t block = 0;
    std::size_t used = 0;
  };

  Workspace() noexcept : track_(track_new_workspaces > 0) {}
  explicit Workspace(std::size_t initial_doubles) : Workspace() { add_block(initial_doubles); }
  /// An arena whose first block is memory it does not own: n doubles at p (64-byte aligned, n a multiple of 8;
  /// it must outlive the arena and every pointer taken from it). Beyond it the arena grows by blocks of its own
  /// of max(request, grow_doubles) instead of doubling its capacity: for arenas sized by an estimate that are
  /// kept (PointPotentialPlan), where a request beyond the estimate should cost about its own size.
  Workspace(double* p, std::size_t n, std::size_t grow_doubles) : grow_(grow_doubles) {
    blocks_.reserve(4);
    Block b;
    b.ptr = p;
    b.size = b.real = n;
    b.owned = false;
    blocks_.push_back(b);
  }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& o) noexcept
      : blocks_(std::move(o.blocks_)),
        cur_(std::exchange(o.cur_, 0)),
        used_(std::exchange(o.used_, 0)),
        grow_(std::exchange(o.grow_, 0)),
        peak_(std::exchange(o.peak_, 0)),
        limit_(std::exchange(o.limit_, 0)),
        track_(std::exchange(o.track_, false)) {}
  Workspace& operator=(Workspace&& o) noexcept {
    if (this != &o) {
      free_all();
      blocks_ = std::move(o.blocks_);
      cur_ = std::exchange(o.cur_, 0);
      used_ = std::exchange(o.used_, 0);
      grow_ = std::exchange(o.grow_, 0);
      peak_ = std::exchange(o.peak_, 0);
      limit_ = std::exchange(o.limit_, 0);
      track_ = std::exchange(o.track_, false);
    }
    return *this;
  }
  ~Workspace() { free_all(); }

  /// n doubles, 64-byte aligned, uninitialised. Throws std::bad_alloc only while growing.
  double* alloc(std::size_t n) {
    // sizes beyond any addressable arena (e.g. a negative int cast to size_t) must not wrap around in the
    // rounding below or in n * sizeof(double): fail like an allocation failure instead
    if (n > kMaxDoubles) throw std::bad_alloc();
    n = (n + 7) & ~std::size_t{7};
    if (n == 0) n = 8;
    if (blocks_.empty() || blocks_[cur_].size - used_ < n) return alloc_slow(n);
    double* p = blocks_[cur_].ptr + used_;
    used_ += n;
#ifdef BITE_POISON_WORKSPACE
    poison(p, n);
#endif
    return p;
  }

  double* alloc_zero(std::size_t n) {
    double* p = alloc(n);
    std::memset(p, 0, n * sizeof(double));
    return p;
  }

  Mark mark() const noexcept { return {cur_, used_}; }

  void release(Mark m) noexcept {
    cur_ = m.block;
    used_ = m.used;
    if (cur_ == 0 && used_ == 0 && blocks_.size() > 1) consolidate();
  }

  /// With tracking: the high-water mark (doubles) of the allocations alive at the same time since construction,
  /// set_tracking(true) or reset_peak(). Without: capacity() (an upper bound).
  std::size_t peak() const noexcept {
    if (!track_) return capacity();
    const std::size_t d = depth();
    return d > peak_ ? d : peak_;
  }
  void reset_peak() noexcept {
    if (!track_) return;
    for (std::size_t b = 0; b < cur_; ++b) blocks_[b].size = blocks_[b].filled;
    if (!blocks_.empty()) blocks_[cur_].size = used_;
    peak_ = depth();
  }
  /// Peak tracking on / off (see the header comment); meant for an arena with nothing allocated.
  void set_tracking(bool on) noexcept {
    track_ = on;
    for (Block& b : blocks_) b.size = b.real;
    reset_peak();
  }
  bool tracking() const noexcept { return track_; }
  /// With tracking: counts n more doubles as allocated now, without allocating them. For a kernel whose layout (and so
  /// its size) depends on more than the shell classes: it notes the bound over the layouts, so that the peak of a probe
  /// with the most primitives bounds the calls with fewer (bite::workspace_bytes).
  BITE_ISA_INTERNAL void note(std::size_t n) noexcept {
    if (track_ && depth() + n > peak_) peak_ = depth() + n;
  }
  /// Cap on capacity() in doubles (0: none); see the header comment. Does not shrink what is already held.
  void set_limit(std::size_t doubles) noexcept { limit_ = doubles; }
  std::size_t limit() const noexcept { return limit_; }
  /// One block of at least n doubles, if the arena holds less and nothing is allocated from it (else no effect):
  /// later allocations up to n doubles in total then never grow it. May throw std::bad_alloc.
  void reserve(std::size_t n) {
    if (capacity() >= n || cur_ != 0 || used_ != 0) return;
    n = (n + 7) & ~std::size_t{7};
    free_all();
    add_block(n);
  }

  /// Total doubles owned.
  std::size_t capacity() const noexcept {
    std::size_t c = 0;
    for (const Block& b : blocks_) c += b.real;
    return c;
  }

  /// RAII mark/release.
  class Scope {
   public:
    explicit Scope(Workspace& ws) noexcept : ws_(ws), m_(ws.mark()) {}
    ~Scope() { ws_.release(m_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    Workspace& ws_;
    Mark m_;
  };

 private:
  struct Block {
    double* ptr = nullptr;
    std::size_t size = 0;    // what alloc()'s fast path may use: real, or with tracking the highest end reached
    std::size_t real = 0;    // doubles owned
    std::size_t filled = 0;  // doubles allocated from it when the arena moved on to the next block
    bool owned = true;       // false: the borrowed first block of Workspace(p, n, grow)
  };

  // alloc() beyond the fast path: the next block or a new one, and with tracking every allocation that ends
  // above the highest end reached in its block (so the fast path never raises the high-water mark)
  BITE_WS_NOINLINE double* alloc_slow(std::size_t n) {
    if (!blocks_.empty() && blocks_[cur_].real - used_ >= n) {
      // tracking: room below the end of the current block
    } else if (!blocks_.empty() && cur_ + 1 < blocks_.size() && blocks_[cur_ + 1].real >= n) {
      // blocks after cur_ are unused (stack discipline): reuse the next one or replace them
      blocks_[cur_].filled = used_;
      ++cur_;
      used_ = 0;
    } else {
      grow(n);
      used_ = 0;
    }
    double* p = blocks_[cur_].ptr + used_;
    used_ += n;
    if (track_) {
      blocks_[cur_].size = used_;
      const std::size_t d = depth();
      if (d > peak_) peak_ = d;
    }
#ifdef BITE_POISON_WORKSPACE
    poison(p, n);
#endif
    return p;
  }

  // doubles allocated now (the unused tails of earlier blocks not counted)
  std::size_t depth() const noexcept {
    std::size_t d = used_;
    for (std::size_t b = 0; b < cur_; ++b) d += blocks_[b].filled;
    return d;
  }
  static constexpr std::size_t kMinBlock = 1 << 14;  // 128 KiB
  static constexpr std::size_t kMaxDoubles = (std::size_t{1} << 58);  // 2 EiB: never satisfiable
  static constexpr std::align_val_t kAlign{64};

#ifdef BITE_POISON_WORKSPACE
  static void poison(double* p, std::size_t n) noexcept {
#if BITE_POISON_WORKSPACE + 0 == 2
    const std::uint64_t bits = 0xF3DE3C0B5E6A3C1FULL;  // -1.35e250: finite, overflows when squared
#else
    const std::uint64_t bits = 0x7FF8DEADBEEF0BADULL;  // quiet NaN with a recognisable payload
#endif
    for (std::size_t i = 0; i < n; ++i) std::memcpy(p + i, &bits, sizeof bits);
  }
#endif

  // the replacing branch of alloc(): drops the unused blocks after cur_ and appends one of the growth size
  void grow(std::size_t n) {
    const std::size_t keep = blocks_.empty() ? 0 : cur_ + 1;
    if (!blocks_.empty()) blocks_[cur_].filled = used_;
    for (std::size_t b = keep; b < blocks_.size(); ++b) free_block(blocks_[b]);
    blocks_.resize(keep);
    std::size_t want = grow_ ? grow_ : 2 * capacity();
    if (want < n) want = n;
    if (want < kMinBlock && !grow_) want = kMinBlock;
    if (limit_ != 0) {
      // under a cap grow by little more than the request (capped calls reserve their estimate up front; the
      // blocks are merged into one when the arena is next fully released)
      const std::size_t c = capacity(), room = limit_ > c ? (limit_ - c) & ~std::size_t{7} : 0;
      want = c / 8 > n ? c / 8 : n;
      if (want < 2048) want = 2048;
      if (want > room) want = room;
      if (want < n) workspace_limit_exceeded(n, c, limit_);
    }
    add_block(want);
    cur_ = blocks_.size() - 1;
  }

  void add_block(std::size_t n) {
    // room in blocks_ first: once the block is allocated nothing may throw before blocks_ owns it (a
    // std::bad_alloc from growing blocks_ after the allocation leaked the block, i59)
    if (blocks_.size() == blocks_.capacity()) blocks_.reserve(blocks_.empty() ? 4 : 2 * blocks_.size());
    Block b;
    b.ptr = static_cast<double*>(::operator new(n * sizeof(double), kAlign));
    b.real = n;
    b.size = track_ ? 0 : n;
    blocks_.push_back(b);  // cannot throw: capacity reserved above
  }
  static void free_block(Block& b) noexcept {
    if (b.ptr && b.owned) ::operator delete(b.ptr, kAlign);
    b.ptr = nullptr;
    b.size = b.real = 0;
  }
  void free_all() noexcept {
    for (Block& b : blocks_) free_block(b);
    blocks_.clear();
    cur_ = used_ = 0;
  }
  void consolidate() noexcept {
    const std::size_t total = capacity();
    double* p = static_cast<double*>(::operator new(total * sizeof(double), kAlign, std::nothrow));
    if (!p) return;  // keep the fragmented blocks; still correct
    free_all();
    Block b;
    b.ptr = p;
    b.real = total;
    b.size = track_ ? 0 : total;
    blocks_.push_back(b);
  }

  std::vector<Block> blocks_;
  std::size_t cur_ = 0;
  std::size_t used_ = 0;
  std::size_t grow_ = 0;  // 0: double the capacity when growing
  std::size_t peak_ = 0;   // with tracking: high-water mark of depth()
  std::size_t limit_ = 0;  // cap on capacity(), 0: none
  bool track_ = false;     // high-water mark tracking (set_tracking, TrackPeaks)
};

}  // namespace bite::kernel
