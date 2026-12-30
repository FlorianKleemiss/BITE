// RI exchange with LK screening (bite/ri_exchange.hpp: definitions, error bound, reproducibility).
//
// Work layout. A Q pass has nbf half-transform tasks (one target function mu each: gather its B rows and the rows of the
// factor, one sequential dgemm) and product tasks (a slice of the columns (i, Q) of Z, one dsyrk, or for the screened
// path an orbital group, a staircase of dgemm). One dynamic task list holds both kinds of consecutive passes; a task
// waits only for tasks with smaller numbers, which are finished or running, so there is no deadlock and no barrier.
// Every product goes to a private n x n block and is added to one of kLanes partial sums of K in task order
// (add_in_turn): the same sum for every thread count without a private K per thread and density.
// exchange_response() has its own, simpler layout (Impl::response).
#include "bite/ri_exchange.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/linalg.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"

namespace bite {
namespace {

using std::size_t;

constexpr size_t kQBlock = 256;   // Q per block of norms (and at most per pass of the screened path)
constexpr size_t kQGather = 512;  // B columns gathered at a time (L2-sized buffer; unscreened path)
constexpr size_t kGroup = 2;      // localized orbitals per product of the screened path
constexpr size_t kRowBlocks = 32; // blocks of K rows of the ordered addition
constexpr size_t kTile = 48;     // rows per tile of a group product, at least
constexpr size_t kTiles = 6;     // tiles per group product, at most
// Partial sums of K: product number x goes to sum x % kLanes, so it waits for product x - kLanes only (one lane: the
// threads of a 16-thread team spent 15 % of a glycine-15 build waiting for their turn).
constexpr size_t kLanes = 4;
// Unscreened path: a pass must have work for a large team. With few columns (i, Q) per pass (many functions, little
// buffer) there are only a handful of dsyrk slices; K is then cut into tiles, too (8 benzenes def2-SVPD with 98 MB:
// two slices per pass of 24 Q, 1.7 times the time of one static loop per pass over a single buffer).
constexpr size_t kMinHalf = 64;       // two buffers only if each holds this many Q
constexpr size_t kMinProducts = 200; // product tasks per pass, at least, if the tiles are not smaller than
constexpr size_t kMinTile = 64;       // this many functions
// exchange_response(): Q per pass (fewer only if buffer_bytes asks for it), columns of one half-transform product, columns
// (k, Q) of one product C^T Z (fewer, down to an eighth, if that gives less than kRespPieces of them), and result tiles per
// pass, at least, while a tile keeps kRespTile rows.
constexpr size_t kRespQMin = 128;
constexpr size_t kRespColumns = 512;
constexpr size_t kRespPiece = 1024;
constexpr size_t kRespPieces = 64;
constexpr size_t kRespProducts = 200;
constexpr size_t kRespTile = 32;
constexpr double kMinWork = 1e9;  // n^2 R naux below this (about 10 ms on 16 threads): the bounds cost more than they save
constexpr double kPays = 0.7;     // screened path only if its estimated work is below this fraction of the full work
constexpr double kDense = 0.5;    // fraction of function pairs in the list above which no orbital can be local

std::atomic<bool> g_always{false};  // drv::set_ri_exchange_always_screen
std::atomic<long> g_fault{-1};      // drv::set_ri_exchange_fault

[[noreturn]] void fail(const std::string& m) { throw std::invalid_argument("bite::RiExchange: " + m); }

constexpr size_t up8(size_t n) { return (n + 7) & ~size_t{7}; }

/// 64-byte aligned doubles, not initialised (first touched by the threads that write them). Aligned rows keep the BLAS
/// kernels, and so the last bits, independent of where the allocator puts the buffer.
class Buffer {
 public:
  double* get(size_t n) {
    if (n > cap_) {
      release();
      p_ = static_cast<double*>(::operator new(detail::result_size({n, sizeof(double)}), std::align_val_t{64}));
      cap_ = n;
    }
    return p_;
  }
  double* data() const noexcept { return p_; }
  size_t capacity() const noexcept { return cap_; }
  void release() noexcept {
    ::operator delete(p_, std::align_val_t{64});
    p_ = nullptr, cap_ = 0;
  }
  Buffer() = default;
  Buffer(Buffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), cap_(std::exchange(o.cap_, 0)) {}
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(p_, o.p_), std::swap(cap_, o.cap_);
    return *this;
  }
  ~Buffer() { release(); }

 private:
  double* p_ = nullptr;
  size_t cap_ = 0;
};

double sum_squares(const double* p, size_t n) {
  double s[8] = {};
  size_t k = 0;
  for (; k + 8 <= n; k += 8)
    for (size_t j = 0; j < 8; ++j) s[j] += p[k + j] * p[k + j];
  for (; k < n; ++k) s[0] += p[k] * p[k];
  return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

/// float >= v (v >= 0; NaN stays NaN, overflow gives inf)
float round_up(double v) {
  const float f = static_cast<float>(v * (1.0 + 1e-12));
  return static_cast<double>(f) < v ? std::nextafter(f, std::numeric_limits<float>::infinity()) : f;
}

struct Stopped {};  // another task failed: leave quietly (its exception is the one reported)

/// Busy wait for a condition another running task will make true.
template <class F>
void wait_for(const std::atomic<bool>& stop, F&& ready) {
  for (unsigned k = 0; !ready(); ++k) {
    if (stop.load(std::memory_order_relaxed)) throw Stopped{};
    if (k > 64) std::this_thread::yield();
  }
}

/// parallel_tasks for tasks that wait for each other: a failure in f releases the waiting ones. An exception of
/// parallel_tasks itself (a thread's state) cannot strand one: a task is taken only by a thread that then runs it, and
/// everything a task waits for has a smaller number, so it has been taken before.
template <class F>
void linked_tasks(size_t n, int nt, std::atomic<bool>& stop, F&& f) {
  stop = false;
  try {
    drv::parallel_tasks(n, nt, [&](size_t t, drv::ThreadState& st) {
      try {
        if (long k = static_cast<long>(t); g_fault.load(std::memory_order_relaxed) == k &&
                                           g_fault.compare_exchange_strong(k, -1))
          throw std::runtime_error("bite::RiExchange: injected fault");
        f(t, static_cast<size_t>(st.tid));
      } catch (const Stopped&) {
      } catch (...) {
        stop = true;
        throw;
      }
    });
  } catch (...) {
    stop = true;
    throw;
  }
}

/// parallel_tasks with the thread number and the fault hook, for tasks that do not wait for each other.
template <class F>
void plain_tasks(size_t n, int nt, F&& f) {
  drv::parallel_tasks(n, nt, [&](size_t t, drv::ThreadState& st) {
    if (long k = static_cast<long>(t);
        g_fault.load(std::memory_order_relaxed) == k && g_fault.compare_exchange_strong(k, -1))
      throw std::runtime_error("bite::RiExchange: injected fault");
    f(t, static_cast<size_t>(st.tid));
  });
}

struct alignas(64) Counter {
  std::atomic<size_t> v{0};
};

/// Turns of the additions: done[lane * kRowBlocks + rb] = contributions of the lane that are in.
using Turns = std::vector<Counter>;

/// add(rb) for every block of K rows, each when all earlier contributions of this one's lane are in: the order of the
/// additions to an element is fixed, the order in which a task visits the blocks is not.
template <class F>
void add_in_turn(Turns& turns, size_t number, const std::atomic<bool>& stop, F&& add) {
  Counter* done = turns.data() + number % kLanes * kRowBlocks;
  const size_t turn = number / kLanes;
  std::array<bool, kRowBlocks> in{};
  size_t left = kRowBlocks;
  auto sweep = [&] {
    const size_t before = left;
    for (size_t rb = 0; rb < kRowBlocks; ++rb) {
      if (in[rb] || done[rb].v.load(std::memory_order_acquire) != turn) continue;
      add(rb);
      done[rb].v.store(turn + 1, std::memory_order_release);
      in[rb] = true;
      --left;
    }
    return left != before;
  };
  while (left != 0) wait_for(stop, sweep);
}

struct Segment {  // columns [c0, c1) of the factor: one density, one sign
  size_t dens, c0, c1;
  double sign;
};

struct Run {  // consecutive functions of a tile: columns [u, u + len) of the product are functions mu .. mu + len - 1
  size_t u, mu, len;
};

struct Work {  // one thread
  Buffer buf;
  std::vector<std::uint32_t> ent, grp, fn, at;
  std::vector<double> no, top;
  std::vector<Run> runs;
  std::vector<size_t> run0, cut;
  double flop = 0.0;
};

}  // namespace

struct RiExchange::Impl {
  size_t n = 0, na = 0, q0 = 0, nq = 0, nblk = 0, kmax = 0;
  const double* B = nullptr;
  RiExchangeOptions opt;
  std::vector<size_t> ptr;           // per function mu: its entries in row / src
  std::vector<size_t> row;           // row of B
  std::vector<std::uint32_t> src;    // partner function
  std::vector<float> nrm;            // [row][block] >= |B[row][Q in block]|_2; empty: no screening
  std::vector<double> xyz;           // centre per function (order of the localized orbitals)
  RiExchangeStats stats;
  bool always = false;               // test hook

  // kept between calls
  Buffer z, lanes;              // lanes: partial sums 1 .. kLanes - 1 of K
  size_t nd = 0;
  std::vector<Work> scratch;  // per thread
  std::vector<double> Lf;       // factor, n x R
  std::vector<float> La;        // |factor|, rounded up

  /// where product number x of density d is added (lane 0: K itself)
  double* target(double* K, size_t x, size_t d) const {
    const size_t l = x % kLanes;
    return (l == 0 ? K : lanes.data() + (l - 1) * nd * n * n) + d * n * n;
  }

  void ready_scratch(size_t need, int nt, bool capped) {
    if (capped)
      for (Work& t : scratch)
        if (t.buf.capacity() > need) t.buf.release();
    if (scratch.size() < static_cast<size_t>(nt) || capped) scratch.resize(static_cast<size_t>(nt));
    for (Work& t : scratch) t.buf.get(need);
  }

  size_t thread_doubles(size_t R) const {
    const size_t q = std::min(kQGather, up8(nq));
    const size_t half = kmax * (up8(R) + q) + 16;
    const size_t prod = n * n + n * (kGroup * std::min(kQBlock, q) + kGroup + 8) + 16;
    return std::max(half, prod);
  }

  // Z[mu][.][0, q) for the columns col[0, nc) (null: all R) of the factor and the entries ent[0, k) of mu: ld = lz
  void half(size_t qa, size_t q, const std::uint32_t* ent, size_t k, size_t mu, const double* F, size_t R,
            const std::uint32_t* grp, size_t ngrp, const size_t* gb, size_t nc, double* zz, size_t lz, double* w) const {
    const size_t lw = up8(nc), qs = std::min(kQGather, up8(q)), p0 = ptr[mu];
    double *Wt = w, *Bt = w + k * lw;
    auto entry = [&](size_t j) { return p0 + (ent ? ent[j] : j); };
    if (k == 0) {
      for (size_t c = 0; c < nc; ++c) std::fill_n(zz + c * lz, lz, 0.0);
      return;
    }
    for (size_t j = 0; j < k; ++j) {
      const double* s = F + static_cast<size_t>(src[entry(j)]) * R;
      double* d = Wt + j * lw;
      if (!grp) std::copy_n(s, nc, d);
      else
        for (size_t g = 0; g < ngrp; ++g)
          for (size_t c = gb[grp[g]]; c < gb[grp[g] + 1]; ++c) *d++ = s[c];
    }
    for (size_t a = 0; a < q; a += qs) {
      const size_t m = std::min(qs, q - a), lb = up8(m);
      for (size_t j = 0; j < k; ++j) {
        const double* s = B + row[entry(j)] * na + qa + a;
#if defined(__GNUC__)
        // the rows of one function lie far apart in B: the hardware prefetcher starts anew in each of them
        if (j + 2 < k) {
          const double* f = B + row[entry(j + 2)] * na + qa + a;
          for (size_t e = 0; e < m; e += 8) __builtin_prefetch(f + e);
        }
#endif
        std::memcpy(Bt + j * lb, s, m * sizeof(double));
      }
      la::gemm(true, false, static_cast<int>(nc), static_cast<int>(m), static_cast<int>(k), 1.0, Wt, static_cast<int>(lw),
               Bt, static_cast<int>(lb), 0.0, zz + a, static_cast<int>(lz), 1);
    }
    if (q < lz)
      for (size_t c = 0; c < nc; ++c) std::fill_n(zz + c * lz + q, lz - q, 0.0);
  }

  void localize(const std::vector<Segment>& seg, size_t R, int nt);
  void dense(const std::vector<Segment>& seg, size_t R, double* K, int nt);
  /// response(), density with no columns, q auxiliary functions per pass: S = Zy Zo^T instead of C^T Z? By the operation
  /// counts of a pass; S must fit in the place of My.
  bool through_k(size_t no, size_t q) const { return n * (q + 2) < 3 * no * q && n <= no * no * q / n; }
  /// Doubles one thread holds in response(): a block of factor rows and one of B rows, or a tile of V.
  size_t response_doubles(size_t R) const {
    return std::max(kmax * (up8(std::max(R, kRespColumns)) + std::min(kQGather, up8(nq))), n * up8(R)) + 16;
  }
  struct Plan {
    size_t q, group;  // auxiliary functions and perturbations per pass
  };
  Plan response_plan(size_t R, size_t npert) const {
    // a set (C or one Y[p]) takes (n + R) R doubles per auxiliary function: Z and C^T Z
    const size_t fit = opt.buffer_bytes / detail::result_size({n + R, R, sizeof(double)});
    size_t q = std::min(std::clamp(fit / (npert + 1), kRespQMin, kQGather), up8(nq));
    if (fit / q < 2) q = std::min(q, std::max<size_t>(8, fit / 2));
    q = q / 8 * 8;
    const size_t group = std::min(std::max<size_t>(fit / q, 2) - 1, npert), passes = (npert + group - 1) / group;
    return {q, (npert + passes - 1) / passes};  // equal groups
  }
  void response(size_t ndens, const size_t* ncol, size_t R, const double* C, size_t npert, const double* const* Y,
                double* const* V, int nt);
  /// start(): clears K and readies the buffers, called once it is decided that this path runs
  bool screened(const std::vector<Segment>& seg, size_t R, double* K, int nt, const std::function<void()>& start);
  bool run(size_t ndens, const size_t* ncol, const double* C, double* K, const double* w, bool only_screened);
  double product(const double* Z, const size_t* zoff, const std::uint32_t* col, size_t g, size_t lz, double tq, double sign,
                 double* Kd, size_t turn, Turns& kdone, const std::atomic<bool>& stop, Work& w) const;
};

// One orbital group (g columns): Kd += sign sum_i Z[mu][i] Z[nu][i]^T over the pairs whose norms can reach tq. The
// functions are sorted by the norm of their Z row; row tile I then needs the columns from its own start to the last
// function with N[first of I] N[u] >= tq, a staircase of one dsyrk and one dgemm per tile. Kd receives a pair in either
// triangle (the caller adds the triangles). Returns the floating-point operations.
double RiExchange::Impl::product(const double* Z, const size_t* zoff, const std::uint32_t* col, size_t g, size_t lz,
                                 double tq, double sign, double* Kd, size_t turn, Turns& kdone,
                                 const std::atomic<bool>& stop, Work& w) const {
  double top[kGroup] = {}, flop = 0.0;
  auto &fn = w.fn, &at = w.at;
  auto &no = w.no, &nm = w.top;
  fn.clear(), at.clear(), no.clear();
  for (size_t m = 0; m < n; ++m) {
    if (col[m] == 0) continue;
    const double* x = Z + (zoff[m] + col[m] - 1) * lz;
    fn.push_back(static_cast<std::uint32_t>(m));
    for (size_t i = 0; i < g; ++i) {
      no.push_back(std::sqrt(sum_squares(x + i * lz, lz)));
      top[i] = std::max(top[i], no.back());
    }
  }
  nm.assign(fn.size(), 0.0);
  for (size_t s = 0; s < fn.size(); ++s) {
    bool k = false;
    for (size_t i = 0; i < g; ++i) {
      k |= !(no[s * g + i] * top[i] < tq);
      nm[s] = std::max(nm[s], no[s * g + i]);
    }
    if (k) at.push_back(static_cast<std::uint32_t>(s));
  }
  std::stable_sort(at.begin(), at.end(), [&](std::uint32_t a, std::uint32_t b) { return nm[a] > nm[b]; });
  const size_t nk = at.size(), ld = g * lz, tile = std::max(kTile, (nk + kTiles - 1) / kTiles);
  // cut[I]: end of the columns of tile I (a tile end), found in the norm order; then every tile in function order
  w.cut.clear(), w.runs.clear(), w.run0.assign(1, 0);
  size_t nt = 0;
  for (size_t a = 0; a < nk; a += tile, ++nt) {
    size_t c = a;
    while (c < nk && !(nm[at[a]] * nm[at[c]] < tq)) ++c;
    w.cut.push_back(std::min(nk, (c + tile - 1) / tile * tile));
  }
  for (size_t I = 0; I < nt; ++I) {
    const size_t a = I * tile, e = std::min(nk, a + tile);
    std::sort(at.begin() + static_cast<std::ptrdiff_t>(a), at.begin() + static_cast<std::ptrdiff_t>(e));
    for (size_t u = a; u < e; ++u) {
      const size_t m = fn[at[u]];
      if (u > a && w.runs.back().mu + w.runs.back().len == m) ++w.runs.back().len;
      else w.runs.push_back({u, m, 1});
    }
    w.run0.push_back(w.runs.size());
  }
  double *P = w.buf.data(), *C = P + up8(nk * ld);
  for (size_t u = 0; u < nk; ++u)
    std::memcpy(P + u * ld, Z + (zoff[fn[at[u]]] + col[fn[at[u]]] - 1) * lz, ld * sizeof(double));
  const int ik = static_cast<int>(ld), in = static_cast<int>(nk);
  for (size_t I = 0; I < nt; ++I) {
    const size_t a = I * tile, e = std::min(nk, a + tile), c = w.cut[I];
    if (c <= a) continue;
    la::syrk_upper(static_cast<int>(e - a), ik, P + a * ld, ik, C + a * nk + a, in, 1);
    if (c > e)
      la::gemm(false, true, static_cast<int>(e - a), static_cast<int>(c - e), ik, 1.0, P + a * ld, ik, P + e * ld, ik, 0.0,
               C + a * nk + e, in, 1);
    flop += static_cast<double>((e - a) * (e - a + 1 + 2 * (c - e)) * ld);
  }
  add_in_turn(kdone, turn, stop, [&](size_t rb) {
    const size_t m0 = n * rb / kRowBlocks, m1 = n * (rb + 1) / kRowBlocks;
    for (size_t I = 0; I < nt; ++I) {
      const size_t c = w.cut[I];
      if (c <= I * tile) continue;
      for (size_t r = w.run0[I]; r < w.run0[I + 1]; ++r) {
        const Run& q = w.runs[r];
        for (size_t m = std::max(m0, q.mu), me = std::min(m1, q.mu + q.len); m < me; ++m) {
          const size_t s = q.u + (m - q.mu);
          const double* cs = C + s * nk;
          double* k = Kd + m * n;
          for (size_t p = r; p < w.runs.size() && w.runs[p].u < c; ++p) {
            const Run& o = w.runs[p];
            const size_t skip = p == r ? s - o.u : 0;  // the diagonal tile holds the columns from s on
            const double* x = cs + o.u + skip;
            double* y = k + o.mu + skip;
            const size_t len = o.len - skip;
            if (sign > 0)
              for (size_t j = 0; j < len; ++j) y[j] += x[j];
            else
              for (size_t j = 0; j < len; ++j) y[j] -= x[j];
          }
        }
      }
    }
  });
  return flop;
}

// Every segment's columns C -> C U with U orthogonal (one Householder reflection per column) so that the result is lower
// triangular in the pivot order: the pivoted Cholesky factor of C C^T, backward stable, without forming the matrix. Then
// the columns are ordered along the molecule (nearest-neighbour chain of their centroids), so that a group is local.
void RiExchange::Impl::localize(const std::vector<Segment>& seg, size_t R, int nt) {
  constexpr size_t kRows = 64;
  std::vector<double> v(R), d(n), tmp;
  for (const Segment& s : seg) {
    const size_t r = s.c1 - s.c0;
    for (size_t m = 0; m < n; ++m) d[m] = sum_squares(&Lf[m * R + s.c0], r);
    for (size_t k = 0; k + 1 < r; ++k) {
      const size_t p = static_cast<size_t>(std::max_element(d.begin(), d.end()) - d.begin()), len = r - k;
      const double* pr = &Lf[p * R + s.c0 + k];
      const double norm = std::sqrt(sum_squares(pr, len));
      // rank deficient: the remaining columns are zero to rounding, nothing to order (nor in K: below 1e-280). Smaller
      // norms would overflow 2 / |v|^2
      if (!(norm > 1e-140)) break;
      std::copy_n(pr, len, v.begin());
      v[0] += std::copysign(norm, v[0]);
      const double beta = 2.0 / sum_squares(v.data(), len);
      auto rows = [&](size_t a, size_t e) {
        double y[kRows];
        la::gemv(false, static_cast<int>(e - a), static_cast<int>(len), beta, &Lf[a * R + s.c0 + k], static_cast<int>(R),
                 v.data(), 0.0, y, 1);
        for (size_t m = a; m < e; ++m) {
          double* c = &Lf[m * R + s.c0 + k];
          const double f = y[m - a];
          for (size_t i = 0; i < len; ++i) c[i] -= f * v[i];
          d[m] = std::max(0.0, d[m] - c[0] * c[0]);  // only ranks the pivots
        }
      };
      const size_t nb = (n + kRows - 1) / kRows;
      if (n * len < 60000 || nt == 1)
        for (size_t b = 0; b < nb; ++b) rows(b * kRows, std::min(n, (b + 1) * kRows));
      else
        drv::parallel_tasks(nb, std::min(nt, 8), [&](size_t b, drv::ThreadState&) {
          rows(b * kRows, std::min(n, (b + 1) * kRows));
        });
      d[p] = -1.0;
    }
    // centroids and chain
    std::vector<double> c(4 * r, 0.0);
    for (size_t m = 0; m < n; ++m)
      for (size_t i = 0; i < r; ++i) {
        const double x = Lf[m * R + s.c0 + i], q = x * x;
        c[4 * i] += q;
        for (size_t t = 0; t < 3; ++t) c[4 * i + 1 + t] += q * xyz[3 * m + t];
      }
    for (size_t i = 0; i < r; ++i)
      for (size_t t = 1; t < 4; ++t) c[4 * i + t] = c[4 * i] > 0.0 ? c[4 * i + t] / c[4 * i] : 0.0;
    std::vector<size_t> ord;
    std::vector<char> used(r, 0);
    size_t cur = 0;
    for (size_t i = 0; i < r; ++i)
      if (c[4 * i + 1] < c[4 * cur + 1]) cur = i;
    for (size_t k = 0; k < r; ++k) {
      ord.push_back(cur);
      used[cur] = 1;
      double best = std::numeric_limits<double>::infinity();
      size_t next = cur;
      for (size_t i = 0; i < r; ++i) {
        if (used[i]) continue;
        double e = 0.0;
        for (size_t t = 1; t < 4; ++t) e += (c[4 * i + t] - c[4 * cur + t]) * (c[4 * i + t] - c[4 * cur + t]);
        if (e < best) best = e, next = i;
      }
      if (next == cur)
        for (size_t i = 0; i < r; ++i)
          if (!used[i]) next = i;
      cur = next;
    }
    tmp.resize(r);
    for (size_t m = 0; m < n; ++m) {
      double* x = &Lf[m * R + s.c0];
      for (size_t k = 0; k < r; ++k) tmp[k] = x[ord[k]];
      std::copy(tmp.begin(), tmp.end(), x);
    }
  }
}

// All of B, all columns: K += sign Z Z^T per slice of the columns (i, Q) of a segment.
void RiExchange::Impl::dense(const std::vector<Segment>& seg, size_t R, double* K, int nt) {
  const size_t lz1 = detail::result_size({n, R, sizeof(double)});
  // one pass if Z fits as a whole, else two half-size buffers in turn, so that the half transform of a pass overlaps the
  // products of the one before; not if that makes the passes thin (gemm on few columns, idle threads)
  size_t q = up8(nq), nbuf = 1;
  if (q > opt.buffer_bytes / lz1) {
    nbuf = opt.buffer_bytes / 2 / lz1 >= kMinHalf ? 2 : 1;
    q = std::max<size_t>(8, opt.buffer_bytes / nbuf / lz1 / 8 * 8);
  }
  const size_t np = (nq + q - 1) / q;
  double* Z = z.get(detail::result_size({n, R, q, std::min(nbuf, np)}));
  struct Slice {
    size_t a, e;  // columns of Z (multiples of 8)
    const Segment* g;
  };
  const size_t width = std::clamp<size_t>(4 * n, 512, 2048);
  auto slices = [&](size_t lz) {
    std::vector<Slice> s;
    for (const Segment& g : seg) {
      const size_t len = (g.c1 - g.c0) * lz, k = std::max<size_t>(1, (len + width / 2) / width), a = g.c0 * lz;
      size_t at = 0;
      for (size_t i = 1; i <= k; ++i) {
        const size_t e = i == k ? len : len * i / k / 8 * 8;
        if (e > at) s.push_back({a + at, a + e, &g});
        at = e;
      }
    }
    return s;
  };
  const std::vector<Slice> full = slices(q), last = slices(up8(nq - (np - 1) * q));
  // tiles (rows I, columns J >= I) of K per slice; one tile: the whole upper triangle
  size_t g = 1;
  while (full.size() * (g * (g + 1) / 2) < kMinProducts && n / (g + 1) >= kMinTile) ++g;
  auto cut = [&](size_t I) { return I == g ? n : n * I / g / 8 * 8; };
  std::vector<std::pair<size_t, size_t>> tiles;
  for (size_t I = 0; I < g; ++I)
    for (size_t J = I; J < g; ++J) tiles.emplace_back(I, J);
  const size_t nt2 = tiles.size(), per = n + full.size() * nt2, ntask = (np - 1) * per + n + last.size() * nt2;
  std::vector<Counter> hdone(np), pdone(np);
  Turns kdone(kLanes * (g == 1 ? kRowBlocks : nt2));
  std::atomic<bool> stop{false};
  linked_tasks(ntask, nt, stop, [&](size_t t, size_t tid) {
    const size_t p = std::min(t / per, np - 1), x = t - p * per, qa = p * q, m = std::min(q, nq - qa), lz = up8(m);
    double *Zp = Z + (p % nbuf) * n * R * q, *w = scratch[tid].buf.data();
    if (x < n) {
      if (p >= nbuf) wait_for(stop, [&] { return pdone[p - nbuf].v.load(std::memory_order_acquire) == full.size() * nt2; });
      half(q0 + qa, m, nullptr, ptr[x + 1] - ptr[x], x, Lf.data(), R, nullptr, 0, nullptr, R, Zp + x * R * lz, lz, w);
      hdone[p].v.fetch_add(1, std::memory_order_release);
      return;
    }
    wait_for(stop, [&] { return hdone[p].v.load(std::memory_order_acquire) == n; });
    const size_t slice = (x - n) / nt2, tile = (x - n) % nt2, turn = p * full.size() + slice;
    const Slice& s = (p + 1 == np ? last : full)[slice];
    const auto [I, J] = tiles[tile];
    const size_t r0 = cut(I), nr = cut(I + 1) - r0, c0 = cut(J), nc = cut(J + 1) - c0;
    const int ld = static_cast<int>(R * lz), k = static_cast<int>(s.e - s.a);
    if (I == J)
      la::syrk_upper(static_cast<int>(nr), k, Zp + r0 * R * lz + s.a, ld, w, static_cast<int>(nc), 1);
    else
      la::gemm(false, true, static_cast<int>(nr), static_cast<int>(nc), k, 1.0, Zp + r0 * R * lz + s.a, ld,
               Zp + c0 * R * lz + s.a, ld, 0.0, w, static_cast<int>(nc), 1);
    pdone[p].v.fetch_add(1, std::memory_order_release);
    double* Kd = target(K, turn, s.g->dens);
    auto add = [&](size_t a, size_t e) {  // rows a .. e - 1 of the tile
      for (size_t i = a; i < e; ++i) {
        const double* c = w + i * nc;
        double* kk = Kd + (r0 + i) * n + c0;
        if (s.g->sign > 0)
          for (size_t j = I == J ? i : 0; j < nc; ++j) kk[j] += c[j];
        else
          for (size_t j = I == J ? i : 0; j < nc; ++j) kk[j] -= c[j];
      }
    };
    if (g == 1) {
      add_in_turn(kdone, turn, stop, [&](size_t rb) { add(n * rb / kRowBlocks, n * (rb + 1) / kRowBlocks); });
      return;
    }
    std::atomic<size_t>& done = kdone[turn % kLanes * nt2 + tile].v;
    wait_for(stop, [&] { return done.load(std::memory_order_acquire) == turn / kLanes; });
    add(0, nr);
    done.store(turn / kLanes + 1, std::memory_order_release);
  });
  stats = {false, 1.0, 1.0, np};
}

// With Zo = B C, Zy = B Y (per density): V = (Zo Zy^T + Zy Zo^T) C = Zo My^T + Zy Mo^T,
// M[j][k Q] = sum_nu C[nu j] Z[nu k Q]: 6 n ncol operations per (k, Q). With many columns S = Zy Zo^T is cheaper, 2 n^2 per
// (k, Q), and V = S C + S^T C, 4 n^2 ncol once per pass (through_k()). S takes the place of My.
// A pass is a block of Q and a group of perturbations: the half transforms, one task per target function mu, which gathers
// its B rows once for the whole group (and for C, in the first group of the block); then M; then V in tiles of rows. A tile
// has one task per pass and the passes follow each other: its contributions arrive in a fixed order for any team.
void RiExchange::Impl::response(size_t ndens, const size_t* ncol, size_t R, const double* C, size_t npert,
                                const double* const* Y, double* const* V, int nt) {
  const auto [q, group] = response_plan(R, npert);
  la::blas_int(detail::result_size({group, R}), q, "bite::RiExchange: columns x auxiliary functions of a pass");
  double* const Zo = z.get(detail::result_size({n + R, R, q, group + 1}));  // Zo[mu][k Q], Zy[mu][p][k Q], M[set][j][k Q]
  double *const Zy = Zo + n * R * q, *const M = Zy + group * n * R * q;     // set 0: of Zo, 1 + p: of Zy
  const size_t sets = std::max<size_t>(1, kRespColumns / R);  // perturbations per half-transform product
  const size_t slot = R * q;                                  // doubles per row j of M, also in a last pass of fewer Q
  std::vector<size_t> first(ndens, 0);
  for (size_t d = 1; d < ndens; ++d) first[d] = first[d - 1] + ncol[d - 1];
  struct Piece {
    size_t d, a, e;  // columns [a, e) of (k, Q) of density d
  };
  std::vector<Piece> piece;
  const bool any_k = std::any_of(ncol, ncol + ndens, [&](size_t no) { return no != 0 && through_k(no, q); });
  size_t passes = 0;
  for (size_t qa = 0; qa < nq; qa += q) {
    const size_t m = std::min(q, nq - qa), lz = up8(m), ldo = R * lz;
    const size_t width = std::clamp(group * ldo / kRespPieces / 8 * 8, kRespPiece / 8, kRespPiece);
    piece.clear();
    for (size_t d = 0; d < ndens; ++d)
      if (!through_k(ncol[d], q))
        for (size_t a = 0, len = ncol[d] * lz; a < len; a += width) piece.push_back({d, a, std::min(len, a + width)});
    for (size_t g0 = 0; g0 < npert; g0 += group, ++passes) {
      const size_t ng = std::min(group, npert - g0), ldy = ng * ldo;
      plain_tasks(n, nt, [&](size_t mu, size_t tid) {
        const size_t p0 = ptr[mu], k = ptr[mu + 1] - p0;
        double *Bt = scratch[tid].buf.data(), *Wt = Bt + k * lz, *zo = Zo + mu * ldo, *zy = Zy + mu * ldy;
        if (k == 0) {
          if (g0 == 0) std::fill_n(zo, ldo, 0.0);
          std::fill_n(zy, ldy, 0.0);
          return;
        }
        for (size_t j = 0; j < k; ++j) {
          const double* s = B + row[p0 + j] * na + q0 + qa;
#if defined(__GNUC__)
          if (j + 2 < k) {  // as in half()
            const double* f = B + row[p0 + j + 2] * na + q0 + qa;
            for (size_t e = 0; e < m; e += 8) __builtin_prefetch(f + e);
          }
#endif
          std::memcpy(Bt + j * lz, s, m * sizeof(double));
          std::fill(Bt + j * lz + m, Bt + (j + 1) * lz, 0.0);
        }
        const auto transform = [&](const double* const* F, size_t nset, double* out) {
          const size_t lw = nset * R;
          for (size_t j = 0; j < k; ++j)
            for (size_t p = 0; p < nset; ++p)
              std::copy_n(F[p] + static_cast<size_t>(src[p0 + j]) * R, R, Wt + j * lw + p * R);
          la::gemm(true, false, static_cast<int>(lw), static_cast<int>(lz), static_cast<int>(k), 1.0, Wt, static_cast<int>(lw),
                   Bt, static_cast<int>(lz), 0.0, out, static_cast<int>(lz), 1);
        };
        if (g0 == 0) transform(&C, 1, zo);
        for (size_t p = 0; p < ng; p += sets) transform(Y + g0 + p, std::min(sets, ng - p), zy + p * ldo);
      });
      const size_t tiles =
          std::clamp<size_t>((kRespProducts + ng * ndens - 1) / (ng * ndens), 1, std::max<size_t>(1, n / kRespTile));
      const size_t s0 = g0 == 0 ? 0 : 1, nm = (ng + 1 - s0) * piece.size();
      plain_tasks(nm + (any_k ? ng * ndens * tiles : 0), nt, [&](size_t t, size_t) {
        if (t >= nm) {  // rows of S
          t -= nm;
          const size_t p = t / tiles / ndens, d = t / tiles % ndens, I = t % tiles, r0 = n * I / tiles, c0 = first[d];
          if (!through_k(ncol[d], q)) return;
          la::gemm(false, true, static_cast<int>(n * (I + 1) / tiles - r0), static_cast<int>(n), static_cast<int>(ncol[d] * lz), 1.0,
                   Zy + r0 * ldy + p * ldo + c0 * lz, static_cast<int>(ldy), Zo + c0 * lz, static_cast<int>(ldo), 0.0,
                   M + ((p + 1) * R + c0) * slot + r0 * n, static_cast<int>(n), 1);
          return;
        }
        const size_t set = t / piece.size() + s0;
        const Piece& x = piece[t % piece.size()];
        const size_t c0 = first[x.d], at = c0 * lz + x.a;
        la::gemm(true, false, static_cast<int>(ncol[x.d]), static_cast<int>(x.e - x.a), static_cast<int>(n), 1.0, C + c0,
                 static_cast<int>(R), (set == 0 ? Zo : Zy + (set - 1) * ldo) + at, static_cast<int>(set == 0 ? ldo : ldy), 0.0,
                 M + (set * R + c0) * slot + x.a, static_cast<int>(ldo), 1);
      });
      plain_tasks(ng * ndens * tiles, nt, [&](size_t t, size_t tid) {
        const size_t p = t / tiles / ndens, d = t / tiles % ndens, I = t % tiles, no = ncol[d], c0 = first[d];
        if (no == 0) return;
        const size_t r0 = n * I / tiles, nr = n * (I + 1) / tiles - r0, ln = up8(no);
        const int ir = static_cast<int>(nr), io = static_cast<int>(no), ik = static_cast<int>(no * lz);
        double* w = scratch[tid].buf.data();
        const double* My = M + ((p + 1) * R + c0) * slot;
        if (through_k(no, q)) {
          const int in = static_cast<int>(n);
          la::gemm(false, false, ir, io, in, 1.0, My + r0 * n, in, C + c0, static_cast<int>(R), 0.0, w, static_cast<int>(ln), 1);
          la::gemm(true, false, ir, io, in, 1.0, My + r0, in, C + c0, static_cast<int>(R), 1.0, w, static_cast<int>(ln), 1);
        } else {
          la::gemm(false, true, ir, io, ik, 1.0, Zo + r0 * ldo + c0 * lz, static_cast<int>(ldo), My, static_cast<int>(ldo), 0.0,
                   w, static_cast<int>(ln), 1);
          la::gemm(false, true, ir, io, ik, 1.0, Zy + r0 * ldy + p * ldo + c0 * lz, static_cast<int>(ldy), M + c0 * slot,
                   static_cast<int>(ldo), 1.0, w, static_cast<int>(ln), 1);
        }
        double* v = V[(g0 + p) * ndens + d] + r0 * no;
        for (size_t i = 0; i < nr; ++i)
          for (size_t j = 0; j < no; ++j) v[i * no + j] += w[i * ln + j];
      });
    }
  }
  stats = {false, 1.0, 1.0, passes};
}

// The screened path, block by block of kQBlock auxiliary functions. Returns false (K untouched) if it would not pay.
bool RiExchange::Impl::screened(const std::vector<Segment>& seg, size_t R, double* K, int nt,
                                const std::function<void()>& start) {
  if (!always &&
      static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(R) * static_cast<double>(nq) < kMinWork)
    return false;
  localize(seg, R, nt);
  La.resize(n * R);
  drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) {
    for (size_t i = 0; i < R; ++i) La[m * R + i] = round_up(std::fabs(Lf[m * R + i]));
  });
  std::vector<size_t> gb{0};  // group G: columns gb[G] .. gb[G + 1] - 1, within one segment
  std::vector<const Segment*> gs;
  for (const Segment& s : seg)
    for (size_t a = s.c0; a < s.c1; a = gb.back()) gb.push_back(std::min(s.c1, a + kGroup)), gs.push_back(&s);
  const size_t ng = gs.size();
  const double t = 0.25 * opt.threshold / static_cast<double>(nblk);

  std::vector<float> Y(n * R), ymax(R), reach(n);
  std::vector<std::uint32_t> col(ng * n);  // [G][mu]: 0 = dropped, else 1 + first column of the group in Z[mu]
  std::vector<size_t> nc(n), nsrc(n), zoff(n + 1), gn(ng);
  std::vector<std::vector<float>> tmax(static_cast<size_t>(nt));
  // bounds and lists of a block; the sources of mu are the entries that keep() leaves
  auto keep = [&](size_t b, size_t m, std::uint32_t* out) {
    size_t k = 0;
    double left = t;
    for (size_t j = ptr[m]; j < ptr[m + 1]; ++j) {
      const double x = static_cast<double>(nrm[row[j] * nblk + b]) * static_cast<double>(reach[src[j]]);
      if (x < left) left -= x;
      else {
        if (out) out[k] = static_cast<std::uint32_t>(j - ptr[m]);
        ++k;
      }
    }
    return k;
  };
  auto analyse = [&](size_t b) {
    for (auto& v : tmax) v.assign(R, 0.0f);
    drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState& st) {
      float* y = &Y[m * R];
      std::fill_n(y, R, 0.0f);
      for (size_t j = ptr[m]; j < ptr[m + 1]; ++j) {
        const float f = nrm[row[j] * nblk + b];
        const float* a = &La[static_cast<size_t>(src[j]) * R];
        for (size_t i = 0; i < R; ++i) y[i] += f * a[i];
      }
      // upper bound in spite of the float rounding of the sum (nonnegative terms) and of underflow
      const float up = 1.0f + 1.3e-7f * static_cast<float>(ptr[m + 1] - ptr[m] + 8);
      float* mx = tmax[static_cast<size_t>(st.tid)].data();
      for (size_t i = 0; i < R; ++i) {
        y[i] = y[i] * up + 1e-30f;
        mx[i] = std::max(mx[i], y[i]);
      }
    });
    std::fill(ymax.begin(), ymax.end(), 0.0f);
    for (const auto& v : tmax)
      for (size_t i = 0; i < R; ++i) ymax[i] = std::max(ymax[i], v[i]);
    drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) {
      double r = 0.0;
      for (size_t i = 0; i < R; ++i) r = std::max(r, static_cast<double>(La[m * R + i]) * static_cast<double>(ymax[i]));
      reach[m] = round_up(r);
      size_t c = 0;
      for (size_t G = 0; G < ng; ++G) {
        bool k = false;
        for (size_t i = gb[G]; i < gb[G + 1]; ++i)
          k |= !(static_cast<double>(Y[m * R + i]) * static_cast<double>(ymax[i]) < t);
        col[G * n + m] = k ? static_cast<std::uint32_t>(c + 1) : 0;
        if (k) c += gb[G + 1] - gb[G];
      }
      nc[m] = c;
    });
    drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) { nsrc[m] = nc[m] ? keep(b, m, nullptr) : 0; });
    drv::parallel_for(ng, nt, [&](size_t G, drv::ThreadState&) {
      gn[G] = static_cast<size_t>(std::count_if(&col[G * n], &col[G * n] + n, [](std::uint32_t c) { return c != 0; }));
    });
  };
  double fh = 0.0, fp = 0.0;  // work per auxiliary function, dense: half 2 R rows, products n^2 R
  auto work = [&](double q) {
    for (size_t m = 0; m < n; ++m) fh += 2.0 * q * static_cast<double>(nc[m]) * static_cast<double>(nsrc[m]);
  };
  const double dh = 2.0 * static_cast<double>(R) * static_cast<double>(src.size()),
               dp = static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(R);
  {  // does it pay? three blocks spread over the auxiliary basis
    const size_t ns = std::min<size_t>(3, nblk);
    for (size_t s = 0; s < ns; ++s) {
      analyse((2 * s + 1) * nblk / (2 * ns));
      work(1.0);
      for (size_t G = 0; G < ng; ++G)
        fp += static_cast<double>(gn[G]) * static_cast<double>(gn[G]) * static_cast<double>(gb[G + 1] - gb[G]);
    }
    if (!always && !(fh + fp < kPays * static_cast<double>(ns) * (dh + dp))) return false;
    fh = fp = 0.0;
  }
  start();

  std::vector<size_t> ord(ng);
  for (Work& w : scratch) w.flop = 0.0;
  Turns kdone(kLanes * kRowBlocks);
  std::atomic<bool> stop{false};
  size_t passes = 0;
  for (size_t b = 0; b < nblk; ++b) {
    analyse(b);
    const size_t qb = b * kQBlock, qn = std::min(kQBlock, nq - qb);
    zoff[0] = 0;
    for (size_t m = 0; m < n; ++m) zoff[m + 1] = zoff[m] + nc[m];
    if (zoff[n] == 0) continue;
    work(static_cast<double>(qn));
    std::iota(ord.begin(), ord.end(), size_t{0});
    std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return gn[x] > gn[y]; });
    // the block in as many equal passes as the buffer asks for
    const size_t fit = std::max<size_t>(8, opt.buffer_bytes / sizeof(double) / zoff[n] / 8 * 8);
    const size_t np = (up8(qn) + fit - 1) / fit, q = up8((qn + np - 1) / np);
    for (size_t qa = 0; qa < qn; qa += q) {
      const size_t m = std::min(q, qn - qa), lz = up8(m);
      const double tq = t * static_cast<double>(m) / static_cast<double>(qn);  // sums to t over the passes
      double* Z = z.get(detail::result_size({zoff[n], q}));
      Counter hdone;
      for (Counter& c : kdone) c.v = 0;
      ++passes;
      linked_tasks(n + ng, nt, stop, [&](size_t x, size_t tid) {
        Work& w = scratch[tid];
        if (x < n) {
          if (nc[x]) {
            auto &ent = w.ent, &grp = w.grp;
            ent.resize(ptr[x + 1] - ptr[x]);
            grp.clear();
            for (size_t G = 0; G < ng; ++G)
              if (col[G * n + x]) grp.push_back(static_cast<std::uint32_t>(G));
            const size_t k = keep(b, x, ent.data());
            half(q0 + qb + qa, m, ent.data(), k, x, Lf.data(), R, grp.data(), grp.size(), gb.data(), nc[x],
                 Z + zoff[x] * lz, lz, w.buf.data());
          }
          hdone.v.fetch_add(1, std::memory_order_release);
          return;
        }
        wait_for(stop, [&] { return hdone.v.load(std::memory_order_acquire) == n; });
        const size_t G = ord[x - n];
        const double f = product(Z, zoff.data(), &col[G * n], gb[G + 1] - gb[G], lz, tq, gs[G]->sign,
                                 target(K, x - n, gs[G]->dens), x - n, kdone, stop, w);
        w.flop += f;
      });
    }
  }
  for (const Work& w : scratch) fp += w.flop;
  stats = {true, fh / (dh * static_cast<double>(nq)), fp / (dp * static_cast<double>(nq)), passes};
  return true;
}

void drv::set_ri_exchange_always_screen(bool on) { g_always = on; }
void drv::set_ri_exchange_fault(long task) { g_fault = task; }

RiExchange::RiExchange(const Basis& orb, const DensityFitter& fit, std::span<const ShellPair> pairs, const double* B,
                       const RiExchangeOptions& opt)
    : p_(std::make_unique<Impl>()) {
  Impl& p = *p_;
  drv::check_nthreads(opt.nthreads, "bite::RiExchange");
  if (std::isnan(opt.threshold)) drv::throw_bad_threshold("bite::RiExchange");
  if (orb.angular() != fit.aux().angular()) fail("orbital and auxiliary basis must have the same Angular");
  p.opt = opt;
  p.B = B;
  p.n = orb.nbf(), p.na = fit.naux(), p.q0 = fit.info().ndropped, p.nq = p.na - p.q0;
  p.nblk = (p.nq + kQBlock - 1) / kQBlock;
  const size_t n = p.n;
  {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> l;
    l.reserve(pairs.size());
    for (const ShellPair& q : pairs) {
      if (q.i >= orb.nshell() || q.j > q.i) fail("a pair needs 0 <= j <= i < nshell");
      l.emplace_back(q.i, q.j);
    }
    std::sort(l.begin(), l.end());
    if (std::adjacent_find(l.begin(), l.end()) != l.end()) fail("a shell pair is listed twice");
  }
  // both triangles; the diagonal shell blocks hold both already
  auto each = [&](auto&& f) {
    size_t o = 0;
    for (const ShellPair& q : pairs) {
      const ShellView si = orb.shell(q.i), sj = orb.shell(q.j);
      for (size_t a = 0; a < static_cast<size_t>(si.nfunc); ++a)
        for (size_t c = 0; c < static_cast<size_t>(sj.nfunc); ++c, ++o) {
          f(si.offset + a, sj.offset + c, o);
          if (q.i != q.j) f(sj.offset + c, si.offset + a, o);
        }
    }
    return o;
  };
  p.ptr.assign(n + 1, 0);
  const size_t nrow = each([&](size_t m, size_t, size_t) { ++p.ptr[m + 1]; });
  if (nrow != 0 && p.na != 0 && B == nullptr) fail("B is null");
  for (size_t m = 0; m < n; ++m) p.kmax = std::max(p.kmax, p.ptr[m + 1]), p.ptr[m + 1] += p.ptr[m];
  p.row.resize(p.ptr[n]), p.src.resize(p.ptr[n]);
  {
    std::vector<size_t> at(p.ptr.begin(), p.ptr.end() - 1);
    each([&](size_t m, size_t s, size_t o) {
      p.row[at[m]] = o;
      p.src[at[m]++] = static_cast<std::uint32_t>(s);
    });
  }
  // no orbital can be local when most functions overlap: skip the norms and every later test
  p.always = g_always;
  if (!(opt.threshold > 0.0) || p.nq == 0) return;
  if (!p.always &&
      static_cast<double>(p.src.size()) > kDense * static_cast<double>(n) * static_cast<double>(n))
    return;
  p.xyz.resize(3 * n);
  for (size_t s = 0; s < orb.nshell(); ++s) {
    const ShellView v = orb.shell(s);
    for (size_t f = 0; f < static_cast<size_t>(v.nfunc); ++f)
      for (size_t x = 0; x < 3; ++x) p.xyz[3 * (v.offset + f) + x] = v.center[x];
  }
  p.nrm.resize(detail::result_size({nrow, p.nblk}));
  std::atomic<bool> finite{true};
  drv::parallel_for(nrow, opt.nthreads, [&](size_t r, drv::ThreadState&) {
    const double* b = B + r * p.na + p.q0;
    for (size_t k = 0; k < p.nblk; ++k) {
      const float f = round_up(std::sqrt(sum_squares(b + k * kQBlock, std::min(kQBlock, p.nq - k * kQBlock))));
      if (!std::isfinite(f)) finite = false;
      p.nrm[r * p.nblk + k] = f;
    }
  });
  if (!finite) p.nrm = std::vector<float>();
}

RiExchange::~RiExchange() = default;
RiExchange::RiExchange(RiExchange&&) noexcept = default;
RiExchange& RiExchange::operator=(RiExchange&&) noexcept = default;

void RiExchange::exchange(size_t ndens, const size_t* ncol, const double* C, double* K, const double* w) {
  p_->run(ndens, ncol, C, K, w, false);
}

bool RiExchange::can_screen() const noexcept { return !p_->nrm.empty(); }

bool RiExchange::exchange_if_screened(size_t ndens, const size_t* ncol, const double* C, double* K, const double* w) {
  return p_->run(ndens, ncol, C, K, w, true);
}

bool RiExchange::Impl::run(size_t ndens, const size_t* ncol, const double* C, double* K, const double* w,
                           bool only_screened) {
  Impl& p = *this;
  const size_t n = p.n, nk = detail::result_size({ndens, n, n});
  if (ndens != 0 && ncol == nullptr) fail("ncol is null");
  size_t Rin = 0;
  for (size_t d = 0; d < ndens; ++d) {
    if (ncol[d] > std::numeric_limits<size_t>::max() - Rin) throw std::length_error("bite::RiExchange: too many columns");
    Rin += ncol[d];
  }
  if (nk == 0) return !only_screened;
  if (K == nullptr) fail("K is null");
  if (Rin != 0 && C == nullptr) fail("C is null");
  la::blas_int(n, n, "bite::RiExchange: nbf^2");
  la::blas_int(Rin, kQGather, "bite::RiExchange: columns x 512");
  ExecOptions ex;
  ex.nthreads = p.opt.nthreads;
  ex.workspace_bytes_max = p.opt.workspace_bytes_max;
  const size_t need = p.thread_doubles(Rin);
  const drv::WorkspaceBudget budget(ex, "bite::RiExchange", [&] {
    drv::ThreadNeed t;
    t.total = need;
    return t;
  });
  const int nt = drv::resolve_threads(p.opt.nthreads);
  p.stats = {};
  if (only_screened && p.nrm.empty()) return false;

  // factor: columns scaled by sqrt|w|, per density the positive weights first; zero weights dropped
  std::vector<Segment> seg;
  std::vector<std::pair<size_t, double>> from;
  for (size_t d = 0, c = 0; d < ndens; c += ncol[d++])
    for (const bool neg : {false, true}) {
      const size_t c0 = from.size();
      for (size_t i = c; i < c + ncol[d]; ++i) {
        const double v = w ? w[i] : 1.0;
        if (v != 0.0 && (v < 0.0) == neg) from.emplace_back(i, std::sqrt(std::fabs(v)));
      }
      if (from.size() > c0) seg.push_back({d, c0, from.size(), neg ? -1.0 : 1.0});
    }
  const size_t R = from.size();
  const auto clear = [&] {
    drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) {
      for (size_t d = 0; d < ndens; ++d) std::fill_n(K + (d * n + m) * n, n, 0.0);
    });
  };
  if (R == 0 || p.nq == 0) {
    if (only_screened) return false;
    clear();
    return true;
  }
  const auto start = [&] {
    clear();
    p.nd = ndens;
    p.lanes.get(detail::result_size({kLanes - 1, nk}));
    drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) {
      for (size_t d = 0; d < ndens * (kLanes - 1); ++d) std::fill_n(p.lanes.data() + (d * n + m) * n, n, 0.0);
    });
    p.ready_scratch(need, nt, budget.active());
  };
  p.Lf.resize(detail::result_size({n, R}));
  auto load = [&] {
    bool ok = true;
    for (size_t m = 0; m < n; ++m) {
      for (size_t i = 0; i < R; ++i) p.Lf[m * R + i] = C[m * Rin + from[i].first] * from[i].second;
      ok &= drv::all_finite(&p.Lf[m * R], R);
    }
    return ok;
  };
  const bool finite = load();
  if (p.nrm.empty() || !finite || !p.screened(seg, R, K, nt, start)) {
    if (only_screened) return false;
    start();
    p.dense(seg, R, K, nt);
  }

  // the partial sums, then the triangles together: K exactly symmetric
  drv::parallel_for(n, nt, [&](size_t m, drv::ThreadState&) {
    for (size_t l = 1; l < kLanes; ++l)
      for (size_t d = 0; d < ndens; ++d) {
        const double* x = p.target(nullptr, l, d) + m * n;
        double* k = K + (d * n + m) * n;
        for (size_t j = 0; j < n; ++j) k[j] += x[j];
      }
  });
  constexpr size_t kT = 64;
  const size_t nb = (n + kT - 1) / kT;
  drv::parallel_tasks(ndens * nb, nt, [&](size_t t, drv::ThreadState&) {
    double* k = K + t / nb * n * n;
    const size_t a = t % nb * kT, e = std::min(n, a + kT);
    for (size_t b = 0; b < e; b += kT)
      for (size_t i = std::max(a, b); i < e; ++i)
        for (size_t j = b, je = std::min(i, b + kT); j < je; ++j) k[i * n + j] = k[j * n + i] = k[i * n + j] + k[j * n + i];
  });
  return true;
}

void RiExchange::exchange_response(size_t ndens, const size_t* ncol, const double* C, size_t npert, const double* const* Y,
                                   double* const* V) {
  Impl& p = *p_;
  const size_t n = p.n;
  if (ndens != 0 && ncol == nullptr) fail("ncol is null");
  size_t R = 0;
  for (size_t d = 0; d < ndens; ++d) {
    if (ncol[d] > std::numeric_limits<size_t>::max() - R) throw std::length_error("bite::RiExchange: too many columns");
    R += ncol[d];
  }
  if (detail::result_size({npert, n, R}) == 0) return;
  if (C == nullptr || Y == nullptr || V == nullptr) fail("C, Y or V is null");
  for (size_t k = 0; k < npert; ++k) {
    if (Y[k] == nullptr) fail("a pointer in Y is null");
    for (size_t d = 0; d < ndens; ++d)
      if (ncol[d] != 0 && V[k * ndens + d] == nullptr) fail("a pointer in V is null");
  }
  {  // V is cleared before Y and C are read
    using Range = std::pair<std::uintptr_t, std::uintptr_t>;
    const auto range = [](const double* x, size_t len) {
      return Range{reinterpret_cast<std::uintptr_t>(x), reinterpret_cast<std::uintptr_t>(x + len)};
    };
    std::vector<Range> v;
    for (size_t k = 0; k < npert * ndens; ++k)
      if (ncol[k % ndens] != 0) v.push_back(range(V[k], n * ncol[k % ndens]));
    std::sort(v.begin(), v.end());
    for (size_t k = 1; k < v.size(); ++k)
      if (v[k].first < v[k - 1].second) fail("the blocks of V overlap each other");
    for (size_t k = 0; k <= npert; ++k) {
      const Range x = range(k == npert ? C : Y[k], n * R);
      const auto at = std::lower_bound(v.begin(), v.end(), Range{x.second, 0});  // the first block that starts behind x
      if (at != v.begin() && std::prev(at)->second > x.first) fail(k == npert ? "V overlaps C" : "V overlaps Y");
    }
  }
  la::blas_int(n, up8(R), "bite::RiExchange: nbf x columns");
  la::blas_int(std::max(R, kRespColumns), kQGather, "bite::RiExchange: columns x 512");
  ExecOptions ex;
  ex.nthreads = p.opt.nthreads;
  ex.workspace_bytes_max = p.opt.workspace_bytes_max;
  const size_t need = p.response_doubles(R);
  const drv::WorkspaceBudget budget(ex, "bite::RiExchange", [&] {
    drv::ThreadNeed t;
    t.total = need;
    return t;
  });
  const int nt = drv::resolve_threads(p.opt.nthreads);
  p.stats = {};
  drv::parallel_tasks(npert * ndens, nt, [&](size_t k, drv::ThreadState&) { std::fill_n(V[k], n * ncol[k % ndens], 0.0); });
  if (p.nq == 0) return;
  p.ready_scratch(need, nt, budget.active());
  p.response(ndens, ncol, R, C, npert, Y, V, nt);
}

size_t RiExchange::response_thread_bytes(size_t R) const noexcept { return p_->response_doubles(R) * sizeof(double); }
size_t RiExchange::response_buffer_bytes(size_t R, size_t npert) const {
  if (R == 0 || npert == 0 || p_->n == 0 || p_->nq == 0) return 0;
  const Impl::Plan pl = p_->response_plan(R, npert);
  return detail::result_size({p_->n + R, R, pl.q, pl.group + 1, sizeof(double)});
}

size_t RiExchange::nbf() const noexcept { return p_->n; }
const RiExchangeStats& RiExchange::stats() const noexcept { return p_->stats; }
size_t RiExchange::thread_bytes(size_t R) const noexcept { return p_->thread_doubles(R) * sizeof(double); }
size_t RiExchange::bytes() const noexcept {
  const Impl& p = *p_;
  size_t b = (p.z.capacity() + p.lanes.capacity()) * sizeof(double) +
             (p.ptr.capacity() + p.row.capacity()) * sizeof(size_t) +
             p.src.capacity() * sizeof(std::uint32_t) + (p.nrm.capacity() + p.La.capacity()) * sizeof(float) +
             (p.xyz.capacity() + p.Lf.capacity()) * sizeof(double);
  for (const Work& w : p.scratch)
    b += (w.buf.capacity() + w.no.capacity() + w.top.capacity()) * sizeof(double) + w.runs.capacity() * sizeof(Run) +
         (w.ent.capacity() + w.grp.capacity() + w.fn.capacity() + w.at.capacity()) * sizeof(std::uint32_t);
  return b;
}
void RiExchange::release_buffers() noexcept {
  p_->z.release();
  p_->lanes.release();
  p_->scratch = std::vector<Work>();
  p_->Lf = std::vector<double>();
  p_->La = std::vector<float>();
}

}  // namespace bite
