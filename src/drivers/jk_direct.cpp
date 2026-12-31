// Integral-direct J / K builds (bite/fock.hpp).
//
// Unique shell quartets (P|Q), P = (I,J) >= Q = (K,L) over the shell pairs that survive screening, are
// enumerated in the linear order p(p+1)/2 + q and cut into fixed chunks whose estimated cost tapers from 1.6
// to 0.4 times the mean (independent of the thread count; short chunks last). A chunk accumulates
//     Jacc[ab] += f (ab|cd) D_cd,  Jacc[cd] += f (ab|cd) D_ab,
//     Kacc[ac] += f (ab|cd) D_bd,  Kacc[bd] += f (ab|cd) D_ac,  Kacc[ad] += f (ab|cd) D_bc,  Kacc[bc] += f (ab|cd) D_ad
// with the degeneracy f = (I!=J ? 2 : 1)(K!=L ? 2 : 1)(P!=Q ? 2 : 1) of the quartet's orbit, into its own
// buffer; buffers are folded in chunk order (SlicedFold below: only the rows a chunk wrote, by row slices on
// several threads at once), and finally
//     J = (Jacc + Jacc^T) / 4,   K = (Kacc + Kacc^T) / 8.
// (Each element of a full quartet block is visited once per orbit member it represents; the transposes
// collect the mirror images.) Bit-identical for every thread count.
// Many densities (response right-hand sides): the integrals of a quartet are computed once for all of them;
// from kInterleaveMin density planes on, densities and buffers are density-interleaved and one contiguous loop
// over the densities applies each integral (quartet_update_multi), with per density exactly the arithmetic of
// the planar update, so the bits do not depend on the layout.
// Memory: at most max(1, ExecOptions::buffer_bytes / (8 (lenJ + lenK))) chunk buffers exist at a time (a chunk
// waits until the chunk `window` places before it has been folded), independent of the thread count.
// J-engine (W52 Q27): a quartet that only J needs (J alone, or J + K with a K bound Q_ab Q_cd min(1, w_K) below the
// threshold) does not form its AO block, unless the ket batches below take both of its pairs: then its block is formed
// there and updates J alone (faster than the J-engine for these classes). Per kept pair p its Hermite
// density DH_p[d][k][h] = sum_rows E_p[k][h][row] D_p[row]
// is built once per call (hermite_density); kernel::coulomb_4c_jengine contracts the R tables of a bra pair
// with the Hermite densities of its ket pairs (batched per bra row and ket L in blocks of kJBlock ket pairs), giving
// Hermite potentials V_p, and hermite_apply turns them into J rows: Jacc[ab] += E_ab^T V_ab, the same f-weighted
// sums as the full update (J only depends on D^s). Quartets that K needs keep the full path, which also gives their J;
// every computed quartet takes exactly one of these paths, decided per quartet by the screening test and its two pairs.
// The J-engine is used only for a single density with bounded Hermite densities (drivers/jk_rule.hpp: its contraction
// is per primitive quartet and density, so from 2 densities on the AO path wins), and in J + K only if the J-only
// quartets carry at least kJengMinShare of the cost model's work (sampled, summed in row order). All of it is a
// property of the problem, the same for every thread count; otherwise every quartet takes the full path, as before
// Q27.
// Ket batches (W53 M1): the full-path quartets of one bra row and one ket tile whose two pairs kernel::coulomb_4c_tile
// takes (segmented spherical pairs with L <= kernel::kTileMaxL = 3) are computed together, one kernel call per ket L,
// into a per-chunk buffer; the others one by one with kernel::coulomb_4c. J-only quartets take the batches up to
// L = kJOnlyTileMaxL = 2 (drivers/jk_rule.hpp). All of them are then digested in ket order, as before. A block does not
// depend on the other kets of its call, so nothing depends on where a chunk cuts a row.
#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/jk_rule.hpp"
#include "drivers/parallel.hpp"
#include "drivers/options_check.hpp"
#include "drivers/jk_update.hpp"
#include "drivers/quartet_common.hpp"
#include "drivers/screening.hpp"
#include "drivers/shell_symmetry.hpp"
#include "bite/fock.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using drv::row_of;
using drv::tri;
using std::size_t;

constexpr std::uint64_t kMaxChunks = 512;
constexpr std::uint64_t kTile = drv::kJKTile;
constexpr size_t kTileBlock = drv::kJKTileBlock;
static_assert(kernel::kTileMaxL == 3);
constexpr std::uint64_t kJBlock = 256;  // ket pairs per block of the J-engine pass inside a chunk
constexpr int kMaxPairL = 20;            // la + lb of a shell pair (l <= 10 per shell)
// J + K: the J-engine is used if the J-only quartets carry at least this share of the cost model's work (pcost products
// of the computed quartets). Measured shares (def2-SVP, converged densities, threshold 1e-12; J + K / dJ + dK):
// decane 0.023 / 0.062, sucrose 0.036 / 0.099 (J-engine slower by 1-3 %), C33H68 0.193 / 0.428 (J + K: no gain at
// 16 threads, not reliably faster at 1 thread; dJ + dK faster), polyglycine-15 0.407 / 0.640 (faster); hence 0.3.
// Rechecked with the ket batches on nine cases up to def2-QZVPPD, the choices stay right (2026-12-29).
// docs/benchmarks.md (W52 Q27 follow-up; RM1 F2).
constexpr double kJengMinShare = 0.3;
// density planes (symmetric + antisymmetric) from which the density-interleaved update is used. Its density loop
// has a run-time trip count; below about a dozen planes the planar update with compile-time ket dims is faster
// (AKL005 2026-12-24, J + K, 16 / 48 threads: heptane def2-SVP 12 planes 1.10 / 1.04 times the planar time, 16
// planes 0.80 / 0.84; decane def2-SVP 12 planes 0.96 / 0.82, 16 planes 0.93 / 0.89; 9 planes and fewer slower)
constexpr std::size_t kInterleaveMin = 14;

/// Where the row block of one shell lies in a chunk buffer: J planes (ndens) then K planes (ndk), planar
/// (plane d at d n^2) or density-interleaved (element e of plane d at e * planes + d).
struct RowLayout {
  size_t n, lenJ, ndens, ndk;
  bool inter, wantJ, wantK;
  const Shells* O;
  /// f(offset, length) for every contiguous range of the rows of shell sh in part 0 (J) or 1 (K)
  template <class F>
  void ranges(int part, size_t sh, F&& f) const {
    if (part == 0 ? !wantJ : !wantK) return;
    const size_t np = part == 0 ? ndens : ndk, base = part == 0 ? 0 : lenJ, r0 = O->v[sh].offset * n, nr = O->dim[sh] * n;
    if (inter)
      f(base + r0 * np, nr * np);
    else
      for (size_t d = 0; d < np; ++d) f(base + d * n * n + r0, nr);
  }
};

/// The chunk buffers of build_jk and their fold into the target in chunk order, by row slices. As OrderedFold
/// (drivers/contracted_detail.hpp), every element receives the chunk buffers in chunk order 0, 1, 2, ..., so the
/// result is bit-identical for every thread count, but
///  * a buffer records which shells' rows its chunk wrote (J: the bra shell I and the ket shells K of its
///    quartets; K: the bra shells I and J), and only those rows are zeroed for reuse and folded: the others hold
///    +0.0, and the target, a sum of such buffers starting at +0.0, is never -0.0, so adding them changes no bit;
///  * the rows are cut into slices of shells, each with its own next chunk, and any thread that hands in a buffer
///    folds whichever slices are free (one thread per slice at a time, outside the common lock), so several
///    threads fold at once. With many densities a buffer is large (2 x 69 x nbf^2 doubles: 35 MB for heptane
///    def2-SVP) and a single folding thread was the bottleneck of the whole call.
class SlicedFold {
 public:
  struct Buf {
    std::unique_ptr<double[]> p;
    std::vector<unsigned char> dj, dk;  // rows of shell s written (J part, K part)
  };

  /// on_folded: called (outside the fold's own lock) every time a chunk becomes folded in every slice, i.e. every
  /// time folded() grows, by whichever thread folded its last slice; build_jk wakes its window waiters there.
  SlicedFold(size_t nchunks, size_t len, double* target, const RowLayout& lay, size_t nslices,
             std::function<void()> on_folded)
      : len_(len), target_(target), lay_(lay), on_folded_(std::move(on_folded)), slot_(nchunks, nullptr),
        remaining_(nchunks, 0) {
    // slices of consecutive shells with about equal numbers of rows
    const size_t ns = lay.O->size(), nbf = lay.O->nbf;
    nslices = std::clamp<size_t>(nslices, 1, std::max<size_t>(ns, 1));
    start_.push_back(0);
    size_t rows = 0;
    for (size_t sh = 0; sh < ns; ++sh) {
      rows += lay.O->dim[sh];
      if (start_.size() < nslices && rows * nslices >= start_.size() * nbf && sh + 1 < ns) start_.push_back(sh + 1);
    }
    start_.push_back(ns);
    next_.assign(start_.size() - 1, 0);
    smtx_ = std::make_unique<std::mutex[]>(next_.size());
  }

  /// A buffer of zeros (rows written by its last chunk are zeroed here, by the acquiring thread).
  Buf* acquire() {
    Buf* b = nullptr;
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        b = free_.back();
        free_.pop_back();
      }
    }
    if (b) {
      for (size_t sh = 0; sh < b->dj.size(); ++sh) {
        if (b->dj[sh]) lay_.ranges(0, sh, [&](size_t o, size_t l) { std::fill(b->p.get() + o, b->p.get() + o + l, 0.0); });
        if (b->dk[sh]) lay_.ranges(1, sh, [&](size_t o, size_t l) { std::fill(b->p.get() + o, b->p.get() + o + l, 0.0); });
      }
      std::fill(b->dj.begin(), b->dj.end(), 0);
      std::fill(b->dk.begin(), b->dk.end(), 0);
      return b;
    }
    auto fresh = std::make_unique<Buf>();  // allocated and faulted in outside the lock (as OrderedFold)
    fresh->p = std::make_unique<double[]>(len_);
    fresh->dj.assign(lay_.O->size(), 0);
    fresh->dk.assign(lay_.O->size(), 0);
    b = fresh.get();
    std::lock_guard<std::mutex> lk(m_);
    store_.push_back(std::move(fresh));
    return b;
  }

  /// Hands in the finished buffer of chunk c and folds what is ready in every slice that no other thread folds.
  void submit(size_t c, Buf* b) {
    {
      std::lock_guard<std::mutex> lk(m_);
      slot_[c] = b;
      remaining_[c] = next_.size();
    }
    for (size_t k = 0; k < next_.size(); ++k) drain((c + k) % next_.size());
  }

  /// Folds whatever is ready in the slices no other thread folds (after all chunks: what is left).
  void finish() {
    for (size_t s = 0; s < next_.size(); ++s) drain(s);
  }

  /// Chunks 0 .. folded() - 1 are folded in every slice (their buffers are free again).
  size_t folded() {
    std::lock_guard<std::mutex> lk(m_);
    return *std::min_element(next_.begin(), next_.end());
  }

 private:
  void drain(size_t s) {
    for (;;) {
      if (!smtx_[s].try_lock()) return;  // its folder will see the new buffer (re-check below)
      for (;;) {
        Buf* b = nullptr;
        size_t c = 0;
        {
          std::lock_guard<std::mutex> lk(m_);
          c = next_[s];
          if (c < slot_.size()) b = slot_[c];
        }
        if (!b) break;
        const double* src = b->p.get();
        auto add = [&](size_t o, size_t l) {
          double* t = target_ + o;
          const double* x = src + o;
          for (size_t i = 0; i < l; ++i) t[i] += x[i];
        };
        for (size_t sh = start_[s]; sh < start_[s + 1]; ++sh) {
          if (b->dj[sh]) lay_.ranges(0, sh, add);
          if (b->dk[sh]) lay_.ranges(1, sh, add);
        }
        bool whole = false;
        {
          std::lock_guard<std::mutex> lk(m_);
          next_[s] = c + 1;
          if (--remaining_[c] == 0) {
            slot_[c] = nullptr;
            free_.push_back(b);
            whole = true;
          }
        }
        // folded() just grew: whatever path got here (a submit, a waiting thread's finish), the waiters must hear it
        if (whole && on_folded_) on_folded_();
      }
      smtx_[s].unlock();
      std::lock_guard<std::mutex> lk(m_);
      if (next_[s] >= slot_.size() || slot_[next_[s]] == nullptr) return;  // nothing arrived meanwhile
    }
  }

  size_t len_;
  double* target_;
  RowLayout lay_;
  std::function<void()> on_folded_;
  std::mutex m_;
  std::vector<Buf*> slot_;
  std::vector<size_t> remaining_;  // slices still to fold, per chunk
  std::vector<size_t> start_;      // first shell of each slice, then nshell
  std::vector<size_t> next_;       // next chunk to fold, per slice
  std::unique_ptr<std::mutex[]> smtx_;
  std::vector<std::unique_ptr<Buf>> store_;
  std::vector<Buf*> free_;
};

}  // namespace

void build_jk(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt,
              const ShellSymmetry* sym) {
  drv::check_exec(opt, "bite::build_jk");
  const bool symm = drv::has_symmetry(sym);
  if (symm && opt.nonsymmetric_k)
    throw std::invalid_argument("bite::build_jk: nonsymmetric_k cannot be combined with a symmetry");
  std::vector<std::uint32_t> rep;  // symmetry: first pair of the orbit of every pair (natural order)
  if (symm) rep = drv::pair_orbits(orb, *sym, "bite::build_jk");
  const Shells O(orb);
  const size_t n = O.nbf, n2 = n * n;
  require_ptr(D, ndens * n2, "density");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || (!wantJ && !wantK)) return;
  // Under ExecOptions::workspace_bytes_max the J-engine's Hermite densities (ThreadNeed::shared, held once) come off
  // the cap first and the rest is divided over the threads (Q22's rule, applied here so that this branch needs no
  // change of WorkspaceBudget; the budget then sees shared = 0).
  ExecOptions ob = opt;
  drv::ThreadNeed need;
  const bool capped = opt.workspace_bytes_max != 0 && drv::detail::current_probe() == nullptr &&
                      drv::detail::current_budget() == nullptr;
  if (capped) {
    WorkspaceArgs a;
    a.ndens = ndens;
    need = drv::thread_need(Workload::BuildJK, orb, opt, a);
    const std::size_t sh = need.shared * sizeof(double), one = sh + need.total * sizeof(double);
    if (opt.workspace_bytes_max < one) drv::throw_budget_too_small("bite::build_jk", opt.workspace_bytes_max, one);
    ob.workspace_bytes_max = opt.workspace_bytes_max - sh;
    need.shared = 0;
  }
  const drv::WorkspaceBudget budget(ob, "bite::build_jk", [&] { return need; });
  const int nt = opt.nthreads;
  const double tau = screen_threshold_finite(opt, D, ndens * n * n);
  const bool scr = tau > 0.0;

  // Only K sees the extra antisymmetric planes. Its quartet images contribute -Kacc[Da]^T,
  // while the images of the symmetric parts contribute +Kacc[Ds]^T.
  const JKDensityParts densities(D, ndens, n, wantK && opt.nonsymmetric_k);
  const size_t ndk = densities.count;
  const auto& Ds = densities.values;
  const size_t ns = O.size();
  std::vector<double> Dmax(ns * ns, 0.0);
  parallel_for(ns, nt, [&](size_t I, ThreadState&) {
    for (size_t Jn = 0; Jn < ns; ++Jn) {
      double w = 0.0;
      for (size_t d = 0; d < ndk; ++d)
        for (size_t a = 0; a < O.dim[I]; ++a) {
          const double* row = Ds.data() + d * n2 + (O.v[I].offset + a) * n + O.v[Jn].offset;
          for (size_t b = 0; b < O.dim[Jn]; ++b) w = std::max(w, std::fabs(row[b]));
        }
      Dmax[I * ns + Jn] = w;
    }
  });
  double wglob = 0.0;
  for (double w : Dmax) wglob = std::max(wglob, w);
  // Many densities: the density-interleaved layout (element e of density d at e * ndk + d, buffers alike), so a
  // quartet's integrals are applied to all densities by one contiguous loop (quartet_update_multi; per density
  // the same operations in the same order as the planar quartet_update, so the same bits)
  const bool inter = ndk >= kInterleaveMin;
  std::vector<double> Dt;
  if (inter) {
    Dt.resize(ndk * n2);
    parallel_for(n, nt, [&](size_t a, ThreadState&) {
      for (size_t b = 0; b < n; ++b)
        for (size_t d = 0; d < ndk; ++d) Dt[(a * n + b) * ndk + d] = Ds[d * n2 + a * n + b];
    });
  }

  // shell pairs (natural order) with pair data and Schwarz factors
  std::vector<PairIJ> all;
  all.reserve(ns * (ns + 1) / 2);
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  PairTable tab(O, all, nt, scr || symm, opt.omega);
  if (symm) drv::orbit_schwarz(orb, rep, tab.q, "bite::build_jk");
  double qmax = 0.0;
  for (double q : tab.q) qmax = std::max(qmax, q);
  std::vector<std::uint32_t> kept;  // indices into `all`
  for (size_t p = 0; p < all.size(); ++p)
    if (!scr || tab.q[p] * qmax * std::min(1.0, wglob) >= tau) kept.push_back(static_cast<std::uint32_t>(p));
  const std::uint64_t K_ = kept.size();
  // symmetry: orbits contiguous (ordered by their first pair); per kept pair the first index and size of its orbit
  std::vector<std::uint32_t> ofirst, osize;
  if (symm) {
    std::stable_sort(kept.begin(), kept.end(), [&](std::uint32_t a, std::uint32_t b) { return rep[a] < rep[b]; });
    ofirst.resize(K_);
    osize.resize(K_);
    for (size_t p = 0, e = 0; p < K_; p = e) {
      while (e < K_ && rep[kept[e]] == rep[kept[p]]) ++e;
      for (size_t i = p; i < e; ++i) {
        ofirst[i] = static_cast<std::uint32_t>(p);
        osize[i] = static_cast<std::uint32_t>(e - p);
      }
    }
  }
  // bra rows that compute quartets (all, or the last pair of every orbit) and the symmetry weight of quartet (p, q)
  auto row_runs = [&](size_t p) { return !symm || p + 1 == static_cast<size_t>(ofirst[p]) + osize[p]; };
  auto weight = [&](size_t p, size_t q) {
    if (!symm) return 1.0;
    return (q >= ofirst[p] && q != p ? 0.5 : 1.0) * static_cast<double>(osize[p]);
  };

  // per kept pair, contiguous: cost weight, Schwarz factor, shells, density weight of the pair block itself
  std::vector<double> pcost(K_), kq(K_, 0.0), kd(K_);
  std::vector<std::uint32_t> ki(K_), kj(K_);
  for (size_t p = 0; p < K_; ++p) {
    const PairIJ pr = all[kept[p]];
    pcost[p] = O.cost(pr.i) * O.cost(pr.j);
    if (scr) kq[p] = tab.q[kept[p]];
    ki[p] = pr.i;
    kj[p] = pr.j;
    kd[p] = Dmax[pr.i * ns + pr.j];
  }
  // Quartet (p, q) is skipped if Q_p Q_q min(1, w) < tau, w = the largest density block it touches (J: the bra
  // and the ket pair block w_J; K: the four cross blocks w_K). The test runs twice per quartet (cost model, chunk
  // loop), so the bra part is hoisted out of the ket loop (Bra). Max is exact: the decisions are those of the plain
  // form. A computed quartet takes the full path (integral block, J and K update) if K is requested and
  // Q_p Q_q min(1, w_K) >= tau (or without screening), else it is J only: the ket batches with a J update alone if they
  // take both of its pairs and both have L <= kJOnlyTileMaxL (kJtile: faster than the J-engine there), else the J-engine path (kJeng: Hermite
  // densities, no AO block). Q_p Q_q min(1, max(w_J, w_K)) >= tau iff one of the two separate tests passes (rounding is
  // monotone), so the computed quartets are exactly those of the single test; the split only decides how J is formed.
  // kept pairs the ket-batched kernel takes: L + 1 (0: kernel::coulomb_4c)
  std::vector<std::uint8_t> kt(K_);
  bool any_tile = false, any_jtile = false;
  for (size_t p = 0; p < K_; ++p) {
    const kernel::ShellPairData& d = tab.d[kept[p]];
    kt[p] = kernel::coulomb_4c_tile_takes(d) ? static_cast<std::uint8_t>(d.L + 1) : std::uint8_t{0};
    any_tile = any_tile || kt[p] != 0;
    any_jtile = any_jtile || (kt[p] != 0 && kt[p] <= drv::kJOnlyTileMaxL + 1);
  }
  const auto jtile = [&](size_t p) { return kt[p] != 0 && kt[p] <= drv::kJOnlyTileMaxL + 1; };
  struct Bra {
    double q, d;
    const double *ri, *rj;  // Dmax rows of the bra shells
    bool jtile;             // J-only quartets of the pair may go to the ket batches
  };
  enum Path : int { kSkip = 0, kFull = 1, kJeng = 2, kJtile = 3 };
  // J-only quartets exist whenever J is wanted and K is not, or with screening on; use_je (the J-engine path for them)
  // is decided below from the cost model's sums (J + K) and is true for J alone, in both cases only for a single
  // density with bounded Hermite densities (jk_rule.hpp; problem data only). Without the J-engine the single test (as
  // before Q27) decides; split selects the two-test form.
  size_t herm = 0;  // Hermite-density doubles of one density (nprim nherm summed over the kept pairs)
  if (wantJ && ndens <= drv::kJEngineMaxDensities)
    for (size_t p = 0; p < K_; ++p)
      herm += static_cast<size_t>(tab.d[kept[p]].nprim) * static_cast<size_t>(tab.d[kept[p]].nherm);
  bool use_je = wantJ && ndens <= drv::kJEngineMaxDensities && ndens * herm <= drv::kJEngineMaxHermite &&
                (!wantK || scr);
  bool split = use_je;
  auto bra = [&](size_t p) { return Bra{kq[p], kd[p], Dmax.data() + ki[p] * ns, Dmax.data() + kj[p] * ns, jtile(p)}; };
  auto path = [&](const Bra& b, size_t q) -> int {
    if (!scr) return wantK || !use_je ? kFull : b.jtile && jtile(q) ? kJtile : kJeng;
    if (!split) {
      double w = wantJ ? std::max(b.d, kd[q]) : 0.0;
      if (wantK) {
        const std::uint32_t c = ki[q], e = kj[q];
        w = std::max(w, std::max(std::max(b.ri[c], b.ri[e]), std::max(b.rj[c], b.rj[e])));
      }
      return b.q * kq[q] * std::min(1.0, w) < tau ? kSkip : kFull;
    }
    const double qq = b.q * kq[q];
    if (wantK) {
      const std::uint32_t c = ki[q], e = kj[q];
      const double wk = std::max(std::max(b.ri[c], b.ri[e]), std::max(b.rj[c], b.rj[e]));
      if (qq * std::min(1.0, wk) >= tau) return kFull;
    }
    if (wantJ && qq * std::min(1.0, std::max(b.d, kd[q])) >= tau) return b.jtile && jtile(q) ? kJtile : kJeng;
    return kSkip;
  };
  // shortcut: the cost model weighs a J-engine quartet as 1/4 of a full one (measured ratio for def2-SVP classes:
  // see docs/benchmarks.md, Q27); the weights only move chunk boundaries (load balance), never results
  auto qcost = [&](const Bra& b, size_t p, size_t q) {
    const int w = path(b, q);
    return pcost[p] * pcost[q] * (w == kSkip ? 0.01 : w == kFull ? 1.0 : 0.25);
  };

  // fixed chunks of the linear quartet order (thread-count independent)
  const std::uint64_t NQ = tri(K_);
  std::vector<double> rowcost(K_, 0.0);
  if (use_je && wantK) {
    // J + K: the J-engine pays off only where J-only quartets are a large part of the work (W52 Q27: small or compact
    // molecules have few, cheap ones, and the J-engine's fixed costs then made J + K about 3 % slower). The share of
    // the J-only quartets in the work of all computed ones is taken over the quartets with (p + q) % m == 0 (m = 32
    // from 1024 kept pairs on, else 1: a lattice across all rows and columns; the pass costs about 0.1 % of a J + K
    // call), per row in q order and summed in row order, so the decision depends only on the problem (basis,
    // densities, threshold), never on the thread count.
    // shortcut: a sampled share (only the J-engine yes / no decision depends on it, never the values; the lattice
    // matched the full sum to 0.001 on the calibration systems, e.g. C33H68 0.1935 against 0.1933)
    const size_t m = K_ >= 1024 ? 32 : 1;
    std::vector<double> rowjo(K_, 0.0), rowall(K_, 0.0);
    parallel_for(K_, nt, [&](size_t p, ThreadState&) {
      if (!row_runs(p)) return;
      const Bra b = bra(p);
      double jo = 0.0, all = 0.0;
      for (size_t q = (m - p % m) % m; q <= p; q += m) {
        const int w = path(b, q);
        const double pq = pcost[p] * pcost[q];
        if (w != kFull && w != kSkip) jo += pq;
        if (w != kSkip) all += pq;
      }
      rowjo[p] = jo;
      rowall[p] = all;
    });
    double jo = 0.0, all = 0.0;
    for (size_t p = 0; p < K_; ++p) jo += rowjo[p], all += rowall[p];
    use_je = jo >= kJengMinShare * all;
    split = use_je;
  }
  parallel_for(K_, nt, [&](size_t p, ThreadState&) {
    if (!row_runs(p)) return;
    const Bra b = bra(p);
    double c = 0.0;
    for (size_t q = 0; q <= p; ++q) c += qcost(b, p, q);
    rowcost[p] = c;
  });
  // rowstart[p] = estimated cost of the rows before p (rowstart[K_] = total)
  std::vector<double> rowstart(K_ + 1);
  double total = 0.0;
  for (std::uint64_t p = 0; p < K_; ++p) {
    rowstart[p] = total;
    total += rowcost[p];
  }
  rowstart[K_] = total;
  // Chunk k (1 <= k < nchunk) ends after the first quartet at which the running cost reaches
  // goal(k) = total G(k / nchunk), G(x) = (x - 3/8 x^2) / (5/8): the estimated chunk cost falls linearly from
  // 1.6 to 0.4 times the mean, so the chunks that are handed out last (the tail of the dynamic schedule) are
  // short. Each cut depends only on the cost estimates, never on the thread count, and is found independently
  // of the others (in parallel: a serial scan was 2-3 % of the wall time at 32 threads, AKL007 2026-12-10).
  // Within row p the running cost is rowstart[p] + c with c summed from q = 0 as in rowcost[p], so at q = p it
  // equals rowstart[p + 1] bit for bit and the cut is always found in the row the search picked.
  const std::uint64_t nchunk = std::clamp<std::uint64_t>(NQ / 64, 1, kMaxChunks);
  std::vector<std::uint64_t> cut(static_cast<size_t>(nchunk - 1), NQ);
  parallel_for(cut.size(), nt, [&](size_t k1, ThreadState&) {
    const double x = static_cast<double>(k1 + 1) / static_cast<double>(nchunk);
    const double goal = total * (x - 0.375 * x * x) / 0.625;
    // first row p with rowstart[p + 1] >= goal
    const auto it = std::lower_bound(rowstart.begin() + 1, rowstart.end(), goal);
    if (it == rowstart.end()) return;  // goal above the total (rounding): no cut
    const std::uint64_t p = static_cast<std::uint64_t>(it - rowstart.begin()) - 1;
    if (!row_runs(p)) return;  // (cannot happen for goal > 0: a skipped row adds no cost)
    const Bra b = bra(p);
    double c = 0.0;
    for (std::uint64_t q = 0; q <= p; ++q) {
      c += qcost(b, p, q);
      if (rowstart[p] + c >= goal) {
        cut[k1] = tri(p) + q + 1;
        return;
      }
    }
  });
  std::vector<std::uint64_t> bounds{0};
  for (std::uint64_t L : cut)
    if (L > bounds.back() && L < NQ) bounds.push_back(L);  // cuts are non-decreasing; drop repeats
  if (bounds.back() != NQ) bounds.push_back(NQ);
  const size_t nch = bounds.size() - 1;

  // J-engine: Hermite densities of every kept pair, DH[ndens hoff[p] + d lh[p] + k nherm + h] =
  // sum_row E_p[k][h][row] Ds[d][row] (the symmetric parts: J of a non-symmetric density is J of its symmetric part),
  // lh[p] = nprim nherm of pair p; hoff = prefix sums of lh
  std::vector<size_t> hoff;
  std::vector<double> DH;
  size_t maxlh = 0, maxrows = 0;
  std::vector<std::uint8_t> kL;  // L of every kept pair
  if (use_je) {
    hoff.assign(K_ + 1, 0);
    for (size_t p = 0; p < K_; ++p) {
      const kernel::ShellPairData& d = tab.d[kept[p]];
      const size_t lh = static_cast<size_t>(d.nprim) * static_cast<size_t>(d.nherm);
      hoff[p + 1] = hoff[p] + lh;
      maxlh = std::max(maxlh, lh);
      maxrows = std::max(maxrows, static_cast<size_t>(d.nrows));
    }
    kL.resize(K_);
    for (size_t p = 0; p < K_; ++p) kL[p] = static_cast<std::uint8_t>(tab.d[kept[p]].L);
    DH.resize(ndens * hoff[K_]);
    parallel_for(K_, nt, [&](size_t p, ThreadState& st) {
      const kernel::ShellPairData& d = tab.d[kept[p]];
      const size_t I = ki[p], Jn = kj[p], di = O.dim[I], dj = O.dim[Jn], oi = O.v[I].offset, oj = O.v[Jn].offset;
      const size_t nr = di * dj, lh = hoff[p + 1] - hoff[p];
      if (lh == 0) return;
      st.fit(st.w, ndens * nr);
      for (size_t e = 0; e < ndens; ++e)
        for (size_t a = 0; a < di; ++a)
          for (size_t b = 0; b < dj; ++b) st.w[e * nr + a * dj + b] = Ds[e * n2 + (oi + a) * n + oj + b];
      kernel::hermite_density(d, ndens, st.w.data(), lh, DH.data() + ndens * hoff[p]);
    });
  }

  const size_t lenJ = wantJ ? ndens * n2 : 0, lenK = wantK ? ndk * n2 : 0;
  std::vector<double> acc(lenJ + lenK, 0.0);
  std::mutex wmtx;
  std::condition_variable wcv;
  // slices: about one per 32768 doubles of a buffer (one for a single small density), at most 64. Every growth of
  // fold.folded() -- the only state besides `aborted` that a window waiter tests -- notifies: lock / unlock wmtx
  // first, so a waiter between its test and its wait cannot miss it. (2026-12-24, R21: the pre-wait fold below
  // advanced folded() without a notify and build_jk could hang.)
  SlicedFold fold(nch, lenJ + lenK, acc.data(), RowLayout{n, lenJ, ndens, ndk, inter, wantJ, wantK, &O},
                  std::min<size_t>(64, (lenJ + lenK) / 32768 + 1), [&] {
                    { std::lock_guard<std::mutex> lk(wmtx); }
                    wcv.notify_all();
                  });
  // Memory bound: chunk c may start only once chunk c - window has been folded, so at most `window` chunk
  // buffers exist at a time (window = opt.buffer_bytes / buffer size, >= 1). Chunks are handed out in
  // increasing order, so the oldest unfolded chunk is always running or being folded (never waiting): no
  // deadlock. The window decides only WHEN a chunk runs, never what it adds or in which order buffers are folded.
  const size_t buf_bytes = std::max<size_t>(1, (lenJ + lenK) * sizeof(double));
  const size_t window = std::max<size_t>(1, opt.buffer_bytes / buf_bytes);
  bool aborted = false;
  auto chunk_body = [&](size_t c, ThreadState& st) {
    // shortcut: every chunk zeroes and folds the whole rows its quartets wrote (SlicedFold; before 2026-12-24 whole
    // n x n J and K planes: 1 % of the thread time, water18 at 32
    // threads). A shell-pair-blocked layout of the planes and buffers (contiguous quartet blocks) was measured
    // bit-identical but no faster (synthetic update 6.9 against 6.6 ns per integral; build_jk at 24 threads
    // 1.01-1.03 times, inside the noise; AKL007 2026-12-10): the update cost was loop overhead, not locality
    SlicedFold::Buf* const B = fold.acquire();
    double* const buf = B->p.get();
    unsigned char* const rowJ = B->dj.data();
    unsigned char* const rowK = B->dk.data();
    if (inter) st.fit(st.tmp, 2 * ndk);
    // J-engine potentials: st.buf = [bra pair p: ndens lh[p]] [ket pairs of the current J block, DH layout from
    // hoff[jb]]; st.w = one pair's J rows (ndens x nrows). A ket potential is zeroed when its first quartet arrives.
    // Sized by the largest pair (kJBlock maxlh for the block, not the actual block): per-thread memory then depends
    // only on the shell shapes, as bite::workspace_bytes estimates it.
    double* VB = nullptr;
    double* VK = nullptr;
    if (use_je) {
      st.fit(st.buf, ndens * (kJBlock + 1) * maxlh);
      st.fit(st.w, ndens * maxrows);
      VB = st.buf.data();
      VK = VB + ndens * maxlh;
    }
    // J[rows of the pair block] += E_p^T V (V: ndens x lh[p], ld lh[p]); planar or density-interleaved buffer
    auto japply = [&](size_t p, const double* V) {
      const kernel::ShellPairData& d = tab.d[kept[p]];
      const size_t I = ki[p], Jn = kj[p], di = O.dim[I], dj = O.dim[Jn], oi = O.v[I].offset, oj = O.v[Jn].offset;
      const size_t nr = di * dj;
      double* jr = st.w.data();
      std::fill_n(jr, ndens * nr, 0.0);
      kernel::hermite_apply(d, ndens, V, hoff[p + 1] - hoff[p], jr);
      rowJ[I] = 1;
      for (size_t e = 0; e < ndens; ++e)
        for (size_t a = 0; a < di; ++a) {
          const double* src = jr + e * nr + a * dj;
          if (inter) {
            double* dst = buf + ((oi + a) * n + oj) * ndens + e;
            for (size_t b = 0; b < dj; ++b) dst[b * ndens] += src[b];
          } else {
            double* dst = buf + e * n2 + (oi + a) * n + oj;
            for (size_t b = 0; b < dj; ++b) dst[b] += src[b];
          }
        }
    };
    // J-engine kets of one bra row in the current J block: one kernel call per ket L (q ascending within one L)
    std::array<std::uint32_t, kJBlock> jq{}, jt{};
    std::array<kernel::JEngineKet, kJBlock> jk{};
    std::array<unsigned char, kJBlock> kused{};
    auto jflush = [&](size_t p, size_t njq, std::uint64_t jb) {
      const size_t lp = hoff[p + 1] - hoff[p];
      if (njq == 0 || lp == 0) return;
      // stable counting sort by ket L
      std::array<std::uint32_t, kMaxPairL + 2> cntL{};
      for (size_t i = 0; i < njq; ++i) ++cntL[kL[jq[i]] + 1];
      for (int l = 0; l <= kMaxPairL; ++l) cntL[l + 1] += cntL[l];
      for (size_t i = 0; i < njq; ++i) jt[cntL[kL[jq[i]]]++] = jq[i];
      std::fill_n(VB, ndens * lp, 0.0);
      const double fp = ki[p] != kj[p] ? 2.0 : 1.0;
      size_t nk = 0;
      for (size_t i = 0; i < njq; ++i) {
        const size_t q = jt[i], lq = hoff[q + 1] - hoff[q];
        if (lq == 0) continue;  // no primitive pair: zero block
        double* vk = VK + ndens * (hoff[q] - hoff[jb]);
        if (!kused[q - jb]) {
          std::fill_n(vk, ndens * lq, 0.0);
          kused[q - jb] = 1;
        }
        jk[nk++] = kernel::JEngineKet{&tab.d[kept[q]], DH.data() + ndens * hoff[q], vk, lq,
                                      fp * (ki[q] != kj[q] ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0) * weight(p, q)};
      }
      for (size_t g0 = 0; g0 < nk;) {
        size_t g1 = g0 + 1;
        while (g1 < nk && jk[g1].cd->L == jk[g0].cd->L) ++g1;
        kernel::coulomb_4c_jengine(tab.d[kept[p]], std::span<const kernel::JEngineKet>(jk.data() + g0, g1 - g0), opt.omega,
                                   st.ws, ndens, DH.data() + ndens * hoff[p], lp, VB);
        g0 = g1;
      }
      if (nk > 0) japply(p, VB);
    };
    const std::uint64_t L0 = bounds[c], L1 = bounds[c + 1];
    const std::uint64_t p0 = row_of(L0), q0 = L0 - tri(p0);
    const std::uint64_t pl = row_of(L1 - 1), ql = L1 - 1 - tri(pl);
    auto degeneracy = [&](size_t p, size_t q) {  // with a symmetry the orbit weight included
      return (ki[p] != kj[p] ? 2.0 : 1.0) * (ki[q] != kj[q] ? 2.0 : 1.0) * (p != q ? 2.0 : 1.0) * weight(p, q);
    };
    // J / K update with the block v of quartet (p, q), degeneracy included; withK only if wantK, false for a kJtile quartet
    // (these exist for a single density only, never with interleaved planes)
    auto digest = [&](size_t p, size_t q, const double* v, bool withK) {
      const size_t I = ki[p], Jn = kj[p], Kn = ki[q], Ln = kj[q];
      const size_t di = O.dim[I], dj = O.dim[Jn], dk = O.dim[Kn], dl = O.dim[Ln];
      const size_t oi = O.v[I].offset, oj = O.v[Jn].offset, ok = O.v[Kn].offset, ol = O.v[Ln].offset;
      if (wantJ) rowJ[I] = 1, rowJ[Kn] = 1;  // J[ab] (rows of I), J[cd] (rows of K)
      if (withK) rowK[I] = 1, rowK[Jn] = 1;  // K[a.], K[b.]
      // updates go straight into the chunk buffer (rows of length n; the d loop runs along rows)
      if (inter) {
        UpdateArgs u{n, di, dj, dk, dl, oi, oj, ok, ol, v, Dt.data(), wantJ ? buf : nullptr, wantK ? buf + lenJ : nullptr};
        quartet_update_multi(u, ndens, ndk, st.tmp.data());
        return;
      }
      const UpdateFn update = update_for(dk, dl);
      UpdateArgs u{n, di, dj, dk, dl, oi, oj, ok, ol, v, nullptr, nullptr, nullptr};
      for (size_t d = 0; d < ndk; ++d) {
        u.D = Ds.data() + d * n2;
        u.Ja = wantJ && d < ndens ? buf + d * n2 : nullptr;
        u.Ka = withK ? buf + lenJ + d * n2 : nullptr;
        update(u);
      }
    };
    // one quartet with kernel::coulomb_4c
    auto quartet = [&](size_t p, size_t q) {
      const size_t nel = O.dim[ki[p]] * O.dim[kj[p]] * O.dim[ki[q]] * O.dim[kj[q]];
      st.fit(st.blk, nel);
      double* v = st.blk.data();
      kernel::coulomb_4c(tab.d[kept[p]], tab.d[kept[q]], opt.omega, st.ws, v);
      const double deg = degeneracy(p, q);
      if (deg != 1.0)
        for (size_t e = 0; e < nel; ++e) v[e] *= deg;
      digest(p, q, v, wantK);
    };
    // full-path quartets of bra row p and the kets [lo, hi) of one tile (hi - lo <= kTile). The block buffer is held for the
    // whole chunk and has a fixed size, so the arena need does not depend on the queue lengths (bite::workspace_bytes
    // counts it: ket_batch_need, src/drivers/workspace.cpp).
    kernel::Workspace::Scope tile_scope(st.ws);
    double* const tblk = any_tile ? st.ws.alloc(kTile * kTileBlock) : nullptr;
    std::array<std::array<kernel::TileKet, kTile>, kernel::kTileMaxL + 1> tq;
    auto row = [&](size_t p, size_t lo, size_t hi) {
      const Bra br = bra(p);
      if (kt[p] == 0) {
        for (size_t q = lo; q < hi; ++q)
          if (path(br, q) == kFull) quartet(p, q);
        return;
      }
      std::array<std::uint32_t, kTile> fq;  // the full-path and kJtile kets, ascending
      std::array<bool, kTile> fk;           // K update
      std::array<size_t, kernel::kTileMaxL + 1> nt_l{};
      size_t nf = 0;
      for (size_t q = lo; q < hi; ++q) {
        const int w = path(br, q);
        if (w != kFull && w != kJtile) continue;
        if (const int l = kt[q] - 1; l >= 0)
          tq[static_cast<size_t>(l)][nt_l[static_cast<size_t>(l)]++] =
              kernel::TileKet{&tab.d[kept[q]], tblk + nf * kTileBlock, degeneracy(p, q)};
        fk[nf] = wantK && w == kFull;
        fq[nf++] = static_cast<std::uint32_t>(q);
      }
      for (size_t l = 0; l < tq.size(); ++l)
        if (nt_l[l] != 0)
          kernel::coulomb_4c_tile(tab.d[kept[p]], std::span<const kernel::TileKet>(tq[l].data(), nt_l[l]), opt.omega, st.ws);
      for (size_t i = 0; i < nf; ++i) {
        if (kt[fq[i]] != 0)
          digest(p, fq[i], tblk + i * kTileBlock, fk[i]);
        else
          quartet(p, fq[i]);
      }
    };
    // the chunk's quartets [L0, L1) in tiles of kTile ket pairs (ket pair data stays in cache while the bra rows pass
    // over it), the tiles in blocks of kJBlock ket pairs; after the quartets of a block that form
    // integrals (J alone: the ket batches) its J-engine quartets: per bra row, its kets in the block go to the kernel
    // together and the bra potential is applied after the row; the ket potentials collect the whole block and are
    // applied after its last row, in ket order. The order is fixed by the chunk alone.
    for (std::uint64_t jb = 0; jb <= pl; jb += kJBlock) {
      const std::uint64_t je = std::min<std::uint64_t>(jb + kJBlock, K_);
      if (!use_je || wantK || any_jtile) {
        for (std::uint64_t qb = jb; qb < je && qb <= pl; qb += kTile)
          for (std::uint64_t p = p0; p <= pl; ++p) {
            const std::uint64_t lo = std::max(qb, p == p0 ? q0 : std::uint64_t{0});
            const std::uint64_t hi = std::min(qb + kTile, p == pl ? ql + 1 : p + 1);
            if (lo >= hi || !row_runs(static_cast<size_t>(p))) continue;
            row(static_cast<size_t>(p), static_cast<size_t>(lo), static_cast<size_t>(hi));
          }
      }
      if (!use_je) continue;
      kused.fill(0);
      for (std::uint64_t p = p0; p <= pl; ++p) {
        const std::uint64_t lo = std::max(jb, p == p0 ? q0 : std::uint64_t{0});
        const std::uint64_t hi = std::min(je, p == pl ? ql + 1 : p + 1);
        if (lo >= hi || !row_runs(static_cast<size_t>(p))) continue;
        // the path is tested again (J + K: once more than for the full-path pass; about 1 % of a J + K build, and no
        // per-chunk record whose size would grow with the system)
        size_t njq = 0;
        const Bra br = bra(static_cast<size_t>(p));
        for (std::uint64_t q = lo; q < hi; ++q)
          if (path(br, static_cast<size_t>(q)) == kJeng) jq[njq++] = static_cast<std::uint32_t>(q);
        jflush(static_cast<size_t>(p), njq, jb);
      }
      for (std::uint64_t q = jb; q < je; ++q)
        if (kused[q - jb]) japply(static_cast<size_t>(q), VK + ndens * (hoff[q] - hoff[jb]));
    }
    fold.submit(c, B);
  };
  parallel_tasks(nch, nt, [&](size_t c, ThreadState& st) {
    // folded(): buffers folded in every slice (a finished chunk's buffer stays until its last slice is folded);
    // before waiting, help with what is ready
    if (c >= window && c - window >= fold.folded()) fold.finish();
    {
      std::unique_lock<std::mutex> lk(wmtx);
      wcv.wait(lk, [&] { return aborted || c < fold.folded() + window; });
      if (aborted) return;  // another chunk threw; parallel_tasks rethrows its exception
    }
    try {
      chunk_body(c, st);
    } catch (...) {
      {
        std::lock_guard<std::mutex> lk(wmtx);
        aborted = true;
      }
      wcv.notify_all();
      throw;
    }
  });
  fold.finish();

  // element (a, b) of plane d of the accumulators: planar d n^2 + a n + b, interleaved (a n + b) stride + d
  if (inter) {
    parallel_for(ndens, nt, [&](size_t d, ThreadState&) {
      const size_t plane = densities.antisymmetric_plane(d);
      const double* A = acc.data();
      const double* B = acc.data() + lenJ;
      for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b) {
          if (wantJ) J[d * n2 + a * n + b] = 0.25 * (A[(a * n + b) * ndens + d] + A[(b * n + a) * ndens + d]);
          if (wantK) {
            K[d * n2 + a * n + b] = 0.125 * (B[(a * n + b) * ndk + d] + B[(b * n + a) * ndk + d]);
            if (plane != JKDensityParts::symmetric_only)
              K[d * n2 + a * n + b] += 0.125 * (B[(a * n + b) * ndk + plane] - B[(b * n + a) * ndk + plane]);
          }
        }
    });
    return;
  }
  for (size_t d = 0; d < ndens; ++d) {
    const size_t plane = densities.antisymmetric_plane(d);
    const double* anti = plane == JKDensityParts::symmetric_only ? nullptr : acc.data() + lenJ + plane * n2;
    for (size_t a = 0; a < n; ++a)
      for (size_t b = 0; b < n; ++b) {
        if (wantJ) {
          const double* A = acc.data() + d * n2;
          J[d * n2 + a * n + b] = 0.25 * (A[a * n + b] + A[b * n + a]);
        }
        if (wantK) {
          const double* A = acc.data() + lenJ + d * n2;
          K[d * n2 + a * n + b] = 0.125 * (A[a * n + b] + A[b * n + a]);
          if (anti) K[d * n2 + a * n + b] += 0.125 * (anti[a * n + b] - anti[b * n + a]);
        }
      }
  }
}

JKResult build_jk(const Basis& orb, std::span<const double> D, bool want_j, bool want_k, const ExecOptions& opt,
                  const ShellSymmetry* sym) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("bite::build_jk: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  JKResult r;
  if (want_j) r.J = detail::result_buffer({nd, n2});
  if (want_k) r.K = detail::result_buffer({nd, n2});
  build_jk(orb, nd, D.data(), want_j ? r.J.data() : nullptr, want_k ? r.K.data() : nullptr, opt, sym);
  return r;
}

}  // namespace bite
