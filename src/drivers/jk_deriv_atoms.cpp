// coulomb_4c_deriv_jk (bite/hessians.hpp): per-atom derivative Coulomb and exchange matrices,
//     J[d][k][x][mu][nu] = sum_{la si} D[d]_{la si} d(mu nu|la si) / dR_{atoms[k], x}
//     K[d][k][x][mu][nu] = sum_{la si} D[d]_{la si} d(mu la|nu si) / dR_{atoms[k], x}
// with the TOTAL derivative (every function centre on the atom moves; D symmetrised, fixed).
//
// The total atom derivative g^X = sum over the quartet's centres on atom X of d(ab|cd)/d(centre) has the 8-fold
// permutational symmetry of (ab|cd) itself. So build_jk's scheme (jk_direct.cpp) applies per atom and direction
// unchanged: unique quartets (P|Q), P = (I,J) >= Q = (K,L) over the kept shell pairs, linear order p(p+1)/2 + q, fixed
// chunks of about equal estimated cost (independent of the thread count); per quartet and listed atom X of the quartet
// the block v = f g^X_x (f = orbit degeneracy) goes through quartet_update (drivers/jk_update.hpp) into accumulators
// Jacc^{X x}, Kacc^{X x}; finally J = (Jacc + Jacc^T)/4, K = (Kacc + Kacc^T)/8 (exactly symmetric).
//
// Centre derivatives (kernel::coulomb_4c_deriv on derivative pairs built once per call). The centres of a quartet fall
// into groups by atom; only groups on listed atoms are needed, and the block of a group is either the sum of its
// centres or, by translational invariance, minus the sum of the other centres. The first explicit centre set E (in
// the order: A, B, C, D alone = 3 derivative rows on one side; A+B by one (dA dB ab|cd) call or C+D by one
// (ab|dC dD cd) call = 6 rows; A+B+C = two calls) for which every listed group is inside E or has its complement
// inside E is computed. All atoms listed: four distinct atoms -> two calls (D never explicitly), a bra or ket pair on
// one atom -> one call, one atom -> skipped; a subset of atoms often needs a single centre.
//
// Screening (opt.screening; Screening::off() or threshold <= 0 or infinite: every quartet). With exact Schwarz factors
// Q of the pair and Qd = max(||dA ab||, ||a dB b||) of its derivative view, every element of a centre block satisfies
// |d(ab|cd)/dA_x| <= Qd_ab Q_cd (C, D: Q_ab Qd_cd), so every group block (at most two centres, or minus at most one by
// translational invariance) is bounded by 2 M, M = max(Qd_ab Q_cd, Q_ab Qd_cd). The orbit of the quartet adds to an
// element of J at most 2 M * 2 (S_IJ + S_KL) and to an element of K at most 2 M c (S_IK + S_IL + S_JK + S_JL), S_XY the
// sum of |D| over the shell block (X, Y) (per density; the maximum over the densities is used). K: an element (m, n),
// m in shell X, n in shell Y, receives sum_ls D_ls (ml|ns) over the orbit members with {X, l} one pair and {Y, s} the
// other, so (l, s) runs over the block (partner of X in its pair, partner of Y in the other pair): one block if no
// shell is in both pairs (c = 1); if the bra and ket pairs share a shell (I = K, ..., or the same pair), X and Y may
// each sit in either pair and two blocks can add, e.g. I = K: (IJ|IL) and (IL|IJ) both give D_JL to K(I, I) (c = 2).
// A quartet is skipped when that bound is below the threshold: each skipped quartet changes each element by less
// than the threshold.
//
// Accumulation: every chunk sums into its own buffer of nmat * U * 3 * nbf^2 doubles (nmat = ndens per requested
// matrix, U distinct listed atoms). StripedFold adds the buffers into the result in chunk order, per stripe of the
// result: stripes are folded concurrently by the threads that hand in buffers, each stripe strictly in chunk order, so
// every element receives the same additions in the same order for every thread count (bit-identical). At most
// max(1, opt.buffer_bytes / buffer size) buffers exist at a time (a chunk starts only when the chunk `window` places
// before it has been folded completely); the number of chunks is capped so that zeroing and folding the buffers stays
// small against the quartet work (kFoldDoubles).
#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/contracted_detail.hpp"
#include "drivers/jk_update.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using namespace drv::ctr;
using drv::parallel_for;
using drv::parallel_tasks;
using drv::ThreadState;
using kernel::Workspace;
using std::size_t;

constexpr std::uint64_t kMaxChunks = 512;
constexpr std::uint64_t kMinChunks = 64;     // lower end of the fold-traffic cap on the chunk count
constexpr double kFoldDoubles = 134217728.0;  // 2^27: chunk count x buffer length (zeroed and folded once per chunk)
constexpr std::uint64_t kTile = 32;          // ket pairs per cache tile inside a chunk
constexpr size_t kStripe = size_t{1} << 15;  // doubles per fold stripe (at most 256 stripes)

inline std::uint64_t tri(std::uint64_t p) { return p * (p + 1) / 2; }

/// row p of linear quartet index L = p(p+1)/2 + q, q <= p
inline std::uint64_t row_of(std::uint64_t L) {
  auto p = static_cast<std::uint64_t>((std::sqrt(8.0 * static_cast<double>(L) + 1.0) - 1.0) / 2.0);
  while (tri(p) > L) --p;
  while (tri(p + 1) <= L) ++p;
  return p;
}

/// sqrt(max diagonal of (v|v)) of a pair-data view (plain pair or derivative view): exact Schwarz factor
double view_schwarz(const kernel::ShellPairData& v, double omega, Workspace& ws) {
  if (v.nprim == 0 || v.E == nullptr) return 0.0;
  Workspace::Scope sc(ws);
  double* dg = ws.alloc(static_cast<size_t>(v.nrows));
  kernel::coulomb_4c_diag(v, omega, ws, dg);
  double m = 0.0;
  for (int r = 0; r < v.nrows; ++r) m = std::max(m, std::fabs(dg[r]));
  return std::sqrt(m);
}

/// Ordered reduction of per-chunk buffers (len doubles) into target, folded per stripe (see the head comment), with
/// the memory window: admit(c) blocks until chunk c - window has been folded completely. Chunks must be handed out
/// in increasing order (parallel_tasks does): the oldest chunk not yet folded is then always admitted and running,
/// and every stripe that can advance is advanced by the thread that made it possible (decided under the lock), so no
/// stripe stalls.
class StripedFold {
 public:
  StripedFold(size_t nchunks, size_t len, double* target, size_t window)
      : len_(len),
        target_(target),
        window_(std::max<size_t>(1, window)),
        nst_(std::clamp<size_t>(len / kStripe, 1, 256)),
        slot_(nchunks, nullptr),
        left_(nchunks, 0),
        next_(nst_, 0),
        busy_(nst_, 0) {}

  /// false: another chunk failed (do not run)
  bool admit(size_t c) {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait(lk, [&] { return aborted_ || c < done_ + window_; });
    return !aborted_;
  }

  void abort() {
    {
      std::lock_guard<std::mutex> lk(m_);
      aborted_ = true;
    }
    cv_.notify_all();
  }

  /// A zeroed buffer of len doubles (recycled, or a new one allocated outside the lock).
  double* acquire() {
    double* b = nullptr;
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!free_.empty()) {
        b = free_.back();
        free_.pop_back();
      }
    }
    if (b) {
      std::fill(b, b + len_, 0.0);
      return b;
    }
    auto fresh = std::make_unique<double[]>(len_);  // value-initialised: zero
    b = fresh.get();
    std::lock_guard<std::mutex> lk(m_);
    store_.push_back(std::move(fresh));
    return b;
  }

  /// Hands in the buffer of chunk c, then folds stripes while any stripe is idle and its next chunk is available.
  void submit(size_t c, double* buf) {
    const size_t nch = slot_.size();
    bool advanced = false;
    std::unique_lock<std::mutex> lk(m_);
    slot_[c] = buf;
    left_[c] = nst_;
    const size_t start = c % nst_;
    for (;;) {
      size_t s = nst_;
      for (size_t k = 0; k < nst_; ++k) {
        const size_t t = (start + k) % nst_;
        if (!busy_[t] && next_[t] < nch && slot_[next_[t]] != nullptr) {
          s = t;
          break;
        }
      }
      if (s == nst_) break;
      busy_[s] = 1;
      const size_t ch = next_[s];
      const double* src = slot_[ch];
      lk.unlock();
      const size_t lo = len_ / nst_ * s + std::min(s, len_ % nst_);
      const size_t hi = lo + len_ / nst_ + (s < len_ % nst_ ? 1 : 0);
      for (size_t i = lo; i < hi; ++i) target_[i] += src[i];
      lk.lock();
      busy_[s] = 0;
      ++next_[s];
      if (--left_[ch] == 0) {  // every stripe has passed chunk ch (and so every earlier chunk)
        free_.push_back(slot_[ch]);
        slot_[ch] = nullptr;
        done_ = ch + 1;
        advanced = true;
      }
    }
    lk.unlock();
    if (advanced) cv_.notify_all();
  }

 private:
  size_t len_;
  double* target_;
  size_t window_;
  size_t nst_;
  std::mutex m_;
  std::condition_variable cv_;
  std::vector<double*> slot_;
  std::vector<size_t> left_;
  std::vector<size_t> next_;
  std::vector<char> busy_;
  size_t done_ = 0;
  bool aborted_ = false;
  std::vector<std::unique_ptr<double[]>> store_;
  std::vector<double*> free_;
};

void deriv_jk_impl(const Basis& orb, size_t ndens, const double* D, std::span<const int> atoms, double* J, double* K,
                   const ExecOptions& opt) {
  const Shells O(orb);
  const size_t ns = O.size(), n = O.nbf, n2 = n * n, KL = atoms.size();
  for (size_t i = 0; i < ns; ++i) {
    if (O.v[i].atom < 0)
      throw std::invalid_argument("bite::coulomb_4c_deriv_jk: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (O.v[i].l > kernel::deriv_max_l)
      throw std::invalid_argument("bite::coulomb_4c_deriv_jk: derivatives need shells with l <= " +
                                  std::to_string(kernel::deriv_max_l));
  }
  for (size_t k = 0; k < KL; ++k)
    if (atoms[k] < 0)
      throw std::invalid_argument("bite::coulomb_4c_deriv_jk: atoms[" + std::to_string(k) + "] is negative");
  const bool wantJ = J != nullptr, wantK = K != nullptr;
  if (ndens == 0 || n == 0 || KL == 0 || (!wantJ && !wantK)) return;
  require_ptr(D, ndens * n2, "density");
  const size_t outlen = detail::result_size({ndens, KL, 3, n2});
  const drv::WorkspaceBudget budget(opt, "bite::coulomb_4c_deriv_jk", [&] {
    WorkspaceArgs wa;
    wa.ndens = ndens;
    wa.natoms = drv::distinct_atoms(atoms);
    return drv::thread_need(Workload::Coulomb4cDerivJK, orb, opt, wa);
  });
  if (wantJ) std::fill(J, J + outlen, 0.0);
  if (wantK) std::fill(K, K + outlen, 0.0);

  // distinct listed atoms (slots), the slot of every output index and of every shell (-1: atom not listed)
  std::vector<int> uat(atoms.begin(), atoms.end());
  std::sort(uat.begin(), uat.end());
  uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
  const size_t U = uat.size();
  auto slot_of = [&](int atom) -> int {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  };
  std::vector<int> sslot(ns);
  bool any = false;
  for (size_t i = 0; i < ns; ++i) {
    sslot[i] = slot_of(O.v[i].atom);
    any = any || sslot[i] >= 0;
  }
  if (!any) return;  // no listed atom carries a shell: zero matrices

  const int nt = opt.nthreads;
  const double tau = screen_threshold_finite(opt, D, ndens * n2);
  const bool scr = tau > 0.0;
  const JKDensityParts dens(D, ndens, n, false);  // (D + D^T)/2
  const std::vector<double>& Ds = dens.values;

  // per density: sums of |Ds| over the shell blocks (screening)
  std::vector<double> S(scr ? ndens * ns * ns : 0, 0.0);
  double wglob = 0.0;  // >= the bracket of the quartet bound for every quartet
  if (scr) {
    parallel_for(ns, nt, [&](size_t I, ThreadState&) {
      for (size_t d = 0; d < ndens; ++d)
        for (size_t Jn = 0; Jn < ns; ++Jn) {
          double s = 0.0;
          for (size_t a = 0; a < O.dim[I]; ++a) {
            const double* row = Ds.data() + d * n2 + (O.v[I].offset + a) * n + O.v[Jn].offset;
            for (size_t b = 0; b < O.dim[Jn]; ++b) s += std::fabs(row[b]);
          }
          S[(d * ns + I) * ns + Jn] = s;
        }
    });
    for (size_t d = 0; d < ndens; ++d) {
      double m = 0.0;
      for (size_t e = 0; e < ns * ns; ++e) m = std::max(m, S[d * ns * ns + e]);
      wglob = std::max(wglob, (wantJ ? 4.0 * m : 0.0) + (wantK ? 8.0 * m : 0.0));  // K: c = 2 at most
    }
  }

  // shell pairs (natural order): derivative pair data (da, db and dab: every explicit centre set needs one of them)
  // and the exact Schwarz factors of the pair (q) and of its derivative view (qd)
  std::vector<PairIJ> all;
  all.reserve(ns * (ns + 1) / 2);
  for (std::uint32_t i = 0; i < ns; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  const size_t np = all.size();
  std::vector<kernel::DerivPair> dp(np);
  std::vector<drv::PooledArena> arena(std::min<size_t>(np, 64));
  parallel_tasks(arena.size(), nt, [&](size_t c, ThreadState&) {
    for (size_t p = c; p < np; p += arena.size())
      dp[p] = kernel::make_deriv_pair(O.v[all[p].i], O.v[all[p].j], O.ang, kernel::kPairNeedA | kernel::kPairNeedB,
                                      *arena[c]);
  });
  std::vector<double> q(scr ? np : 0), qd(scr ? np : 0);
  double qmax = 0.0, qdmax = 0.0;
  if (scr) {
    parallel_for(np, nt, [&](size_t p, ThreadState& st) {
      q[p] = view_schwarz(dp[p].base, opt.omega, st.ws);
      qd[p] = view_schwarz(dp[p].dab, opt.omega, st.ws);
    });
    for (size_t p = 0; p < np; ++p) {
      qmax = std::max(qmax, q[p]);
      qdmax = std::max(qdmax, qd[p]);
    }
  }
  std::vector<std::uint32_t> kept;  // indices into `all`
  for (size_t p = 0; p < np; ++p)
    if (!scr || 2.0 * std::max(qd[p] * qmax, q[p] * qdmax) * wglob >= tau) kept.push_back(static_cast<std::uint32_t>(p));
  const std::uint64_t K_ = kept.size();

  // a quartet is skipped when no centre is on a listed atom, all four are on one atom, or by the screening bound
  auto skip = [&](size_t p, size_t r) {
    const size_t P = kept[p], R = kept[r];
    const size_t I = all[P].i, Jn = all[P].j, Kn = all[R].i, Ln = all[R].j;
    if (sslot[I] < 0 && sslot[Jn] < 0 && sslot[Kn] < 0 && sslot[Ln] < 0) return true;
    const int a0 = O.v[I].atom;
    if (O.v[Jn].atom == a0 && O.v[Kn].atom == a0 && O.v[Ln].atom == a0) return true;
    if (!scr) return false;
    double w = 0.0;
    const double ck = I == Kn || I == Ln || Jn == Kn || Jn == Ln ? 2.0 : 1.0;  // a shell in both pairs (head comment)
    for (size_t d = 0; d < ndens; ++d) {
      const double* Sd = S.data() + d * ns * ns;
      const double wd = (wantJ ? 2.0 * (Sd[I * ns + Jn] + Sd[Kn * ns + Ln]) : 0.0) +
                        (wantK ? ck * (Sd[I * ns + Kn] + Sd[I * ns + Ln] + Sd[Jn * ns + Kn] + Sd[Jn * ns + Ln]) : 0.0);
      w = std::max(w, wd);
    }
    return 2.0 * std::max(qd[P] * q[R], q[P] * qd[R]) * w < tau;
  };
  std::vector<double> pcost(K_);
  for (size_t p = 0; p < K_; ++p) pcost[p] = O.cost(all[kept[p]].i) * O.cost(all[kept[p]].j);
  auto qcost = [&](size_t p, size_t r) { return pcost[p] * pcost[r] * (skip(p, r) ? 0.01 : 1.0); };

  const size_t plane = 3 * n2;  // one atom: [x][mu][nu]
  const size_t lenJ = wantJ ? detail::result_size({ndens, U, plane}) : 0;
  const size_t lenK = wantK ? detail::result_size({ndens, U, plane}) : 0;
  const size_t len = lenJ + lenK;

  // fixed chunks of the linear quartet order (thread-count independent; as jk_gradient.cpp)
  const std::uint64_t NQ = tri(K_);
  if (NQ == 0) return;
  std::vector<double> rowcost(K_, 0.0);
  parallel_for(K_, nt, [&](size_t p, ThreadState&) {
    double c = 0.0;
    for (size_t r = 0; r <= p; ++r) c += qcost(p, r);
    rowcost[p] = c;
  });
  double total = 0.0;
  for (double c : rowcost) total += c;
  const auto fold_cap =
      static_cast<std::uint64_t>(std::clamp(kFoldDoubles / static_cast<double>(len), static_cast<double>(kMinChunks),
                                            static_cast<double>(kMaxChunks)));
  const std::uint64_t nchunk = std::clamp<std::uint64_t>(NQ / 64, 1, fold_cap);
  const double target = total / static_cast<double>(nchunk);
  std::vector<std::uint64_t> bounds{0};
  {
    double acc = 0.0;
    for (std::uint64_t p = 0; p < K_; ++p) {
      if (acc + rowcost[p] < target) {
        acc += rowcost[p];
        continue;
      }
      for (std::uint64_t r = 0; r <= p; ++r) {
        acc += qcost(p, r);
        if (acc >= target) {
          bounds.push_back(tri(p) + r + 1);
          acc = 0.0;
        }
      }
    }
    if (bounds.back() != NQ) bounds.push_back(NQ);
  }
  const size_t nch = bounds.size() - 1;

  std::vector<double> acc = detail::result_buffer({len});
  // the accumulation window: opt.buffer_bytes; under a workspace cap what it leaves beyond the estimate (at least one
  // slot; the fold order, hence every bit of the result, does not depend on it)
  const size_t slot_bytes = std::max<size_t>(1, len * sizeof(double));
  const size_t window = std::max<size_t>(1, drv::budget_batch_bytes(opt.buffer_bytes, slot_bytes) / slot_bytes);
  budget.reserve((window - 1) * slot_bytes);  // the slot beyond the first (counted in shared) comes off the team
  StripedFold fold(nch, len, acc.data(), window);

  auto chunk_body = [&](size_t ch, ThreadState& st) {
    double* buf = fold.acquire();
    auto quartet = [&](size_t p, size_t r) {
      if (skip(p, r)) return;
      const PairIJ bra = all[kept[p]], ket = all[kept[r]];
      const kernel::DerivPair& ab = dp[kept[p]];
      const kernel::DerivPair& cd = dp[kept[r]];
      const size_t sh[4] = {bra.i, bra.j, ket.i, ket.j};
      const size_t di = O.dim[sh[0]], dj = O.dim[sh[1]], dk = O.dim[sh[2]], dl = O.dim[sh[3]];
      const size_t nel = di * dj * dk * dl;
      const double deg = (sh[0] != sh[1] ? 2.0 : 1.0) * (sh[2] != sh[3] ? 2.0 : 1.0) * (p != r ? 2.0 : 1.0);
      // centre groups by atom (bit c = centre c), the listed ones with their slots
      unsigned lm[4];
      int lu[4], nl = 0;
      unsigned seen = 0;
      for (int c = 0; c < 4; ++c) {
        if ((seen >> c) & 1u) continue;
        unsigned g = 0;
        for (int e = c; e < 4; ++e)
          if (O.v[sh[e]].atom == O.v[sh[c]].atom) g |= 1u << e;
        seen |= g;
        if (sslot[sh[c]] >= 0) {
          lm[nl] = g;
          lu[nl++] = sslot[sh[c]];
        }
      }
      // explicit centre set: each listed group inside it or its complement inside it
      auto covers = [&](unsigned E) {
        for (int l = 0; l < nl; ++l)
          if ((lm[l] & ~E) != 0u && ((~lm[l] & 15u) & ~E) != 0u) return false;
        return true;
      };
      constexpr unsigned kCand[6] = {1u, 2u, 4u, 8u, 3u, 12u};
      unsigned E = 7u;
      for (const unsigned e : kCand)
        if (covers(e)) {
          E = e;
          break;
        }
      int idx[4] = {-1, -1, -1, -1};  // position of an explicit centre in the kernel output
      {
        int s = 0;
        for (int c = 0; c < 4; ++c)
          if ((E >> c) & 1u) idx[c] = s++;
      }
      Workspace::Scope sc(st.ws);
      st.fit(st.blk, static_cast<size_t>(kernel::deriv_count(E)) * 3 * nel);
      kernel::coulomb_4c_deriv(ab, cd, opt.omega, E, st.ws, st.blk.data());  // [explicit centre][x][a][b][c][d]
      // the degeneracy (a power of two: exact) once on the explicit blocks; a group of one explicit centre is used
      // in place, other groups are summed into tmp (minus the sum of the others: -(a + b) = (-a) - b exactly)
      if (deg != 1.0)
        for (double& e : st.blk) e *= deg;
      st.fit(st.tmp, nel);
      const UpdateFn update = update_for(dk, dl);
      UpdateArgs u{n, di, dj, dk, dl, O.v[sh[0]].offset, O.v[sh[1]].offset, O.v[sh[2]].offset, O.v[sh[3]].offset,
                   nullptr, nullptr, nullptr, nullptr};
      for (int l = 0; l < nl; ++l) {
        const bool direct = (lm[l] & ~E) == 0u;
        const unsigned use = direct ? lm[l] : (~lm[l] & 15u);  // translational invariance: minus the others
        for (size_t x = 0; x < 3; ++x) {
          const double* v = nullptr;
          if (direct && kernel::deriv_count(use) == 1) {
            v = st.blk.data() + (static_cast<size_t>(idx[std::countr_zero(use)]) * 3 + x) * nel;
          } else {
            double* t = st.tmp.data();
            bool first = true;
            for (int c = 0; c < 4; ++c) {
              if (!((use >> c) & 1u)) continue;
              const double* src = st.blk.data() + (static_cast<size_t>(idx[c]) * 3 + x) * nel;
              if (first && direct)
                std::copy(src, src + nel, t);
              else if (first)
                for (size_t e = 0; e < nel; ++e) t[e] = -src[e];
              else if (direct)
                for (size_t e = 0; e < nel; ++e) t[e] += src[e];
              else
                for (size_t e = 0; e < nel; ++e) t[e] -= src[e];
              first = false;
            }
            v = t;
          }
          u.v = v;
          for (size_t d = 0; d < ndens; ++d) {
            const size_t off = (d * U + static_cast<size_t>(lu[l])) * plane + x * n2;
            u.D = Ds.data() + d * n2;
            u.Ja = wantJ ? buf + off : nullptr;
            u.Ka = wantK ? buf + lenJ + off : nullptr;
            update(u);
          }
        }
      }
    };
    const std::uint64_t L0 = bounds[ch], L1 = bounds[ch + 1];
    const std::uint64_t p0 = row_of(L0), q0 = L0 - tri(p0);
    const std::uint64_t pl = row_of(L1 - 1), ql = L1 - 1 - tri(pl);
    for (std::uint64_t qb = 0; qb <= pl; qb += kTile)
      for (std::uint64_t p = p0; p <= pl; ++p) {
        const std::uint64_t lo = std::max(qb, p == p0 ? q0 : std::uint64_t{0});
        const std::uint64_t hi = std::min(qb + kTile, p == pl ? ql + 1 : p + 1);
        for (std::uint64_t r = lo; r < hi; ++r) quartet(static_cast<size_t>(p), static_cast<size_t>(r));
      }
    fold.submit(ch, buf);
  };
  parallel_tasks(nch, nt, [&](size_t ch, ThreadState& st) {
    if (!fold.admit(ch)) return;  // another chunk threw; parallel_tasks rethrows its exception
    try {
      chunk_body(ch, st);
    } catch (...) {
      fold.abort();
      throw;
    }
  });

  // J = (Jacc + Jacc^T)/4, K = (Kacc + Kacc^T)/8, scattered to the listed order (repeats copied)
  std::vector<size_t> kslot(KL);
  for (size_t k = 0; k < KL; ++k) kslot[k] = static_cast<size_t>(slot_of(atoms[k]));
  parallel_for(ndens * KL * 3, nt, [&](size_t e, ThreadState&) {
    const size_t d = e / (3 * KL), k = (e / 3) % KL, x = e % 3;
    const size_t src = (d * U + kslot[k]) * plane + x * n2, dst = (d * KL + k) * plane + x * n2;
    for (int m = 0; m < 2; ++m) {
      if (m == 0 ? !wantJ : !wantK) continue;
      const double* A = acc.data() + (m == 0 ? 0 : lenJ) + src;
      double* out = (m == 0 ? J : K) + dst;
      const double h = m == 0 ? 0.25 : 0.125;
      for (size_t a = 0; a < n; ++a)
        for (size_t b = 0; b < n; ++b) out[a * n + b] = h * (A[a * n + b] + A[b * n + a]);
    }
  });
}

}  // namespace

void coulomb_4c_deriv_jk(const Basis& orb, std::size_t ndens, const double* D, std::span<const int> atoms, double* J,
                         double* K, const ExecOptions& opt) {
  drv::check_exec(opt, "bite::coulomb_4c_deriv_jk");
  deriv_jk_impl(orb, ndens, D, atoms, J, K, opt);
}

JKResult coulomb_4c_deriv_jk(const Basis& orb, std::span<const double> D, std::span<const int> atoms, bool want_j,
                             bool want_k, const ExecOptions& opt) {
  const size_t n2 = orb.nbf() * orb.nbf();
  if (n2 == 0 ? !D.empty() : D.size() % n2 != 0)
    throw std::invalid_argument("bite::coulomb_4c_deriv_jk: D.size() is not a multiple of nbf^2");
  const size_t nd = n2 == 0 ? 0 : D.size() / n2;
  JKResult r;
  if (want_j) r.J = detail::result_buffer({nd, atoms.size(), 3, n2});
  if (want_k) r.K = detail::result_buffer({nd, atoms.size(), 3, n2});
  coulomb_4c_deriv_jk(orb, nd, D.data(), atoms, want_j ? r.J.data() : nullptr, want_k ? r.K.data() : nullptr, opt);
  return r;
}

}  // namespace bite
