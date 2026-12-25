// Per-atom contracted first derivatives of the RI integrals (bite/derivatives.hpp, BITE #51):
//   coulomb_3c_deriv_atoms_density       out[d][k][x][P]      = sum_mn D[d]_mn d(mn|P)/dR_{atoms[k], x}
//   coulomb_3c_deriv_atoms_coefficients  out[v][k][x][mu][nu] = sum_P c[v]_P d(mn|P)/dR_{atoms[k], x}
//   coulomb_2c_deriv_atoms               out[v][k][x][P]      = sum_Q d(P|Q)/dR_{atoms[k], x} c[v]_Q
//   coulomb_3c_deriv_atoms_mo            out[k][x][p][i][P]   = sum_mn c1_mp c2_ni d(mn|P)/dR_{atoms[k], x}
//   coulomb_3c_deriv_atoms_half          out[k][x][mu][i][P]  = sum_n c2_ni d(mu n|P)/dR_{atoms[k], x}
//   (the MO-transformed forms are described at their section below)
// Total derivatives: every function centre on the atom moves (Shell::atom of the orbital and auxiliary shells).
//
// Three-index forms. Per (orbital shell pair i >= j, auxiliary shell) triple only the centres that a listed atom needs
// are computed by the Hermite kernel (A by the derivative bra, C by the Hermite shift), already contracted with the
// weights; B = -(A + C) is applied to the CONTRACTED values (translational invariance), so it costs nothing. With
// slots ua, ub, uc of the atoms of A, B, C (-1: not listed) a triple adds
//     pair on two atoms:  slot ua += gA,  slot ub -= gA + gC,  slot uc += gC
//     pair on one atom T: slot uT -= gC,  slot uc += gC  (a triple with all three centres on T is zero and skipped)
// where gA, gC are the contracted A and C pieces. A triple without a listed centre is skipped, so a short atom list is
// cheap (pairs off the list only meet the auxiliary shells of listed atoms).
//  * density form: the rows of the pair's plain and A-derivative Hermite -> AO matrices are contracted with the
//    densities once per pair (kernel::contract_deriv_pair_rows); the unmodified block kernel then returns
//    [3][ndens][dk] pieces instead of [3][nrows][dk] blocks. out[d][slot][x][P] sums over all pairs: the pair data
//    are built in phases of consecutive pairs (bounded memory), shared by all threads; within a phase the auxiliary
//    shells are the tasks, each loops over the phase's pairs in order. Every element is therefore summed over the
//    pairs in one fixed order: bit-identical for every thread count.
//  * coefficient form: the ket intermediate W1 is contracted with the coefficient vectors before the Hermite -> AO
//    products (kernel::coulomb_3c_deriv_ket_contracted). Per pair one task with its own pair data loops over all
//    auxiliary shells and writes the pair's block of every listed atom once (no reduction); diagonal shell blocks
//    are symmetrised.
// Screening: the element bound B(pair, P) of coulomb_3c_deriv_bounds (rigorous) times the weight sum of the triple,
// decided per density / vector (a triple is computed if any of them needs it, and adds only to those that do); by
// translational invariance a triple adds at most one block's worth to any element (see derivatives.hpp).
//
// Two-index form: rows (auxiliary shells i) are the tasks; each computes d(i|j)/dA_i for every j on another atom
// (both orders of a pair are computed, as the row owns its output: twice the minimal 2c work, which is small against
// the 3c forms) and adds  slot(atom i) += dA c_j,  slot(atom j) -= dA c_j  (Q = -P).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/derivatives.hpp"
#include "core/result_buffer.hpp"
#include "drivers/linalg.hpp"
#include "drivers/options_check.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"
#include "md/hermite.hpp"

namespace bite {
namespace {

using kernel::Workspace;
using std::size_t;

void require_shells(const Basis& b, const char* where, const char* which) {
  for (size_t i = 0; i < b.nshell(); ++i) {
    const ShellView v = b.shell(i);
    if (v.atom < 0)
      throw std::invalid_argument(std::string(where) + ": " + which + " shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (v.l > kernel::deriv_max_l)
      throw std::invalid_argument(std::string(where) + ": derivatives need shells with l <= " +
                                  std::to_string(kernel::deriv_max_l));
  }
}

// distinct listed atoms (slots), slot of every list entry, first list entry of every slot
struct AtomSlots {
  std::vector<int> uat, kslot;
  std::vector<size_t> first;
  AtomSlots(std::span<const int> atoms, const char* where) {
    for (size_t k = 0; k < atoms.size(); ++k)
      if (atoms[k] < 0)
        throw std::invalid_argument(std::string(where) + ": atoms[" + std::to_string(k) + "] is negative");
    uat.assign(atoms.begin(), atoms.end());
    std::sort(uat.begin(), uat.end());
    uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
    kslot.resize(atoms.size());
    first.assign(uat.size(), atoms.size());
    for (size_t k = 0; k < atoms.size(); ++k) {
      kslot[k] = slot(atoms[k]);
      const size_t u = static_cast<size_t>(kslot[k]);
      if (first[u] == atoms.size()) first[u] = k;
    }
  }
  int slot(int atom) const {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  }
  size_t size() const { return uat.size(); }
};

double screen_threshold(const ExecOptions& opt) {
  const Screening& s = opt.screening;
  return (s.enabled && s.threshold > 0.0 && std::isfinite(s.threshold)) ? s.threshold : 0.0;
}

// Centres of (ab|P) a triple needs (kernel mask; 0: the triple contributes nothing to a listed atom).
unsigned triple_mask(bool same, int atom_a, int atom_c, int ua, int ub, int uc) {
  if (same) return (atom_c == atom_a || (ua < 0 && uc < 0)) ? 0u : unsigned{kernel::kDerivC};
  const bool needA = ua >= 0 || ub >= 0, needC = ub >= 0 || uc >= 0;
  return (needA ? unsigned{kernel::kDerivA} : 0u) | (needC ? unsigned{kernel::kDerivC} : 0u);
}

// Adds the contracted values of one triple to the slots (see the file comment). acc(u) -> pointer to slot u's
// block of len values; gA / gC: contracted A / C values (gA unused for a pair on one atom).
template <class Acc>
void add_triple(bool same, int ua, int ub, int uc, const double* gA, const double* gC, size_t len, Acc&& acc) {
  if (same) {
    if (ua >= 0) {
      double* o = acc(ua);
      for (size_t e = 0; e < len; ++e) o[e] -= gC[e];
    }
  } else {
    if (ua >= 0) {
      double* o = acc(ua);
      for (size_t e = 0; e < len; ++e) o[e] += gA[e];
    }
    if (ub >= 0) {
      double* o = acc(ub);
      for (size_t e = 0; e < len; ++e) o[e] -= gA[e] + gC[e];
    }
  }
  if (uc >= 0) {
    double* o = acc(uc);
    for (size_t e = 0; e < len; ++e) o[e] += gC[e];
  }
}

// Orbital shell pairs i >= j with their atom slots.
struct OrbPair {
  unsigned i, j;
  int ua, ub;
  bool same;
};

// One-centre data of every auxiliary shell, built once (as deriv_drivers.cpp).
struct AuxData {
  std::vector<drv::PooledArena> arena;
  std::vector<kernel::ShellPairData> d;
  AuxData(const Basis& aux, int nthreads) {
    const size_t n = aux.nshell();
    d.resize(n);
    const size_t nchunk = std::min<size_t>(n, 64);
    arena.resize(nchunk);
    drv::parallel_tasks(nchunk, nthreads, [&](size_t t, drv::ThreadState&) {
      for (size_t k = t; k < n; k += nchunk)
        d[k] = kernel::make_one_centre_data(aux.shell(k), aux.angular(), *arena[t]);
    });
  }
};

// Common set-up of the three-index forms.
struct Setup3c {
  std::vector<OrbPair> pairs;     // relevant pairs (a shell on a listed atom, or some auxiliary shell is)
  std::vector<int> auxslot;       // slot of every auxiliary shell's atom
  Coulomb3cDerivBounds bounds;    // per entry of pairs (only with screening)
  double tau = 0.0;
  // finite = false (the density / coefficients have a NaN or infinite entry): no screening, so that the value reaches
  // the output as in an unscreened call (the pair and triple bounds do not see the weights)
  Setup3c(const Basis& orb, const Basis& aux, const AtomSlots& S, const ExecOptions& opt, bool finite = true) {
    tau = finite ? screen_threshold(opt) : 0.0;
    auxslot.resize(aux.nshell());
    bool aux_listed = false;
    for (size_t k = 0; k < aux.nshell(); ++k) {
      auxslot[k] = S.slot(aux.shell(k).atom);
      aux_listed = aux_listed || auxslot[k] >= 0;
    }
    for (size_t i = 0; i < orb.nshell(); ++i)
      for (size_t j = 0; j <= i; ++j) {
        const int ai = orb.shell(i).atom, aj = orb.shell(j).atom;
        const int ua = S.slot(ai), ub = S.slot(aj);
        if (ua < 0 && ub < 0 && !aux_listed) continue;
        pairs.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), ua, ub, ai == aj});
      }
    if (tau > 0.0 && !pairs.empty()) {
      std::vector<ShellPair> list(pairs.size());
      for (size_t p = 0; p < pairs.size(); ++p) list[p] = {pairs[p].i, pairs[p].j};
      bounds = coulomb_3c_deriv_bounds(orb, list, aux, opt);
    }
  }
  // pair data needed by pair p: the derivative bra if A (hence B) is on a listed atom and the pair spans two atoms
  unsigned need(const OrbPair& p) const {
    return (!p.same && (p.ua >= 0 || p.ub >= 0)) ? unsigned{kernel::kPairNeedA} : unsigned{kernel::kPairNeedBase};
  }
};

// rough number of doubles of the pair data of a pair (phase planning only; does not change any result)
double pair_doubles(const ShellView& a, const ShellView& b, bool deriv) {
  const int L = a.l + b.l;
  const double rows = static_cast<double>(a.nfunc) * b.nfunc, np = static_cast<double>(a.nprim) * b.nprim;
  return np * rows * (md::nherm(L) + (deriv ? 3.0 * md::nherm(L + 1) : 0.0)) + 64.0 * np + 256.0;
}

void check_out_null(const void* p, size_t n, const char* where, const char* what) {
  if (n != 0 && p == nullptr) throw std::invalid_argument(std::string(where) + ": " + what + " is null");
}

}  // namespace

// =================================================================================================================
// density form
// =================================================================================================================

void coulomb_3c_deriv_atoms_density(const Basis& orb, const Basis& aux, size_t ndens, const double* D,
                                    std::span<const int> atoms, double* out, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_density";
  drv::check_exec(opt, where);
  if (orb.angular() != aux.angular())
    throw std::invalid_argument(std::string(where) + ": orb and aux must have the same Angular (cartesian/spherical)");
  require_shells(orb, where, "orbital");
  require_shells(aux, where, "auxiliary");
  const AtomSlots S(atoms, where);
  const size_t n = orb.nbf(), m = aux.nbf(), K = atoms.size();
  const size_t total = ndens * K * 3 * m;
  check_out_null(D, ndens * n * n, where, "D");
  if (total == 0) return;
  check_out_null(out, total, where, "out");
  const drv::WorkspaceBudget budget(opt, where, [&] {
    WorkspaceArgs wa;
    wa.aux = &aux;
    wa.ndens = ndens;
    wa.natoms = S.size();
    return drv::thread_need(Workload::CoulombDerivAtoms, orb, opt, wa);
  });
  std::fill(out, out + total, 0.0);
  if (n == 0) return;

  const Angular ang = orb.angular();
  const Setup3c su(orb, aux, S, opt, drv::all_finite(D, ndens * n * n));
  const size_t np = su.pairs.size();
  if (np == 0) return;
  // pair weights w[p][d][r] (r over the pair block, symmetrised density), weight sums wsum[p][d] and their maximum
  std::vector<size_t> woff(np + 1, 0);
  for (size_t p = 0; p < np; ++p)
    woff[p + 1] = woff[p] + ndens * static_cast<size_t>(orb.shell(su.pairs[p].i).nfunc) *
                                static_cast<size_t>(orb.shell(su.pairs[p].j).nfunc);
  std::vector<double> w(woff[np]), wsum(np * ndens), wmax(np, 0.0);
  drv::parallel_for(np, opt.nthreads, [&](size_t p, drv::ThreadState&) {
    const OrbPair& pr = su.pairs[p];
    const ShellView a = orb.shell(pr.i), b = orb.shell(pr.j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), drow = di * dj;
    const bool diag = pr.i == pr.j;
    double mx = 0.0;
    for (size_t d = 0; d < ndens; ++d) {
      const double* Dd = D + d * n * n;
      double* wd = w.data() + woff[p] + d * drow;
      double s = 0.0;
      for (size_t f = 0; f < di; ++f)
        for (size_t h = 0; h < dj; ++h) {
          const size_t mu = a.offset + f, nu = b.offset + h;
          const double v = diag ? Dd[mu * n + nu] : Dd[mu * n + nu] + Dd[nu * n + mu];
          wd[f * dj + h] = v;
          s += std::fabs(v);
        }
      wsum[p * ndens + d] = s;
      if (s > mx || s != s) mx = s;  // a NaN weight propagates (std::max would drop it)
    }
    wmax[p] = mx;
  });

  const AuxData aux1(aux, opt.nthreads);
  // the accumulator of slot u is the output of its first list entry
  const size_t mx3 = 3 * m;
  auto acc_row = [&](size_t d, int u) { return out + (d * K + S.first[static_cast<size_t>(u)]) * mx3; };
  // auxiliary shells as tasks, largest first (cost only orders the hand-out)
  std::vector<size_t> korder(aux.nshell());
  for (size_t k = 0; k < korder.size(); ++k) korder[k] = k;
  std::stable_sort(korder.begin(), korder.end(), [&](size_t x, size_t y) {
    return drv::shell_cost(aux.shell(x)) > drv::shell_cost(aux.shell(y));
  });

  // 256 MiB of pair data per phase (at least one pair); under a workspace cap what the cap leaves beyond the estimate
  const size_t phase_bytes = drv::budget_batch_bytes(size_t{256} << 20, 0);
  budget.reserve(phase_bytes);  // the team is cut to what the cap holds beside the phase
  const double phase_doubles = static_cast<double>(phase_bytes) / 8.0;
  std::vector<kernel::DerivPair> pd;
  for (size_t p0 = 0; p0 < np;) {
    // phase [p0, p1): pairs with nonzero weights
    size_t p1 = p0;
    double est = 0.0;
    while (p1 < np) {
      const OrbPair& pr = su.pairs[p1];
      const double e = wmax[p1] > 0.0
                           ? pair_doubles(orb.shell(pr.i), orb.shell(pr.j), su.need(pr) == kernel::kPairNeedA)
                           : 0.0;
      if (p1 > p0 && est + e > phase_doubles) break;
      est += e;
      ++p1;
    }
    const size_t nph = p1 - p0;
    pd.assign(nph, kernel::DerivPair{});
    {
      const size_t nchunk = std::min<size_t>(nph, 64);
      std::vector<drv::PooledArena> arena(nchunk);
      drv::parallel_tasks(nchunk, opt.nthreads, [&](size_t t, drv::ThreadState&) {
        for (size_t q = t; q < nph; q += nchunk) {
          const OrbPair& pr = su.pairs[p0 + q];
          if (wmax[p0 + q] == 0.0) continue;
          const ShellView a = orb.shell(pr.i), b = orb.shell(pr.j);
          const kernel::DerivPair full = kernel::make_deriv_pair(a, b, ang, su.need(pr), *arena[t]);
          // rows contracted with the densities once per pair: the block kernel then returns [3][ndens][dk] blocks
          pd[q] = kernel::contract_deriv_pair_rows(full, static_cast<int>(ndens), w.data() + woff[p0 + q],
                                                   static_cast<size_t>(a.nfunc) * static_cast<size_t>(b.nfunc),
                                                   *arena[t]);
        }
      });
      drv::parallel_tasks(korder.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
        const size_t k = korder[t];
        const ShellView sc = aux.shell(k);
        const int uc = su.auxslot[k];
        const size_t dk = static_cast<size_t>(sc.nfunc), off = sc.offset;
        st.fit(st.ibuf, ndens);
        std::uint32_t* keep = st.ibuf.data();
        for (size_t q = 0; q < nph; ++q) {
          const size_t p = p0 + q;
          if (wmax[p] == 0.0) continue;
          const OrbPair& pr = su.pairs[p];
          const ShellView a = orb.shell(pr.i);
          const unsigned mask = triple_mask(pr.same, a.atom, sc.atom, pr.ua, pr.ub, uc);
          if (mask == 0u) continue;
          // screening per density, so that each density's result does not depend on the others in the call
          const double bnd = su.tau > 0.0 ? su.bounds(p, k) : 0.0;
          bool any = false;
          for (size_t d = 0; d < ndens; ++d) {
            const double ws = wsum[p * ndens + d];
            keep[d] = !(ws == 0.0) && (su.tau == 0.0 || !(bnd * ws < su.tau));
            any = any || keep[d];
          }
          if (!any) continue;
          const size_t b3 = 3 * ndens * dk;
          const bool wA = mask & kernel::kDerivA, wC = mask & kernel::kDerivC;
          st.fit(st.blk, (wA && wC ? 2 : 1) * b3);
          kernel::coulomb_3c_deriv(pd[q], aux1.d[k], opt.omega, mask, st.ws, st.blk.data());
          const double* bA = wA ? st.blk.data() : nullptr;  // [x][d][f]
          const double* bC = wC ? st.blk.data() + (wA ? b3 : 0) : nullptr;
          for (size_t d = 0; d < ndens; ++d)
            for (size_t x = 0; x < 3 && keep[d]; ++x) {
              const size_t g0 = (x * ndens + d) * dk;
              add_triple(pr.same, pr.ua, pr.ub, uc, bA ? bA + g0 : nullptr, bC ? bC + g0 : nullptr, dk,
                         [&](int u) { return acc_row(d, u) + x * m + off; });
            }
        }
      });
    }
    pd.clear();
    p0 = p1;
  }
  // repeated list entries: copies of the first
  for (size_t d = 0; d < ndens; ++d)
    for (size_t k = 0; k < K; ++k) {
      const size_t f = S.first[static_cast<size_t>(S.kslot[k])];
      if (f != k) std::memcpy(out + (d * K + k) * mx3, out + (d * K + f) * mx3, mx3 * sizeof(double));
    }
}

// =================================================================================================================
// coefficient form
// =================================================================================================================

void coulomb_3c_deriv_atoms_coefficients(const Basis& orb, const Basis& aux, size_t nvec, const double* c,
                                         std::span<const int> atoms, double* out, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_coefficients";
  drv::check_exec(opt, where);
  if (orb.angular() != aux.angular())
    throw std::invalid_argument(std::string(where) + ": orb and aux must have the same Angular (cartesian/spherical)");
  require_shells(orb, where, "orbital");
  require_shells(aux, where, "auxiliary");
  const AtomSlots S(atoms, where);
  const size_t n = orb.nbf(), m = aux.nbf(), K = atoms.size(), U = S.size(), nn = n * n;
  const size_t total = nvec * K * 3 * nn;
  check_out_null(c, nvec * m, where, "c");
  if (total == 0) return;
  check_out_null(out, total, where, "out");
  const drv::WorkspaceBudget budget(opt, where, [&] {
    WorkspaceArgs wa;
    wa.aux = &aux;
    wa.ndens = nvec;
    wa.natoms = U;
    return drv::thread_need(Workload::CoulombDerivAtoms, orb, opt, wa);
  });
  const Angular ang = orb.angular();
  const Setup3c su(orb, aux, S, opt, drv::all_finite(c, nvec * m));
  // index of every pair i >= j in su.pairs (-1: not relevant, zero blocks)
  const size_t ns = orb.nshell();
  std::vector<long> pidx(ns * (ns + 1) / 2, -1);
  for (size_t p = 0; p < su.pairs.size(); ++p)
    pidx[static_cast<size_t>(su.pairs[p].i) * (su.pairs[p].i + 1) / 2 + su.pairs[p].j] = static_cast<long>(p);
  // coefficient sums csum[k][v] per auxiliary shell (screening) and their maximum
  std::vector<double> csum(aux.nshell() * nvec), cmax(aux.nshell(), 0.0);
  for (size_t k = 0; k < aux.nshell(); ++k) {
    const ShellView sc = aux.shell(k);
    for (size_t v = 0; v < nvec; ++v) {
      double s = 0.0;
      for (int f = 0; f < sc.nfunc; ++f) s += std::fabs(c[v * m + sc.offset + static_cast<size_t>(f)]);
      csum[k * nvec + v] = s;
      if (s > cmax[k] || s != s) cmax[k] = s;  // a NaN coefficient propagates (std::max would drop it)
    }
  }
  const AuxData aux1(aux, opt.nthreads);
  // tasks: every shell pair i >= j, largest estimated cost first
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      const long p = pidx[i * (i + 1) / 2 + j];
      cost.push_back(p < 0 ? 1e-6 : drv::shell_cost(orb.shell(i)) * drv::shell_cost(orb.shell(j)));
    }
  std::vector<size_t> order(items.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return cost[x] > cost[y]; });

  drv::parallel_tasks(order.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = items[order[t]].first, j = items[order[t]].second;
    const ShellView a = orb.shell(i), b = orb.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), drow = di * dj;
    const size_t xlen = 3 * drow;
    // X[v][u][x][r]
    st.fit_zero(st.buf, nvec * U * xlen);
    double* X = st.buf.data();
    const long pl = pidx[i * (i + 1) / 2 + j];
    if (pl >= 0) {
      const size_t p = static_cast<size_t>(pl);
      const OrbPair& pr = su.pairs[p];
      Workspace::Scope scope(st.pair_ws);
      kernel::DerivPair pd{};
      bool have = false;
      st.fit(st.tmp, 2 * nvec * xlen);
      double* gA = st.tmp.data();
      double* gC = gA + nvec * xlen;
      st.fit(st.ibuf, nvec);
      std::uint32_t* keep = st.ibuf.data();
      for (size_t k = 0; k < aux.nshell(); ++k) {
        const ShellView sc = aux.shell(k);
        const int uc = su.auxslot[k];
        const unsigned mask = triple_mask(pr.same, a.atom, sc.atom, pr.ua, pr.ub, uc);
        if (mask == 0u || cmax[k] == 0.0) continue;
        // screening per vector, so that each vector's result does not depend on the others in the call
        const double bnd = su.tau > 0.0 ? su.bounds(p, k) : 0.0;
        bool any = false;
        for (size_t v = 0; v < nvec; ++v) {
          const double cs = csum[k * nvec + v];
          keep[v] = !(cs == 0.0) && (su.tau == 0.0 || !(bnd * cs < su.tau));
          any = any || keep[v];
        }
        if (!any) continue;
        if (!have) {
          pd = kernel::make_deriv_pair(a, b, ang, su.need(pr), st.pair_ws);
          have = true;
        }
        const bool wA = mask & kernel::kDerivA, wC = mask & kernel::kDerivC;
        // g[v][x][r] = sum_{f in shell} c[v][f] block[x][r][f], contracted inside the kernel (before the Hermite -> AO
        // products); a vector below the screening threshold is computed with the others but not added
        kernel::coulomb_3c_deriv_ket_contracted(pd, aux1.d[k], opt.omega, mask, static_cast<int>(nvec), c + sc.offset,
                                                m, st.ws, wA ? gA : nullptr, wC ? gC : nullptr);
        for (size_t v = 0; v < nvec; ++v)
          if (keep[v])
            add_triple(pr.same, pr.ua, pr.ub, uc, gA + v * xlen, gC + v * xlen, xlen,
                       [&](int u) { return X + (v * U + static_cast<size_t>(u)) * xlen; });
      }
    }
    // write the block (and its mirror) of every list entry
    const bool diag = i == j;
    for (size_t v = 0; v < nvec; ++v)
      for (size_t k = 0; k < K; ++k) {
        const double* xk = X + (v * U + static_cast<size_t>(S.kslot[k])) * xlen;
        for (size_t x = 0; x < 3; ++x) {
          double* o = out + ((v * K + k) * 3 + x) * nn;
          const double* xb = xk + x * drow;
          for (size_t f = 0; f < di; ++f) {
            const size_t mu = a.offset + f;
            for (size_t h = 0; h < dj; ++h) {
              const size_t nu = b.offset + h;
              const double val = diag ? 0.5 * (xb[f * dj + h] + xb[h * dj + f]) : xb[f * dj + h];
              o[mu * n + nu] = val;
              o[nu * n + mu] = val;
            }
          }
        }
      }
  });
}

// =================================================================================================================
// two-index form
// =================================================================================================================

void coulomb_2c_deriv_atoms(const Basis& aux, size_t nvec, const double* c, std::span<const int> atoms, double* out,
                            const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_2c_deriv_atoms";
  drv::check_exec(opt, where);
  require_shells(aux, where, "auxiliary");
  const AtomSlots S(atoms, where);
  const size_t m = aux.nbf(), K = atoms.size(), U = S.size(), ns = aux.nshell();
  const size_t total = nvec * K * 3 * m;
  check_out_null(c, nvec * m, where, "c");
  if (total == 0) return;
  check_out_null(out, total, where, "out");
  const drv::WorkspaceBudget budget(opt, where, [&] {
    WorkspaceArgs wa;  // no auxiliary basis: aux itself is the basis of the estimate
    wa.ndens = nvec;
    wa.natoms = U;
    return drv::thread_need(Workload::CoulombDerivAtoms, aux, opt, wa);
  });
  std::vector<int> slot(ns);
  for (size_t k = 0; k < ns; ++k) slot[k] = S.slot(aux.shell(k).atom);
  const AuxData one(aux, opt.nthreads);
  std::vector<size_t> order(ns);
  for (size_t k = 0; k < ns; ++k) order[k] = k;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
    return drv::shell_cost(aux.shell(x)) > drv::shell_cost(aux.shell(y));
  });
  drv::parallel_tasks(ns, opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = order[t];
    const ShellView si = aux.shell(i);
    const size_t di = static_cast<size_t>(si.nfunc), xlen = 3 * di;
    st.fit_zero(st.buf, nvec * U * xlen);
    double* X = st.buf.data();  // [v][u][x][p]
    st.fit(st.tmp, nvec * xlen);
    double* s = st.tmp.data();
    const int ui = slot[i];
    for (size_t j = 0; j < ns; ++j) {
      const ShellView sj = aux.shell(j);
      const int uj = slot[j];
      if (sj.atom == si.atom || (ui < 0 && uj < 0)) continue;  // one atom: zero total derivative (Q = -P)
      const size_t dj = static_cast<size_t>(sj.nfunc), blk = di * dj;
      st.fit(st.blk, 6 * blk);
      kernel::coulomb_2c_deriv(one.d[i], one.d[j], opt.omega, st.ws, st.blk.data());
      const double* dA = st.blk.data();  // [3][di][dj], d/dP
      for (size_t v = 0; v < nvec; ++v) {
        const double* cv = c + v * m + sj.offset;
        for (size_t xp = 0; xp < xlen; ++xp) {
          const double* row = dA + xp * dj;
          double acc = 0.0;
          for (size_t q = 0; q < dj; ++q) acc += row[q] * cv[q];
          s[v * xlen + xp] = acc;
        }
        if (ui >= 0) {
          double* o = X + (v * U + static_cast<size_t>(ui)) * xlen;
          for (size_t e = 0; e < xlen; ++e) o[e] += s[v * xlen + e];
        }
        if (uj >= 0) {
          double* o = X + (v * U + static_cast<size_t>(uj)) * xlen;
          for (size_t e = 0; e < xlen; ++e) o[e] -= s[v * xlen + e];
        }
      }
    }
    for (size_t v = 0; v < nvec; ++v)
      for (size_t k = 0; k < K; ++k) {
        const double* xk = X + (v * U + static_cast<size_t>(S.kslot[k])) * xlen;
        for (size_t x = 0; x < 3; ++x)
          std::memcpy(out + ((v * K + k) * 3 + x) * m + si.offset, xk + x * di, di * sizeof(double));
      }
  });
}

// =================================================================================================================
// vector overloads
// =================================================================================================================

namespace {
size_t count_of(size_t len, size_t unit, const char* where, const char* what) {
  if (unit == 0) {
    if (len != 0) throw std::invalid_argument(std::string(where) + ": " + what + " must be empty for an empty basis");
    return 0;
  }
  if (len % unit != 0) throw std::invalid_argument(std::string(where) + ": " + what + " size is not a multiple");
  return len / unit;
}
}  // namespace

std::vector<double> coulomb_3c_deriv_atoms_density(const Basis& orb, const Basis& aux, std::span<const double> D,
                                                   std::span<const int> atoms, const ExecOptions& opt) {
  const size_t nd = count_of(D.size(), orb.nbf() * orb.nbf(), "bite::coulomb_3c_deriv_atoms_density", "D");
  auto r = detail::result_buffer({nd, atoms.size(), 3, aux.nbf()});
  coulomb_3c_deriv_atoms_density(orb, aux, nd, D.data(), atoms, r.data(), opt);
  return r;
}
std::vector<double> coulomb_3c_deriv_atoms_coefficients(const Basis& orb, const Basis& aux, std::span<const double> c,
                                                        std::span<const int> atoms, const ExecOptions& opt) {
  const size_t nv = count_of(c.size(), aux.nbf(), "bite::coulomb_3c_deriv_atoms_coefficients", "c");
  auto r = detail::result_buffer({nv, atoms.size(), 3, orb.nbf(), orb.nbf()});
  coulomb_3c_deriv_atoms_coefficients(orb, aux, nv, c.data(), atoms, r.data(), opt);
  return r;
}
std::vector<double> coulomb_2c_deriv_atoms(const Basis& aux, std::span<const double> c, std::span<const int> atoms,
                                           const ExecOptions& opt) {
  const size_t nv = count_of(c.size(), aux.nbf(), "bite::coulomb_2c_deriv_atoms", "c");
  auto r = detail::result_buffer({nv, atoms.size(), 3, aux.nbf()});
  coulomb_2c_deriv_atoms(aux, nv, c.data(), atoms, r.data(), opt);
  return r;
}

// =================================================================================================================
// MO-transformed forms (RI-K CPHF / Hessians; follow-up i51b of BITE #51)
// =================================================================================================================
//   coulomb_3c_deriv_atoms_mo    out[k][x][p][i][P]  = sum_{mu nu} c1[mu][p] c2[nu][i] d(mu nu|P)/dR_{atoms[k] x}
//   coulomb_3c_deriv_atoms_half  out[k][x][mu][i][P] = sum_nu c2[nu][i] d(mu nu|P)/dR_{atoms[k] x}   (c1 = identity)
//
// Split of the total derivative of atom T (G = G_orb + G_aux), per triple (pair i >= j, auxiliary shell k):
//   rows R[mu][nu][P] (mu on T, every nu): the part of d(mu nu|P)/dR_T carried by the centre of mu, such that
//       G_orb[p][i][P] = sum_{mu on T} sum_nu R[mu][nu][P] (c1[mu][p] c2[nu][i] + c2[mu][i] c1[nu][p]);
//     pair on two atoms: R[mu][nu] = dA (shell i on T), R[nu][mu] = dB = -(dA + dC) (shell j on T: translational
//     invariance, one kernel call gives dA and dC); pair on one atom T: only dA + dB = -dC counts, so the row of the
//     first shell carries all of it, R[mu][nu] = -dC (i == j: -dC / 2 on both orders; the block is symmetric);
//   auxiliary part Y[mu][nu][P] (P on T, every mu, nu, both orders) = dC, G_aux[p][i][P] = sum c1 c2 Y;
//   a triple with all three centres on one atom contributes nothing and is skipped (-dC on the row, +dC in Y).
// Every element of R and Y comes from exactly one triple (assigned, not summed). Then per atom T, direction x and
// block of auxiliary columns, with single-threaded products in fixed tasks (bit-identical for every thread count):
//   T2[mu][i][P] = sum_nu c2[nu][i] R[mu][nu][P],  T1[p][mu][P] = sum_nu c1[nu][p] R[mu][nu][P]      (mu on T)
//   W[mu][i][P]  = sum_nu c2[nu][i] Y[mu][nu][P]                                                 (P on T)
//   G[p][i][P]  += sum_mu c1[mu][p] W[mu][i][P] + sum_{mu on T} (c1[mu][p] T2[mu][i][P] + c2[mu][i] T1[p][mu][P])
// so the products with the full c1 touch only the rows of the atom (the dense route transforms all 3 n^2 naux).
// Memory: a batch of atoms (all distinct listed atoms for the pointer form; for the streamed form as many as fit
// buffer_bytes / 2 with their output blocks) is processed in blocks of auxiliary shells sized so that R, T1, T2, Y
// and W fit buffer_bytes (streamed: buffer_bytes / 2), at least one shell; the pair data in phases of at most
// 256 MiB (as the density form).
namespace {

struct MOSide {
  const double* c = nullptr;  // nbf x nmo row-major
  size_t nmo = 0;
  bool ident = false;         // identity (nmo = nbf, c unused)
};

using BlockSink = std::function<void(std::size_t, std::span<const double>)>;

MOSide side_of(const MOCoefficients& c, size_t n, const char* where, const char* what) {
  if (c.nmo != 0 && n > std::numeric_limits<size_t>::max() / c.nmo)
    throw std::invalid_argument(std::string(where) + ": " + what + " too large");
  if (c.values.size() != n * c.nmo)
    throw std::invalid_argument(std::string(where) + ": " + what + ".values must hold nbf * nmo = " +
                                std::to_string(n * c.nmo) + " values (has " + std::to_string(c.values.size()) + ")");
  return {c.values.data(), c.nmo, false};
}

// a[s] = max_p sum_{mu in shell s} |c[mu][p]| (identity: 1): with these, a triple whose element bound times
// a1[i] a2[j] + a1[j] a2[i] (i == j: a1[i] a2[i]) is below the threshold changes every output element by less.
std::vector<double> shell_column_weights(const Basis& orb, const MOSide& c) {
  const size_t ns = orb.nshell();
  std::vector<double> a(ns, c.ident ? 1.0 : 0.0);
  if (c.ident || c.nmo == 0) return a;
  std::vector<double> col(c.nmo);
  for (size_t s = 0; s < ns; ++s) {
    const ShellView v = orb.shell(s);
    std::fill(col.begin(), col.end(), 0.0);
    for (int f = 0; f < v.nfunc; ++f) {
      const double* row = c.c + (v.offset + static_cast<size_t>(f)) * c.nmo;
      for (size_t p = 0; p < c.nmo; ++p) col[p] += std::fabs(row[p]);
    }
    double m = 0.0;
    for (double x : col) {
      if (x != x) {  // a NaN coefficient propagates (max_element would drop it)
        m = x;
        break;
      }
      m = std::max(m, x);
    }
    a[s] = m;
  }
  return a;
}

int bint(size_t v, const char* what) { return la::blas_int(v, what); }

// buffer without value-initialisation (fully written before it is read, or zeroed in parallel)
struct RawBuf {
  std::unique_ptr<double[]> p;
  size_t cap = 0;
  double* get(size_t n) {
    if (n > cap) {
      p.reset();
      p.reset(new double[n]);
      cap = n;
    }
    return p.get();
  }
};

void deriv_atoms_mo(const Basis& orb, const Basis& aux, MOSide c1, MOSide c2, std::span<const int> atoms, double* out,
                    const BlockSink* sink, const ExecOptions& opt, const char* where) {
  drv::check_exec(opt, where);
  if (orb.angular() != aux.angular())
    throw std::invalid_argument(std::string(where) + ": orb and aux must have the same Angular (cartesian/spherical)");
  require_shells(orb, where, "orbital");
  require_shells(aux, where, "auxiliary");
  const AtomSlots S(atoms, where);
  const size_t n = orb.nbf(), m = aux.nbf(), K = atoms.size();
  const bool ident = c1.ident;
  const size_t n1 = ident ? n : c1.nmo, n2 = c2.nmo;
  size_t blk = 3 * m;  // doubles of one list entry, 3 n1 n2 naux
  for (size_t f : {n1, n2}) {
    if (f != 0 && blk > std::numeric_limits<size_t>::max() / f)
      throw std::invalid_argument(std::string(where) + ": output too large");
    blk *= f;
  }
  if (!sink) {
    if (K != 0 && blk > std::numeric_limits<size_t>::max() / K)
      throw std::invalid_argument(std::string(where) + ": output too large");
    if (K * blk == 0) return;
    check_out_null(out, K * blk, where, "out");
  }
  // 32-bit BLAS sizes used below (leading dimensions n2 naux, nbf ncol, nslots ncol, n2 ncol are bounded by these)
  if (blk != 0) {
    la::blas_int(n2, m, (std::string(where) + ": nmo2 * naux").c_str());
    la::blas_int(n, m, (std::string(where) + ": nbf * naux").c_str());
    la::blas_int(n1, n, (std::string(where) + ": nmo1 * nbf").c_str());
  }
  const drv::WorkspaceBudget budget(opt, where, [&] {
    WorkspaceArgs wa;
    wa.aux = &aux;
    wa.natoms = S.size();
    wa.nmo = {ident ? 0 : c1.nmo, c2.nmo, 0, 0};
    return drv::thread_need(Workload::CoulombDerivAtomsMo, orb, opt, wa);
  });
  if (blk == 0 || n == 0) {  // nothing to compute: zero blocks
    if (!sink) {
      std::fill(out, out + K * blk, 0.0);
      return;
    }
    const std::vector<double> z(blk, 0.0);
    for (size_t k = 0; k < K; ++k) (*sink)(k, std::span<const double>(z.data(), blk));
    return;
  }

  const Angular ang = orb.angular();
  const int nt = opt.nthreads;
  // a NaN / infinite coefficient: no screening (the pair bounds do not see the column weights), see Setup3c
  const bool finite_c = (c1.ident || drv::all_finite(c1.c, n * c1.nmo)) && (c2.ident || drv::all_finite(c2.c, n * c2.nmo));
  const double tau = finite_c ? screen_threshold(opt) : 0.0;
  const size_t ns = orb.nshell(), nk = aux.nshell();
  const std::vector<double> w1 = shell_column_weights(orb, c1), w2 = shell_column_weights(orb, c2);
  // rigorous element bounds of every pair i >= j (global index i (i + 1) / 2 + j), once for all batches
  Coulomb3cDerivBounds bounds;
  if (tau > 0.0) {
    std::vector<ShellPair> all;
    all.reserve(ns * (ns + 1) / 2);
    for (size_t i = 0; i < ns; ++i)
      for (size_t j = 0; j <= i; ++j) all.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j)});
    bounds = coulomb_3c_deriv_bounds(orb, all, aux, opt);
  }
  const AuxData aux1(aux, nt);
  // work buffers: opt.buffer_bytes; under a workspace cap what it leaves beyond the estimate (half for the blocks, half
  // for the pair-data phases), at least the smallest block
  const size_t cap_bytes = std::max<size_t>(drv::budget_batch_bytes(opt.buffer_bytes, 0, 0.5), 1);
  budget.reserve(cap_bytes + drv::budget_batch_bytes(size_t{256} << 20, 0, 0.5));  // blocks + phases
  const double cap = static_cast<double>(cap_bytes);
  std::vector<size_t> korder_all(nk);
  for (size_t k = 0; k < nk; ++k) korder_all[k] = k;

  // reused buffers of the blocks
  RawBuf Rb, Yb, T1b, T2b, Wb;
  std::vector<double> C1r, C2r;

  // one batch: G[u] (3 n1 n2 naux doubles each, every element written here) for the sorted distinct atoms batoms[u]
  auto run_batch = [&](const std::vector<int>& batoms, const std::vector<double*>& G, double blk_cap) {
    const size_t nb = batoms.size();
    // columns [g0, g1) of every block of the batch set to zero (no contribution)
    auto zero_cols = [&](size_t g0, size_t g1) {
      drv::parallel_for(nb * 3 * n1, nt, [&](size_t up, drv::ThreadState&) {
        double* g = G[up / (3 * n1)] + (up % (3 * n1)) * n2 * m;
        for (size_t i = 0; i < n2; ++i) std::fill(g + i * m + g0, g + i * m + g1, 0.0);
      });
    };
    auto bslot = [&](int atom) -> int {
      const auto it = std::lower_bound(batoms.begin(), batoms.end(), atom);
      return it != batoms.end() && *it == atom ? static_cast<int>(it - batoms.begin()) : -1;
    };
    // rows: the orbital functions of the batch atoms, grouped by atom (AO order within an atom)
    std::vector<int> oslot(ns), kslot(nk);
    std::vector<std::vector<size_t>> rows_of(nb);
    for (size_t s = 0; s < ns; ++s) {
      const ShellView v = orb.shell(s);
      oslot[s] = bslot(v.atom);
      if (oslot[s] >= 0)
        for (int f = 0; f < v.nfunc; ++f) rows_of[static_cast<size_t>(oslot[s])].push_back(v.offset + static_cast<size_t>(f));
    }
    std::vector<size_t> rowoff(nb + 1, 0), rowmu;
    for (size_t u = 0; u < nb; ++u) {
      rowoff[u + 1] = rowoff[u] + rows_of[u].size();
      rowmu.insert(rowmu.end(), rows_of[u].begin(), rows_of[u].end());
    }
    const size_t nS = rowmu.size();
    std::vector<long> rowidx(n, -1);
    for (size_t r = 0; r < nS; ++r) rowidx[rowmu[r]] = static_cast<long>(r);
    if (nS != 0) {
      la::blas_int(nS, n, (std::string(where) + ": rows of the atom batch * nbf").c_str());
      la::blas_int(nS, m, (std::string(where) + ": rows of the atom batch * naux").c_str());
    }
    C1r.assign(ident ? 0 : nS * n1, 0.0);
    C2r.assign(nS * n2, 0.0);
    for (size_t r = 0; r < nS; ++r) {
      if (!ident) std::memcpy(C1r.data() + r * n1, c1.c + rowmu[r] * n1, n1 * sizeof(double));
      std::memcpy(C2r.data() + r * n2, c2.c + rowmu[r] * n2, n2 * sizeof(double));
    }
    bool aux_on = false;
    for (size_t k = 0; k < nk; ++k) {
      kslot[k] = bslot(aux.shell(k).atom);
      aux_on = aux_on || kslot[k] >= 0;
    }
    // relevant pairs with their screening weight (a pair with weight 0 contributes exactly nothing)
    struct BPair {
      unsigned i, j;
      int ua, ub;
      bool same;
      size_t g;
      double w;
    };
    std::vector<BPair> bp;
    for (size_t i = 0; i < ns; ++i)
      for (size_t j = 0; j <= i; ++j) {
        const int ua = oslot[i], ub = oslot[j];
        if (ua < 0 && ub < 0 && !aux_on) continue;
        const double w = i == j ? w1[i] * w2[i] : w1[i] * w2[j] + w1[j] * w2[i];
        if (w == 0.0) continue;
        bp.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j), ua, ub,
                      orb.shell(i).atom == orb.shell(j).atom, i * (i + 1) / 2 + j, w});
      }
    if (bp.empty()) {
      zero_cols(0, m);
      return;
    }
    auto need = [&](const BPair& p) {
      return (!p.same && (p.ua >= 0 || p.ub >= 0)) ? unsigned{kernel::kPairNeedA} : unsigned{kernel::kPairNeedBase};
    };
    // pair-data phases (at most about 256 MiB each); a single phase is built once for all column blocks
    const double phase_doubles = static_cast<double>(drv::budget_batch_bytes(size_t{256} << 20, 0, 0.5)) / 8.0;
    std::vector<size_t> phase{0};
    {
      double est = 0.0;
      for (size_t p = 0; p < bp.size(); ++p) {
        const double e = pair_doubles(orb.shell(bp[p].i), orb.shell(bp[p].j), need(bp[p]) == kernel::kPairNeedA);
        if (p > phase.back() && est + e > phase_doubles) {
          phase.push_back(p);
          est = 0.0;
        }
        est += e;
      }
      phase.push_back(bp.size());
    }
    std::vector<kernel::DerivPair> pd;
    std::vector<drv::PooledArena> arena;
    size_t built = phase.size();
    auto build = [&](size_t ph) {
      if (built == ph) return;
      pd.clear();
      arena.clear();
      const size_t p0 = phase[ph], nph = phase[ph + 1] - p0;
      pd.assign(nph, kernel::DerivPair{});
      const size_t nchunk = std::min<size_t>(nph, 64);
      arena.resize(nchunk);
      drv::parallel_tasks(nchunk, nt, [&](size_t t, drv::ThreadState&) {
        for (size_t q = t; q < nph; q += nchunk) {
          const BPair& pr = bp[p0 + q];
          pd[q] = kernel::make_deriv_pair(orb.shell(pr.i), orb.shell(pr.j), ang, need(pr), *arena[t]);
        }
      });
      built = ph;
    };

    // column blocks: consecutive auxiliary shells whose buffers fit blk_cap (at least one shell)
    const size_t e1 = ident ? 0 : n1;
    auto colbytes = [&](size_t k) {
      const double dk = aux.shell(k).nfunc;
      double b = 24.0 * dk * static_cast<double>(nS) * static_cast<double>(n + e1 + n2);
      if (kslot[k] >= 0) b += 24.0 * dk * static_cast<double>(n) * static_cast<double>(n + n2);
      return b;
    };
    struct Run {
      int u;
      size_t g0, g1, y0;  // global columns [g0, g1), first local column of Y
    };
    for (size_t k0 = 0; k0 < nk;) {
      size_t k1 = k0;
      double est = 0.0;
      bool any_aux = false;
      while (k1 < nk) {
        const double e = colbytes(k1);
        if (k1 > k0 && est + e > blk_cap) break;
        est += e;
        any_aux = any_aux || kslot[k1] >= 0;
        ++k1;
      }
      const size_t kb0 = k0, kb1 = k1;
      k0 = k1;
      const size_t c0 = aux.shell(kb0).offset, cend = kb1 < nk ? aux.shell(kb1).offset : m, ncol = cend - c0;
      if (nS == 0 && !any_aux) {
        zero_cols(c0, cend);
        continue;
      }
      std::vector<size_t> ycol(kb1 - kb0, 0);
      std::vector<Run> runs;
      size_t ncolS = 0;
      for (size_t k = kb0; k < kb1; ++k) {
        if (kslot[k] < 0) continue;
        const ShellView sc = aux.shell(k);
        const size_t dk = static_cast<size_t>(sc.nfunc);
        ycol[k - kb0] = ncolS;
        if (!runs.empty() && runs.back().u == kslot[k] && runs.back().g1 == sc.offset)
          runs.back().g1 += dk;
        else
          runs.push_back({kslot[k], sc.offset, sc.offset + dk, ncolS});
        ncolS += dk;
      }
      double* const R = Rb.get(3 * nS * n * ncol);  // zeroed below: screened / skipped triples leave holes
      double* const Y = Yb.get(3 * n * n * ncolS);
      double* const T2 = T2b.get(3 * nS * n2 * ncol);  // T1, T2, W: written by the products (beta = 0)
      double* const T1 = ident ? nullptr : T1b.get(3 * n1 * nS * ncol);
      double* const W = Wb.get(3 * n * n2 * ncolS);
      drv::parallel_for(3 * nS * n, nt,
                        [&](size_t r, drv::ThreadState&) { std::fill(R + r * ncol, R + (r + 1) * ncol, 0.0); });
      drv::parallel_for(ncolS ? 3 * n * n : 0, nt,
                        [&](size_t r, drv::ThreadState&) { std::fill(Y + r * ncolS, Y + (r + 1) * ncolS, 0.0); });

      // (A) integral blocks into R and Y; auxiliary shells as tasks (each owns its columns), largest first
      std::vector<size_t> korder(korder_all.begin() + static_cast<std::ptrdiff_t>(kb0),
                                 korder_all.begin() + static_cast<std::ptrdiff_t>(kb1));
      std::stable_sort(korder.begin(), korder.end(), [&](size_t x, size_t y) {
        return drv::shell_cost(aux.shell(x)) > drv::shell_cost(aux.shell(y));
      });
      for (size_t ph = 0; ph + 1 < phase.size(); ++ph) {
        build(ph);
        const size_t p0 = phase[ph], nph = phase[ph + 1] - p0;
        drv::parallel_tasks(korder.size(), nt, [&](size_t t, drv::ThreadState& st) {
          const size_t k = korder[t];
          const ShellView sc = aux.shell(k);
          const int uc = kslot[k];
          const size_t dk = static_cast<size_t>(sc.nfunc), cR = sc.offset - c0, cY = ycol[k - kb0];
          for (size_t q = 0; q < nph; ++q) {
            const BPair& pr = bp[p0 + q];
            const ShellView a = orb.shell(pr.i), b = orb.shell(pr.j);
            bool rowM, rowN = false;
            const bool ya = uc >= 0;
            unsigned mask;
            if (pr.same) {
              if (a.atom == sc.atom) continue;  // all three centres on one atom
              rowM = pr.ua >= 0;
              if (!rowM && !ya) continue;
              mask = kernel::kDerivC;
            } else {
              rowM = pr.ua >= 0;
              rowN = pr.ub >= 0;
              if (!rowM && !rowN && !ya) continue;
              mask = (rowM || rowN ? unsigned{kernel::kDerivA} : 0u) | (rowN || ya ? unsigned{kernel::kDerivC} : 0u);
            }
            if (tau > 0.0 && bounds(pr.g, k) * pr.w < tau) continue;
            const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), b3 = 3 * di * dj * dk;
            const bool wA = mask & kernel::kDerivA, wC = mask & kernel::kDerivC;
            st.fit(st.blk, (wA && wC ? 2 : 1) * b3);
            kernel::coulomb_3c_deriv(pd[q], aux1.d[k], opt.omega, mask, st.ws, st.blk.data());
            const double* bA = wA ? st.blk.data() : nullptr;  // [x][a][b][f]
            const double* bC = wC ? st.blk.data() + (wA ? b3 : 0) : nullptr;
            const double sdiag = pr.i == pr.j ? -0.5 : -1.0;
            for (size_t x = 0; x < 3; ++x)
              for (size_t f = 0; f < di; ++f) {
                const size_t mu = a.offset + f;
                for (size_t h = 0; h < dj; ++h) {
                  const size_t nu = b.offset + h, e = ((x * di + f) * dj + h) * dk;
                  if (pr.same) {
                    if (rowM) {
                      double* o = R + ((x * nS + static_cast<size_t>(rowidx[mu])) * n + nu) * ncol + cR;
                      for (size_t d = 0; d < dk; ++d) o[d] = sdiag * bC[e + d];
                    }
                  } else {
                    if (rowM) {
                      double* o = R + ((x * nS + static_cast<size_t>(rowidx[mu])) * n + nu) * ncol + cR;
                      for (size_t d = 0; d < dk; ++d) o[d] = bA[e + d];
                    }
                    if (rowN) {
                      double* o = R + ((x * nS + static_cast<size_t>(rowidx[nu])) * n + mu) * ncol + cR;
                      for (size_t d = 0; d < dk; ++d) o[d] = -(bA[e + d] + bC[e + d]);
                    }
                  }
                  if (ya) {
                    double* o = Y + ((x * n + mu) * n + nu) * ncolS + cY;
                    for (size_t d = 0; d < dk; ++d) o[d] = bC[e + d];
                    if (pr.i != pr.j) {
                      double* o2 = Y + ((x * n + nu) * n + mu) * ncolS + cY;
                      for (size_t d = 0; d < dk; ++d) o2[d] = bC[e + d];
                    }
                  }
                }
              }
          }
        });
      }

      // (B) first products: T2, T1 per row (x, r), W per (x, mu); groups of 4 rows as tasks
      constexpr size_t RB = 4;
      const size_t nrr = 3 * nS, nwr = ncolS ? 3 * n : 0, tr = (nrr + RB - 1) / RB, tw = (nwr + RB - 1) / RB;
      const int in = bint(n, "nbf"), in1 = bint(n1, "nmo1"), in2 = bint(n2, "nmo2"), icol = bint(ncol, "ncol");
      drv::parallel_tasks(tr + tw, nt, [&](size_t t, drv::ThreadState&) {
        if (t < tr) {
          for (size_t xr = t * RB; xr < std::min(nrr, (t + 1) * RB); ++xr) {
            const double* Rr = R + xr * n * ncol;
            la::gemm(true, false, in2, icol, in, 1.0, c2.c, in2, Rr, icol, 0.0, T2 + xr * n2 * ncol, icol, 1);
            if (!ident) {
              const size_t x = xr / nS, r = xr % nS;
              la::gemm(true, false, in1, icol, in, 1.0, c1.c, in1, Rr, icol, 0.0, T1 + (x * n1 * nS + r) * ncol,
                       bint(nS * ncol, "rows * ncol"), 1);
            }
          }
        } else {
          const int icS = bint(ncolS, "ncol");
          for (size_t xm = (t - tr) * RB; xm < std::min(nwr, (t - tr + 1) * RB); ++xm)
            la::gemm(true, false, in2, icS, in, 1.0, c2.c, in2, Y + xm * n * ncolS, icS, 0.0,
                     W + xm * n2 * ncolS, icS, 1);
        }
      });

      // (C) output: tasks (atom, x, 16 rows p); per task in fixed order the c2 T1 term (sets the columns of the block),
      // the c1 T2 term, then the auxiliary part
      constexpr size_t PB = 16;
      const size_t npc = (n1 + PB - 1) / PB;
      const int ld_pi = bint(n2 * m, "nmo2 * naux"), im = bint(m, "naux");
      drv::parallel_tasks(nb * 3 * npc, nt, [&](size_t t, drv::ThreadState&) {
        const size_t u = t / (3 * npc), x = (t / npc) % 3, p0 = (t % npc) * PB, p1 = std::min(n1, p0 + PB);
        const int ipc = static_cast<int>(p1 - p0);
        double* Gx = G[u] + x * n1 * n2 * m;
        const size_t ro = rowoff[u], nr = rowoff[u + 1] - ro;
        const int inr = static_cast<int>(nr);
        if (nr != 0) {
          // sets the columns (beta = 0): sum_{mu on T} c2[mu][i] T1[p][mu][P]   (identity c1: T1[p][mu] = R[mu][p])
          for (size_t p = p0; p < p1; ++p) {
            const double* Bp = ident ? R + ((x * nS + ro) * n + p) * ncol : T1 + ((x * n1 + p) * nS + ro) * ncol;
            const int ldb = ident ? bint(n * ncol, "nbf * ncol") : icol;
            la::gemm(true, false, in2, icol, inr, 1.0, C2r.data() + ro * n2, in2, Bp, ldb, 0.0, Gx + p * n2 * m + c0, im, 1);
          }
          // sum_{mu on T} c1[mu][p] T2[mu][i][P]
          if (ident) {
            for (size_t r = ro; r < ro + nr; ++r) {
              const size_t mu = rowmu[r];
              if (mu < p0 || mu >= p1) continue;
              for (size_t i = 0; i < n2; ++i) {
                double* dst = Gx + (mu * n2 + i) * m + c0;
                const double* src = T2 + ((x * nS + r) * n2 + i) * ncol;
                for (size_t c = 0; c < ncol; ++c) dst[c] += src[c];
              }
            }
          } else {
            for (size_t i = 0; i < n2; ++i)
              la::gemm(true, false, ipc, icol, inr, 1.0, C1r.data() + ro * n1 + p0, in1,
                       T2 + ((x * nS + ro) * n2 + i) * ncol, bint(n2 * ncol, "nmo2 * ncol"), 1.0,
                       Gx + (p0 * n2 + i) * m + c0, ld_pi, 1);
          }
        } else {
          for (size_t p = p0; p < p1; ++p)
            for (size_t i = 0; i < n2; ++i) std::fill(Gx + (p * n2 + i) * m + c0, Gx + (p * n2 + i) * m + cend, 0.0);
        }
        // auxiliary part of the atom (columns of its runs)
        for (const Run& run : runs) {
          if (run.u != static_cast<int>(u)) continue;
          const size_t len = run.g1 - run.g0;
          if (ident) {
            for (size_t mu = p0; mu < p1; ++mu)
              for (size_t i = 0; i < n2; ++i) {
                double* dst = Gx + (mu * n2 + i) * m + run.g0;
                const double* src = W + ((x * n + mu) * n2 + i) * ncolS + run.y0;
                for (size_t c = 0; c < len; ++c) dst[c] += src[c];
              }
          } else {
            for (size_t i = 0; i < n2; ++i)
              la::gemm(true, false, ipc, static_cast<int>(len), in, 1.0, c1.c + p0, in1,
                       W + (x * n * n2 + i) * ncolS + run.y0, bint(n2 * ncolS, "nmo2 * ncol"), 1.0,
                       Gx + (p0 * n2 + i) * m + run.g0, ld_pi, 1);
          }
        }
      });
    }
  };

  if (!sink) {
    // one batch: every distinct listed atom, written into its first list entry
    std::vector<double*> G(S.size());
    for (size_t u = 0; u < S.size(); ++u) {
      G[u] = out + S.first[u] * blk;
    }
    run_batch(S.uat, G, cap);
    for (size_t k = 0; k < K; ++k) {
      const size_t f = S.first[static_cast<size_t>(S.kslot[k])];
      if (f != k) std::memcpy(out + k * blk, out + f * blk, blk * sizeof(double));
    }
    return;
  }
  // streamed: batches of consecutive list entries with at most `per` distinct atoms
  const size_t per = std::max<size_t>(1, static_cast<size_t>(cap / 2.0 / (8.0 * static_cast<double>(blk))));
  RawBuf gbuf;
  for (size_t k = 0; k < K;) {
    std::vector<int> bat;
    size_t k1 = k;
    for (; k1 < K; ++k1) {
      if (std::find(bat.begin(), bat.end(), atoms[k1]) != bat.end()) continue;
      if (bat.size() == per) break;
      bat.push_back(atoms[k1]);
    }
    std::sort(bat.begin(), bat.end());
    double* const g = gbuf.get(bat.size() * blk);
    std::vector<double*> G(bat.size());
    for (size_t u = 0; u < bat.size(); ++u) G[u] = g + u * blk;
    run_batch(bat, G, cap / 2.0);
    for (size_t kk = k; kk < k1; ++kk) {
      const size_t u = static_cast<size_t>(std::lower_bound(bat.begin(), bat.end(), atoms[kk]) - bat.begin());
      (*sink)(kk, std::span<const double>(G[u], blk));
    }
    k = k1;
  }
}

}  // namespace

void coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1, MOCoefficients c2,
                               std::span<const int> atoms, double* out, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_mo";
  deriv_atoms_mo(orb, aux, side_of(c1, orb.nbf(), where, "c1"), side_of(c2, orb.nbf(), where, "c2"), atoms, out,
                 nullptr, opt, where);
}
void coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1, MOCoefficients c2,
                               std::span<const int> atoms, const BlockSink& sink, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_mo";
  if (!sink) throw std::invalid_argument(std::string(where) + ": sink is empty");
  deriv_atoms_mo(orb, aux, side_of(c1, orb.nbf(), where, "c1"), side_of(c2, orb.nbf(), where, "c2"), atoms, nullptr,
                 &sink, opt, where);
}
std::vector<double> coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1,
                                              MOCoefficients c2, std::span<const int> atoms, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_mo";
  (void)side_of(c1, orb.nbf(), where, "c1");  // invalid_argument for a wrong nmo before the output is allocated
  (void)side_of(c2, orb.nbf(), where, "c2");
  auto r = detail::result_buffer({atoms.size(), 3, c1.nmo, c2.nmo, aux.nbf()});
  coulomb_3c_deriv_atoms_mo(orb, aux, c1, c2, atoms, r.data(), opt);
  return r;
}
void coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2, std::span<const int> atoms,
                                 double* out, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_half";
  deriv_atoms_mo(orb, aux, MOSide{nullptr, orb.nbf(), true}, side_of(c2, orb.nbf(), where, "c2"), atoms, out, nullptr,
                 opt, where);
}
void coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2, std::span<const int> atoms,
                                 const BlockSink& sink, const ExecOptions& opt) {
  static constexpr const char* where = "bite::coulomb_3c_deriv_atoms_half";
  if (!sink) throw std::invalid_argument(std::string(where) + ": sink is empty");
  deriv_atoms_mo(orb, aux, MOSide{nullptr, orb.nbf(), true}, side_of(c2, orb.nbf(), where, "c2"), atoms, nullptr,
                 &sink, opt, where);
}
std::vector<double> coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2,
                                                std::span<const int> atoms, const ExecOptions& opt) {
  (void)side_of(c2, orb.nbf(), "bite::coulomb_3c_deriv_atoms_half", "c2");  // before the output is allocated
  auto r = detail::result_buffer({atoms.size(), 3, orb.nbf(), c2.nmo, aux.nbf()});
  coulomb_3c_deriv_atoms_half(orb, aux, c2, atoms, r.data(), opt);
  return r;
}

}  // namespace bite
