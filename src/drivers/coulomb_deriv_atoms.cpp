// Per-atom contracted first derivatives of the RI integrals (bite/derivatives.hpp, BITE #51):
//   coulomb_3c_deriv_atoms_density       out[d][k][x][P]      = sum_mn D[d]_mn d(mn|P)/dR_{atoms[k], x}
//   coulomb_3c_deriv_atoms_coefficients  out[v][k][x][mu][nu] = sum_P c[v]_P d(mn|P)/dR_{atoms[k], x}
//   coulomb_2c_deriv_atoms               out[v][k][x][P]      = sum_Q d(P|Q)/dR_{atoms[k], x} c[v]_Q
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
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/derivatives.hpp"
#include "core/result_buffer.hpp"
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
  Setup3c(const Basis& orb, const Basis& aux, const AtomSlots& S, const ExecOptions& opt) {
    tau = screen_threshold(opt);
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
  std::fill(out, out + total, 0.0);
  if (n == 0) return;

  const Angular ang = orb.angular();
  const Setup3c su(orb, aux, S, opt);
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
      mx = std::max(mx, s);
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

  constexpr double phase_doubles = 32.0 * 1024 * 1024;  // 256 MiB of pair data per phase (at least one pair)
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
        st.ibuf.resize(ndens);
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
            keep[d] = ws > 0.0 && (su.tau == 0.0 || bnd * ws >= su.tau);
            any = any || keep[d];
          }
          if (!any) continue;
          const size_t b3 = 3 * ndens * dk;
          const bool wA = mask & kernel::kDerivA, wC = mask & kernel::kDerivC;
          st.blk.resize((wA && wC ? 2 : 1) * b3);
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
  const Angular ang = orb.angular();
  const Setup3c su(orb, aux, S, opt);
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
      cmax[k] = std::max(cmax[k], s);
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
    st.buf.assign(nvec * U * xlen, 0.0);
    double* X = st.buf.data();
    const long pl = pidx[i * (i + 1) / 2 + j];
    if (pl >= 0) {
      const size_t p = static_cast<size_t>(pl);
      const OrbPair& pr = su.pairs[p];
      Workspace::Scope scope(st.pair_ws);
      kernel::DerivPair pd{};
      bool have = false;
      st.tmp.resize(2 * nvec * xlen);
      double* gA = st.tmp.data();
      double* gC = gA + nvec * xlen;
      st.ibuf.resize(nvec);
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
          keep[v] = cs > 0.0 && (su.tau == 0.0 || bnd * cs >= su.tau);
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
    st.buf.assign(nvec * U * xlen, 0.0);
    double* X = st.buf.data();  // [v][u][x][p]
    st.tmp.resize(nvec * xlen);
    double* s = st.tmp.data();
    const int ui = slot[i];
    for (size_t j = 0; j < ns; ++j) {
      const ShellView sj = aux.shell(j);
      const int uj = slot[j];
      if (sj.atom == si.atom || (ui < 0 && uj < 0)) continue;  // one atom: zero total derivative (Q = -P)
      const size_t dj = static_cast<size_t>(sj.nfunc), blk = di * dj;
      st.blk.resize(6 * blk);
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

}  // namespace bite
