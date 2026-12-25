// multipole_hessian / multipole_deriv_atoms (bite/hessians.hpp): second derivatives and per-atom first-derivative
// matrices of the multipole integrals M^c_mn = <mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu> with respect to atom positions.
// The origin O is fixed (it does not move with any atom), so M is NOT translationally invariant in the function
// centres alone: dA + dB + dO = 0 per shell pair, and d/dO (x-Ox)^i = -i (x-Ox)^(i-1) is a lower multipole.
//
// multipole_hessian: per shell pair i >= j one kernel call (kernel::multipole_hess, Gauss-Hermite) gives AA, BB and AB
// for every component; the weights are contracted at once and the blocks placed with HessianAccumulator (scheme (1)
// of hessian_accum.hpp, one matrix per component):
//     a != b:  H[a a] += AA,  H[b b] += BB,  H[a b] += AB, H[b a] += AB^T
//     a == b:  H[a a] += AA + BB + AB + AB^T  (= d2/dO dO of the pair, lower multipoles; zero for order <= 1, where
//              such pairs are skipped)
// multipole_deriv_atoms: per shell pair one kernel call (kernel::multipole_deriv, the validated first-derivative
// kernel) when a shell of the pair sits on a listed atom: X[atom of a] += dA, X[atom of b] += dB. Every output element
// belongs to exactly one shell pair and is written once (no reduction), as in nuclear_deriv_atoms.
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/hessians.hpp"
#include "core/result_buffer.hpp"
#include "drivers/hessian_accum.hpp"
#include "drivers/hessian_args.hpp"
#include "drivers/parallel.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/kernels.hpp"

namespace bite {
namespace {

using std::size_t;

void check_multipole(const std::array<double, 3>& origin, int order, const char* what) {
  if (order < 0 || order > 4) drv::hessian_arg_error(what, "order must be in [0, 4]");
  for (double o : origin)
    if (!std::isfinite(o)) drv::hessian_arg_error(what, "origin must be finite");
}

}  // namespace

void multipole_hessian(const Basis& basis, const std::array<double, 3>& origin, int order, const double* D, int natom,
                       double* out, const ExecOptions& opt) {
  const char* what = "multipole_hessian";
  check_multipole(origin, order, what);
  drv::check_hessian_shells(basis, natom, what);
  drv::require_hessian_ptr(D, basis.nbf(), what, "D");
  drv::require_hessian_ptr(out, static_cast<size_t>(natom), what, "out");
  const size_t nmp = static_cast<size_t>(kernel::multipole_ncomp(order));
  const size_t n = basis.nbf(), ns = basis.nshell();
  const drv::WorkspaceBudget budget(opt, "bite::multipole_hessian", [&] {
    WorkspaceArgs wa;
    wa.natoms = static_cast<size_t>(natom);
    wa.order = order;
    return drv::thread_need(Workload::MultipoleHessian, basis, opt, wa);
  });
  const Angular ang = basis.angular();
  // work items: shell pairs i >= j in basis order (pairs on one atom only for order >= 2, see header)
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  cost.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const ShellView a = basis.shell(i), b = basis.shell(j);
      if (a.atom == b.atom && order <= 1) continue;
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      cost.push_back(static_cast<double>(a.nprim * b.nprim) * (a.l + b.l + 2 + order) *
                     static_cast<double>(a.nfunc * b.nfunc) * static_cast<double>(nmp));
    }
  // h[c * 21 + g] (g: AA xx..zz (6), BB (6), AB 3 x 3 row-major (9)) of the pair (i, j) contracted with D; false if all
  // weights are zero (nothing to add). Same arithmetic for both schemes below.
  auto pair_h = [&](size_t i, size_t j, drv::ThreadState& st, double* h) -> bool {
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    const bool diag = i == j;
    std::vector<double>& w = st.w;
    st.fit(w, blk);
    bool nz = false;  // any weight != 0 (a NaN counts: it must not be skipped)
    for (size_t x = 0; x < di; ++x)
      for (size_t y = 0; y < dj; ++y) {
        const size_t mu = a.offset + x, nu = b.offset + y;
        const double v = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
        w[x * dj + y] = v;
        nz |= v != 0.0;
      }
    if (!nz) return false;
    st.fit(st.blk, 21 * nmp * blk);
    double* d2 = st.blk.data();
    kernel::multipole_hess(a, b, origin.data(), order, ang, st.ws, d2);
    for (size_t c = 0; c < nmp; ++c)
      for (size_t g = 0; g < 21; ++g) {
        const double* v = d2 + (g * nmp + c) * blk;
        double t = 0.0;
        for (size_t e = 0; e < blk; ++e) t += w[e] * v[e];
        h[c * 21 + g] = t;
      }
    return true;
  };

  // Scheme A (atom-pair tasks): the pairs are grouped by atom pair (hi >= lo) and cut into tasks of at most about
  // 1/kTaskTarget of the total cost; every task sums its pairs, in order, into its own slot of 21 nmp doubles
  // (normalised: hi-atom block, lo-atom block, AB with rows on hi); the slots are added to the output in task order,
  // per component in parallel. Plan and sums depend on the problem only, so results are bit-identical for every
  // thread count; many small tasks keep every thread busy, memory is ntask 21 nmp doubles (a few MB).
  constexpr size_t kTaskTarget = drv::kMultipoleTaskTarget, kSlotBudget = drv::kMultipoleSlotBudget;  // slot doubles at most (32 MiB)
  // natom <= 400: more atom pairs than kSlotBudget allows slots for are refused below anyway (and the key table stays small)
  // Small problems (total estimated cost below kMinCost, e.g. water, C15H32 at order 1: a few ms) are faster with the
  // fixed chunks (no planning, one parallel region); the choice depends on the problem only, never on the thread count.
  constexpr double kMinCost = 4.0e6;  // between C15H32 order 1 (2.2e6, chunks faster) and order 2 (5.6e6, tasks faster)
  double total = 0.0;
  for (double c : cost) total += c;
  const bool key_ok = natom <= 400 && total >= kMinCost;
  std::vector<unsigned> key(key_ok ? items.size() : 0);
  std::vector<size_t> perm;  // pair indices ordered by atom-pair key (counting sort, stable: original order within a key)
  std::vector<size_t> tb;    // task bounds into perm
  std::vector<double> tcost;
  if (key_ok) {
    const size_t nkey = static_cast<size_t>(natom) * (static_cast<size_t>(natom) + 1) / 2;
    std::vector<size_t> start(nkey + 1, 0);
    for (size_t t = 0; t < items.size(); ++t) {
      const unsigned x = static_cast<unsigned>(basis.shell(items[t].first).atom);
      const unsigned y = static_cast<unsigned>(basis.shell(items[t].second).atom);
      const unsigned hi = std::max(x, y), lo = std::min(x, y);
      key[t] = hi * (hi + 1) / 2 + lo;
      ++start[key[t] + 1];
    }
    for (size_t k = 0; k < nkey; ++k) start[k + 1] += start[k];
    perm.resize(items.size());
    for (size_t t = 0; t < items.size(); ++t) perm[start[key[t]]++] = t;
    const double target = total / static_cast<double>(kTaskTarget);
    double acc = 0.0;
    tb.push_back(0);
    for (size_t t = 0; t < perm.size(); ++t) {
      acc += cost[perm[t]];
      if (t + 1 == perm.size() || key[perm[t + 1]] != key[perm[t]] || acc >= target) {
        tb.push_back(t + 1);
        tcost.push_back(acc);
        acc = 0.0;
      }
    }
  }
  const size_t ntask = tcost.size();
  if (key_ok && ntask * nmp * 21 <= kSlotBudget) {
    std::vector<double> slots(ntask * nmp * 21, 0.0);
    std::vector<size_t> ord(ntask);
    for (size_t t = 0; t < ntask; ++t) ord[t] = t;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return tcost[x] > tcost[y]; });
    drv::parallel_tasks(ntask, opt.nthreads, [&](size_t q, drv::ThreadState& st) {
      const size_t t = ord[q];
      double* s = slots.data() + t * nmp * 21;
      st.fit(st.buf, 21 * nmp);
      double* h = st.buf.data();
      for (size_t u = tb[t]; u < tb[t + 1]; ++u) {
        const size_t it = perm[u];
        if (!pair_h(items[it].first, items[it].second, st, h)) continue;
        const int aa = basis.shell(items[it].first).atom, ab = basis.shell(items[it].second).atom;
        for (size_t c = 0; c < nmp; ++c) {
          const double* hc = h + c * 21;
          double* sc = s + c * 21;
          if (aa == ab) {
            for (int e = 0; e < 6; ++e) sc[e] += hc[e] + hc[6 + e];
            for (int e = 0; e < 9; ++e) sc[12 + e] += hc[12 + e];
          } else if (aa > ab) {
            for (int e = 0; e < 21; ++e) sc[e] += hc[e];
          } else {  // swap the roles of the two atoms: AA <-> BB, AB -> AB^T (exact)
            for (int e = 0; e < 6; ++e) {
              sc[e] += hc[6 + e];
              sc[6 + e] += hc[e];
            }
            for (int x = 0; x < 3; ++x)
              for (int y = 0; y < 3; ++y) sc[12 + 3 * x + y] += hc[12 + 3 * y + x];
          }
        }
      }
    });
    // atom pair (hi, lo) of every task
    std::vector<unsigned> thi(ntask), tlo(ntask);
    for (size_t t = 0; t < ntask; ++t) {
      const size_t it = perm[tb[t]];
      const unsigned x = static_cast<unsigned>(basis.shell(items[it].first).atom);
      const unsigned y = static_cast<unsigned>(basis.shell(items[it].second).atom);
      thi[t] = std::max(x, y);
      tlo[t] = std::min(x, y);
    }
    const size_t n3 = 3 * static_cast<size_t>(natom);
    drv::parallel_for(nmp, opt.nthreads, [&](size_t c, drv::ThreadState&) {
      double* H = out + c * n3 * n3;
      std::fill(H, H + n3 * n3, 0.0);
      for (size_t t = 0; t < ntask; ++t) {
        const double* sc = slots.data() + (t * nmp + c) * 21;
        const size_t a = 3 * static_cast<size_t>(thi[t]), b = 3 * static_cast<size_t>(tlo[t]);
        if (a != b) {
          for (size_t x = 0; x < 3; ++x)
            for (size_t y = 0; y < 3; ++y) {
              H[(a + x) * n3 + a + y] += sc[kernel::kHessSym[x][y]];
              H[(b + x) * n3 + b + y] += sc[6 + kernel::kHessSym[x][y]];
              const double v = sc[12 + 3 * x + y];
              H[(a + x) * n3 + b + y] += v;
              H[(b + y) * n3 + a + x] += v;
            }
        } else {
          for (size_t x = 0; x < 3; ++x)
            for (size_t y = 0; y < 3; ++y)
              H[(a + x) * n3 + a + y] += sc[kernel::kHessSym[x][y]] + (sc[12 + 3 * x + y] + sc[12 + 3 * y + x]);
        }
      }
    });
    return;
  }

  // Scheme B (fallback: small problems, or slots above the budget, natom above a few hundred): fixed chunks of pairs, one
  // upper-triangle buffer per chunk (hessian_accum.hpp (1)); at most 128 chunks, fewer for large natom.
  drv::HessianAccumulator acc(natom, cost, nmp);
  drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ch, drv::ThreadState& st) {
    double* s = acc.slot(ch);
    std::vector<double> hv(21 * nmp);
    for (size_t it = acc.begin(ch); it < acc.end(ch); ++it) {
      const size_t i = items[it].first, j = items[it].second;
      const ShellView a = basis.shell(i), b = basis.shell(j);
      if (!pair_h(i, j, st, hv.data())) continue;
      for (size_t c = 0; c < nmp; ++c) {
        const double* h = hv.data() + c * 21;
        double* sm = acc.matrix(s, c);
        double AA[9], BB[9];
        drv::sym9(h, 1.0, AA);
        drv::sym9(h + 6, 1.0, BB);
        const double* AB = h + 12;
        if (a.atom != b.atom) {
          acc.add_self(sm, a.atom, AA);
          acc.add_self(sm, b.atom, BB);
          acc.add_pair(sm, a.atom, b.atom, AB);
        } else {
          for (int e = 0; e < 9; ++e) AA[e] += BB[e];
          acc.add_self(sm, a.atom, AA);
          acc.add_pair(sm, a.atom, a.atom, AB);  // AB + AB^T
        }
      }
    }
  });
  acc.finish(out, opt.nthreads);
}

std::vector<double> multipole_hessian(const Basis& basis, const std::array<double, 3>& origin, int order,
                                      std::span<const double> D, const ExecOptions& opt) {
  const char* what = "multipole_hessian";
  check_multipole(origin, order, what);
  if (D.size() != basis.nbf() * basis.nbf()) drv::hessian_arg_error(what, "D must have nbf x nbf elements");
  const int na = drv::hessian_natom({&basis}, what);
  auto r = detail::result_buffer({static_cast<size_t>(kernel::multipole_ncomp(order)), static_cast<size_t>(3 * na),
                                  static_cast<size_t>(3 * na)});
  multipole_hessian(basis, origin, order, D.data(), na, r.data(), opt);
  return r;
}

void multipole_deriv_atoms(const Basis& basis, const std::array<double, 3>& origin, int order,
                           std::span<const int> atoms, double* out, const ExecOptions& opt) {
  const char* what = "multipole_deriv_atoms";
  check_multipole(origin, order, what);
  const size_t n = basis.nbf(), ns = basis.nshell(), K = atoms.size();
  for (size_t i = 0; i < ns; ++i) {
    const ShellView v = basis.shell(i);
    if (v.atom < 0) drv::hessian_arg_error(what, "shell " + std::to_string(i) + " has no atom (Shell::atom < 0)");
    if (v.l > kernel::deriv_max_l)
      drv::hessian_arg_error(what, "derivatives need shells with l <= " + std::to_string(kernel::deriv_max_l));
  }
  for (size_t k = 0; k < K; ++k)
    if (atoms[k] < 0) drv::hessian_arg_error(what, "atoms[" + std::to_string(k) + "] is negative");
  if (K == 0 || n == 0) return;
  if (out == nullptr) drv::hessian_arg_error(what, "out is null");
  const size_t nmp = static_cast<size_t>(kernel::multipole_ncomp(order));

  // distinct listed atoms (slots); slot of each output index k
  std::vector<int> uat(atoms.begin(), atoms.end());
  std::sort(uat.begin(), uat.end());
  uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
  const size_t U = uat.size();
  const drv::WorkspaceBudget budget(opt, "bite::multipole_deriv_atoms", [&] {
    WorkspaceArgs wa;
    wa.natoms = U;
    wa.order = order;
    return drv::thread_need(Workload::NuclearDerivAtoms, basis, opt, wa);
  });
  auto slot_of = [&](int atom) -> int {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  };
  std::vector<size_t> kslot(K);
  for (size_t k = 0; k < K; ++k) kslot[k] = static_cast<size_t>(slot_of(atoms[k]));

  // work items: shell pairs i >= j, largest estimated cost first (pairs without a listed atom only write zeros)
  const Angular ang = basis.angular();
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  cost.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const bool listed = slot_of(a.atom) >= 0 || slot_of(b.atom) >= 0;
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      cost.push_back(static_cast<double>(a.nfunc * b.nfunc) *
                     (listed ? static_cast<double>(a.nprim * b.nprim * (a.l + b.l + 2 + order)) * 6.0 * nmp
                             : 3.0 * K * nmp));
    }
  std::vector<size_t> ord(items.size());
  for (size_t t = 0; t < ord.size(); ++t) ord[t] = t;
  std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return cost[x] > cost[y]; });

  const size_t nn = n * n;
  drv::parallel_tasks(ord.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = items[ord[t]].first, j = items[ord[t]].second;
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    const size_t sb = 3 * nmp * blk;  // one listed atom: [x][c][f][f']
    const int ua = slot_of(a.atom), ub = slot_of(b.atom);
    st.fit_zero(st.buf, U * sb);
    double* X = st.buf.data();
    if (ua >= 0 || ub >= 0) {
      st.fit(st.blk, 2 * sb);
      double* d = st.blk.data();  // [A, B][3][ncomp][a][b]
      kernel::multipole_deriv(a, b, origin.data(), order, ang, st.ws, d);
      if (ua >= 0) {
        double* x = X + static_cast<size_t>(ua) * sb;
        for (size_t e = 0; e < sb; ++e) x[e] += d[e];
      }
      if (ub >= 0) {
        double* x = X + static_cast<size_t>(ub) * sb;
        for (size_t e = 0; e < sb; ++e) x[e] += d[sb + e];
      }
    }
    const bool diag = i == j;
    for (size_t k = 0; k < K; ++k) {
      const double* xk = X + kslot[k] * sb;
      for (size_t c = 0; c < 3 * nmp; ++c) {  // c = x ncomp + component
        double* o = out + (3 * nmp * k + c) * nn;
        const double* xb = xk + c * blk;
        for (size_t f = 0; f < di; ++f) {
          const size_t mu = a.offset + f;
          for (size_t h = 0; h < dj; ++h) {
            const size_t nu = b.offset + h;
            const double v = diag ? 0.5 * (xb[f * dj + h] + xb[h * dj + f]) : xb[f * dj + h];
            o[mu * n + nu] = v;
            o[nu * n + mu] = v;
          }
        }
      }
    }
  });
}

std::vector<double> multipole_deriv_atoms(const Basis& basis, const std::array<double, 3>& origin, int order,
                                          std::span<const int> atoms, const ExecOptions& opt) {
  check_multipole(origin, order, "multipole_deriv_atoms");
  auto r = detail::result_buffer({atoms.size(), 3, static_cast<size_t>(kernel::multipole_ncomp(order)), basis.nbf(),
                                  basis.nbf()});
  multipole_deriv_atoms(basis, origin, order, atoms, r.data(), opt);
  return r;
}

}  // namespace bite
