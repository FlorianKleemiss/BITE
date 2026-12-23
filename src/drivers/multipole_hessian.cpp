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
  drv::HessianAccumulator acc(natom, cost, nmp);
  drv::parallel_tasks(acc.nchunk(), opt.nthreads, [&](size_t ch, drv::ThreadState& st) {
    double* s = acc.slot(ch);
    for (size_t it = acc.begin(ch); it < acc.end(ch); ++it) {
      const size_t i = items[it].first, j = items[it].second;
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
      const bool diag = i == j;
      std::vector<double>& w = st.w;
      w.resize(blk);
      double wmax = 0.0;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = a.offset + x, nu = b.offset + y;
          const double v = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
          w[x * dj + y] = v;
          wmax = std::max(wmax, std::abs(v));
        }
      if (wmax == 0.0) continue;
      st.blk.resize(21 * nmp * blk);
      double* d2 = st.blk.data();
      kernel::multipole_hess(a, b, origin.data(), order, ang, st.ws, d2);
      for (size_t c = 0; c < nmp; ++c) {
        double h[21];
        for (size_t g = 0; g < 21; ++g) {
          const double* v = d2 + (g * nmp + c) * blk;
          double t = 0.0;
          for (size_t e = 0; e < blk; ++e) t += w[e] * v[e];
          h[g] = t;
        }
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
    st.buf.assign(U * sb, 0.0);
    double* X = st.buf.data();
    if (ua >= 0 || ub >= 0) {
      st.blk.resize(2 * sb);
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
