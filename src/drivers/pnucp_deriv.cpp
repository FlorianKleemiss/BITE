// First derivatives of W = sum_x <d_x mu| V |d_x nu> (bite/relativistic.hpp):
//   pnucp_deriv_atoms  out[k][x][mu][nu] = dW_mn / dR_{atoms[k], x}  (the conventions of nuclear_deriv_atoms)
//   pnucp_gradient     out[A][x] = sum_mn D_mn dW_mn / dR_{A, x}     (the conventions of nuclear_gradient)
// with every centre on the atom moving: functions through Shell::atom, charge c through charge_atom[c].
//
// pnucp_deriv_atoms, as nuclear_deriv_atoms: per shell pair (i >= j) one kernel call (kernel::pnucp_deriv_blocks)
// gives dW/dA (all charges) and, for every listed atom with charges, the summed charge derivative of the charges on
// that atom (one group each); a pair with no shell on a listed atom needs only those groups. dW/dB follows from
// translational invariance, dB = -(dA + dC_all), with dC_all the derivative summed over every charge. Pairs on one
// atom T: W^T = dC_T - dC_all; W^U = dC_U for every other listed atom U. Every output element belongs to exactly one
// shell pair and is written once (no reduction): bit-identical for every thread count; each block depends only on
// its own atom, so a subset gives the same doubles as the full list. Diagonal shell blocks are symmetrised,
// off-diagonal ones written to both triangles.
//
// pnucp_gradient, as nuclear_gradient: row tasks (shell i with every j <= i), the density block of the pair
// (D_ij + D_ji^T off the diagonal) contracted into one Hermite vector per primitive pair
// (kernel::pnucp_deriv_contracted), per-row partial gradients summed in row order (deterministic).
#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bite/relativistic.hpp"
#include "core/result_buffer.hpp"
#include "drivers/parallel.hpp"
#include "integrals/pnucp_kernel.hpp"

namespace bite {

using std::size_t;

namespace {

void check_pnucp_deriv_l(const Basis& basis, const char* what) {
  for (size_t i = 0; i < basis.nshell(); ++i)
    if (basis.shell(i).l > kernel::pnucp_deriv_max_l)
      throw std::invalid_argument(std::string("bite::") + what + ": derivatives of pnucp need shells with l <= " +
                                  std::to_string(kernel::pnucp_deriv_max_l) + " (shell " + std::to_string(i) +
                                  " has l = " + std::to_string(basis.shell(i).l) + ")");
}

}  // namespace

void pnucp_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges, std::span<const int> charge_atom,
                       std::span<const int> atoms, double* out, const ExecOptions& opt) {
  const size_t n = basis.nbf(), ns = basis.nshell(), nq = charges.size(), K = atoms.size();
  for (size_t i = 0; i < ns; ++i)
    if (basis.shell(i).atom < 0)
      throw std::invalid_argument("bite::pnucp_deriv_atoms: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
  check_pnucp_deriv_l(basis, "pnucp_deriv_atoms");
  if (!charge_atom.empty() && charge_atom.size() != nq)
    throw std::invalid_argument("bite::pnucp_deriv_atoms: charge_atom must be empty or have one entry per charge");
  std::vector<int> qa(nq);
  for (size_t c = 0; c < nq; ++c) {
    qa[c] = charge_atom.empty() ? static_cast<int>(c) : charge_atom[c];
    if (qa[c] < -1)
      throw std::invalid_argument("bite::pnucp_deriv_atoms: charge atom index of charge " + std::to_string(c) +
                                  " below -1");
  }
  for (size_t k = 0; k < K; ++k)
    if (atoms[k] < 0)
      throw std::invalid_argument("bite::pnucp_deriv_atoms: atoms[" + std::to_string(k) + "] is negative");
  if (K == 0 || n == 0) return;
  if (out == nullptr) throw std::invalid_argument("bite::pnucp_deriv_atoms: out is null");

  // distinct listed atoms (slots); slot of each output index k
  std::vector<int> uat(atoms.begin(), atoms.end());
  std::sort(uat.begin(), uat.end());
  uat.erase(std::unique(uat.begin(), uat.end()), uat.end());
  const int U = static_cast<int>(uat.size());
  const drv::WorkspaceBudget budget(opt, "bite::pnucp_deriv_atoms", [&] {
    WorkspaceArgs wa;
    wa.natoms = uat.size();
    wa.ndens = nq;  // the charges
    return drv::thread_need(Workload::NuclearDerivAtoms, basis, opt, wa);
  });
  auto slot_of = [&](int atom) -> int {
    const auto it = std::lower_bound(uat.begin(), uat.end(), atom);
    return it != uat.end() && *it == atom ? static_cast<int>(it - uat.begin()) : -1;
  };
  std::vector<int> kslot(K);
  for (size_t k = 0; k < K; ++k) kslot[k] = slot_of(atoms[k]);
  // charge groups: one per listed atom that carries a non-zero charge (group[c] = -1: in no group)
  std::vector<int> ugroup(static_cast<size_t>(U), -1);
  std::vector<int> group(nq, -1);
  int ng = 0;
  bool have_charge = false;
  for (size_t c = 0; c < nq; ++c) {
    if (charges[c].charge == 0.0) continue;
    have_charge = true;
    const int u = qa[c] >= 0 ? slot_of(qa[c]) : -1;
    if (u < 0) continue;
    if (ugroup[static_cast<size_t>(u)] < 0) ugroup[static_cast<size_t>(u)] = ng++;
    group[c] = ugroup[static_cast<size_t>(u)];
  }

  // work items: shell pairs i >= j, largest estimated cost first
  std::vector<std::pair<unsigned, unsigned>> items;
  std::vector<double> cost;
  items.reserve(ns * (ns + 1) / 2);
  cost.reserve(ns * (ns + 1) / 2);
  for (size_t i = 0; i < ns; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const ShellView a = basis.shell(i), b = basis.shell(j);
      const int L = a.l + b.l + 3;
      const double nh = (L + 1) * (L + 2) * (L + 3) / 6.0;
      items.push_back({static_cast<unsigned>(i), static_cast<unsigned>(j)});
      cost.push_back(a.nprim * b.nprim * nh * (static_cast<double>(nq) + 3.0 * a.nfunc * b.nfunc * (ng + 3)));
    }
  std::vector<size_t> order(items.size());
  for (size_t t = 0; t < order.size(); ++t) order[t] = t;
  std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return cost[x] > cost[y]; });

  const Angular ang = basis.angular();
  const size_t nn = n * n;
  drv::parallel_tasks(order.size(), opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = items[order[t]].first, j = items[order[t]].second;
    const ShellView a = basis.shell(i), b = basis.shell(j);
    const size_t di = static_cast<size_t>(a.nfunc), dj = static_cast<size_t>(b.nfunc), blk = di * dj;
    const int ua = slot_of(a.atom), ub = slot_of(b.atom);
    const bool same = a.atom == b.atom;
    // X[u][x][f][f']: block of listed atom u
    st.fit_zero(st.buf, static_cast<size_t>(U) * 3 * blk);
    double* X = st.buf.data();
    const bool with_all = ua >= 0 || ub >= 0;
    if (have_charge && (ng > 0 || with_all)) {
      const int ncol = ng + (with_all ? 1 : 0);
      st.fit(st.blk, 3 * blk * static_cast<size_t>(1 + ncol));
      double* dA = st.blk.data();
      double* dC = dA + 3 * blk;
      const double* dCall = dC + static_cast<size_t>(ng) * 3 * blk;  // valid if with_all
      kernel::pnucp_deriv_blocks(a, b, charges, group.data(), ng, with_all, ang, st.ws, dA, dC);
      for (int u = 0; u < U; ++u) {
        const int g = ugroup[static_cast<size_t>(u)];
        if (g < 0) continue;
        const double* s = dC + static_cast<size_t>(g) * 3 * blk;
        std::copy(s, s + 3 * blk, X + static_cast<size_t>(u) * 3 * blk);
      }
      if (same) {
        if (ua >= 0) {  // W^T = dA + dB + dC_T = dC_T - dC_all  (x holds dC_T or zeros)
          double* x = X + static_cast<size_t>(ua) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] -= dCall[e];
        }
      } else {
        if (ua >= 0) {
          double* x = X + static_cast<size_t>(ua) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] += dA[e];
        }
        if (ub >= 0) {  // dB = -(dA + dC_all)
          double* x = X + static_cast<size_t>(ub) * 3 * blk;
          for (size_t e = 0; e < 3 * blk; ++e) x[e] -= dA[e] + dCall[e];
        }
      }
    }
    const bool diag = i == j;
    for (size_t k = 0; k < K; ++k) {
      const double* xk = X + static_cast<size_t>(kslot[k]) * 3 * blk;
      for (size_t c = 0; c < 3; ++c) {
        double* o = out + (3 * k + c) * nn;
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

std::vector<double> pnucp_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges,
                                      std::span<const int> charge_atom, std::span<const int> atoms,
                                      const ExecOptions& opt) {
  auto r = detail::result_buffer({atoms.size(), 3, basis.nbf(), basis.nbf()});
  pnucp_deriv_atoms(basis, charges, charge_atom, atoms, r.data(), opt);
  return r;
}

void pnucp_gradient(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                    std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt) {
  const size_t n = basis.nbf(), ns = basis.nshell(), nq = charges.size();
  if (natom < 0) throw std::invalid_argument("bite::pnucp_gradient: natom must be >= 0");
  for (size_t i = 0; i < ns; ++i) {
    const int a = basis.shell(i).atom;
    if (a < 0)
      throw std::invalid_argument("bite::pnucp_gradient: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    if (a >= natom)
      throw std::invalid_argument("bite::pnucp_gradient: shell " + std::to_string(i) + " atom index " +
                                  std::to_string(a) + " >= natom");
  }
  if (!charge_atom.empty() && charge_atom.size() != nq)
    throw std::invalid_argument("bite::pnucp_gradient: charge_atom must be empty or have one entry per charge");
  std::vector<int> qa(nq);
  for (size_t k = 0; k < nq; ++k) {
    qa[k] = charge_atom.empty() ? static_cast<int>(k) : charge_atom[k];
    if (qa[k] < -1 || qa[k] >= natom)
      throw std::invalid_argument("bite::pnucp_gradient: charge atom index of charge " + std::to_string(k) +
                                  " outside [-1, natom)");
  }
  if (n != 0 && D == nullptr) throw std::invalid_argument("bite::pnucp_gradient: D is null");
  const size_t g = 3 * static_cast<size_t>(natom);
  if (g != 0 && out == nullptr) throw std::invalid_argument("bite::pnucp_gradient: out is null");
  check_pnucp_deriv_l(basis, "pnucp_gradient");
  const drv::WorkspaceBudget budget(opt, "bite::pnucp_gradient", [&] {
    WorkspaceArgs wa;
    wa.ndens = nq;  // the charges
    return drv::thread_need(Workload::NuclearDerivAtoms, basis, opt, wa);
  });
  std::fill(out, out + g, 0.0);
  if (ns == 0 || g == 0) return;

  const Angular ang = basis.angular();
  std::vector<ShellView> sv;
  sv.reserve(ns);
  for (size_t i = 0; i < ns; ++i) sv.push_back(basis.shell(i));
  std::vector<double> part(ns * g, 0.0);
  drv::parallel_tasks(ns, opt.nthreads, [&](size_t t, drv::ThreadState& st) {
    const size_t i = ns - 1 - t;  // largest rows first
    double* gr = part.data() + i * g;
    std::vector<double>& gq = st.blk;  // per-charge pieces of the row
    st.fit_zero(gq, 3 * nq);
    double gab_row[3] = {0, 0, 0};
    const ShellView& sa = sv[i];
    for (size_t j = 0; j <= i; ++j) {
      const ShellView& sb = sv[j];
      const size_t di = static_cast<size_t>(sa.nfunc), dj = static_cast<size_t>(sb.nfunc);
      const bool diag = i == j;
      std::vector<double>& w = st.w;
      st.fit(w, di * dj);
      bool any = false;
      for (size_t x = 0; x < di; ++x)
        for (size_t y = 0; y < dj; ++y) {
          const size_t mu = sa.offset + x, nu = sb.offset + y;
          const double v = diag ? D[mu * n + nu] : D[mu * n + nu] + D[nu * n + mu];
          w[x * dj + y] = v;
          any = any || v != 0.0;
        }
      if (!any) continue;
      double gab[2][3] = {{0, 0, 0}, {0, 0, 0}};
      kernel::pnucp_deriv_contracted(sa, sb, charges, ang, w.data(), st.ws, gab, gq.data());
      for (size_t x = 0; x < 3; ++x) {
        gab_row[x] += gab[0][x];
        gr[3 * static_cast<size_t>(sb.atom) + x] += gab[1][x];
      }
    }
    for (size_t x = 0; x < 3; ++x) gr[3 * static_cast<size_t>(sa.atom) + x] += gab_row[x];
    for (size_t k = 0; k < nq; ++k)
      if (qa[k] >= 0)
        for (size_t x = 0; x < 3; ++x) gr[3 * static_cast<size_t>(qa[k]) + x] += gq[3 * k + x];
  });
  for (size_t r = 0; r < ns; ++r)
    for (size_t e = 0; e < g; ++e) out[e] += part[r * g + e];
}

std::vector<double> pnucp_gradient(const Basis& basis, std::span<const PointCharge> charges,
                                   std::span<const double> D, std::span<const int> charge_atom,
                                   const ExecOptions& opt) {
  if (D.size() != basis.nbf() * basis.nbf())
    throw std::invalid_argument("bite::pnucp_gradient: D must have nbf^2 entries");
  int na = 0;
  for (size_t i = 0; i < basis.nshell(); ++i) {
    if (basis.shell(i).atom < 0)
      throw std::invalid_argument("bite::pnucp_gradient: shell " + std::to_string(i) +
                                  " has no atom (Shell::atom < 0)");
    na = std::max(na, basis.shell(i).atom + 1);
  }
  if (charge_atom.empty())
    na = std::max(na, static_cast<int>(charges.size()));
  else
    for (int a : charge_atom) na = std::max(na, a + 1);
  auto r = detail::result_buffer({3, static_cast<size_t>(na)});
  pnucp_gradient(basis, charges, D.data(), charge_atom, na, r.data(), opt);
  return r;
}

}  // namespace bite
