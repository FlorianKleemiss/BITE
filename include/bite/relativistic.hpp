// bite - integrals for relativistic (spin-free X2C-1e) Hamiltonians.
//
//   W[mu][nu] = sum_{x,y,z} < d chi_mu/dx | V | d chi_nu/dx >,   V(r) = - sum_C q_C / |r - R_C|
//
// i.e. (p . V p) with p = -i nabla, the potential, sign and point charges being those of nuclear()
// (so W is the libcint integral int1e_pnucp; see the accuracy note below). Derivatives are with respect
// to the electron coordinate; since both functions are differentiated, the sign convention cancels.
// Output layout [mu][nu], nbf^2 doubles, row-major; W is EXACTLY symmetric (mirror elements are
// bit-identical). Spherical and cartesian bases, any Normalization, general contractions: the functions
// are those of the Basis, exactly as in nuclear().
//
// ALGORITHM. For a cartesian primitive x^i y^j z^k exp(-a r^2),
//   d/dx = i x^(i-1) y^j z^k exp(-a r^2) - 2a x^(i+1) y^j z^k exp(-a r^2),
// so the 1-D Hermite expansion of d_x G_i d_x G_j is a combination of the E coefficients of the pair
// (i+-1, j+-1). Per shell pair and primitive pair one fused kernel (src/integrals/pnucp_kernel.cpp) builds
// one E table up to (la+1, lb+1), the derivative tables from it, and one Hermite R table up to
// la+lb+2 summed over the charges (as nuclear()); no auxiliary l+-1 shells or matrices are formed.
// The contraction is factorised: the z sums depend only on the z powers (ka, kb) and are shared by
// every cartesian pair with those powers; the y and x sums follow per pair. Shell pairs up to
// (la, lb) = (3, 3) run in their own compiled copies with fixed loop bounds, higher l in a generic loop.
// Shell pairs are threaded (ExecOptions::nthreads); the result is bit-identical for every thread count.
// Accuracy (2026-12-11): against the previous four-block path at most 7.8e-14 of sqrt(|W_ii W_jj|)
// for l <= 9 on both shells, spherical and cartesian; against libcint int1e_pnucp 1e-10 of the largest
// element up to la + lb = 8 (beyond that libcint's own nuclear integrals limit the comparison).
//
// LIMITS. Shells with l > 9 need l = 11 intermediates, which the library does not have:
// std::invalid_argument is thrown (the message names the shell). Point charges only (no finite
// nuclei). Memory: per thread a workspace of O((la+lb+3)^3) doubles; no matrix beyond the output.
// Other exceptions: std::bad_alloc; std::invalid_argument for a null `out` with a non-empty tensor.
//
// FIRST DERIVATIVES (BITE #45, for analytic spin-free X2C-1e gradients). Total derivatives with respect to atom
// positions, with the conventions of nuclear_deriv_atoms / nuclear_gradient (bite/hessians.hpp,
// bite/derivatives.hpp): the functions of atom A (Shell::atom) AND the charges on it (charge_atom[c]; empty span:
// charge c on atom c; -1: fixed) move, so the operator-centre term is included. Centre derivatives (d/dA, not the
// electron gradient): bite dW/dA_mu = - libcint int1e_ippnucp (verified in tests/ref/test_pnucp_deriv.cpp).
//   pnucp_deriv_atoms(b, q, qatom, atoms)   out[k][x][mu][nu] = dW_mn / dR_{atoms[k], x}, the CPHF / per-perturbation
//                                           form (pyscf x2c/sfx2c1e_grad.py builds h1 per atom from these);
//   pnucp_gradient(b, q, D, qatom)          out[A][x] = sum_mn D_mn dW_mn / dR_{A, x}, the density-contracted form
//                                           (an adjoint / Lagrangian X2C gradient contracts dW with one matrix).
// Method: d/dA_x of a primitive is 2 alpha G_{i+1} - i G_{i-1} and commutes with the electron derivatives inside W,
// so dW/dA is a combination of the fused pnucp kernel's primitive blocks of the shells la + 1 and la - 1 (one
// charge-summed R table of order la + lb + 3); the charge derivative is the same kernel on the R table shifted by
// one Hermite index (d/dC_x R_tuv = -R_{t+1,u,v}); dW/dB = -(dW/dA + sum_c dW/dC_c) (translational invariance).
// pnucp_gradient contracts the density into one Hermite vector per primitive pair (no derivative block is formed).
// Shells l <= 8 (the A derivative needs the l + 1 shell); point charges only; results bit-identical for every
// thread count; opt.omega and opt.screening are not used.
#pragma once

#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// W[mu][nu] = sum_x <d_x mu| V_nuc |d_x nu>, nbf^2 doubles, exactly symmetric (see above).
void pnucp(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
std::vector<double> pnucp(const Basis& basis, std::span<const PointCharge> charges, const ExecOptions& opt = {});

/// out[k][x][mu][nu] = dW_mn / dR_{atoms[k], x}, total derivative (functions on the atom through Shell::atom AND the
/// charges on it through charge_atom: empty span = charge c on atom c, -1 = fixed). Result 3 atoms.size() nbf^2
/// doubles, [atoms.size()][3][nbf][nbf] row-major, OVERWRITTEN, exactly symmetric in mu, nu. atoms: any non-negative
/// atom indices, any order, repeats allowed (an atom with neither shells nor charges gives zero matrices); each
/// matrix depends only on its atom, so the caller batches atoms to bound memory. sum_mn D_mn out[k][x] =
/// pnucp_gradient(b, q, D, charge_atom)[3 atoms[k] + x]; the sum over every atom vanishes when every charge is on an
/// atom. std::invalid_argument for a shell with atom < 0 or l > 8, a negative entry of atoms, a charge atom below -1,
/// a charge_atom size mismatch or a null out (with atoms and nbf > 0). Same argument rules as nuclear_deriv_atoms.
void pnucp_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges, std::span<const int> charge_atom,
                       std::span<const int> atoms, double* out, const ExecOptions& opt = {});
std::vector<double> pnucp_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges,
                                      std::span<const int> charge_atom, std::span<const int> atoms,
                                      const ExecOptions& opt = {});

/// out[A][x] = sum_mn D_mn dW_mn / dR_{A, x} (3 natom doubles, overwritten), function-centre and charge-position
/// parts; charge k moves with atom charge_atom[k] (empty: atom k; -1: dropped). D (nbf^2, row-major) need not be
/// symmetric (only its symmetric part contributes, W being symmetric). Argument rules of nuclear_gradient:
/// std::invalid_argument for natom < 0, a shell with atom < 0 or >= natom, a charge atom outside [-1, natom), a
/// charge_atom size mismatch, a null D or out, a shell with l > 8. The vector overload uses natom = 1 + the largest
/// shell or charge atom (D.size() must be nbf^2).
void pnucp_gradient(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                    std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> pnucp_gradient(const Basis& basis, std::span<const PointCharge> charges,
                                   std::span<const double> D, std::span<const int> charge_atom = {},
                                   const ExecOptions& opt = {});

}  // namespace bite
