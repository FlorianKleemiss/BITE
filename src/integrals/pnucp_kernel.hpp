// Fused pnucp shell-pair kernel: W_ab = sum_{d=x,y,z} <d_d a| V |d_d b>, V = -sum_C q_C / |r - R_C|
// (libcint int1e_pnucp; driver: drivers/pnucp.cpp). Internal header.
#pragma once

#include <span>

#include "integrals/kernels.hpp"

namespace bite::kernel {

/// Block of shells a, b (l <= 9 each), layout and Angular as kernel::nuclear. One E table (la+1, lb+1) and one
/// charge-summed Hermite R table (L = la+lb+2) per primitive pair; the derivatives act through the E coefficients.
/// A zero output stride selects a packed block.
void pnucp_pair(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang, Workspace& ws,
                double* out, std::size_t stride = 0);

/// Largest l of a differentiated shell (pnucp_deriv_blocks / pnucp_deriv_contracted): the A derivative needs the
/// l + 1 shell, i.e. E tables up to l + 2 and R of order la + lb + 3.
inline constexpr int pnucp_deriv_max_l = max_angular_momentum - 2;

/// First-derivative BLOCKS of W for one shell pair (l <= pnucp_deriv_max_l each), packed [a][b] blocks in the
/// Angular `ang` (as pnucp_pair with stride 0):
///   dA[x][r]         = dW[r] / dA_x, W of ALL charges                                         [3][nrows]
///   dC[(3 g + x)][r] = sum_{c: group[c] == g} dW[r] / dC_{c,x},  g < ngroup                  [ngroup (+ 1)][3][nrows]
///   with_all: one more block g = ngroup, the sum over EVERY charge.
/// group[c] in [0, ngroup) or -1 (no group); zero charges are skipped. OVERWRITTEN. Without with_all dA is zero and
/// only the charges in groups are evaluated. Translational invariance: dW/dB = -(dA + dC[all]). A block depends only
/// on the charges of its group (same doubles whatever the other groups are).
void pnucp_deriv_blocks(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, const int* group,
                        int ngroup, bool with_all, Angular ang, Workspace& ws, double* dA, double* dC);

/// Density-contracted first derivatives of W for one shell pair, w: [a.nfunc][b.nfunc] weights in the Angular ang:
///   gAB[0|1][x] += sum_r w[r] dW[r] / d(A|B)_x,   gq[3 c + x] += sum_r w[r] dW[r] / dC_{c,x}  (every charge c of q)
/// No block is formed: the weights are contracted into one Hermite vector per primitive pair.
void pnucp_deriv_contracted(const ShellView& a, const ShellView& b, std::span<const PointCharge> q, Angular ang,
                            const double* w, Workspace& ws, double gAB[2][3], double* gq);

}  // namespace bite::kernel
