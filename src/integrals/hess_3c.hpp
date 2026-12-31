// Second centre derivatives of the three-centre Coulomb integral (ab|c) (internal header, S6 pieces 3 and 4).
//
// ============================================================================================
// Second-derivative bra (piece 3)
// ============================================================================================
// For every stored primitive pair k of the ordinary pair data and every output function pair row, the
// derivatives of the product a b are re-expanded in Hermite Gaussians on P_k (as the first-derivative bra of
// deriv_kernels.hpp, one order higher):
//     d^2/dX_x dY_y (a b)_row = sum_{h in box(L + 2)} E^{XY}[k][h][comp * nrows + row] Lambda_h(r; p_k, P_k)
// from the 1-D Hermite tables of (la + 2, lb + 2) and the 1-D rules (f_i = x_A^i e^{-a x_A^2}, d/dA f_i =
// 2a f_{i+1} - i f_{i-1}):
//     A:  2a E^{i+1,j} - i E^{i-1,j}                     B: likewise on j with b
//     AA: 4a^2 E^{i+2,j} - 2a (2i+1) E^{i,j} + i(i-1) E^{i-2,j}          BB: likewise
//     AB: 4ab E^{i+1,j+1} - 2a j E^{i+1,j-1} - 2b i E^{i-1,j+1} + ij E^{i-1,j-1}
// These are the rules for exponents of similar size. Above an exponent ratio of 16 the factors of the tight side are
// formed from the diffuse centre instead, where nothing cancels (W52 Q47; rules in hess_bra.cpp, fill_tables).
// A component xy (x != y) is the product of two first-derivative factors; xx uses the second-derivative
// factor of direction x. Contraction coefficients and cart->sph are folded in as in ShellPairData::E.
// The ket centre needs no new bra: d/dC is a shift of the Hermite index (minus sign, see deriv_kernels.hpp),
// so d^2/dA dC uses E^A with one shift and d^2/dC dC the plain E with two shifts, all against one R
// evaluation of order la + lb + 2 + lc.
// The 1-D factors are summed per (cartesian pair, component) directly into the Hermite box (no index plans):
// the build costs the number of non-zero products and needs no cache, at every l <= hess_max_l.
//
// ============================================================================================
// Contracted form (piece 4, RI-J Hessian)
// ============================================================================================
// sum_rows w[row] E^{..}[k][h][row] is formed BEFORE the Hermite step: w is transformed to cartesian
// components once per (pair, contraction pair) and weighted by the coefficients per primitive pair, then the
// 1-D factor products are summed into DE (box(L)), DEA (box(L+1) x 3) and DEAA (box(L+2) x 6). The ket is
// contracted with its coefficient vector before the gather, so a (pair, aux shell) costs one R box of
// order L + 2 + lc per primitive pair and three short dot products. Only AA, AC and CC are formed; the
// other blocks follow from translational invariance (dB = -(dA + dC)).
#pragma once

#include "integrals/hess_2c.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Views of make_hess_pair (bits).
enum : unsigned {
  kHessNeedA = 1u,   ///< da: first derivative w.r.t. A, L + 1, rows [x][row]
  kHessNeedB = 2u,   ///< db
  kHessNeedAA = 4u,  ///< daa: L + 2, rows [comp][row], comp in kHessComp order (6)
  kHessNeedAB = 8u,  ///< dab: L + 2, rows [3 x + y][row] (x on A, y on B; 9)
  kHessNeedBB = 16u, ///< dbb: L + 2, 6 components as daa
  kHessNeedAll = 31u,  ///< the five views above (coulomb_3c_hess)
  kHessNeedD1 = 32u,   ///< d1: L + 1, rows [A x, y, z | B x, y, z][row] (6; four-centre class, hess_4c.hpp)
  kHessNeedD2 = 64u,   ///< d2: L + 2, rows [AA (6, kHessComp) | AB (9, 3 x + y) | BB (6)][row] (21; hess_4c.hpp)
  /// layout flag, not a view: every derivative view with component-minor rows [row][comp] instead of
  /// [comp][row] (HessPair::comp_minor; read only by contract_coulomb_4c_hess, which is told per view)
  kHessCompMinor = 128u,
  /// r2: second derivative under a rigid shift of BOTH centres, (d/dA + d/dB)_x (d/dA + d/dB)_y = AA + AB + BA + BB,
  /// L + 2, 6 components (kHessComp) laid out as daa. Shifting both centres by d moves P by d and leaves E unchanged,
  /// so the view is the plain E with the Hermite index raised by e_x + e_y: copied, no arithmetic. For a pair on one
  /// atom (coulomb_4c_hessian) it replaces AA + 2 AB + BB, whose O(mu) terms (mu = ab/p) cancel only in exact
  /// arithmetic (relative rounding ~ eps x the largest exponent, W52 Q36).
  kHessNeedR2 = 256u
};

/// Second-derivative pair: ordinary pair data (with E) and the requested derivative views (Eu / wc / E1 null).
struct HessPair {
  Angular ang = Angular::Spherical;
  unsigned built = 0;
  ShellPairData base{};
  ShellPairData da{}, db{}, daa{}, dab{}, dbb{};
  ShellPairData d1{}, d2{};
  ShellPairData r2{};  ///< kHessNeedR2
  ShellView a{}, b{};
  bool comp_minor = false;  ///< derivative views built with kHessCompMinor (rows [row][comp])
};
/// Arrays live in ws (lifetime rules of ShellPairData). Both shells must have l <= hess_max_l
/// (std::invalid_argument otherwise). Memory per view: nprim x nherm(L + order) x round4(ncomp x nrows) doubles
/// plus one primitive pair's cartesian block as scratch: meant for blocks, not for the contracted path.
HessPair make_hess_pair(const ShellView& a, const ShellView& b, Angular ang, unsigned need, Workspace& ws);

/// Components of the full second-derivative block of (ab|c), out[45][a][b][c]: the centre pairs in the order
/// AA (6, kHessComp), AB (9, 3 x + y), AC (9), BB (6), BC (9), CC (6); offsets below.
inline constexpr int kHess3cNcomp = 45;
enum : int { kH3AA = 0, kH3AB = 6, kH3AC = 15, kH3BB = 24, kH3BC = 30, kH3CC = 39 };

/// Every block of d^2 (ab|c) computed directly (no translational invariance): reference / block form. The pair
/// needs all views (kHessNeedAll); c: one-centre data, same Angular. out[45][a][b][c].
void coulomb_3c_hess(const HessPair& ab, const ShellPairData& c, double omega, Workspace& ws, double* out);

/// Density-contracted second-derivative bra of one pair (see header):
///   DE[k][h]       = sum_r w[r] E[k][h][r]              h in box(L)
///   DEA[k][h][x]   = sum_r w[r] E^A[k][h][x nrows + r]  h in box(L + 1)
///   DEAA[k][h][e]  = sum_r w[r] E^AA[k][h][e nrows + r] h in box(L + 2), e in kHessComp order
struct ContractedHessBra {
  const ShellPairData* base = nullptr;
  const double* DE = nullptr;
  const double* DEA = nullptr;
  const double* DEAA = nullptr;
  const double* DEBB = nullptr;  ///< as DEAA for B (contract_hess_bra with need_bb), else null
};
/// base: make_shell_pair_data(a, b, ...) (E not needed); w: [base.nrows] weights in its row order. Arrays in ws.
/// need_bb: also DEBB. A copy of the result with DEAA = DEBB makes the contracted kernels return d^2 / dB^2 as aa.
ContractedHessBra contract_hess_bra(const ShellPairData& base, const ShellView& a, const ShellView& b, const double* w,
                                    Workspace& ws, bool need_bb = false);
/// Adds sum_{r, f} w[r] cvec[f] d^2 (ab|c)[r][f] for the centre pairs AA (aa[6], kHessComp), AC (ac[3 x + y], x on A,
/// y on C) and CC (cc[6]). cvec: [ncontr x nf] of c.
void coulomb_3c_hess_contracted(const ContractedHessBra& cb, const ShellPairData& c, const double* cvec, double omega,
                                Workspace& ws, double aa[6], double ac[9], double cc[6]);

/// Sum of nrank contracted terms with ONE R evaluation per bra primitive pair: adds
/// sum_t sum_{r, f} w_t[r] cvecs[t][f] d^2 (ab|c)[r][f] for AA, AC, CC, where cbs[t] = contract_hess_bra(base, a, b,
/// w_t, ...) of the SAME base (pair data) for every t and cvecs[t] is [ncontr x nf] of c. Ranks whose ket groups are
/// all zero are skipped. Equals nrank coulomb_3c_hess_contracted calls up to the summation order (coulomb_3c_hessian_lowrank).
void coulomb_3c_hess_contracted_multi(const ContractedHessBra* cbs, int nrank, const ShellPairData& c,
                                      const double* const* cvecs, double omega, Workspace& ws, double aa[6],
                                      double ac[9], double cc[6]);

/// General-weight form (coulomb_3c_hessian_general, BITE #50): adds sum_{r, col} G[col][r] d^2 (ab|c)[r][col] for the
/// centre pairs AA (aa[6]), AC (ac[3 x + y]) and CC (cc[6]) as coulomb_3c_hess_contracted, with a weight that need not
/// factorise into a pair part and a ket part. ab: make_hess_pair with at least kHessNeedA | kHessNeedAA (and the base
/// E); c: one-centre data, same Angular; G: [ncol][nr], ncol = c.ncontr_a * c.nfa (the ket functions in shell
/// order), nr = ab.base.nrows (pair rows in E order). Per bra primitive pair one R evaluation of order L + 2 + lc, the
/// ket gather per column into W2[col][h] (h in box(L + 2)), V[h][r] = sum_col G[col][r] W2[col][h], then
///   AA_e = E^AA_e . V,   AC_xy = -E^A_x . V[h + e_y],   CC_e = E . V[h + e_x + e_y]   (sums over h and r).
void coulomb_3c_hess_general(const HessPair& ab, const ShellPairData& c, const double* G, double omega, Workspace& ws,
                             double aa[6], double ac[9], double cc[6]);

}  // namespace bite::kernel
