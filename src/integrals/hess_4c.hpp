// Second centre derivatives of the four-centre Coulomb integral (ab|cd) (internal header, S6 pieces 14 and 15).
//
// No new integral kernel: the derivative of a pair product is re-expanded in Hermite Gaussians on the pair centre
// (the second-derivative bra of hess_3c.hpp), and the energy kernel coulomb_4c (coulomb_4c.cpp) is linear in both
// expansions, so every second-derivative block is one coulomb_4c call on derivative views of the two pairs:
//     bra-bra  (AA, AB, BB):        coulomb_4c(ab.d2, cd.base)     R of order la + lb + lc + ld + 2
//     ket-ket  (CC, CD, DD):        coulomb_4c(ab.base, cd.d2)
//     bra-ket  (AC, AD, BC, BD):    coulomb_4c(ab.d1, cd.d1)       (the ket sign (-1)^|h'| is that of the kernel)
// with the views of make_hess_pair (kHessNeedD1: [A x,y,z | B x,y,z], kHessNeedD2: [AA | AB | BB]). Accuracy and
// limits are those of the views (hess_3c.hpp; shells l <= hess_max_l) and of coulomb_4c (la + lb + lc + ld + 2 <= 40,
// always true for l <= 8).
//
// The density-contracted driver (coulomb_4c_hessian, src/drivers/jk_hessian.cpp) uses the same blocks with ket views
// da / daa where one ket centre is enough, the rigid-shift view r2 when both pairs sit on one atom each (kHessNeedR2,
// hess_3c.hpp), and translational invariance for the fourth centre, through
// contract_coulomb_4c_hess (hess_4c_contract.cpp): all blocks of a quartet in one call, one R evaluation per
// primitive quartet, the weights taken into one pair's Hermite expansion before the other (no integral block formed).
#pragma once

#include "core/isa.hpp"
#include "integrals/hess_3c.hpp"
#include "integrals/pair_data.hpp"
#include "integrals/workspace.hpp"

namespace bite::kernel {

/// Components of the full second-derivative block of (ab|cd), out[78][a][b][c][d]: the centre pairs in the order
/// AA (6, kHessComp), AB (9, 3 x + y, x on the first centre), AC, AD (9 each), BB (6), BC, BD (9), CC (6), CD (9),
/// DD (6). kHess4cOff[X][Y] (X <= Y, centres 0..3) is the offset of a centre pair.
inline constexpr int kHess4cNcomp = 78;
enum : int {
  kH4AA = 0,
  kH4AB = 6,
  kH4AC = 15,
  kH4AD = 24,
  kH4BB = 33,
  kH4BC = 39,
  kH4BD = 48,
  kH4CC = 57,
  kH4CD = 63,
  kH4DD = 72
};
inline constexpr int kHess4cOff[4][4] = {
    {kH4AA, kH4AB, kH4AC, kH4AD}, {-1, kH4BB, kH4BC, kH4BD}, {-1, -1, kH4CC, kH4CD}, {-1, -1, -1, kH4DD}};

/// Every block of d^2 (ab|cd) computed directly (no translational invariance): reference / block form. Both pairs
/// need the views kHessNeedD1 | kHessNeedD2 (std::logic_error otherwise), same Angular. out[78][a][b][c][d].
void coulomb_4c_hess(const HessPair& ab, const HessPair& cd, double omega, Workspace& ws, double* out);

/// One block of contract_coulomb_4c_hess: component views bra (nb components, rows [cb][ab], or [ab][cb] if bra_cm)
/// of the pair ab and ket (nk components, rows [ck][cd], or [cd][ck] if ket_cm) of cd, both built from the plain pair
/// data passed with them (same primitive pairs, make_hess_pair; *_cm: kHessCompMinor), and out[nb * nk].
/// Component-minor views are the fast layout (register-tiled accumulation).
struct Hess4cBlock {
  const ShellPairData* bra = nullptr;
  int nb = 1;
  const ShellPairData* ket = nullptr;
  int nk = 1;
  double* out = nullptr;
  bool bra_cm = false, ket_cm = false;
};
inline constexpr int kMaxHess4cBlocks = 4;

/// Density-contracted second-derivative blocks of one quartet: for every block
///   out[cb * nk + ck] = sum_{ab, cd} w[ab][cd] (ab|cd)[cb ab][ck cd]
/// (the values of contract_coulomb_4c_deriv2 / contract_coulomb_4c_deriv on the same views up to rounding; no
/// primitive-quartet screening). ab, cd: the plain pair data (rows ab, cd of w); 0 <= nblk <= kMaxHess4cBlocks.
/// std::invalid_argument if a view does not match its plain pair (rows, primitive pairs) or the total L of a block
/// exceeds 40. The result depends only on the arguments (not on the thread or the workspace state).
BITE_ISA_BEGIN  // AVX2 copies in the inline namespace avx2 (core/isa.hpp)
void contract_coulomb_4c_hess(const ShellPairData& ab, const ShellPairData& cd, double omega, Workspace& ws,
                              const double* w, const Hess4cBlock* blk, int nblk);
BITE_ISA_END

}  // namespace bite::kernel
