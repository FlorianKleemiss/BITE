// bite - second derivatives with respect to nuclear (atom) coordinates: contracted nuclear Hessians, and the
// per-atom first-derivative matrices that CPHF right-hand sides need (own conventions, at the end).
// The ECP analogues, ecp_hessian and ecp_deriv_atoms, follow the same conventions and live in bite/ecp.hpp.
//
// ================================================================================================
// Conventions (shared by every Hessian helper; the first-derivative rules of derivatives.hpp, one order higher)
// ================================================================================================
// * TOTAL derivative w.r.t. ATOM positions: every function centre on atom A (Shell::atom) moves with A.
//   std::invalid_argument if a shell has atom < 0 or atom >= natom. Centre derivatives (NOT libcint's
//   electron-coordinate "ip"), bohr.
// * Weights (densities, coefficient vectors) are held fixed; they need not be symmetric: a weight matrix
//   enters as (W + W^T)/2 (the density convention of the corresponding gradient helper).
// * Result: out[(3 A + x) * 3 natom + (3 B + y)] = sum weights * d^2 X / dR_{A,x} dR_{B,y},
//   a 3 natom x 3 natom row-major matrix, OVERWRITTEN. It is exactly symmetric (every element and its
//   mirror image are the same double). Rows of atoms without centres are zero.
// * Bit-identical for every thread count (accumulation schemes: src/drivers/hessian_accum.hpp).
// * Translational invariance: sum_B out[(3 A + x) * 3 natom + 3 B + y] = 0 (to rounding) whenever every
//   centre belongs to an atom. It is also used to save work (centres on one atom cancel and are skipped).
//   Exception: multipole_hessian, whose operator origin is fixed (see there).
// * Differentiated shells must have l <= 8 (max_angular_momentum - 2); std::invalid_argument otherwise.
// * Execution: ExecOptions (drivers.hpp). opt.omega selects the operator of the Coulomb classes as everywhere
//   (0: 1/r, > 0: erf, < 0: erfc) and is validated there as everywhere (finite, |omega| <= max_abs_omega, else
//   std::invalid_argument); the one-electron classes ignore it and do not check it. opt.screening is used by
//   coulomb_3c_hessian and coulomb_4c_hessian only (see there); the other helpers compute every contribution.
// * Exponents: every exponent Basis accepts (<= max_exponent(l), bite/basis.hpp) gives finite Hessians; the
//   l + 2 of the second derivatives needs no lower limit (every pair l1, l2 <= 8 and every Hessian class was
//   finite up to 1e5 x max_exponent(l)).
// * Vector overloads: natom = 1 + the largest Shell::atom over all bases passed (nuclear_hessian: or charge
//   atom, as nuclear_gradient); std::invalid_argument for a shell with atom < 0; result 9 natom^2 doubles.
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "bite/fock.hpp"

namespace bite {

// ---- one-electron classes ----------------------------------------------------------------------------------

/// sum_mn W_mn d^2 S_mn / dR_{A,x} dR_{B,y} (W: energy-weighted density, nbf x nbf row-major).
/// S depends on the centre difference only: per shell pair on atoms a != b one Gauss-Hermite pass over the
/// twice-differentiated 1-D factors gives h = d^2/dA dA (6 components, weights contracted at once), placed as
/// H_aa += h, H_bb += h, H_ab = H_ba -= h; pairs on one atom contribute nothing.
void overlap_hessian(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> overlap_hessian(const Basis& basis, std::span<const double> W, const ExecOptions& opt = {});

/// sum_mn D_mn d^2 T_mn / dR_{A,x} dR_{B,y}; method as overlap_hessian.
void kinetic_hessian(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> kinetic_hessian(const Basis& basis, std::span<const double> D, const ExecOptions& opt = {});

/// sum_mn D_mn d^2 V_mn / dR_{A,x} dR_{B,y},  V = -sum_k q_k / |r - C_k|  (point charges, no omega): the
/// function-function, function-charge and charge-charge blocks. Charge k moves with atom charge_atom[k] (empty
/// span: atom k; -1: the charge is fixed, its rows and columns are dropped), the conventions of
/// nuclear_gradient; std::invalid_argument for a charge atom outside [-1, natom) or a size mismatch. With every
/// charge on an atom the result is translationally invariant. Per shell pair on two atoms one Hermite pass with
/// R of order la + lb + 2 per (primitive pair, charge) gives AA (all charges), AC_k and CC_k (the charge
/// derivative is a shift of the Hermite index); the B blocks follow from A + B + C_k = 0 per charge. Pairs on
/// one atom need only CC_k.
void nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                     std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});
std::vector<double> nuclear_hessian(const Basis& basis, std::span<const PointCharge> charges,
                                    std::span<const double> D, std::span<const int> charge_atom = {},
                                    const ExecOptions& opt = {});

/// sum_mn D_mn d^2 M^c_mn / dR_{A,x} dR_{B,y},  M^c = <mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu>, i + j + k = order (0..4),
/// components c in the order of multipole() (bite/drivers.hpp; order 1: x, y, z, the dipole of an electric-field
/// perturbation). The origin O is FIXED (it moves with no atom); only the function centres move. Result
/// out[c][(3 A + x) * 3 natom + 3 B + y], ncomp = (order+1)(order+2)/2 matrices of 3 natom x 3 natom, row-major,
/// OVERWRITTEN, each exactly symmetric. No translational invariance: the row sums are the origin derivative,
///   sum_B out[c][(3 A + x) 3 natom + 3 B + y] = e_y(c) sum_mn D_mn dM^(c - e_y)_mn / dR_{A,x}
/// (e_y(c): the power of y in c; c - e_y: that monomial with one y less, a component of order - 1; for the dipole
/// delta_{c y} times the overlap gradient of D). Origin: finite, else std::invalid_argument; order outside [0, 4]:
/// std::invalid_argument. Per shell pair one Gauss-Hermite pass gives the AA, BB and AB blocks of every component
/// (balanced 1-D forms, kernel::multipole_hess); pairs on one atom contribute d^2/dO^2, a lower multipole, which
/// vanishes for order <= 1 (such pairs are skipped there).
void multipole_hessian(const Basis& basis, const std::array<double, 3>& origin, int order, const double* D, int natom,
                       double* out, const ExecOptions& opt = {});
std::vector<double> multipole_hessian(const Basis& basis, const std::array<double, 3>& origin, int order,
                                      std::span<const double> D, const ExecOptions& opt = {});

// ---- Coulomb classes (RI-J terms) --------------------------------------------------------------------------

/// Hessian of the Coulomb interaction of two frozen fitted densities:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_PQ c_P c2_Q d^2 (P|Q) / dR_{A,x} dR_{B,y}      (c, c2: aux.nbf())
/// One kernel call per shell pair on two different atoms (d^2/dP dP; the PQ and QQ blocks follow from
/// translational invariance). With c2 = c it is c^T M^xy c, which enters the RI-J Hessian as -1/2 c^T M^xy c.
void coulomb_2c_hessian(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_2c_hessian(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                       const ExecOptions& opt = {});

/// General two-index weights (BITE #50): out[(3 A + x) * 3 natom + 3 B + y] = sum_PQ G_PQ d^2 (P|Q) / dR_{A,x} dR_{B,y},
/// G: aux.nbf() x aux.nbf() row-major, not required symmetric (every ordered pair P, Q counts; the pair block enters
/// as G_PQ + G_QP). With G = c c2^T (G_PQ = c_P c2_Q) the result is bit-identical to coulomb_2c_hessian(aux, c, c2)
/// (same weights, same operation order); e.g. the RI-K metric term -1/2 sum_ij d_ij^T M^xy d_ij is one call with
/// G = -1/2 sum_ij d_ij d_ij^T instead of nocc (nocc + 1) / 2 factorised calls. Method, cost, checks and
/// conventions as coulomb_2c_hessian (no screening).
void coulomb_2c_hessian_general(const Basis& aux, const double* G, int natom, double* out, const ExecOptions& opt = {});
/// G: aux.nbf()^2 doubles; natom as the other vector overloads.
std::vector<double> coulomb_2c_hessian_general(const Basis& aux, std::span<const double> G, const ExecOptions& opt = {});

/// RI-J three-index term with the density and the fit coefficients held fixed:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_{mn P} D_mn c_P d^2 (mn|P) / dR_{A,x} dR_{B,y}
/// D: orb.nbf() x orb.nbf() row-major, c: aux.nbf(); the density convention of coulomb_3c_gradient (D need not be
/// symmetric: every ordered pair m, n contributes D_mn (mn|P)^xy). orb and aux must have the same Angular type.
/// Per orbital shell pair the density is contracted into the second-derivative bra, per auxiliary shell the
/// coefficients into the ket (R of order l_m + l_n + l_P + 2); the centre pairs AA, AC, CC are computed, AB, BB,
/// BC follow from translational invariance. With c = M^-1 gamma[D] it is the term sum D c (mn|P)^xy of the RI-J
/// Hessian. Shells of both bases l <= 8; memory: per thread the contracted bra of one pair (workspace).
/// Screening (opt.screening, as coulomb_3c_gradient; Estimate is treated as Rigorous): a (pair, auxiliary shell)
/// triple is skipped when a rigorous Schwarz x density bound of its contribution is below the threshold, so each
/// skipped triple changes each element by less than the threshold (docs/implementation.md part 2, section 5.5).
/// Measured at the default 1e-14 (core-Hamiltonian density, fitted c): 19.8 % of the triples skipped on decane,
/// 49.5 % on eicosane def2-SVP / def2-universal-jkfit, max|H - H_unscreened| 1.4e-14 / 4.1e-13 (max|H| 73 / 97;
/// for eicosane the changed summation order alone gives 4.2e-13).
/// Screening::off(), enabled = false or a threshold <= 0 or infinite computes every triple; a NaN threshold (screening
/// enabled) throws std::invalid_argument.
void coulomb_3c_hessian(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom, double* out,
                        const ExecOptions& opt = {});
std::vector<double> coulomb_3c_hessian(const Basis& orb, const Basis& aux, std::span<const double> D,
                                       std::span<const double> c, const ExecOptions& opt = {});

/// General three-index weights (BITE #50):
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_{mn P} Gamma_mn^P d^2 (mn|P) / dR_{A,x} dR_{B,y},
/// e.g. the RI-K term with Gamma_mn^P = sum_ij C_mi C_nj d_ij^P, which does not factorise into D_mn c_P (as
/// coulomb_3c_hessian needs: nocc (nocc + 1) / 2 calls). Conventions of coulomb_3c_hessian: Gamma not required
/// symmetric in m, n (every ordered pair counts, the pair block enters as Gamma_mn^P + Gamma_nm^P); orb and aux of
/// one Angular type; shells l <= 8; any opt.omega. Dense form: Gamma[mu][nu][P] row-major, orb.nbf()^2 aux.nbf()
/// doubles (n^2 naux: medium systems; the callback form below needs no tensor); it makes no symmetry assumption
/// (both Gamma_mn^P and Gamma_nm^P are read) and has no symmetry flag.
/// Method: per orbital shell pair (j <= i) the pair's Gamma block over every P is gathered once and the
/// second-derivative views of the pair (A, AA, plain) are built once; per auxiliary shell one kernel call
/// (kernel::coulomb_3c_hess_general: one R evaluation, the ket gathered per auxiliary function, the weight block
/// contracted between ket and bra; AA, AC, CC; the rest by translational invariance). One call costs about 6.6
/// factorised calls ((H2O)6 def2-SVP / def2-universal-jkfit: 70 times faster than the 465 factorised calls of its
/// RI-K term at 8 threads; docs/benchmarks.md). With Gamma = D (x) c the result equals coulomb_3c_hessian to rounding
/// (not bit for bit: the factorised path contracts D at the cartesian level). Memory per thread: the pair views
/// (about 10 nherm(L + 2) x pair functions doubles per primitive pair) and one pair block of
/// nfunc(i) nfunc(j) aux.nbf() doubles; result bit-identical for every thread count.
/// Screening (opt.screening; Estimate is treated as Rigorous; docs/implementation.md part 2, section 5.5): the
/// bound of coulomb_3c_hessian with sum_r |w_r| sum_f |c_f| replaced by sum_{r, f} |W_rf| over the symmetrised
/// weight block of the triple, computed from the block itself, so each skipped triple changes each element by less
/// than the threshold for any Gamma. Screening::off(), enabled = false or a threshold <= 0 or infinite computes
/// every triple; a NaN threshold (screening enabled) throws std::invalid_argument.
void coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const double* Gamma, int natom, double* out,
                                const ExecOptions& opt = {});
/// Gamma: orb.nbf()^2 aux.nbf() doubles; natom as the other vector overloads.
std::vector<double> coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, std::span<const double> Gamma,
                                               const ExecOptions& opt = {});

/// Weight source of the callback form of coulomb_3c_hessian_general (the consumer builds Gamma on the fly, e.g.
/// from a half-transformed X[mu][j][P] = sum_i C_mi d_ij^P as one GEMM per pair: Gamma_mn^P = sum_j X[mu][j][P] C_nj).
struct Coulomb3cWeights {
  /// block(ish, jsh, buf) must write buf[x][y][P] = Gamma[offset(ish) + x][offset(jsh) + y][P] for every function
  /// x of orbital shell ish, y of jsh and every auxiliary function P: nfunc(ish) nfunc(jsh) aux.nbf() doubles,
  /// row-major (buf is not zeroed). Called once per needed ordered pair, concurrently from several threads for
  /// different pairs (must be thread-safe); an exception propagates out of coulomb_3c_hessian_general. The order of the
  /// calls, and which exception propagates if several calls throw, are unspecified.
  std::function<void(std::size_t ish, std::size_t jsh, double* buf)> block;
  /// false (default, correct for every Gamma): block is called for (ish, jsh) and (jsh, ish), and an off-diagonal
  /// pair block enters as Gamma_mn^P + Gamma_nm^P, as in the dense form. true: an opt-in speed-up (half the block
  /// calls) that the CALLER must guarantee: Gamma_mn^P = Gamma_nm^P for every m, n, P (e.g. RI-K with symmetric
  /// d_ij^P); block is then called for ish >= jsh only and an off-diagonal block enters twice. With true and a
  /// non-symmetric Gamma, 2 Gamma_mn^P (mu in ish >= jsh) replaces Gamma_mn^P + Gamma_nm^P: a wrong result, not
  /// detected.
  bool symmetric = false;
  /// Optional (empty: no pair pre-screening, block is called for every pair). With screening, bound(ish, jsh) for
  /// ish >= jsh must return an upper bound of |Gamma_mn^P| over mu in ish, nu in jsh (both orders) and every P; a
  /// pair whose rigorous bound with it is below the threshold is skipped without calling block, and the work split
  /// uses the kept pairs. A bound that is too small breaks the error guarantee.
  std::function<double(std::size_t ish, std::size_t jsh)> bound;
};
/// Callback form: as the dense form with Gamma supplied per orbital shell pair by w (see Coulomb3cWeights). The
/// triple test always uses the exact block; without w.bound every pair's block is requested. std::invalid_argument
/// if w.block is empty (and there is work).
void coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const Coulomb3cWeights& w, int natom, double* out,
                                const ExecOptions& opt = {});
std::vector<double> coulomb_3c_hessian_general(const Basis& orb, const Basis& aux, const Coulomb3cWeights& w,
                                               const ExecOptions& opt = {});

/// Low-rank weights (BITE #50 follow-up):
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_{mn P} Gamma_mn^P d^2 (mn|P) / dR_{A,x} dR_{B,y},
///   Gamma_mn^P = sum_{t < rank} a[m][t] b[n][t] c[P][t]
/// with a, b: orb.nbf() x rank and c: aux.nbf() x rank, row-major (t fastest). It is the sum of `rank` factorised
/// terms D_t (x) c_t with D_t = a_t b_t^T (what coulomb_3c_hessian takes), but costs less: for the RI-K term
/// Gamma_mn^P = sum_ij C_mi C_nj d_ij^P (d_ij = d_ji) give one t per pair i <= j, a_t = C_i, b_t = C_j, c_t = d_ij
/// (for i < j: 2 d_ij; the Hessian only sees D_t + D_t^T, so a_t b_t^T need not be symmetrised), rank = nocc
/// (nocc + 1) / 2. Result as coulomb_3c_hessian_general of the dense Gamma (to rounding, <= 1e-13 relative); Gamma
/// need not be symmetric (every ordered pair m, n counts), result [3 natom][3 natom] overwritten, exactly
/// symmetric, bit-identical for every thread count. rank 0: zero result.
/// Method, chosen from the rank (measured crossover; docs/benchmarks.md): rank 1: one coulomb_3c_hessian call;
/// rank 2..9: the driver of
/// coulomb_3c_hessian with the rank loop inside (per pair every rank's density is contracted into the bra, per
/// auxiliary shell one kernel call shares the R evaluation of all ranks; memory per thread: `rank` contracted
/// bras of one pair); larger rank: coulomb_3c_hessian_general with a callback that builds the pair block from the
/// factors (no n^2 naux tensor). The route is a function of rank only, never of the data or the thread count.
/// Screening (opt.screening; Estimate is treated as Rigorous): a triple is skipped when a rigorous bound of its
/// contribution, below the threshold, so each skipped triple changes each element by less than the threshold
/// (rank <= 9: the sum over t of the coulomb_3c_hessian bound; larger rank: that of coulomb_3c_hessian_general).
/// Screening::off(), enabled = false or a threshold <= 0 or infinite computes every triple; a NaN threshold (screening
/// enabled) throws std::invalid_argument. A NaN or inf in a, b or c switches the screening off for the call (it
/// reaches the result as with Screening::off()).
void coulomb_3c_hessian_lowrank(const Basis& orb, const Basis& aux, const double* a, const double* b, const double* c,
                                std::size_t rank, int natom, double* out, const ExecOptions& opt = {});
/// a, b: orb.nbf() rank doubles, c: aux.nbf() rank doubles; natom as the other vector overloads.
std::vector<double> coulomb_3c_hessian_lowrank(const Basis& orb, const Basis& aux, std::span<const double> a,
                                               std::span<const double> b, std::span<const double> c, std::size_t rank,
                                               const ExecOptions& opt = {});

// ---- Coulomb classes (exact four-centre J/K terms) -----------------------------------------------------------

/// Second derivative of the J- and K-type four-centre energies of coulomb_4c_gradient (bite/derivatives.hpp) at
/// fixed densities:
///   out[(3 A + x) * 3 natom + 3 B + y] = sum_t sum_{mu nu la si} d^2 (mu nu|la si) / dR_{A,x} dR_{B,y}
///                          ( cj[t] Da[t][mu][nu] Db[t][la][si] + ck[t] Da[t][mu][la] Db[t][nu][si] )
/// Arguments and density conventions exactly as coulomb_4c_gradient: Da, Db nterm x nbf x nbf row-major, both
/// symmetrised ((D + D^T)/2); cj, ck nterm weights (nullptr = all zero); e.g. the RHF two-electron term is one term
/// Da = Db = D, cj = 1/2, ck = -1/4; a range-separated exchange part is a second call with opt.omega. Hessian
/// conventions as above (shells l <= 8, atoms in [0, natom)).
/// Method: unique shell quartets (8-fold symmetry) with the image-averaged weights of the gradient; per quartet the
/// energy kernel on second-derivative pair views (AA, AB, BB; AC, BC; CC: 45 of the 78 components), the fourth
/// centre by translational invariance, one kernel call when the bra or the ket pair sits on one atom, none when all
/// four shells do. Memory: the derivative views of every shell pair (about 27 nherm(L + 2) + 9 nherm(L + 1) doubles
/// per primitive pair and function pair, against 12 nherm(L + 1) of the gradient's views), held for the call if they
/// fit in opt.buffer_bytes (default 4 GiB); otherwise built within that cap in phases over blocks of ket pairs, the
/// bra views once per phase (slower; at least one tile of 32 ket pairs and one bra pair are always held). The result
/// is bit-identical for every buffer_bytes and thread count.
/// Screening (opt.screening, as coulomb_4c_gradient; Estimate is treated as Rigorous): a quartet is skipped when a
/// rigorous bound of its contribution to any element, 4 f max(Qdd_ab Q_cd, Qd_ab Qd_cd, Q_ab Qdd_cd) sum |Wavg| (Q:
/// exact Schwarz factor of the pair; Qd, Qdd: Gaussian-envelope bounds of its first / second derivatives), is below
/// the threshold, so each skipped quartet changes each element by less than the threshold (docs/implementation.md
/// part 2, section 5.6). Screening::off(), enabled = false or a threshold <= 0 or infinite computes every quartet; a
/// NaN threshold throws std::invalid_argument.
void coulomb_4c_hessian(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                        const double* ck, int natom, double* out, const ExecOptions& opt = {});
/// nterm = Da.size() / nbf^2; Db the same size; cj, ck empty (all zero) or nterm entries; natom as the other vector
/// overloads (1 + the largest Shell::atom).
std::vector<double> coulomb_4c_hessian(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                       std::span<const double> cj, std::span<const double> ck,
                                       const ExecOptions& opt = {});

// ---- per-atom first-derivative MATRICES for CPHF right-hand sides --------------------------------------------
// No weights, no natom; one matrix per listed atom and direction. The Hessian conventions above do not apply
// (first derivatives: shells l <= 9, max_angular_momentum - 1).

/// out[k][x][mu][nu] = d V_mn / dR_{atoms[k], x},  V = -sum_c q_c / |r - C_c|  (point charges, no omega),
/// total derivative: the functions on the atom (Shell::atom) AND the charges on it (charge_atom[c], empty span:
/// atom c, -1: fixed) move, i.e. the operator-centre term is included. Result 3 atoms.size() nbf^2 doubles,
/// [atoms.size()][3][nbf][nbf] row-major, OVERWRITTEN, exactly symmetric in mu, nu. atoms: any non-negative atom
/// indices, any order, repeats allowed (an atom with neither shells nor charges gives zero matrices); the caller
/// batches atoms to bound memory. sum_mn D_mn out[k][x] = nuclear_gradient(b, q, D, charge_atom)[3 atoms[k] + x];
/// sum over every atom of out[.][x] = -(sum over the fixed charges of dV/dC_x), zero when every charge is on an
/// atom. std::invalid_argument for a shell with atom < 0 or l > 9, a negative entry of atoms, a charge atom below
/// -1, a charge_atom size mismatch or a null out (with atoms and nbf > 0).
/// Method: per shell pair one Hermite pass (R of order la + lb + 1 per primitive pair and charge) gives dV/dA over
/// all charges and, by a shift of the Hermite index, the summed charge derivative of the charges on each listed
/// atom; dV/dB follows from A + B + sum_c C_c = 0. Each output element is written by exactly one shell pair (no
/// reduction): bit-identical for every thread count, and independent of which other atoms are listed.
void nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges, std::span<const int> charge_atom,
                         std::span<const int> atoms, double* out, const ExecOptions& opt = {});
std::vector<double> nuclear_deriv_atoms(const Basis& basis, std::span<const PointCharge> charges,
                                        std::span<const int> charge_atom, std::span<const int> atoms,
                                        const ExecOptions& opt = {});

/// out[k][x][c][mu][nu] = d M^c_mn / dR_{atoms[k], x},  M^c = <mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu> (components c and
/// order 0..4 as multipole(), bite/drivers.hpp), total derivative with the functions on the atom (Shell::atom)
/// moving and the origin O FIXED. Result 3 ncomp atoms.size() nbf^2 doubles, [atoms.size()][3][ncomp][nbf][nbf]
/// row-major, OVERWRITTEN, exactly symmetric in mu, nu. atoms: any non-negative atom indices, any order, repeats
/// allowed (an atom without shells gives zero matrices); the caller batches atoms to bound memory.
/// sum_mn D_mn out[k][x][c] is the gradient of sum D M^c; the sum over every atom of out[.][x][c] is the origin term
/// -dM^c/dO_x = e_x(c) M^(c - e_x) (dipole: delta_{c x} S). std::invalid_argument for a shell with atom < 0 or
/// l > 9, a negative entry of atoms, order outside [0, 4], a non-finite origin or a null out (with atoms and
/// nbf > 0). Method: per shell pair with a shell on a listed atom one kernel call (the multipole_deriv kernel) gives
/// dA and dB; each output element is written by exactly one shell pair (no reduction): bit-identical for every
/// thread count, and independent of which other atoms are listed.
void multipole_deriv_atoms(const Basis& basis, const std::array<double, 3>& origin, int order,
                           std::span<const int> atoms, double* out, const ExecOptions& opt = {});
std::vector<double> multipole_deriv_atoms(const Basis& basis, const std::array<double, 3>& origin, int order,
                                          std::span<const int> atoms, const ExecOptions& opt = {});
/// Per-atom derivative Coulomb and exchange matrices of the four-centre integrals at fixed densities (CPHF right-hand
/// sides and derivative Fock matrices of an exact-integral Hessian; the matrix form of coulomb_4c_gradient):
///   J[d][k][x][mu][nu] = sum_{la si} D[d]_{la si} d(mu nu|la si) / dR_{atoms[k], x}
///   K[d][k][x][mu][nu] = sum_{la si} D[d]_{la si} d(mu la|nu si) / dR_{atoms[k], x}
/// (J, K of build_jk, bite/fock.hpp, differentiated), the total derivative with every function centre on the atom
/// (Shell::atom) moving. D: ndens x nbf x nbf row-major, symmetrised ((D + D^T)/2: exact for J; for K as build_jk
/// without nonsymmetric_k, which is not used here). J or K may be null (not computed); each non-null output receives
/// ndens * atoms.size() * 3 * nbf^2 doubles, [ndens][atoms.size()][3][nbf][nbf], OVERWRITTEN, exactly symmetric in mu,
/// nu. atoms: any non-negative atom indices, any order, repeats allowed (an atom without shells gives zero matrices);
/// the matrices of an atom agree for every list to rounding (the list changes only the summation order, through the
/// chunking; screening decisions do not depend on it), so the caller batches atoms to bound memory.
/// Relations: sum_mn D'_mn J[d][k][x]_mn = coulomb_4c_gradient(orb, D', D[d], cj = 1, no ck)[3 atoms[k] + x] and the
/// same with K and ck = 1; sum over every atom of J[d][.][x] (K) = 0 (translational invariance) to rounding.
/// UKS: D = {Dalpha, Dbeta}, J[Dtot] = J[0] + J[1]; a range-separated exchange part is a second call with opt.omega.
/// Differentiated shells l <= 9 (max_angular_momentum - 1). std::invalid_argument for a shell with atom < 0 or l > 9,
/// a negative entry of atoms, or a null D (with ndens, nbf and atoms non-empty).
/// Method: unique shell quartets (8-fold symmetry; the total atom derivative has the symmetry of the integral), per
/// quartet only the centre derivatives that the listed atoms need, by translational invariance where cheaper (all
/// atoms: two kernel calls, one when the bra or the ket pair sits on one atom, none for one atom; a subset often one
/// single-centre call), digested per listed atom as build_jk digests the integrals. Derivative pair data of every
/// shell pair are held for the call (those of coulomb_4c_gradient).
/// Screening (opt.screening; Estimate is treated as Rigorous): a quartet is skipped when a rigorous bound of its
/// contribution to any element of any requested matrix, 2 max(Qd_ab Q_cd, Q_ab Qd_cd) times 2 (S_ab + S_cd) [J] plus
/// c (S_ac + S_ad + S_bc + S_bd) [K] (Q, Qd: exact Schwarz factors of the pair and of its derivative view; S: sum of
/// |D| over the shell block, largest over the densities; c = 2 if the bra and ket pairs share a shell, else 1), is
/// below the threshold, so each skipped quartet changes each element of J and of K by less than the threshold. Screening::off(), enabled = false or a threshold <= 0 or infinite computes
/// every quartet (a NaN threshold throws).
/// Memory and reproducibility: one reduction buffer of 8 nmat * U * 3 nbf^2 bytes (nmat = ndens per requested matrix,
/// U = distinct listed atoms) for the whole call, plus per-chunk accumulation buffers of the same size, at most
/// max(1, opt.buffer_bytes / that) alive at a time (measured peak about window + 1.26 buffers with the pair data;
/// buffer_bytes = 0: twice the output beside it), folded in chunk order (per stripe, in parallel): bit-identical for
/// every thread count and every buffer_bytes; fewer buffers than threads idle some threads. Under
/// ExecOptions::workspace_bytes_max (Workload::Coulomb4cDerivJK) the window is what the cap leaves beyond the estimate,
/// at least one buffer (again no bit changes) and the threads are cut as for the other covered drivers.
void coulomb_4c_deriv_jk(const Basis& orb, std::size_t ndens, const double* D, std::span<const int> atoms, double* J,
                         double* K, const ExecOptions& opt = {});
/// ndens = D.size() / nbf^2 (must divide exactly); J / K empty if not requested.
JKResult coulomb_4c_deriv_jk(const Basis& orb, std::span<const double> D, std::span<const int> atoms,
                             bool want_j = true, bool want_k = true, const ExecOptions& opt = {});

}  // namespace bite
