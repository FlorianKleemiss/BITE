// bite - first derivatives with respect to nuclear (function-centre) coordinates.
// Second derivatives (contracted nuclear Hessians): bite/hessians.hpp.
//
// ================================================================================================
// SIGN CONVENTION (read this first)
// ================================================================================================
// Every function here returns derivatives with respect to CENTRE coordinates, d/dA_x, d/dA_y, d/dA_z,
// where A is the centre of a basis function (or the position of a point charge). libcint's "ip"
// integrals (int1e_ipovlp, int2e_ip1, int3c2e_ip1, ...) instead apply the ELECTRON-coordinate gradient
// nabla_r to the first function, which is MINUS the centre derivative:
//     bite d/dA  =  - libcint ip.
// (Verified against libcint in tests/ref/test_deriv_*.cpp.) The nuclear gradient of an energy
// E = sum D_mn X_mn is  dE/dR_atom = sum_mn D_mn dX_mn/dR_atom  with these derivatives directly.
//
// ================================================================================================
// Layouts
// ================================================================================================
// Row-major, last index fastest; derivative components first as [centre][xyz], then operator components,
// then function indices (block extents dim(s) = ncontr*(2l+1) or ncontr*(l+1)(l+2)/2, see engine.hpp).
//
// DerivEngine (one shell block):
//   overlap(a,b), kinetic(a,b), nuclear(a,b,q), coulomb(a,b)   [2][3][a][b]         centres A, B
//   nuclear_all(a,b,q)                                          [2+nq][3][a][b]      A, B, charge 0..nq-1
//   multipole(a,b,O,order)                                      [2][3][ncomp][a][b]  A, B
//   coulomb(a,b,c), overlap_3c(a,b,c)                           [3][3][a][b][c]      A, B, C
//   coulomb(a,b,c,d)                                            [4][3][a][b][c][d]   A, B, C, D
// All centres are returned; translational invariance (sum over centres = 0 for overlap, kinetic, Coulomb,
// three-centre overlap; A + B + sum of charges = 0 for nuclear_all) is used internally to save one centre
// of work when that is safe. Multipoles: the origin derivative is -(A + B) (not returned). nuclear(a,b,q)
// returns only the function-centre part (cheaper than nuclear_all).
//
// Whole-tensor drivers, "ip1" form = derivative w.r.t. the centre of the FIRST function index only
// (n = nbf of the basis, naux = nbf of the auxiliary basis; doubles written):
//   overlap_deriv(b), kinetic_deriv(b)            [3][mu][nu]               3 n^2       d/dA_mu
//   nuclear_deriv(b, q)                           [3][mu][nu]               3 n^2       d/dA_mu (function part)
//   multipole_deriv(b, O, order)                  [3][comp][mu][nu]         3 ncomp n^2 d/dA_mu
//   nuclear_charge_deriv(b, q, D)                 [ncharge][3]              sum_mn D_mn dV_mn/dC_k
//   coulomb_2c_deriv(aux)                         [3][P][Q]                 3 naux^2    d/dA_P
//   coulomb_3c_deriv_orb(orb, aux)                [3][mu][nu][P]            3 n^2 naux  d/dA_mu
//   coulomb_3c_deriv_aux(orb, aux)                [3][mu][nu][P]            3 n^2 naux  d/dA_P
//   overlap_3c_deriv_orb / overlap_3c_deriv_aux   as coulomb_3c_*
//   coulomb_4c_deriv(orb)                         [3][mu][nu][lam][sig]     3 n^4       d/dA_mu
//                                                 (memory 24 n^4 bytes: n = 100 -> 2.4 GB; small systems only)
// The derivative w.r.t. the second function index follows from the first by symmetry, e.g. for the overlap
// dS_mn/dB_nu = (dS/dA)[x][nu][mu]; the full nuclear gradient of a contracted quantity is provided by the
// gradient helpers below.
//
// Density-contracted gradient helpers, result [natom][3] (dE/dR_atom), atoms from Shell::atom
// (std::invalid_argument if any shell has atom < 0); vector overloads use natom = 1 + max atom index,
// pointer overloads take natom (> every atom index used):
//   overlap_gradient(b, W)              sum_mn W_mn dS_mn          (W: energy-weighted density, n x n)
//   kinetic_gradient(b, D)              sum_mn D_mn dT_mn
//   nuclear_gradient(b, q, D, qatom)    sum_mn D_mn dV_mn, function-centre AND charge-position parts; the
//                                       derivative w.r.t. charge k goes to atom qatom[k] (-1: dropped, e.g.
//                                       fixed external charges). Empty qatom: charge k belongs to atom k.
//   coulomb_3c_gradient(orb, aux, D, c) sum_mnP D_mn c_P d(mn|P)   (RI-J term; c: naux)
//   coulomb_2c_gradient(aux, c, c2)     sum_PQ c_P c2_Q d(P|Q)
// D / W / matrices need not be symmetric (both triangles are used as given).
//
// Execution: ExecOptions (drivers.hpp). The Coulomb classes use opt.omega (0: 1/r, > 0 erf, < 0 erfc).
// Results are bit-identical for every thread count. Differentiated shells must have l <= 9
// (max_angular_momentum - 1); std::invalid_argument otherwise.
//
// Method:
//  * Coulomb classes ((P|Q), (ab|P), (ab|cd)) and the nuclear-attraction gradient helpers: Hermite method.
//    One-centre (auxiliary) functions are solid-harmonic Hermite expansions whose centre derivative is a
//    shift of the Hermite index; orbital pairs get a "derivative bra" (Hermite expansion of d/dA (a b),
//    order la + lb + 1, built once per pair) that the energy kernels consume directly, so one kernel call
//    yields all three Cartesian directions. Remaining centres follow from translational invariance
//    ((ab|P): B = -(A + P); (P|Q): Q = -P; (ab|cd), all centres: D = -(A + B + C)).
//  * coulomb_3c_gradient / nuclear_gradient / nuclear_charge_deriv contract the density with the derivative
//    bra once per pair and the coefficient vector with the auxiliary functions before the Hermite step: no
//    derivative block is ever formed.
//  * Overlap, kinetic, multipole, three-centre overlap and the function-centre nuclear blocks: the centre
//    derivative of a cartesian Gaussian is a combination of the shells l+1 (coefficients 2a d) and l-1,
//    assembled from the validated cartesian kernels over these auxiliary shells.
// Screening (opt.screening; off for Screening::off() or threshold <= 0; Estimate is treated as Rigorous):
//  * coulomb_3c_deriv_orb / _aux, overlap_3c_deriv_orb / _aux, coulomb_4c_deriv: a shell block is written as
//    exact zeros only if a rigorous upper bound of every derivative element of the block is below the threshold,
//    so  |screened - unscreened| < threshold  for every element (as the energy drivers, drivers.hpp). Bounds:
//      d(ab|P)/dA, d/dB   <= Qd_ab Q_P        Qd_ab = max(||dA a b||, ||a dB b||) (Coulomb norms of the
//                                             derivative pair: exact from the pair data, or a Gaussian-envelope
//                                             bound where that already decides)
//      d(ab|P)/dC         <= Q_ab Qd_P        Qd_P = rs (Q(P+) + l Q(P-)), cartesian l+-1 shells of P
//      d(ab|cd)/dA,B      <= Qd_ab Q_cd,  d/dC,D <= Q_ab Qd_cd   (a quartet is skipped if all four are small)
//      d int a b P        Gaussian-envelope bounds with the l+-1 envelopes of the differentiated shell
//    (rs = max row sum of |cart->sph| coefficients, 1 for cartesian shells).
//  * coulomb_3c_gradient skips a (shell pair, auxiliary shell) contribution when
//    2 (Qd_ab Q_P + Q_ab Qd_P) sum|D| sum|c| < threshold (Schwarz x density x coefficients), so its error is
//    bounded by the threshold per contribution.
//  * Every other function here (one-electron and coulomb_2c derivative drivers, the engine, the overlap /
//    kinetic / nuclear / coulomb_2c gradient helpers) computes every block exactly. A caller that contracts
//    DerivEngine::coulomb(a, b, P) blocks itself can screen them with coulomb_3c_deriv_bounds (below).
// Tasks are planned like the energy drivers' (cost-balanced pair x auxiliary-range tasks, contiguous row writes).
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// Per-thread shell-block derivative engine (same rules as Engine: not thread-safe, spans valid until the
/// next computing call on the same engine, one per thread; an exponent <= 0 or not finite, or a non-finite centre,
/// throws std::invalid_argument for a and b of coulomb(a,b,c[,d]) and overlap_3c, elsewhere it is not checked).
class DerivEngine {
 public:
  explicit DerivEngine(Angular angular);
  ~DerivEngine();
  DerivEngine(DerivEngine&&) noexcept;
  DerivEngine& operator=(DerivEngine&&) noexcept;
  DerivEngine(const DerivEngine&) = delete;
  DerivEngine& operator=(const DerivEngine&) = delete;

  Angular angular() const noexcept;
  int dim(const ShellView& s) const noexcept;
  /// Bytes held now and the bound of the high-water mark, as Engine::workspace_bytes / workspace_peak_bytes (the
  /// one-centre cache of the third shell of coulomb(a, b, c) included).
  std::size_t workspace_bytes() const noexcept;
  std::size_t workspace_peak_bytes() const noexcept;

  [[nodiscard]] std::span<const double> overlap(const ShellView& a, const ShellView& b);  ///< [2][3][a][b]
  [[nodiscard]] std::span<const double> kinetic(const ShellView& a, const ShellView& b);  ///< [2][3][a][b]
  /// function-centre part, [2][3][a][b]
  [[nodiscard]] std::span<const double> nuclear(const ShellView& a, const ShellView& b,
                                                 std::span<const PointCharge> charges);
  /// function centres and every charge position, [2 + ncharge][3][a][b]
  [[nodiscard]] std::span<const double> nuclear_all(const ShellView& a, const ShellView& b,
                                                     std::span<const PointCharge> charges);
  /// [2][3][ncomp][a][b], order 0..4
  [[nodiscard]] std::span<const double> multipole(const ShellView& a, const ShellView& b,
                                                   const std::array<double, 3>& origin, int order);
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, double omega = 0.0);  ///< [2][3][a][b]
  /// (ab|c): [3][3][a][b][c]
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 double omega = 0.0);
  /// (ab|cd): [4][3][a][b][c][d]
  [[nodiscard]] std::span<const double> coulomb(const ShellView& a, const ShellView& b, const ShellView& c,
                                                 const ShellView& d, double omega = 0.0);
  /// int a b c: [3][3][a][b][c]
  [[nodiscard]] std::span<const double> overlap_3c(const ShellView& a, const ShellView& b, const ShellView& c);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- whole-tensor derivative drivers (ip1 form) -----------------------------------------------------
void overlap_deriv(const Basis& basis, double* out, const ExecOptions& opt = {});
void kinetic_deriv(const Basis& basis, double* out, const ExecOptions& opt = {});
void nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges, double* out, const ExecOptions& opt = {});
void multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order, double* out,
                     const ExecOptions& opt = {});
/// out[ncharge][3] = sum_mn D[mu*n + nu] d V_mn / d C_k (V = -sum q/|r-C|), D: n x n row-major
void nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges, const double* D, double* out,
                          const ExecOptions& opt = {});
void coulomb_2c_deriv(const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, double* out, const ExecOptions& opt = {});
void coulomb_4c_deriv(const Basis& orb, double* out, const ExecOptions& opt = {});

std::vector<double> overlap_deriv(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> kinetic_deriv(const Basis& basis, const ExecOptions& opt = {});
std::vector<double> nuclear_deriv(const Basis& basis, std::span<const PointCharge> charges,
                                  const ExecOptions& opt = {});
std::vector<double> multipole_deriv(const Basis& basis, const std::array<double, 3>& origin, int order,
                                    const ExecOptions& opt = {});
std::vector<double> nuclear_charge_deriv(const Basis& basis, std::span<const PointCharge> charges,
                                         std::span<const double> D, const ExecOptions& opt = {});
std::vector<double> coulomb_2c_deriv(const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c_deriv_orb(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> overlap_3c_deriv_aux(const Basis& orb, const Basis& aux, const ExecOptions& opt = {});
std::vector<double> coulomb_4c_deriv(const Basis& orb, const ExecOptions& opt = {});

// ---- density-contracted gradients, out[natom][3] ------------------------------------------------------
void overlap_gradient(const Basis& basis, const double* W, int natom, double* out, const ExecOptions& opt = {});
void kinetic_gradient(const Basis& basis, const double* D, int natom, double* out, const ExecOptions& opt = {});
void nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges, const double* D,
                      std::span<const int> charge_atom, int natom, double* out, const ExecOptions& opt = {});
void coulomb_3c_gradient(const Basis& orb, const Basis& aux, const double* D, const double* c, int natom,
                         double* out, const ExecOptions& opt = {});
void coulomb_2c_gradient(const Basis& aux, const double* c, const double* c2, int natom, double* out,
                         const ExecOptions& opt = {});

std::vector<double> overlap_gradient(const Basis& basis, std::span<const double> W, const ExecOptions& opt = {});
std::vector<double> kinetic_gradient(const Basis& basis, std::span<const double> D, const ExecOptions& opt = {});
std::vector<double> nuclear_gradient(const Basis& basis, std::span<const PointCharge> charges,
                                     std::span<const double> D, std::span<const int> charge_atom = {},
                                     const ExecOptions& opt = {});
std::vector<double> coulomb_3c_gradient(const Basis& orb, const Basis& aux, std::span<const double> D,
                                        std::span<const double> c, const ExecOptions& opt = {});
std::vector<double> coulomb_2c_gradient(const Basis& aux, std::span<const double> c, std::span<const double> c2,
                                        const ExecOptions& opt = {});

// ---- element bounds for a consumer's DerivEngine::coulomb (ab|P) loop (opt-in screening) ----------------
// For callers that contract DerivEngine::coulomb(a, b, P) blocks with their own weights (e.g. the RI-K gradient
// Gamma_{mu nu P}, which no driver here takes). Every element of the nine blocks of
//     DerivEngine::coulomb(orb.shell(pairs[k].i), orb.shell(pairs[k].j), aux.shell(p), opt.omega)
// satisfies  |element| <= bound(k, p) = max(pair_qd[k] aux_q[p], pair_q[k] aux_qd[p])  (rigorous up to rounding and
// underflow: a pair whose (ab|ab) underflows gets Q = 0 and bound 0 although its elements may be nonzero, below
// about 1e-160, e.g. s/s exponent 1 at 30 bohr), with the
// exact Schwarz factors of the coulomb_3c_deriv_orb / _aux screening: Q_ab, Qd_ab = max(||dA a b||, ||a dB b||),
// Q_P and Qd_P = rs (Q(P+) + l Q(P-)) (Cauchy-Schwarz; 1/r, erf and erfc are positive definite).
// By translational invariance a triple adds at most one block's worth to any gradient element (two centres on one
// atom add minus the third block, three add zero), so a loop that skips the triple (k, p) when
//     |weight| * bound(k, p) * sum over the block of |Gamma|  <  threshold
// changes every gradient element by less than the threshold per skipped triple (density-weighted screening; the
// error of the whole gradient is at most the threshold times the number of skipped triples, in practice far less).
// opt: omega (must be the omega of the DerivEngine calls) and nthreads; opt.screening is not used. pairs: unlike
// the ShellPair convention elsewhere (i >= j), any shell indices of orb in either order (i < j allowed; entry k
// bounds coulomb(orb.shell(i), orb.shell(j), P) as listed) and the list in any order. C ABI:
// bite_coulomb_3c_deriv_bounds (bite.h), bit-identical factors.
// Cost: one diagonal (ab|ab) evaluation of the plain and the derivative pair per entry and one (P|P) per auxiliary
// shell. std::invalid_argument for an index out of range, different Angular of the bases, or l > 9.
struct Coulomb3cDerivBounds {
  std::vector<double> pair_q, pair_qd;  ///< Q_ab, Qd_ab per entry of pairs
  std::vector<double> aux_q, aux_qd;    ///< Q_P, Qd_P per auxiliary shell
  double operator()(std::size_t k, std::size_t p) const noexcept {
    const double x = pair_qd[k] * aux_q[p], y = pair_q[k] * aux_qd[p];
    return x > y ? x : y;
  }
};
Coulomb3cDerivBounds coulomb_3c_deriv_bounds(const Basis& orb, std::span<const ShellPair> pairs, const Basis& aux,
                                             const ExecOptions& opt = {});

// ---- per-atom contracted RI derivatives (CPHF right-hand sides, RI Hessians; BITE #51) --------------------------
// The TOTAL first derivative with respect to atom T = atoms[k] (every orbital and auxiliary function whose
// Shell::atom is T moves with it), contracted over one index, so that the dense 3 n^2 naux tensors of
// coulomb_3c_deriv_orb / _aux and the 3 naux^2 tensor of coulomb_2c_deriv are never formed (the three-index analogue
// of nuclear_deriv_atoms, bite/hessians.hpp). n = orb.nbf(), naux = aux.nbf(), K = atoms.size():
//   coulomb_3c_deriv_atoms_density(orb, aux, ndens, D, atoms)
//       out[d][k][x][P]      = sum_{mu nu} D[d][mu][nu] d(mu nu|P)/dR_{atoms[k], x}    ndens K 3 naux doubles
//   coulomb_3c_deriv_atoms_coefficients(orb, aux, nvec, c, atoms)
//       out[v][k][x][mu][nu] = sum_P c[v][P] d(mu nu|P)/dR_{atoms[k], x}               nvec K 3 n^2 doubles
//   coulomb_2c_deriv_atoms(aux, nvec, c, atoms)
//       out[v][k][x][P]      = sum_Q d(P|Q)/dR_{atoms[k], x} c[v][Q]  (= (M^x c)_P)    nvec K 3 naux doubles
// D: ndens row-major n x n matrices one after another (need not be symmetric: every ordered pair mu, nu counts, as in
// coulomb_3c_gradient); c: nvec vectors of naux (orbital ones: naux of aux, 2c: naux) one after another. out is
// OVERWRITTEN. atoms: any non-negative atom indices, any order, repeats allowed (an atom without shells gives zeros);
// callers batch atoms (and densities / vectors) to bound memory. Consistency: contracting out with c (density form)
// or D (coefficient form) gives coulomb_3c_gradient(orb, aux, D, c)[3 atoms[k] + x], contracting the 2c form with
// c2 gives coulomb_2c_gradient(aux, c2, c); the sum over every atom of out vanishes (translational invariance).
// For the RI-J Hessian (DUSK): r^x = density(D) - 2c(c) with c = M^-1 gamma[D] is the first-order fit right-hand
// side, and the coefficient form with c is the (mn|P)^x c part of the skeleton derivative Coulomb matrix.
// Shells: Shell::atom >= 0 on every shell of both bases (std::invalid_argument otherwise), l <= 9, orb and aux of one
// Angular type; opt.omega selects the operator (0: 1/r, > 0 erf, < 0 erfc) as everywhere. Results are bit-identical
// for every thread count. std::invalid_argument also for a negative entry of atoms or a null pointer with data.
// Method (3c): per orbital shell pair (i >= j) and auxiliary shell, only the centres that a listed atom needs (A by
// the derivative bra, C by the Hermite shift, B = -(A + C) by translational invariance on the contracted values;
// pairs on one atom need C only, triples on one atom are skipped), contracted inside the Hermite kernel: the density
// form contracts the rows of the pair's Hermite -> AO matrices with the densities once per pair, the coefficient form
// the ket intermediate with the vectors, so no derivative block of the full size is formed. The density form builds
// the pair data in phases of pairs (at most about 256 MiB) shared by all threads and runs the auxiliary shells as
// tasks (each output element summed over the pairs in a fixed order); the coefficient form runs the pairs as tasks
// (each output element written by one pair; diagonal shell blocks symmetrised, so every matrix is exactly symmetric).
// Memory beyond out: the pair weights (ndens n^2 / 2 doubles), the phase's pair data and per-thread scratch.
// Method (2c): rows P (auxiliary shells) as tasks, one d(P|Q)/dP block per pair on two atoms (Q = -P).
// Screening (opt.screening, 3c forms only; Estimate is treated as Rigorous): a (pair, auxiliary shell) triple is
// dropped for density d (vector v) when the element bound of coulomb_3c_deriv_bounds times the weight sum of its block
// (sum |D_d pair weights|, resp. sum_{P in shell} |c_v[P]|) is below the threshold, so each dropped triple changes each
// element by less than the threshold. The decision is per density / vector: each one's result is bit-identical to a
// call with it alone, and each list entry's to a call with that atom alone. Screening::off() or threshold <= 0:
// exact. The 2c form computes every block.
void coulomb_3c_deriv_atoms_density(const Basis& orb, const Basis& aux, std::size_t ndens, const double* D,
                                    std::span<const int> atoms, double* out, const ExecOptions& opt = {});
/// ndens = D.size() / nbf^2 (must divide exactly; nbf = 0 needs an empty D).
std::vector<double> coulomb_3c_deriv_atoms_density(const Basis& orb, const Basis& aux, std::span<const double> D,
                                                   std::span<const int> atoms, const ExecOptions& opt = {});
void coulomb_3c_deriv_atoms_coefficients(const Basis& orb, const Basis& aux, std::size_t nvec, const double* c,
                                         std::span<const int> atoms, double* out, const ExecOptions& opt = {});
/// nvec = c.size() / aux.nbf() (must divide exactly; an empty auxiliary basis needs an empty c).
std::vector<double> coulomb_3c_deriv_atoms_coefficients(const Basis& orb, const Basis& aux, std::span<const double> c,
                                                        std::span<const int> atoms, const ExecOptions& opt = {});
void coulomb_2c_deriv_atoms(const Basis& aux, std::size_t nvec, const double* c, std::span<const int> atoms,
                            double* out, const ExecOptions& opt = {});
/// nvec = c.size() / aux.nbf() (must divide exactly; an empty auxiliary basis needs an empty c).
std::vector<double> coulomb_2c_deriv_atoms(const Basis& aux, std::span<const double> c, std::span<const int> atoms,
                                           const ExecOptions& opt = {});

// ---- per-atom MO-transformed RI three-index derivatives (RI-K CPHF / Hessians; follow-up i51b of BITE #51) --------
// The total first derivative with respect to atom T = atoms[k], as above, with the orbital indices transformed by
// coefficient matrices, so that the dense 3 n^2 naux tensors of coulomb_3c_deriv_orb / _aux (and their transforms)
// are never formed. RI exchange needs this form: K contracts one orbital index with MO coefficients.
//   coulomb_3c_deriv_atoms_mo(orb, aux, c1, c2, atoms)
//       out[k][x][p][i][P]  = sum_{mu nu} c1[mu][p] c2[nu][i] d(mu nu|P)/dR_{atoms[k], x}   K 3 nmo1 nmo2 naux doubles
//   coulomb_3c_deriv_atoms_half(orb, aux, c2, atoms)
//       out[k][x][mu][i][P] = sum_nu c2[nu][i] d(mu nu|P)/dR_{atoms[k], x}                 K 3 nbf nmo2 naux doubles
// c1, c2: row-major nbf x nmo (MOCoefficients, values.size() == nbf * nmo, else std::invalid_argument); they may
// differ (DUSK's RI Hessian: c1 = all MOs, c2 = the occupied ones gives b^{pi,x}_P = (p i|P)^x; c1 = c2 = occupied
// gives (ij|P)^x). Unrestricted: one call per spin. out is OVERWRITTEN; atoms, shells, opt.omega, Angular and the
// error rules as coulomb_3c_deriv_atoms_density. The sum over every atom vanishes (translational invariance), and
// contracting out[k][x][p][i][.] with c1[mu][p] c2[nu][i] reproduces the dense tensors.
// Streamed form (sink): the same blocks, one per list entry, sink(k, block) with block = out[k] (3 nmo1 nmo2 naux
// doubles, [x][p][i][P]), called for k = 0, 1, ... in order on the calling thread outside any parallel region; the
// buffer is reused after sink returns and an exception from sink propagates. Use it when the output of all atoms
// does not fit (decane def2-SVP + universal-jkfit, all MOs x occupied: 282 MB per atom). The atoms are processed in
// batches of consecutive list entries with as many distinct atoms as fit opt.buffer_bytes / 2 (at least one); a
// repeated atom in a later batch is recomputed.
// Method: per (orbital shell pair i >= j, auxiliary shell) triple one kernel call gives dA and dC, dB = -(dA + dC)
// (translational invariance); a pair on one atom needs dC only, and a triple on one atom is skipped. Per atom the
// rows R[mu][nu][P] (mu on the atom: the part of the derivative carried by the centre of mu) and the auxiliary part
// Y[mu][nu][P] (P on the atom) are filled, then transformed with single-threaded products in fixed tasks:
// G = sum_{mu on T} (c1[mu][p] (c2^T R)[mu][i] + c2[mu][i] (c1^T R)[p][mu]) + c1^T (Y c2), so the products with the
// full c1 touch only the rows of the atom. All distinct listed atoms of the pointer form share one integral pass.
// Memory beyond out: R, Y and their products for a block of auxiliary shells (opt.buffer_bytes for the pointer form,
// buffer_bytes / 2 plus the batch's output blocks for the streamed form; at least one auxiliary shell), the pair data
// in phases of at most about 256 MiB, per-thread kernel scratch. The workspace cap of BITE #44
// (workspace_bytes_max, Workload::CoulombDerivAtomsMo) covers these functions: it cuts the threads, and the blocks and
// the phases take what it leaves beyond the estimate (rounding-level deviation, as a smaller buffer_bytes).
// buffer_bytes caps these work buffers, not the RSS (decane
// def2-SVP + jkfit, all MOs x occupied: about 430 MiB at the smallest cap; a cap below one atom's output block is
// exceeded by that block); the default 4 GiB is filled, 2 GiB is the recommended setting (decane: 0.83 of the dense
// route's time at 1870 MiB, against 0.80 at 4044 MiB). Results are bit-identical for every thread count;
// buffer_bytes, the atom list and the form change only the rounding (about 1e-14, blocking of the products).
// Screening (opt.screening; Estimate is treated as Rigorous): a triple is dropped when the element bound of
// coulomb_3c_deriv_bounds times a1[i] a2[j] + a1[j] a2[i] (i == j: a1[i] a2[i]) is below the threshold, with
// a[s] = max_p sum_{mu in shell s} |c[mu][p]| (identity: 1); so each dropped triple changes each element by less than
// the threshold (as the density form). Screening::off() or threshold <= 0: exact.
void coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1, MOCoefficients c2,
                               std::span<const int> atoms, double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1, MOCoefficients c2,
                               std::span<const int> atoms,
                               const std::function<void(std::size_t, std::span<const double>)>& sink,
                               const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_atoms_mo(const Basis& orb, const Basis& aux, MOCoefficients c1, MOCoefficients c2,
                                              std::span<const int> atoms, const ExecOptions& opt = {});
void coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2, std::span<const int> atoms,
                                 double* out, const ExecOptions& opt = {});
void coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2, std::span<const int> atoms,
                                 const std::function<void(std::size_t, std::span<const double>)>& sink,
                                 const ExecOptions& opt = {});
std::vector<double> coulomb_3c_deriv_atoms_half(const Basis& orb, const Basis& aux, MOCoefficients c2,
                                                std::span<const int> atoms, const ExecOptions& opt = {});

// ---- density-contracted four-centre J/K gradient, out[natom][3] -----------------------------------------
// out[3 A + x] = sum_t sum_{mu nu la si} d(mu nu|la si)/dR_{A,x}
//                      ( cj[t] Da[t][mu][nu] Db[t][la][si] + ck[t] Da[t][mu][la] Db[t][nu][si] )
// = sum_t cj[t] dTr(Da J[Db]) + ck[t] dTr(Da K[Db]) at fixed densities (J, K as build_jk, fock.hpp), with the
// TOTAL derivative w.r.t. atom A (all function centres on A; atoms from Shell::atom, std::invalid_argument
// if a shell has atom < 0 or atom >= natom). Da, Db: nterm x nbf x nbf row-major; cj, ck: nterm (nullptr =
// all zero). Both densities are symmetrised first ((D + D^T)/2): exact for J; for a non-symmetric density the
// K part is that of the symmetric parts (as build_jk without nonsymmetric_k). Examples: RHF two-electron
// gradient: one term Da = Db = D, cj = 1/2, ck = -1/4; UHF: Da = Db = Dtot cj = 1/2 plus Da = Db = Dalpha
// and Dbeta with ck = -1/2; a range-separated exchange part is a second call with opt.omega.
// The dense derivative tensor is never formed: unique shell quartets (8-fold symmetry), ket batches for spherical
// segmented pairs with la + lb <= 2 (one kernel call for up to 32 kets), otherwise one (dA dB ab|cd) and
// one (ab|dC cd) kernel call per quartet, D by translational invariance on the contracted pieces (only one
// call when the bra pair or the ket pair sits on one atom, none when all four shells do); fixed chunks
// as build_jk, bit-identical for every thread count. opt.omega as for the other Coulomb classes.
// Screening (opt.screening; Screening::off() or threshold <= 0: every quartet computed): a quartet is skipped
// when max(Qd_ab Q_cd, Q_ab Qd_cd) * Wmax < threshold, with exact Schwarz factors Q and Qd = max(||dA a b||,
// ||a dB b||) and Wmax the bound of the image-averaged density weight from shell-block maxima of |Da|, |Db|.
// This bounds every skipped derivative integral times its weight rigorously (Cauchy-Schwarz; 1/r, erf and
// erfc are positive definite), but NOT the sum over skipped quartets: for the gradient it is an estimate.
// opt.workspace_bytes_max is ignored (docs/guide.md section 11.2).
void coulomb_4c_gradient(const Basis& orb, std::size_t nterm, const double* Da, const double* Db, const double* cj,
                         const double* ck, int natom, double* out, const ExecOptions& opt = {});
/// nterm = Da.size() / nbf^2; Db the same size; cj, ck empty (all zero) or nterm entries.
std::vector<double> coulomb_4c_gradient(const Basis& orb, std::span<const double> Da, std::span<const double> Db,
                                        std::span<const double> cj, std::span<const double> ck,
                                        const ExecOptions& opt = {});

}  // namespace bite
