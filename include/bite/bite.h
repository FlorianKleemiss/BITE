/* bite - C ABI (C99). Usable from C, and through C from Fortran (iso_c_binding), Python
 * (ctypes/cffi), Rust, ...
 *
 * GENERAL RULES
 *   - Every function that can fail returns an int status: 0 = BITE_OK, non-zero = error (see
 *     bite_status). No C++ exception ever crosses this boundary. After a failure bite_last_error()
 *     (the ONE error channel of the whole API) returns a human-readable message of the CALLING THREAD,
 *     valid until the next bite call on that thread; a successful call does not touch it.
 *   - Objects are opaque handles. *_create stores the handle in *out (set to NULL on failure);
 *     *_destroy accepts NULL and always returns 0. Basis, fitter, ECP set, ECP centres, stored J/K and
 *     point-potential plan handles support concurrent use with independent outputs. Destroy a handle after its
 *     calls finish; using a destroyed handle is undefined behaviour (it cannot be detected).
 *     Use one engine or derivative engine per thread.
 *   - Units: lengths in bohr, exponents in bohr^-2. Matrices/tensors are dense double arrays in
 *     ROW-MAJOR (C) order, last index fastest, operator components first. Fortran callers see them
 *     transposed (reverse the index order, or treat them as flat arrays).
 *   - TYPES. Element counts, dimensions, buffer lengths, shell / basis-function / atom indices and
 *     ndens / nvec are int64_t. int is used only for status codes, angular momenta (l, order), per-shell
 *     primitive / contraction counts, atomic numbers, thread counts, and flags / enums.
 *   - ARRAYS. Every array argument is checked. Arrays whose size is a product or sum carry their length
 *     in doubles right after the pointer (nD, nc, nexponents, ...): INPUT lengths must match exactly
 *     (BITE_ERR_INVALID_ARGUMENT), OUTPUT capacities (nout, nJ, ...) must be >= the required size
 *     (BITE_ERR_BUFFER_TOO_SMALL, nothing is written). Arrays indexed by an entity count that is itself
 *     an argument (shells, atoms, charges, pairs) have exactly that many entries: l / nprim / ncontr
 *     [nshell], centers [3 nshell], Z [natom], xyz [3 natom or 3 ncharge], charge [ncharge], pair lists
 *     [2 npair]. Fixed-size arrays (origin[3]) say so. Passing out = NULL with nout = 0 is a size query
 *     (BUFFER_TOO_SMALL, and engines report the required size in *nwritten).
 *   - bite_exec_options. Every whole-tensor / derivative / contracted driver takes a trailing
 *     `const bite_exec_options* opts`; NULL means the defaults (all threads, omega = 0, rigorous
 *     screening, threshold 1e-14). Fill an options struct with bite_exec_options_init, then change
 *     fields. omega = 0 -> 1/r, > 0 -> erf(omega r)/r, < 0 -> erfc(|omega| r)/r (Coulomb classes only,
 *     ignored by the others). Results do not depend on nthreads (bit-identical). The shell-block engine
 *     functions have no options; they take a plain `omega` where they have one.
 *
 * BASIS FUNCTION ORDER
 *   Shells are numbered 0..nshell-1 in creation order; shell i starts at basis function
 *   offset(i) = sum of the sizes of the shells before it. Inside a shell the contraction index is
 *   the slowest, the angular component the fastest: function = offset + k*nang + c with
 *   nang = 2l+1 (spherical, m = -l..l of REAL solid harmonics, p order: y z x) or (l+1)(l+2)/2
 *   (cartesian, lexicographic: l=1 x y z; l=2 xx xy xz yy yz zz; ...). Shell size = ncontr * nang.
 *
 * TENSOR LAYOUTS (nbf = bite_basis_nbf)
 *   overlap, kinetic, nuclear, coulomb_2c   [mu][nu]                nbf*nbf
 *   *_mixed (bra, ket)                      [mu in bra][nu in ket]  nbf_bra*nbf_ket
 *   multipole                               [comp][mu][nu]          ncomp*nbf*nbf, ncomp = bite_multipole_ncomp,
 *                                           components x^i y^j z^k (i+j+k=order, lexicographic)
 *   coulomb_3c (mu nu|P), overlap_3c        [mu][nu][P]             nbf_orb*nbf_orb*nbf_aux
 *   coulomb_4c (mu nu|lam sig)              [mu][nu][lam][sig]      nbf^4
 *   *_3c_packed                             [mu*(mu+1)/2+nu][P]     nbf_orb*(nbf_orb+1)/2*nbf_aux (mu >= nu)
 *   *_3c_pairs                              blocks [mu][nu][P] of a shell-pair list (bite_pair_blocks_size)
 *   Shell blocks (bite_engine_*)          same layouts with the shell block extents.
 */
#ifndef BITE_BITE_H
#define BITE_BITE_H

#include <stddef.h>
#include <stdint.h>

/* Export macro: BITE_SHARED is defined for consumers of a shared build and BITE_BUILDING_SHARED
 * while building it (both set by CMake, option BITE_BUILD_SHARED). Static builds leave it empty. */
#if defined(BITE_SHARED) || defined(BITE_BUILDING_SHARED)
#if defined(_WIN32)
#if defined(BITE_BUILDING_SHARED)
#define BITE_API __declspec(dllexport)
#else
#define BITE_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define BITE_API __attribute__((visibility("default")))
#else
#define BITE_API
#endif
#else
#define BITE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- status codes ------------------------------------------------------------------------ */
typedef enum bite_status {
  BITE_OK = 0,
  BITE_ERR_INVALID_ARGUMENT = 1, /* null pointer, wrong input length, bad l/order/index, inconsistent bases,
                                    a count or size too large to represent (C++ std::length_error) */
  BITE_ERR_BUFFER_TOO_SMALL = 2, /* output capacity smaller than the required number of elements */
  BITE_ERR_IO = 3,               /* basis, ECP or StoredJK file could not be read or parsed, element missing */
  BITE_ERR_OUT_OF_MEMORY = 4,    /* an allocation failed (std::bad_alloc), or a memory budget is exceeded */
  BITE_ERR_INTERNAL = 5          /* any other failure */
} bite_status;

/* Basis normalisation (see bite/basis.hpp). UNIT: coefficients refer to normalised primitives,
 * contracted functions are normalised (the usual basis-set-file convention). */
typedef enum bite_normalization {
  BITE_NORM_UNIT = 0,
  BITE_NORM_PRIMITIVE = 1,
  BITE_NORM_RAW = 2
} bite_normalization;

typedef struct bite_basis bite_basis;   /* opaque, immutable */
typedef struct bite_engine bite_engine; /* opaque, one per thread */

/* ---- library info ------------------------------------------------------------------------ */
BITE_API int bite_version(int* major, int* minor, int* patch);
BITE_API const char* bite_version_string(void); /* "major.minor.patch", never NULL */
BITE_API int bite_cpu_supported(void);          /* 1 if the CPU has what this build needs (see bite::cpu_supported) */
BITE_API const char* bite_build_info(void);     /* openmp/blas/arch of this build */
/* Message of the last failure on the calling thread ("" if none yet). Never NULL. The only error
 * channel: every function of this header reports through it. */
BITE_API const char* bite_last_error(void);
/* Frees every buffer the library keeps alive between driver calls (per-thread scratch workspaces, up to
 * 64 MiB per thread; the pair-data arena pool, up to 256 MiB; the 4c scratch buffer, up to 512 MiB); the
 * next call allocates afresh. Thread-safe; call it while no driver is running (buffers in use are kept).
 * Returns 0. */
BITE_API int bite_release_memory(void);
/* Bytes held now by what bite_release_memory frees (bite::retained_bytes; MKL's buffers not counted). */
BITE_API int bite_retained_bytes(int64_t* bytes);

/* ---- execution options ------------------------------------------------------------------------- */
/* Screening of the Coulomb / three-centre / contracted drivers (see bite/drivers.hpp, Screening):
 *   BITE_SCREEN_OFF       every unique shell tuple computed, bit-exact unscreened reference
 *   BITE_SCREEN_RIGOROUS  (default) a shell block is written as exact zeros only if a rigorous upper
 *                           bound of every element is below the threshold: every element differs from the
 *                           unscreened value by less than the threshold
 *   BITE_SCREEN_ESTIMATE  additionally a NON-rigorous distance-dependent estimate for (mu nu|P);
 *                           measured error < 10 * threshold */
typedef enum bite_screening_mode {
  BITE_SCREEN_OFF = 0,
  BITE_SCREEN_RIGOROUS = 1,
  BITE_SCREEN_ESTIMATE = 2
} bite_screening_mode;

typedef struct bite_exec_options {
  int nthreads;     /* <= 0: OpenMP default; at most 4096 (bite::max_nthreads), else BITE_ERR_INVALID_ARGUMENT */
  double omega;     /* range separation of the Coulomb classes (0, > 0 erf, < 0 erfc); finite, |omega| <= 1e100 */
  int screening;    /* bite_screening_mode */
  double threshold; /* finite absolute threshold (<= 0: off), ignored in BITE_SCREEN_OFF */
  int64_t buffer_bytes; /* bite_build_jk, bite_coulomb_4c_deriv_jk: cap (bytes, >= 0) on the per-chunk
                           accumulation buffers alive at a time; at least one is always allowed;
                           bite_coulomb_4c_hessian: cap on its derivative
                           pair views (built in phases over blocks of ket tiles if all do not fit; one tile and
                           one bra pair always allowed); results do not depend on it;
                           bite_coulomb_3c_deriv_atoms_mo / _half: cap on the work buffers (not the RSS: one atom's
                           output block, <= 256 MiB of pair data and scratch come on top; a cap below one block is
                           exceeded by it); results depend on it at rounding level (~1e-14), bit-identical only
                           across thread counts; 2 GiB recommended there */
} bite_exec_options;

/* nthreads = 0, omega = 0, screening = BITE_SCREEN_RIGOROUS, threshold = 1e-14,
 * buffer_bytes = 4 GiB (= what NULL means) */
BITE_API int bite_exec_options_init(bite_exec_options* opts);

/* Cap (bytes, >= 0; 0: none, the default) on the per-thread scratch of one call summed over its threads
 * (bite::ExecOptions::workspace_bytes_max, docs/guide.md section 11.2) for the C calls made afterwards ON THE CALLING
 * THREAD (thread-local; bite_exec_options is unchanged, so its layout and size stay as before). The covered drivers
 * (bite_workspace_bytes) then run on fewer threads to stay within it and return BITE_ERR_OUT_OF_MEMORY, before any
 * work and without touching the output, if one thread does not fit. A bite_fitter takes the cap in force at its
 * creation. Negative: BITE_ERR_INVALID_ARGUMENT (the cap is left unchanged). */
BITE_API int bite_set_workspace_bytes_max(int64_t bytes);
BITE_API int bite_get_workspace_bytes_max(int64_t* bytes);

/* How bite_stored_jk_* objects keep their integrals (bite::ExecOptions::stored_precision), for the C calls made
 * afterwards ON THE CALLING THREAD (thread-local, like the cap above; bite_exec_options is unchanged). It counts for
 * bite_stored_jk_bytes_needed, _create, _load, _open_streaming and _create_streaming; an existing object keeps its own.
 *   BITE_STORED_MIXED (default)  blocks whose Schwarz bound is at most 2^24 x the threshold as float: rounding error
 *                                per integral <= threshold, same documented bound of J and K, less memory and disk
 *   BITE_STORED_FULL             all doubles
 * Another value: BITE_ERR_INVALID_ARGUMENT (the setting is left unchanged). */
typedef enum bite_stored_precision { BITE_STORED_FULL = 0, BITE_STORED_MIXED = 1 } bite_stored_precision;
BITE_API int bite_set_stored_jk_precision(int precision);
BITE_API int bite_get_stored_jk_precision(int* precision);

/* Estimate (bytes) of the per-thread scratch of an entry point summed over the threads of opts (bite::workspace_bytes,
 * bite/drivers.hpp; nthreads = 1: one thread). aux: required for BITE_WORKLOAD_THREE_CENTER and _CONTRACT_THREE_CENTER,
 * optional for the engines, else ignored (may be NULL). ndens: densities / vectors (BUILD_JK, CONTRACT_THREE_CENTER;
 * values < 1 count as 1); deriv: AO_VALUES order 0..4; gradient: POINT_POTENTIAL with the gradient driver (non-zero);
 * nmo: MO_ERI columns nmo1..nmo4 (4 values; NULL elsewhere). aux is also required for B_TENSOR_Q_SLICE. */
typedef enum bite_workload {
  BITE_WORKLOAD_ENGINE = 0,
  BITE_WORKLOAD_DERIV_ENGINE = 1,
  BITE_WORKLOAD_BUILD_JK = 2,
  BITE_WORKLOAD_THREE_CENTER = 3,
  BITE_WORKLOAD_CONTRACT_THREE_CENTER = 4,
  BITE_WORKLOAD_COULOMB_4C_HESSIAN = 5,
  BITE_WORKLOAD_POINT_POTENTIAL = 6,
  BITE_WORKLOAD_AO_VALUES = 7,
  BITE_WORKLOAD_MO_ERI = 8,
  BITE_WORKLOAD_B_TENSOR_Q_SLICE = 9 /* THREE_CENTER for the Q-slice bite_fitter B tensor (WorkspaceArgs::q_slice) */
} bite_workload;
BITE_API int bite_workspace_bytes(int workload, const bite_basis* orb, const bite_basis* aux,
                                  const bite_exec_options* opts, int64_t ndens, int deriv, int gradient,
                                  const int64_t* nmo, int64_t* bytes);

/* The same estimate for the per-atom derivative drivers (BITE #45, #49, #51), the general Hessians (#50) and
 * multipole_hessian, which the cap of bite_set_workspace_bytes_max also covers (docs/guide.md section 11.2). The
 * estimate counts the per-thread scratch for every thread of opts plus the call's fixed buffers once.
 *   NUCLEAR_DERIV_ATOMS   bite_nuclear_deriv_atoms, bite_pnucp_deriv_atoms, bite_pnucp_gradient, bite_multipole_deriv_atoms
 *                         (natoms listed atoms, order = multipole order 0..4; the pnucp ones with more point charges
 *                         than atoms in orb: ndens = number of charges)
 *   COULOMB_DERIV_ATOMS   bite_coulomb_3c_deriv_atoms_density / _coefficients (aux, ndens densities or vectors, natoms);
 *                         aux NULL: bite_coulomb_2c_deriv_atoms with orb as the auxiliary basis
 *   COULOMB_DERIV_ATOMS_MO  bite_coulomb_3c_deriv_atoms_mo / _half (aux, natoms, nmo = {nmo1, nmo2}; _half: nmo1 = 0)
 *   COULOMB_4C_DERIV_JK   bite_coulomb_4c_deriv_jk (ndens, natoms)
 *   HESSIAN_GENERAL       bite_coulomb_3c_hessian_general / _lowrank (aux, ndens = rank, natoms = natom); aux NULL:
 *                         bite_coulomb_2c_hessian_general with orb as the auxiliary basis
 *   MULTIPOLE_HESSIAN     bite_multipole_hessian (natoms = natom, order)
 * Values below 1 of ndens and natoms count as 1; nmo: 2 values, only for COULOMB_DERIV_ATOMS_MO (else NULL). */
typedef enum bite_workload_atoms {
  BITE_WORKLOAD_NUCLEAR_DERIV_ATOMS = 10,
  BITE_WORKLOAD_COULOMB_DERIV_ATOMS = 11,
  BITE_WORKLOAD_COULOMB_DERIV_ATOMS_MO = 12,
  BITE_WORKLOAD_COULOMB_4C_DERIV_JK = 13,
  BITE_WORKLOAD_HESSIAN_GENERAL = 14,
  BITE_WORKLOAD_MULTIPOLE_HESSIAN = 15
} bite_workload_atoms;
BITE_API int bite_workspace_bytes_atoms(int workload, const bite_basis* orb, const bite_basis* aux,
                                        const bite_exec_options* opts, int64_t ndens, int64_t natoms, int order,
                                        const int64_t* nmo, int64_t* bytes);

/* ---- basis ------------------------------------------------------------------------------- */
/* Creates a basis from flat arrays (all copied):
 *   nshell                  number of shells (>= 0)
 *   l[nshell]               angular momentum of each shell, 0..10
 *   centers[3*nshell]       x,y,z of each shell centre (bohr)
 *   nprim[nshell]           primitives per shell (>= 1)
 *   ncontr[nshell]          contracted functions per shell (>= 1), sharing the primitives
 *   exponents[nexponents]   exponents of shell 0, then shell 1, ...; nexponents = sum nprim
 *   coefficients[ncoefficients]  per shell ncontr*nprim values, CONTRACTION-MAJOR: coefficient of
 *                           primitive p in contraction k at [k*nprim + p] (for NORM_UNIT they refer to
 *                           normalised primitives); ncoefficients = sum ncontr*nprim
 *   spherical               non-zero: real spherical functions, 0: cartesian
 *   normalization           bite_normalization */
BITE_API int bite_basis_create(bite_basis** out, int64_t nshell, const int* l, const double* centers,
                                   const int* nprim, const int* ncontr, const double* exponents, int64_t nexponents,
                                   const double* coefficients, int64_t ncoefficients, int spherical,
                                   int normalization);

/* Creates the basis of a molecule from a Gaussian94 (.gbs) basis-set file: atoms Z[natom] with
 * positions xyz[3*natom] in bohr; shells in atom order (atom index of a shell = its atom). */
BITE_API int bite_basis_from_gaussian94(bite_basis** out, const char* path, int64_t natom, const int* Z,
                                            const double* xyz, int spherical, int normalization);

BITE_API int bite_basis_destroy(bite_basis* basis);

BITE_API int bite_basis_nbf(const bite_basis* basis, int64_t* nbf);
BITE_API int bite_basis_nshell(const bite_basis* basis, int64_t* nshell);
BITE_API int bite_basis_is_spherical(const bite_basis* basis, int* spherical);
BITE_API int bite_basis_shell_offset(const bite_basis* basis, int64_t ishell, int64_t* offset);
BITE_API int bite_basis_shell_size(const bite_basis* basis, int64_t ishell, int64_t* size);
BITE_API int bite_basis_shell_l(const bite_basis* basis, int64_t ishell, int* l);
/* Number of multipole components (order+1)(order+2)/2, order 0..4. */
BITE_API int bite_multipole_ncomp(int order, int64_t* ncomp);

/* ---- whole-tensor drivers (OpenMP) ---------------------------------------------------------- */
/* Pattern: (handles, parameters, input arrays, double* out, int64_t nout, const bite_exec_options* opts).
 * nout >= the size of the layout above. omega comes from opts (Coulomb classes). */
BITE_API int bite_overlap(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_overlap_mixed(const bite_basis* bra, const bite_basis* ket, double* out, int64_t nout,
                                    const bite_exec_options* opts);
BITE_API int bite_kinetic(const bite_basis* basis, double* out, int64_t nout, const bite_exec_options* opts);
/* point charges: charge[ncharge], position xyz[3*ncharge] (bohr); V = -sum_C q_C/|r-R_C| */
BITE_API int bite_nuclear(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                              double* out, int64_t nout, const bite_exec_options* opts);
/* origin[3]; order 0..4 */
BITE_API int bite_multipole(const bite_basis* basis, const double* origin, int order, double* out,
                                int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_2c(const bite_basis* aux, double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_2c_mixed(const bite_basis* bra, const bite_basis* ket, double* out, int64_t nout,
                                       const bite_exec_options* opts);
BITE_API int bite_coulomb_3c(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                 const bite_exec_options* opts);
BITE_API int bite_overlap_3c(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                 const bite_exec_options* opts);
BITE_API int bite_coulomb_4c(const bite_basis* orb, double* out, int64_t nout, const bite_exec_options* opts);

/* Spin-free X2C-1e integral sum_x <d_x mu | V_nuc | d_x nu>. Charges and layout as bite_nuclear. */
BITE_API int bite_pnucp(const bite_basis* basis, int64_t ncharge, const double* charge, const double* xyz,
                       double* out, int64_t nout, const bite_exec_options* opts);

/* ---- basis functions and potentials on grid points ------------------------------------------- */
/* Points are xyz[3*npts], in bohr. AO output is [component][point][function] with 1, 4, 10, 20 or 35
 * components for deriv 0, 1, 2, 3 or 4 (value, x/y/z, then xx/xy/xz/yy/yz/zz, then
 * xxx/xxy/xxz/xyy/xyz/xzz/yyy/yyz/yzz/zzz, then xxxx/xxxy/xxxz/xxyy/xxyz/xxzz/xyyy/xyyz/xyzz/xzzz/
 * yyyy/yyyz/yyzz/yzzz/zzzz; as bite/grid.hpp). The subset form packs
 * columns in the order of shells[nshell]; repeats are allowed. The AO drivers are serial. */
BITE_API int bite_ao_values(const bite_basis* basis, int64_t npts, const double* xyz, int deriv,
                            double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_ao_values_subset(const bite_basis* basis, int64_t nshell, const int64_t* shells,
                                   int64_t npts, const double* xyz, int deriv, double* out, int64_t nout,
                                   const bite_exec_options* opts);
/* Cutoff radius per shell for the value and derivatives through order deriv. */
BITE_API int bite_ao_shell_radii(const bite_basis* basis, double threshold, int deriv,
                                 double* out, int64_t nout, const bite_exec_options* opts);
/* Positive point-charge potential, out[point][mu][nu]. The contracted form multiplies each
 * point's matrix by F[point][nu] and writes G[point][mu]. F and G must not overlap. */
BITE_API int bite_point_potential(const bite_basis* basis, int64_t npts, const double* xyz,
                                 double* out, int64_t nout, const bite_exec_options* opts);
/* Point-coordinate Hessian of the positive potential, out[point][xx,xy,xz,yy,yz,zz][mu][nu]. */
BITE_API int bite_point_potential_hessian(const bite_basis* basis, int64_t npts, const double* xyz,
                                         double* out, int64_t nout, const bite_exec_options* opts);
/* Contract the point Hessian with one AO density D[mu][nu]. Output is [point][xx,xy,xz,yy,yz,zz].
 * Input and output buffers must be disjoint. */
BITE_API int bite_contract_point_potential_hessian(const bite_basis* basis, int64_t npts, const double* xyz,
                                                   const double* D, int64_t nD, double* out, int64_t nout,
                                                   const bite_exec_options* opts);
BITE_API int bite_contract_point_potential(const bite_basis* basis, int64_t npts, const double* xyz,
                                          const double* F, int64_t nF, double* G, int64_t nG,
                                          const bite_exec_options* opts);
/* ndens densities in one call (bite::contract_point_potential with ndens, issue #46): F and G hold ndens
 * [point][mu] matrices one after another (nF = ndens*npts*nbf exactly, nG >= ndens*npts*nbf); the potential
 * integrals are evaluated once for all densities. A (pair, point) is skipped only if it would be skipped for every
 * density, so each G_s keeps the error bound of bite_contract_point_potential; ndens = 1 gives its bits. */
BITE_API int bite_contract_point_potential_multi(const bite_basis* basis, int64_t npts, const double* xyz,
                                                int64_t ndens, const double* F, int64_t nF, double* G, int64_t nG,
                                                const bite_exec_options* opts);

/* Point-potential plan (bite::PointPotentialPlan): the shell-pair data of bite_point_potential and
 * bite_contract_point_potential, built once per basis for many calls with few points each. The plan copies the
 * basis (the bite_basis may be destroyed afterwards) and is immutable: one plan may be used by several threads at
 * once. opts of create: only nthreads is used (construction); omega and screening stay per call (opts of every
 * evaluate / contract). Results are BIT-IDENTICAL to bite_point_potential / bite_contract_point_potential with the
 * plan's basis, for every omega, screening and thread count. bite_point_potential_plan_create holds the pair data
 * of every shell pair; _create_with_budget caps the bytes of the pair data at budget_bytes (>= 0, as in
 * bite_stored_jk_create): the plan keeps the pair data of the first shell pairs that fit and every call builds the
 * rest on the fly, with BIT-IDENTICAL results for every budget (only slower; 0 keeps none). The pair envelopes are
 * always kept. bite_point_potential_plan_memory_bytes reports the bytes actually held (never more than
 * budget_bytes plus the envelopes).
 * Calling any function with a destroyed plan is undefined behaviour (not detectable); destroy(NULL) is a no-op. */
typedef struct bite_point_potential_plan bite_point_potential_plan; /* opaque, immutable */
BITE_API int bite_point_potential_plan_create(bite_point_potential_plan** out, const bite_basis* basis,
                                              const bite_exec_options* opts);
BITE_API int bite_point_potential_plan_create_with_budget(bite_point_potential_plan** out, const bite_basis* basis,
                                                          int64_t budget_bytes, const bite_exec_options* opts);
BITE_API int bite_point_potential_plan_destroy(bite_point_potential_plan* plan);
/* nbf of the plan's basis, and the bytes held by its pair data (depends on the basis and budget only, not on the
 * nthreads of create). */
BITE_API int bite_point_potential_plan_nbf(const bite_point_potential_plan* plan, int64_t* nbf);
BITE_API int bite_point_potential_plan_memory_bytes(const bite_point_potential_plan* plan, int64_t* bytes);
/* out[point][mu][nu] (nout >= npts*nbf^2), as bite_point_potential. */
BITE_API int bite_point_potential_plan_evaluate(const bite_point_potential_plan* plan, int64_t npts, const double* xyz,
                                                double* out, int64_t nout, const bite_exec_options* opts);
/* G[point][mu] = sum_nu A[point][mu][nu] F[point][nu] (nF = npts*nbf exactly, nG >= npts*nbf), as
 * bite_contract_point_potential. F and G must not overlap. */
BITE_API int bite_point_potential_plan_contract(const bite_point_potential_plan* plan, int64_t npts, const double* xyz,
                                                const double* F, int64_t nF, double* G, int64_t nG,
                                                const bite_exec_options* opts);
/* ndens densities [s][point][mu] (nF = ndens*npts*nbf exactly, nG >= that), as bite_contract_point_potential_multi. */
BITE_API int bite_point_potential_plan_contract_multi(const bite_point_potential_plan* plan, int64_t npts,
                                                      const double* xyz, int64_t ndens, const double* F, int64_t nF,
                                                      double* G, int64_t nG, const bite_exec_options* opts);

/* Point-potential grid (bite::PointPotentialGrid, W52 Q42): a fixed point set whose potentials are evaluated once
 * and kept for repeated contractions (a COSX K build per SCF iteration on the same grid batch). create takes the
 * plan (the grid shares its state: the plan may be destroyed before the grid), the points, an optional factor hint (NULL with nhint = 0, or npts*nbf doubles
 * like F: the grid keeps the (pair, block)s a contraction with these factors would evaluate; NULL: factor 1
 * everywhere, covering factors |F| <= 1) and budget_bytes (>= 0; INT64_MAX: no cap) for the kept potentials; opts of create: nthreads, screening (selection) and omega (every
 * contract call must use the same omega). contract / contract_multi on the grid's points are BIT-IDENTICAL to
 * bite_point_potential_plan_contract / _contract_multi with the same points, for every hint, budget and thread
 * count. memory_bytes: bytes held (kept potentials, their index, the point copy). destroy(NULL) is a no-op; a destroyed
 * grid used again is undefined (robustness.md section 4). */
typedef struct bite_point_potential_grid bite_point_potential_grid; /* opaque, immutable */
BITE_API int bite_point_potential_grid_create(bite_point_potential_grid** out, const bite_point_potential_plan* plan,
                                              int64_t npts, const double* xyz, const double* factor_hint,
                                              int64_t nhint, int64_t budget_bytes, const bite_exec_options* opts);
BITE_API int bite_point_potential_grid_destroy(bite_point_potential_grid* grid);
BITE_API int bite_point_potential_grid_npts(const bite_point_potential_grid* grid, int64_t* npts);
BITE_API int bite_point_potential_grid_memory_bytes(const bite_point_potential_grid* grid, int64_t* bytes);
/* G[point][mu] (nF = npts*nbf exactly, nG >= npts*nbf); F and G must not overlap. */
BITE_API int bite_point_potential_grid_contract(const bite_point_potential_grid* grid, const double* F, int64_t nF,
                                                double* G, int64_t nG, const bite_exec_options* opts);
/* ndens densities [s][point][mu] (nF = ndens*npts*nbf exactly, nG >= that). */
BITE_API int bite_point_potential_grid_contract_multi(const bite_point_potential_grid* grid, int64_t ndens,
                                                      const double* F, int64_t nF, double* G, int64_t nG,
                                                      const bite_exec_options* opts);

/* ---- effective core potentials -------------------------------------------------------------- */
typedef struct bite_ecp_set bite_ecp_set;
typedef struct bite_ecp_centers bite_ecp_centers;
BITE_API int bite_load_gaussian94_ecp(bite_ecp_set** out, const char* path);
BITE_API int bite_ecp_set_destroy(bite_ecp_set* set);
/* One centre for each atom with an ECP, assigned to that atom's index. Z[natom], xyz[3*natom].
 * The returned centres own their potentials and can outlive the set. */
BITE_API int bite_make_ecp(bite_ecp_centers** out, const bite_ecp_set* set, int64_t natom,
                          const int* Z, const double* xyz);
BITE_API int bite_ecp_centers_destroy(bite_ecp_centers* centers);
/* out[mu][nu], nbf^2 doubles. */
BITE_API int bite_ecp(const bite_basis* basis, const bite_ecp_centers* centers, double* out, int64_t nout,
                     const bite_exec_options* opts);
/* D[mu][nu], out[atom][xyz]. shell_atom[nshell] assigns basis shells to atoms (NULL uses existing owners). */
BITE_API int bite_ecp_gradient(const bite_basis* basis, const bite_ecp_centers* centers,
                              const int64_t* shell_atom, int64_t natom, const double* D, int64_t nD,
                              double* out, int64_t nout, const bite_exec_options* opts);
/* Nuclear Hessian of sum D_mn <m|U|n> (bite::ecp_hessian): out[(3A+x)*3natom + 3B+y], 3natom x 3natom row-major
 * (nout >= 9*natom^2), exactly symmetric; function and ECP centres move with their atoms. shell_atom, natom and D as
 * bite_ecp_gradient (every ECP centre atom < natom). No screening. Shells must have l <= 8. */
BITE_API int bite_ecp_hessian(const bite_basis* basis, const bite_ecp_centers* centers,
                             const int64_t* shell_atom, int64_t natom, const double* D, int64_t nD,
                             double* out, int64_t nout, const bite_exec_options* opts);
/* Per-atom ECP derivative matrices for CPHF right-hand sides (bite::ecp_deriv_atoms): out[k][x][mu][nu] =
 * dU_mn/dR_{atoms[k],x} (functions and ECP centres of the atom move), row-major, nout >= 3*natoms_list*nbf^2,
 * exactly symmetric in mu, nu. shell_atom and natom as bite_ecp_gradient; atoms[natoms_list] in [0, natom), any
 * order, repeats allowed; every shell atom and ECP centre atom must be < natom (checked, as bite_ecp_gradient).
 * No screening. Shells must have l <= 10. */
BITE_API int bite_ecp_deriv_atoms(const bite_basis* basis, const bite_ecp_centers* centers,
                                 const int64_t* shell_atom, int64_t natom, const int64_t* atoms,
                                 int64_t natoms_list, double* out, int64_t nout, const bite_exec_options* opts);

/* ---- packed and pair-list three-centre tensors ---------------------------------------------------- */
/* Packed tensors over mu >= nu:  out[pair][P], pair = mu*(mu+1)/2 + nu,
 * nout >= nbf_orb*(nbf_orb+1)/2 * nbf_aux. */
BITE_API int bite_coulomb_3c_packed(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                        const bite_exec_options* opts);
BITE_API int bite_overlap_3c_packed(const bite_basis* orb, const bite_basis* aux, double* out, int64_t nout,
                                        const bite_exec_options* opts);

/* Significant orbital shell pairs (i >= j, sorted by i then j) under the screening of opts:
 * pairs[2*p] = i, pairs[2*p+1] = j for p < *npair. *npair always receives the number of pairs; if
 * `pairs` is NULL or capacity (in PAIRS, so pairs holds 2*capacity entries) < *npair, nothing is
 * written to `pairs` and BITE_ERR_BUFFER_TOO_SMALL is returned (pairs == NULL: BITE_OK, size query). */
BITE_API int bite_coulomb_3c_significant_pairs(const bite_basis* orb, const bite_basis* aux, int64_t* pairs,
                                                   int64_t capacity, int64_t* npair, const bite_exec_options* opts);
BITE_API int bite_overlap_3c_significant_pairs(const bite_basis* orb, const bite_basis* aux, int64_t* pairs,
                                                   int64_t capacity, int64_t* npair, const bite_exec_options* opts);
/* Doubles needed for a pair list: sum over p of nfunc(i_p) * nfunc(j_p) * nbf_aux. */
BITE_API int bite_pair_blocks_size(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs,
                                       int64_t npair, int64_t* ndoubles);
/* Pair-list layout: for every listed pair (j <= i) one block [mu in i][nu in j][P], blocks in list order. */
BITE_API int bite_coulomb_3c_pairs(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs,
                                       int64_t npair, double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_overlap_3c_pairs(const bite_basis* orb, const bite_basis* aux, const int64_t* pairs,
                                       int64_t npair, double* out, int64_t nout, const bite_exec_options* opts);

/* ---- shell-block engine ------------------------------------------------------------------------ */
/* An engine computes one shell block at a time (shells are addressed as (basis, index)). All bases
 * used with an engine must have the engine's angular type. The block is written to out[0..nout) and
 * its size is stored in *nwritten (may be NULL); if nout is too small nothing is written,
 * BITE_ERR_BUFFER_TOO_SMALL is returned and *nwritten holds the REQUIRED number of doubles. */
BITE_API int bite_engine_create(bite_engine** out, int spherical);
BITE_API int bite_engine_destroy(bite_engine* engine);
/* Bytes the engine holds now and a bound of the high-water mark of its scratch (Engine::workspace_bytes /
 * workspace_peak_bytes);
 * either pointer may be NULL. */
BITE_API int bite_engine_workspace_bytes(const bite_engine* e, int64_t* held, int64_t* peak);

BITE_API int bite_engine_overlap(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                     int64_t ib, double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_engine_kinetic(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                     int64_t ib, double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_engine_nuclear(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                     int64_t ib, int64_t ncharge, const double* charge, const double* xyz,
                                     double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_engine_multipole(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                       int64_t ib, const double* origin, int order, double* out, int64_t nout,
                                       int64_t* nwritten);
BITE_API int bite_engine_coulomb_2c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                        int64_t ib, double omega, double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_engine_coulomb_3c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                        int64_t ib, const bite_basis* bc, int64_t ic, double omega, double* out,
                                        int64_t nout, int64_t* nwritten);
BITE_API int bite_engine_overlap_3c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                        int64_t ib, const bite_basis* bc, int64_t ic, double* out, int64_t nout,
                                        int64_t* nwritten);
BITE_API int bite_engine_coulomb_4c(bite_engine* e, const bite_basis* ba, int64_t ia, const bite_basis* bb,
                                        int64_t ib, const bite_basis* bc, int64_t ic, const bite_basis* bd,
                                        int64_t id, double omega, double* out, int64_t nout, int64_t* nwritten);

/* ===== derivatives (bite/derivatives.hpp) ================================================== *
 * First derivatives with respect to CENTRE coordinates d/dA (libcint "ip" integrals are -d/dA).
 * Layouts (n = nbf of the basis / orb, m = nbf of aux), "ip1" = derivative w.r.t. the centre of the
 * FIRST function index:
 *   overlap/kinetic/nuclear_deriv      [3][mu][nu]            3 n^2        (nuclear: function part)
 *   multipole_deriv                    [3][comp][mu][nu]      3 ncomp n^2
 *   nuclear_charge_deriv               [ncharge][3]           sum_mn D_mn dV_mn/dC_k
 *   coulomb_2c_deriv                   [3][P][Q]              3 m^2
 *   coulomb_3c_deriv_orb, overlap_3c_deriv_orb   [3][mu][nu][P]   d/d centre of mu
 *   coulomb_3c_deriv_aux, overlap_3c_deriv_aux   [3][mu][nu][P]   d/d centre of P
 *   coulomb_4c_deriv                   [3][mu][nu][lam][sig]  3 n^4 (small systems only)
 * Same calling pattern as the energy drivers (trailing opts; omega in opts for the Coulomb classes).
 * Screening (threshold of opts): the 3c/4c derivative drivers skip blocks by a rigorous derivative bound;
 * bite_coulomb_3c_gradient by bound x density x coefficients; all others compute every block.
 * Gradient helpers write [natom][3] (nout >= 3*natom): dE/dR_atom of
 *   overlap: sum W_mn S_mn; kinetic: sum D_mn T_mn; nuclear: sum D_mn V_mn (function centres AND charge
 *   positions; charge k belongs to atom charge_atom[k], -1 = dropped; charge_atom NULL: charge k -> atom k);
 *   coulomb_3c: sum D_mn c_P (mn|P); coulomb_2c: sum c_P c2_Q (P|Q).
 *   shell_atom[nshell] gives the atom of every shell (NULL: the basis' own atoms, set by
 *   bite_basis_from_gaussian94; bite_basis_create leaves them unset -> error). Every atom index must
 *   be < natom. D, W are n x n (nD = n*n), c has m entries (nc = m); matrices need not be symmetric.
 * Differentiated shells must have l <= 9. */
BITE_API int bite_overlap_deriv(const bite_basis* basis, double* out, int64_t nout,
                                    const bite_exec_options* opts);
BITE_API int bite_kinetic_deriv(const bite_basis* basis, double* out, int64_t nout,
                                    const bite_exec_options* opts);
BITE_API int bite_nuclear_deriv(const bite_basis* basis, int64_t ncharge, const double* charge,
                                    const double* xyz, double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_nuclear_charge_deriv(const bite_basis* basis, int64_t ncharge, const double* charge,
                                           const double* xyz, const double* D, int64_t nD, double* out, int64_t nout,
                                           const bite_exec_options* opts);
BITE_API int bite_multipole_deriv(const bite_basis* basis, const double* origin, int order, double* out,
                                      int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_2c_deriv(const bite_basis* aux, double* out, int64_t nout,
                                       const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_deriv_orb(const bite_basis* orb, const bite_basis* aux, double* out,
                                           int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_deriv_aux(const bite_basis* orb, const bite_basis* aux, double* out,
                                           int64_t nout, const bite_exec_options* opts);
BITE_API int bite_overlap_3c_deriv_orb(const bite_basis* orb, const bite_basis* aux, double* out,
                                           int64_t nout, const bite_exec_options* opts);
BITE_API int bite_overlap_3c_deriv_aux(const bite_basis* orb, const bite_basis* aux, double* out,
                                           int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_4c_deriv(const bite_basis* orb, double* out, int64_t nout,
                                       const bite_exec_options* opts);

BITE_API int bite_overlap_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                       const double* W, int64_t nW, double* out, int64_t nout,
                                       const bite_exec_options* opts);
BITE_API int bite_kinetic_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                       const double* D, int64_t nD, double* out, int64_t nout,
                                       const bite_exec_options* opts);
BITE_API int bite_nuclear_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                       int64_t ncharge, const double* charge, const double* xyz,
                                       const int64_t* charge_atom, const double* D, int64_t nD, double* out,
                                       int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_gradient(const bite_basis* orb, const int64_t* orb_shell_atom,
                                          const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                          const double* D, int64_t nD, const double* c, int64_t nc, double* out,
                                          int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_2c_gradient(const bite_basis* aux, const int64_t* shell_atom, int64_t natom,
                                          const double* c, int64_t nc, const double* c2, int64_t nc2, double* out,
                                          int64_t nout, const bite_exec_options* opts);
/* Nuclear Hessian (bite/hessians.hpp) of sum c_P c2_Q (P|Q): out[(3A+x)*3natom + 3B+y], 3natom x 3natom
 * row-major (nout >= 9*natom^2), exactly symmetric, total second derivative w.r.t. atom positions; shell_atom,
 * natom, c, c2 and omega (opts) as bite_coulomb_2c_gradient. Shells must have l <= 8. */
BITE_API int bite_coulomb_2c_hessian(const bite_basis* aux, const int64_t* shell_atom, int64_t natom,
                                         const double* c, int64_t nc, const double* c2, int64_t nc2, double* out,
                                         int64_t nout, const bite_exec_options* opts);
/* Nuclear Hessian of sum D_mn c_P (mn|P) (RI-J term, D and c fixed), layout and symmetry as
 * bite_coulomb_2c_hessian; orb / aux shell atoms, natom, D, c and omega as bite_coulomb_3c_gradient (no screening).
 * Shells must have l <= 8. */
BITE_API int bite_coulomb_3c_hessian(const bite_basis* orb, const int64_t* orb_shell_atom, const bite_basis* aux,
                                         const int64_t* aux_shell_atom, int64_t natom, const double* D, int64_t nD,
                                         const double* c, int64_t nc, double* out, int64_t nout,
                                         const bite_exec_options* opts);
/* General weights (bite::coulomb_2c_hessian_general / coulomb_3c_hessian_general, BITE #50): nuclear Hessians of
 * sum_PQ G_PQ (P|Q) (G[naux][naux] row-major, nG = naux^2 exactly) and of sum_mnP Gamma_mn^P (mn|P) (Gamma[nbf][nbf][naux]
 * row-major, nGamma = nbf^2 naux exactly; e.g. the RI-K term Gamma_mn^P = sum_ij C_mi C_nj d_ij^P); neither need be
 * symmetric. Layout, shell atoms, natom and omega as bite_coulomb_2c_hessian / bite_coulomb_3c_hessian; the 3c form
 * screens triples by opts->screening / threshold as the C++ form (NULL opts: rigorous, 1e-14). Shells l <= 8. */
BITE_API int bite_coulomb_2c_hessian_general(const bite_basis* aux, const int64_t* shell_atom, int64_t natom,
                                             const double* G, int64_t nG, double* out, int64_t nout,
                                             const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_hessian_general(const bite_basis* orb, const int64_t* orb_shell_atom,
                                             const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                             const double* Gamma, int64_t nGamma, double* out, int64_t nout,
                                             const bite_exec_options* opts);
/* Low-rank weights (bite::coulomb_3c_hessian_lowrank): nuclear Hessian of sum_mnP Gamma_mn^P (mn|P) with
 * Gamma_mn^P = sum_{t<rank} a[m][t] b[n][t] c[P][t]; a, b: nbf x rank (na = nb = nbf rank exactly), c: naux x rank
 * (nc = naux rank exactly), row-major. The RI-K term: one t per pair i <= j of occupied orbitals (a = C_i, b = C_j,
 * c = d_ij, doubled for i < j). Cheaper than the dense general form for small rank (rank <= 9: shared R evaluation;
 * above that the callback route); the result agrees with it to 1e-13 relative. Everything else as
 * bite_coulomb_3c_hessian_general. rank = 0: zero result. */
BITE_API int bite_coulomb_3c_hessian_lowrank(const bite_basis* orb, const int64_t* orb_shell_atom,
                                             const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                             const double* a, int64_t na, const double* b, int64_t nb,
                                             const double* c, int64_t nc, int64_t rank, double* out, int64_t nout,
                                             const bite_exec_options* opts);
/* Callback form of bite_coulomb_3c_hessian_general (bite::Coulomb3cWeights): the caller supplies Gamma_mn^P per
 * orbital shell pair instead of the dense tensor (Gamma is never stored by bite).
 *   block(user, ish, jsh, buf): write buf[x][y][P] = Gamma[offset(ish) + x][offset(jsh) + y][P] for every function x
 *     of orbital shell ish, y of jsh and every auxiliary function P (nfunc(ish) nfunc(jsh) naux doubles, row-major,
 *     NOT zeroed); return 0 on success, any non-zero value to abort: the call then returns BITE_ERR_INTERNAL with
 *     "block callback returned <code>" in bite_last_error() and the result array is left UNCHANGED (it is written
 *     only after every block / bound call has succeeded). The first failure stops new tasks, but threads that are
 *     already working still call block / bound until their current task ends, so the callbacks must tolerate calls
 *     after one of them has returned an error.
 *   bound(user, ish, jsh, &B) (may be NULL): for ish >= jsh set B to an upper bound of |Gamma_mn^P| over m in ish,
 *     n in jsh (both orders) and every P; with screening a pair whose rigorous bound is below the threshold is
 *     skipped without calling block. Non-zero return aborts as for block. A bound that is too small breaks the
 *     error guarantee.
 *   symmetric: 0 = block is called for (ish, jsh) and (jsh, ish) and the pair enters as Gamma_mn + Gamma_nm (correct
 *     for every Gamma); non-zero = the CALLER guarantees Gamma_mn^P = Gamma_nm^P for all m, n, P, block is called for
 *     ish >= jsh only and an off-diagonal block counts twice (wrong results, not detected, otherwise).
 * THREADING: block and bound are called CONCURRENTLY from several threads (opts->nthreads; for different pairs, the
 * same pair is never requested twice at once) and must be thread-safe; user is passed through untouched and is
 * shared by all threads. They run inside bite's parallel region on bite's threads and must not call back into bite
 * handles of the same call, throw (C++ exceptions or longjmp across the call are undefined behaviour) or exit: report
 * failure by the return code. Only block / bound are called, before the call returns. Everything else (shell atoms,
 * natom, out, opts, screening, l <= 8) as bite_coulomb_3c_hessian_general. */
typedef int (*bite_hessian_block_fn)(void* user, int64_t ish, int64_t jsh, double* buf);
typedef int (*bite_hessian_bound_fn)(void* user, int64_t ish, int64_t jsh, double* bound);
BITE_API int bite_coulomb_3c_hessian_general_cb(const bite_basis* orb, const int64_t* orb_shell_atom,
                                                const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                                bite_hessian_block_fn block, bite_hessian_bound_fn bound,
                                                int symmetric, void* user, double* out, int64_t nout,
                                                const bite_exec_options* opts);
/* Nuclear Hessians of sum W_mn S_mn, sum D_mn T_mn and sum D_mn V_mn (bite/hessians.hpp): layout and symmetry
 * as bite_coulomb_2c_hessian (out[(3A+x)*3natom + 3B+y], nout >= 9*natom^2); shell_atom, natom, W / D and, for
 * the nuclear attraction, ncharge, charge, xyz and charge_atom (NULL: charge k on atom k; -1: fixed charge) as
 * bite_overlap_gradient / bite_kinetic_gradient / bite_nuclear_gradient. omega is not used. Shells must have
 * l <= 8. */
BITE_API int bite_overlap_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                      const double* W, int64_t nW, double* out, int64_t nout,
                                      const bite_exec_options* opts);
BITE_API int bite_kinetic_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                      const double* D, int64_t nD, double* out, int64_t nout,
                                      const bite_exec_options* opts);
BITE_API int bite_nuclear_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                      int64_t ncharge, const double* charge, const double* xyz,
                                      const int64_t* charge_atom, const double* D, int64_t nD, double* out,
                                      int64_t nout, const bite_exec_options* opts);
/* Per-atom nuclear-attraction derivative matrices for CPHF right-hand sides (bite::nuclear_deriv_atoms):
 * out[k][x][mu][nu] = dV_mn/dR_{atoms[k],x} (functions and charges of the atom move), row-major,
 * nout >= 3*natoms_list*nbf^2, exactly symmetric in mu, nu. shell_atom, natom, ncharge, charge, xyz and
 * charge_atom as bite_nuclear_gradient; atoms[natoms_list] in [0, natom), any order, repeats allowed.
 * omega is not used. Shells must have l <= 9. */
BITE_API int bite_nuclear_deriv_atoms(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                          int64_t ncharge, const double* charge, const double* xyz,
                                          const int64_t* charge_atom, const int64_t* atoms, int64_t natoms_list,
                                          double* out, int64_t nout, const bite_exec_options* opts);
/* Nuclear Hessians of sum D_mn <m|(x-Ox)^i (y-Oy)^j (z-Oz)^k|n> (bite::multipole_hessian), i+j+k = order (0..4),
 * components as bite_multipole: out[c][(3A+x)*3natom + 3B+y], ncomp = bite_multipole_ncomp(order) matrices of
 * 3natom x 3natom, nout >= ncomp*9*natom^2, each exactly symmetric; the origin origin[3] is fixed (only the
 * functions move), so the row sums are the origin derivative, not zero. shell_atom and natom as
 * bite_overlap_gradient. omega is not used. Shells must have l <= 8. */
BITE_API int bite_multipole_hessian(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                        const double* origin, int order, const double* D, int64_t nD, double* out,
                                        int64_t nout, const bite_exec_options* opts);
/* Per-atom multipole derivative matrices (bite::multipole_deriv_atoms): out[k][x][c][mu][nu] =
 * d<mu|(x-Ox)^i (y-Oy)^j (z-Oz)^k|nu>/dR_{atoms[k],x} (functions of the atom move, origin fixed), row-major,
 * nout >= 3*ncomp*natoms_list*nbf^2, exactly symmetric in mu, nu. shell_atom and natom as bite_overlap_gradient;
 * atoms[natoms_list] in [0, natom), any order, repeats allowed. omega is not used. Shells must have l <= 9. */
BITE_API int bite_multipole_deriv_atoms(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                            const double* origin, int order, const int64_t* atoms,
                                            int64_t natoms_list, double* out, int64_t nout,
                                            const bite_exec_options* opts);

/* Derivatives of the spin-free X2C-1e integral W = sum_x <d_x mu | V_nuc | d_x nu> (bite_pnucp; bite/relativistic.hpp):
 * bite_pnucp_deriv_atoms: out[k][x][mu][nu] = dW_mn/dR_{atoms[k],x}, arguments, layout, symmetry and checks of
 * bite_nuclear_deriv_atoms. bite_pnucp_gradient: out[atom][xyz] = sum_mn D_mn dW_mn/dR_{atom,xyz}, arguments and
 * checks of bite_nuclear_gradient. Functions and charges of an atom move together (charge_atom NULL: charge k on
 * atom k; -1: fixed). omega is not used. Shells must have l <= 8. */
BITE_API int bite_pnucp_deriv_atoms(const bite_basis* basis, const int64_t* shell_atom, int64_t natom,
                                        int64_t ncharge, const double* charge, const double* xyz,
                                        const int64_t* charge_atom, const int64_t* atoms, int64_t natoms_list,
                                        double* out, int64_t nout, const bite_exec_options* opts);
BITE_API int bite_pnucp_gradient(const bite_basis* basis, const int64_t* shell_atom, int64_t natom, int64_t ncharge,
                                     const double* charge, const double* xyz, const int64_t* charge_atom,
                                     const double* D, int64_t nD, double* out, int64_t nout,
                                     const bite_exec_options* opts);
/* Per-atom derivative J / K matrices (bite::coulomb_4c_deriv_jk) for CPHF right-hand sides:
 * J[d][k][x][mu][nu] = sum_ls D[d]_ls d(mu nu|la si)/dR_{atoms[k],x}, K[d][k][x][mu][nu] = sum_ls D[d]_ls
 * d(mu la|nu si)/dR_{atoms[k],x} (all centres of the atom move; D symmetrised), row-major
 * [ndens][natoms_list][3][nbf][nbf], exactly symmetric in mu, nu. J or K may be NULL (not computed), else nJ / nK
 * >= ndens*natoms_list*3*nbf^2. shell_atom (NULL: the basis's owners) and natom as bite_coulomb_4c_gradient;
 * atoms[natoms_list] in [0, natom), any order, repeats allowed. omega and screening (opts) as
 * bite_coulomb_4c_gradient (rigorous per element: each skipped quartet changes each element by less than the
 * threshold); buffer_bytes caps the accumulation buffers alive at a time (results do not depend on it).
 * Shells must have l <= 9. */
BITE_API int bite_coulomb_4c_deriv_jk(const bite_basis* orb, const int64_t* shell_atom, int64_t natom,
                                      int64_t ndens, const double* D, int64_t nD, const int64_t* atoms,
                                      int64_t natoms_list, double* J, int64_t nJ, double* K, int64_t nK,
                                      const bite_exec_options* opts);
/* Density-contracted gradient. Da and Db each hold nterm row-major nbf x nbf matrices.
 * cj and ck each hold nterm weights (or NULL with length zero for no contribution).
 * out[atom][xyz]; shell_atom[nshell] or NULL to use the basis's existing owners. */
BITE_API int bite_coulomb_4c_gradient(const bite_basis* orb, const int64_t* shell_atom, int64_t natom,
                                    int64_t nterm, const double* Da, int64_t nDa, const double* Db, int64_t nDb,
                                    const double* cj, int64_t ncj, const double* ck, int64_t nck,
                                    double* out, int64_t nout, const bite_exec_options* opts);
/* Nuclear Hessian (bite::coulomb_4c_hessian) of the J/K four-centre energies of bite_coulomb_4c_gradient at fixed
 * densities: layout and symmetry as bite_coulomb_2c_hessian (out[(3A+x)*3natom + 3B+y], nout >= 9*natom^2);
 * shell_atom, natom, nterm, Da, Db, cj, ck, omega and screening (opts) as bite_coulomb_4c_gradient. Shells must
 * have l <= 8. */
BITE_API int bite_coulomb_4c_hessian(const bite_basis* orb, const int64_t* shell_atom, int64_t natom,
                                     int64_t nterm, const double* Da, int64_t nDa, const double* Db, int64_t nDb,
                                     const double* cj, int64_t ncj, const double* ck, int64_t nck,
                                     double* out, int64_t nout, const bite_exec_options* opts);

/* ---- shell-block derivative engine (bite::DerivEngine) ---------------------------------------- *
 * Same rules as bite_engine_* (one per thread; shells addressed as (basis, index) with the engine's
 * angular type; *nwritten = size of the block, may be NULL; nout too small: nothing written,
 * BITE_ERR_BUFFER_TOO_SMALL and *nwritten = REQUIRED size). Blocks (row-major, last index fastest,
 * dim = functions of the shell) hold ALL centres, d/d(centre):
 *   overlap, kinetic, nuclear, coulomb_2c     [2][3][a][b]           centres A, B (nuclear: function part)
 *   nuclear_all                               [2+ncharge][3][a][b]   A, B, then every charge position
 *   multipole (order 0..4)                    [2][3][ncomp][a][b]    A, B (origin derivative = -(A + B))
 *   coulomb_3c, overlap_3c                    [3][3][a][b][c]        A, B, C
 *   coulomb_4c                                [4][3][a][b][c][d]     A, B, C, D                        */
typedef struct bite_deriv_engine bite_deriv_engine; /* opaque, one per thread */
BITE_API int bite_deriv_engine_create(bite_deriv_engine** out, int spherical);
BITE_API int bite_deriv_engine_destroy(bite_deriv_engine* engine);
BITE_API int bite_deriv_engine_workspace_bytes(const bite_deriv_engine* e, int64_t* held, int64_t* peak);
BITE_API int bite_deriv_engine_overlap(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                           const bite_basis* bb, int64_t ib, double* out, int64_t nout,
                                           int64_t* nwritten);
BITE_API int bite_deriv_engine_kinetic(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                           const bite_basis* bb, int64_t ib, double* out, int64_t nout,
                                           int64_t* nwritten);
BITE_API int bite_deriv_engine_nuclear(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                           const bite_basis* bb, int64_t ib, int64_t ncharge, const double* charge,
                                           const double* xyz, double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_deriv_engine_nuclear_all(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                               const bite_basis* bb, int64_t ib, int64_t ncharge,
                                               const double* charge, const double* xyz, double* out, int64_t nout,
                                               int64_t* nwritten);
BITE_API int bite_deriv_engine_multipole(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                             const bite_basis* bb, int64_t ib, const double* origin, int order,
                                             double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_deriv_engine_coulomb_2c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                              const bite_basis* bb, int64_t ib, double omega, double* out,
                                              int64_t nout, int64_t* nwritten);
BITE_API int bite_deriv_engine_coulomb_3c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                              const bite_basis* bb, int64_t ib, const bite_basis* bc, int64_t ic,
                                              double omega, double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_deriv_engine_overlap_3c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                              const bite_basis* bb, int64_t ib, const bite_basis* bc, int64_t ic,
                                              double* out, int64_t nout, int64_t* nwritten);
BITE_API int bite_deriv_engine_coulomb_4c(bite_deriv_engine* e, const bite_basis* ba, int64_t ia,
                                              const bite_basis* bb, int64_t ib, const bite_basis* bc, int64_t ic,
                                              const bite_basis* bd, int64_t id, double omega, double* out,
                                              int64_t nout, int64_t* nwritten);
/* Element bounds for a caller's own bite_deriv_engine_coulomb_3c loop (bite::coulomb_3c_deriv_bounds): every
 * element of the [3][3][a][b][c] block of (orb shell pairs[2k], orb shell pairs[2k+1] | aux shell p) satisfies
 *   |element| <= max(pair_qd[k] * aux_q[p], pair_q[k] * aux_qd[p])
 * (rigorous up to rounding and underflow, see bite/derivatives.hpp). Skipping a triple when
 * |weight| * bound * sum|Gamma over the block| < threshold changes every gradient element by less than the
 * threshold per skipped triple. pairs[2*npair]: shell indices of orb in [0, nshell(orb)), in EITHER order (i < j
 * allowed, unlike the other pair lists) and any list order. Outputs: pair_q, pair_qd (Q_ab, Qd_ab per listed pair)
 * with capacity pair_capacity entries each, which must be >= npair; aux_q, aux_qd (Q_P, Qd_P per auxiliary SHELL)
 * with capacity aux_capacity entries each, which must be >= nshell(aux). A smaller capacity gives
 * BITE_ERR_BUFFER_TOO_SMALL (NULL with capacity 0 is a size query). opts: omega (must be the omega of the engine
 * calls) and nthreads; screening fields are validated but not used. Orb and aux must have the same angular type,
 * shells l <= 9. No atom indices are involved. Nothing is written on failure. */
BITE_API int bite_coulomb_3c_deriv_bounds(const bite_basis* orb, const int64_t* pairs, int64_t npair,
                                          const bite_basis* aux, double* pair_q, double* pair_qd,
                                          int64_t pair_capacity, double* aux_q, double* aux_qd,
                                          int64_t aux_capacity, const bite_exec_options* opts);
/* Per-atom contracted RI derivatives (bite::coulomb_3c_deriv_atoms_density / _coefficients, coulomb_2c_deriv_atoms;
 * total derivative w.r.t. atom atoms[k], every orbital and auxiliary function of the atom moving), row-major, out
 * overwritten (n = nbf(orb), m = nbf(aux), K = natoms_list):
 *   density       out[d][k][x][P]      = sum_mn D[d][m][n] d(mn|P)/dR_{atoms[k],x} nout >= ndens*K*3*m, nD = ndens*n*n
 *   coefficients  out[v][k][x][mu][nu] = sum_P c[v][P] d(mn|P)/dR_{atoms[k],x}   nout >= nvec*K*3*n*n, nc = nvec*m
 *   2c            out[v][k][x][P]      = sum_Q d(P|Q)/dR_{atoms[k],x} c[v][Q]   nout >= nvec*K*3*m, nc = nvec*m
 * orb / aux shell atoms and natom as bite_coulomb_3c_gradient (2c: as bite_coulomb_2c_gradient); atoms[natoms_list]
 * in [0, natom), any order, repeats allowed. omega and screening from opts (3c forms: decided per density / vector,
 * a triple is skipped for density d (vector v) when its rigorous element bound times the weight sum of d (v) over the
 * triple is below the threshold, so each result equals that of a call with it alone; 2c: exact). Shells l <= 9. */
BITE_API int bite_coulomb_3c_deriv_atoms_density(const bite_basis* orb, const int64_t* orb_shell_atom,
                                                 const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                                 int64_t ndens, const double* D, int64_t nD, const int64_t* atoms,
                                                 int64_t natoms_list, double* out, int64_t nout,
                                                 const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_deriv_atoms_coefficients(const bite_basis* orb, const int64_t* orb_shell_atom,
                                                      const bite_basis* aux, const int64_t* aux_shell_atom,
                                                      int64_t natom, int64_t nvec, const double* c, int64_t nc,
                                                      const int64_t* atoms, int64_t natoms_list, double* out,
                                                      int64_t nout, const bite_exec_options* opts);
BITE_API int bite_coulomb_2c_deriv_atoms(const bite_basis* aux, const int64_t* shell_atom, int64_t natom, int64_t nvec,
                                         const double* c, int64_t nc, const int64_t* atoms, int64_t natoms_list,
                                         double* out, int64_t nout, const bite_exec_options* opts);
/* MO-transformed per-atom RI derivatives (bite::coulomb_3c_deriv_atoms_mo / _half; RI-K CPHF and Hessians), total
 * derivative w.r.t. atoms[k] as above, out overwritten (n = nbf(orb), m = nbf(aux), K = natoms_list):
 *   mo    out[k][x][p][i][P]  = sum_mn c1[m][p] c2[n][i] d(mn|P)/dR_{atoms[k],x}   nout >= K*3*nmo1*nmo2*m
 *   half  out[k][x][mu][i][P] = sum_n c2[n][i] d(mu n|P)/dR_{atoms[k],x}          nout >= K*3*n*nmo2*m
 * c1: n x nmo1 row-major (nc1 = n*nmo1), c2: n x nmo2 (nc2 = n*nmo2). Shell atoms, natom, atoms, omega and screening
 * as bite_coulomb_3c_deriv_atoms_density (a triple is skipped when its rigorous element bound times the coefficient
 * weight of its shells is below the threshold); opts->buffer_bytes caps the intermediate blocks. The streamed
 * (callback) form of the C++ API has no C counterpart: batch the atom list instead. */
BITE_API int bite_coulomb_3c_deriv_atoms_mo(const bite_basis* orb, const int64_t* orb_shell_atom, const bite_basis* aux,
                                            const int64_t* aux_shell_atom, int64_t natom, const double* c1, int64_t nmo1,
                                            int64_t nc1, const double* c2, int64_t nmo2, int64_t nc2,
                                            const int64_t* atoms, int64_t natoms_list, double* out, int64_t nout,
                                            const bite_exec_options* opts);
BITE_API int bite_coulomb_3c_deriv_atoms_half(const bite_basis* orb, const int64_t* orb_shell_atom,
                                              const bite_basis* aux, const int64_t* aux_shell_atom, int64_t natom,
                                              const double* c2, int64_t nmo2, int64_t nc2, const int64_t* atoms,
                                              int64_t natoms_list, double* out, int64_t nout,
                                              const bite_exec_options* opts);
/* ===== end of derivatives ===================================================================== */

/* ===== contracted drivers (bite/density_fitting.hpp, bite/fock.hpp) ======================= *
 * Three-index integrals contracted on the fly (the tensor is never stored), density fitting and
 * integral-direct J/K. n = nbf(orb), m = nbf(aux); several densities / vectors are stored one after
 * another (D: ndens*n*n, gamma / c: ndens*m, J / K: ndens*n*n), every matrix row-major.
 *   bite_contract_3c_density       gamma[d][P] = sum_mn D[d][m][n] T[m][n][P]
 *   bite_contract_3c_coefficients  J[d][m][n]  = sum_P c[d][P] T[m][n][P]
 *     T = (mn|P) (BITE_METRIC_COULOMB, operator by opts->omega) or <mnP> (BITE_METRIC_OVERLAP).
 *     Only the symmetric part of D contributes (non-symmetric input is fine). Screening: the rigorous
 *     bound of the dense drivers, and additionally bound * max|D block| (or max|c shell|) < threshold
 *     (default 1e-14); BITE_SCREEN_OFF = exact. Results are bit-identical for every thread count.
 *   bite_function_integrals        out[mu] = int chi_mu d^3r (nout >= nbf)
 *   bite_fitter_*                  factorised metric M ((P|Q) or <P|Q>) of an auxiliary basis, reusable:
 *     fit: c = M^-1 gamma (Cholesky; pseudo-inverse via eigen-decomposition if the metric is not
 *     positive definite or its condition estimate exceeds max_condition), optional exact charge
 *     conservation sum_P c_P int chi_P = Tr(D S). A bite_fitter is immutable after creation
 *     (thread-safe for concurrent use).
 *   bite_coulomb_matrix_ri         RI-J: J = sum_P c_P (mn|P) with the Coulomb-metric fit
 *   bite_build_jk                  J[d][m][n] = sum_ls (mn|ls) D_ls, K[d][m][n] = sum_ls (ml|ns) D_ls
 *     (D symmetrised; J or K may be NULL = not computed; 8-fold symmetry, Schwarz + density-weighted
 *     screening, range separation by opts->omega; bit-identical for every thread count).
 * Inputs carry their exact length (nD = ndens*n*n, ngamma / nc = ndens*m, ncharges = nvec), outputs
 * their capacity (nJ, nc, ...). `results` (bite_fit_result[ndens or nvec]) may be NULL (not wanted),
 * else nresults >= that count. A NULL bite_exec_options / bite_fit_options means the defaults. */
typedef enum bite_metric { BITE_METRIC_COULOMB = 0, BITE_METRIC_OVERLAP = 1 } bite_metric;
typedef enum bite_fit_solver {
  BITE_FIT_SOLVER_AUTO = 0,
  BITE_FIT_SOLVER_CHOLESKY = 1, /* fails (BITE_ERR_INTERNAL) if M is not positive definite */
  BITE_FIT_SOLVER_EIGEN = 2
} bite_fit_solver;
typedef enum bite_fit_method { BITE_FIT_CHOLESKY = 0, BITE_FIT_EIGEN_PSEUDOINVERSE = 1 } bite_fit_method;

typedef struct bite_fit_options {
  bite_exec_options exec; /* threads, omega, screening of all integrals involved */
  int metric;               /* bite_metric */
  int conserve_charge;      /* non-zero: Lagrange constraint sum_P c_P int chi_P = Tr(D S) */
  int solver;               /* bite_fit_solver */
  double max_condition;     /* pseudo-inverse cut lambda_max / max_condition (default 1e12) */
} bite_fit_options;

typedef struct bite_fit_info {
  int method;         /* bite_fit_method */
  double condition;   /* Cholesky: 1-norm condition estimate; eigen: lambda_max / lambda_min */
  double lambda_min;  /* eigen path only */
  double lambda_max;
  int64_t ndropped;   /* eigenvectors dropped by the pseudo-inverse */
  char note[128];     /* why the eigen path was taken ("" for Cholesky); NUL-terminated, truncated if longer */
} bite_fit_info;

typedef struct bite_fit_result {
  double charge_target; /* Tr(D S) (charge conservation only) */
  double charge_fit;    /* sum_P c_P int chi_P */
  double lagrange;      /* Lagrange multiplier of the charge constraint */
  double projection;    /* c^T gamma */
  double metric_norm;   /* c^T M c (Coulomb metric: (rho_fit|rho_fit)) */
  double residual;      /* max|M c - gamma - lagrange n| / max|gamma| */
} bite_fit_result;

typedef struct bite_fitter bite_fitter; /* opaque */

/* exec = bite_exec_options_init defaults, metric Coulomb, no charge conservation, solver auto, 1e12 */
BITE_API int bite_fit_options_init(bite_fit_options* opts);

BITE_API int bite_contract_3c_density(const bite_basis* orb, const bite_basis* aux, int metric,
                                          int64_t ndens, const double* D, int64_t nD, double* gamma, int64_t ngamma,
                                          const bite_exec_options* opts);
BITE_API int bite_contract_3c_coefficients(const bite_basis* orb, const bite_basis* aux, int metric,
                                               int64_t nvec, const double* c, int64_t nc, double* J, int64_t nJ,
                                               const bite_exec_options* opts);
BITE_API int bite_function_integrals(const bite_basis* basis, double* out, int64_t nout);

BITE_API int bite_fitter_create(bite_fitter** out, const bite_basis* aux, const bite_fit_options* opts);
/* Set metric factorisation, inverse-root and diagnostics threads independently where the backend permits.
 * Zero follows opts->exec.nthreads. One fixes the MKL metric operations to one thread. Negative or above 4096
 * (bite::max_nthreads): BITE_ERR_INVALID_ARGUMENT. */
BITE_API int bite_fitter_create_with_metric_threads(bite_fitter** out, const bite_basis* aux,
                                                   const bite_fit_options* opts, int metric_threads);
BITE_API int bite_fitter_destroy(bite_fitter* fitter);
BITE_API int bite_fitter_naux(const bite_fitter* fitter, int64_t* naux);
BITE_API int bite_fitter_info(const bite_fitter* fitter, bite_fit_info* info);
BITE_API int bite_fitter_fit(const bite_fitter* fitter, const bite_basis* orb, int64_t ndens, const double* D,
                                 int64_t nD, double* c, int64_t nc, bite_fit_result* results, int64_t nresults);
/* c = M^-1 gamma for nvec vectors; with conserve_charge and charges != NULL (ncharges = nvec values) constrained */
BITE_API int bite_fitter_solve(const bite_fitter* fitter, int64_t nvec, const double* gamma, int64_t ngamma,
                                   const double* charges, int64_t ncharges, double* c, int64_t nc,
                                   bite_fit_result* results, int64_t nresults);
/* RI-J with this fitter: J = sum_P c_P (mn|P), c = fit(D) (Coulomb 3c integrals whatever the metric) */
BITE_API int bite_fitter_coulomb_matrix(const bite_fitter* fitter, const bite_basis* orb, int64_t ndens,
                                            const double* D, int64_t nD, double* J, int64_t nJ);
/* Density-fitting B tensor, with the options captured by bite_fitter_create. The packed and pair
 * layouts are the same as bite_coulomb_3c_packed and bite_coulomb_3c_pairs. The range form writes
 * just auxiliary columns q0 <= Q < q1, contiguous in each row. */
BITE_API int bite_fitter_b_tensor_packed(const bite_fitter* fitter, const bite_basis* orb, double* out, int64_t nout);
BITE_API int bite_fitter_b_tensor_pairs(const bite_fitter* fitter, const bite_basis* orb, const int64_t* pairs,
                                       int64_t npair, double* out, int64_t nout);
BITE_API int bite_fitter_b_tensor_pairs_range(const bite_fitter* fitter, const bite_basis* orb, const int64_t* pairs,
                                             int64_t npair, int64_t q0, int64_t q1, double* out, int64_t nout);
BITE_API int bite_fit_density(const bite_basis* orb, const bite_basis* aux, int64_t ndens, const double* D,
                                  int64_t nD, double* c, int64_t nc, bite_fit_result* results, int64_t nresults,
                                  const bite_fit_options* opts);
BITE_API int bite_coulomb_matrix_ri(const bite_basis* orb, const bite_basis* aux, int64_t ndens,
                                        const double* D, int64_t nD, double* J, int64_t nJ,
                                        const bite_exec_options* opts);
BITE_API int bite_build_jk(const bite_basis* orb, int64_t ndens, const double* D, int64_t nD, double* J,
                               int64_t nJ, double* K, int64_t nK, const bite_exec_options* opts);
/* ===== end of contracted drivers ============================================================== */

/* ---- RI exchange from a stored B tensor, with LK screening (bite/ri_exchange.hpp) -------------- */
typedef struct bite_ri_exchange bite_ri_exchange; /* opaque */
/* B: the output of bite_fitter_b_tensor_pairs for the same orb, pairs and fitter (nB = bite_pair_blocks_size).
 * It is NOT copied: keep it alive and unchanged until bite_ri_exchange_destroy (basis and fitter may go).
 * threshold: every element of K is within threshold * ncol of the unscreened K (up to rounding); <= 0: no
 * screening; 1e-10 is the C++ default. buffer_bytes: memory for half-transformed integrals, 0 = 256 MiB.
 * nthreads <= 0: OpenMP default. The cap of bite_set_workspace_bytes_max is taken at creation. */
BITE_API int bite_ri_exchange_create(bite_ri_exchange** out, const bite_basis* orb, const bite_fitter* fitter,
                                     const int64_t* pairs, int64_t npair, const double* B, int64_t nB, int nthreads,
                                     double threshold, int64_t buffer_bytes);
BITE_API int bite_ri_exchange_destroy(bite_ri_exchange* rik);
/* K[d][m][n] = sum_i w_i sum_Q Z[m][i][Q] Z[n][i][Q], i over the ncol[d] columns of density d, Z = C^T B. C: nbf x R
 * row-major, R = sum of ncol, columns of density 0 first (nC = nbf * R). w: R weights of any sign, or NULL with
 * nw = 0 (all 1). K: ndens * nbf^2, overwritten. Bit-identical for every thread count; one call at a time per
 * handle. */
BITE_API int bite_ri_exchange_compute(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C,
                                      int64_t nC, const double* w, int64_t nw, double* K, int64_t nK);
/* The same, but only if the screened path runs: *done = 1 and K, or *done = 0 and K untouched (nothing to screen: the
 * caller's own K builder may be the better choice). */
BITE_API int bite_ri_exchange_compute_if_screened(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol,
                                                  const double* C, int64_t nC, const double* w, int64_t nw, double* K,
                                                  int64_t nK, int* done);
/* Exchange of response densities, npert perturbations at once: V[p][d] = K[C_d Y[p]_d^T + Y[p]_d C_d^T] C_d, unscreened.
 * C: the fixed (occupied) orbitals, nbf x R row-major as above; Y: npert blocks of the same shape (nY = npert * nbf * R).
 * V: overwritten, nV = npert * nbf * R: for each p the matrices V[p][d], nbf x ncol[d] row-major, one after the other.
 * The virtual-occupied block of coupled-perturbed equations is Cvirt^T V. Bit-identical for every thread count. V must not
 * overlap C or Y (BITE_ERR_INVALID_ARGUMENT). */
BITE_API int bite_ri_exchange_response(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C,
                                       int64_t nC, int64_t npert, const double* Y, int64_t nY, double* V, int64_t nV);
/* Upper bounds for that call: scratch of one thread (what the workspace cap counts; without the packing buffers of the
 * matrix products) and the shared buffer (NULL: not wanted). */
BITE_API int bite_ri_exchange_response_bytes(const bite_ri_exchange* rik, int64_t ncol_total, int64_t npert,
                                             int64_t* thread_bytes, int64_t* buffer_bytes);
/* Scratch of one thread for ncol_total columns (what the workspace cap counts). */
BITE_API int bite_ri_exchange_thread_bytes(const bite_ri_exchange* rik, int64_t ncol_total, int64_t* bytes);
/* The last call: 1 if the screened path ran, and its work relative to the unscreened one (NULL: not wanted). */
BITE_API int bite_ri_exchange_screened(const bite_ri_exchange* rik, int* screened, double* half_fraction,
                                       double* product_fraction);

/* ---- stored four-centre integrals for repeated J/K builds ------------------------------------ */
typedef struct bite_stored_jk bite_stored_jk;
BITE_API int bite_stored_jk_bytes_needed(const bite_basis* orb, int64_t* bytes, const bite_exec_options* opts);
/* Returns BITE_ERR_OUT_OF_MEMORY if the integral storage exceeds budget_bytes. */
BITE_API int bite_stored_jk_create(bite_stored_jk** out, const bite_basis* orb, int64_t budget_bytes,
                                  const bite_exec_options* opts);
BITE_API int bite_stored_jk_destroy(bite_stored_jk* stored);
/* D, J and K have the same layouts as bite_build_jk. Omit J or K with a NULL pointer and zero
 * capacity. A nonzero nonsymmetric_k computes K of the density as passed. Omega is fixed at creation. */
BITE_API int bite_stored_jk_contract(const bite_stored_jk* stored, int64_t ndens, const double* D, int64_t nD,
                                    double* J, int64_t nJ, double* K, int64_t nK, int nonsymmetric_k,
                                    const bite_exec_options* opts);
BITE_API int bite_stored_jk_save(const bite_stored_jk* stored, const char* path);
/* The basis, omega and screening threshold must match the saved values. A rejected file, including
 * one that exceeds budget_bytes, returns BITE_ERR_IO with the reason in bite_last_error(). */
BITE_API int bite_stored_jk_load(bite_stored_jk** out, const char* path, const bite_basis* orb, int64_t budget_bytes,
                                const bite_exec_options* opts);
/* Streaming forms (StoredJK::open_streaming / create_streaming): the stored values stay in the file and
 * every contract reads them back, at most buffer_bytes of them in memory at once; bit-identical results.
 * open_streaming returns BITE_ERR_IO for a rejected file or a buffer smaller than the largest
 * shell-quartet block; create_streaming writes the file (as bite_stored_jk_save would) and returns
 * BITE_ERR_INVALID_ARGUMENT for such a buffer and BITE_ERR_IO for a write failure. */
BITE_API int bite_stored_jk_open_streaming(bite_stored_jk** out, const char* path, const bite_basis* orb,
                                          int64_t buffer_bytes, const bite_exec_options* opts);
BITE_API int bite_stored_jk_create_streaming(bite_stored_jk** out, const char* path, const bite_basis* orb,
                                            int64_t buffer_bytes, const bite_exec_options* opts);
/* create_streaming with a limit on the time spent writing the file (bite::StreamWrite; seconds, 0: none, negative or
 * NaN: BITE_ERR_INVALID_ARGUMENT). If the measured write rate shows that the file would take longer, or the limit is
 * reached, the partial file is removed, *out is NULL and the call returns BITE_ERR_IO with *limit_exceeded = 1 (0 in
 * every other case; may be NULL) and the rate in bite_last_error(). Go on with bite_build_jk then. */
BITE_API int bite_stored_jk_create_streaming_limited(bite_stored_jk** out, const char* path, const bite_basis* orb,
                                                    int64_t buffer_bytes, double max_write_seconds,
                                                    int* limit_exceeded, const bite_exec_options* opts);

#ifdef __cplusplus
}
#endif

#endif /* BITE_BITE_H */
