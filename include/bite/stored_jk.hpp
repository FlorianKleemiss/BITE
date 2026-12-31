// bite - stored four-centre integrals for repeated Coulomb / exchange builds.
//
// For small molecules on which many Fock builds use the same integrals (SCF, wavefunction fitting):
// StoredJK computes the unique (ab|cd) once and contracts them per call with the SAME semantics as
// build_jk (bite/fock.hpp):
//   J[d][mu][nu] = sum_{la si} (mu nu|la si) D[d][la][si]
//   K[d][mu][nu] = sum_{la si} (mu la|nu si) D[d][la][si]
// ndens densities per call (row-major nbf x nbf, one after another), J or K null = not computed, D
// symmetrised to (D + D^T)/2 unless ExecOptions::nonsymmetric_k (K of D as passed, see fock.hpp). J and K
// are exactly symmetric where build_jk's are; results are BIT-IDENTICAL for every thread count.
// Agreement with build_jk for the same options and StoredPrecision::Full: J about 1e-15 relative (the same quartets
// enter, summed in a different order). K likewise, except when build_jk computes J and K of one density with the J-engine
// (fock.hpp): its K then omits the quartets that only J needs, so the two agree within the screening bound (measured
// 2.3e-12 relative at threshold 1e-12, 2.5e-6 at 1e-6; H2 chain, 200 functions). StoredPrecision::Mixed adds the
// rounding below.
//
// FIXED AT BUILD TIME: the basis, ExecOptions::omega, the storage threshold tau_b =
// ExecOptions::screening.threshold (0 if screening is off) and ExecOptions::stored_precision. Per call: nthreads,
// nonsymmetric_k, buffer_bytes and the contraction screening (below); the omega of the contraction options is IGNORED.
//
// STORAGE. Shell pairs (I >= J) are kept if Q_IJ * max Q >= tau_b and sorted by decreasing Schwarz factor
// Q_IJ = sqrt(max (ab|ab)); the quartet blocks (P|Q), P >= Q in that order, with Q_P Q_Q >= tau_b (the
// rigorous criterion of coulomb_4c / build_jk; for sorted pairs these are a prefix 0 .. nq(P)-1 of each bra
// row) are stored as full shell blocks [a][b][c][d], one per unique shell quartet (8-fold
// permutational symmetry on the shell level; diagonal shell blocks hold their few duplicates). Size with doubles only:
//     bytes = 8 * sum_P f_P * (f_0 + ... + f_{nq(P)-1})  +  40 * npair + 16,     f_P = nfunc(I) nfunc(J)
// (index part: shell pair, Q, nq, row offset, prefix sum per kept pair). Without screening this is
//     8 * (S^2 + sum_P f_P^2) / 2 + index,   S = sum_P f_P ~ nbf^2 / 2,   i.e. about nbf^4 bytes (nbf^4/8
// doubles); measured: water cc-pVTZ (58 functions) 12 979 056 bytes, benzene def2-SVP (114) 174 481 672.
// Screening lowers it for spatially extended systems (dropped pairs / quartets).
//
// MIXED PRECISION (ExecOptions::stored_precision = Mixed, the default). A block with Q_P Q_Q <= 2^24 tau_b (about
// 1.7e7 tau_b) is stored as float: |(ab|cd)| <= Q_P Q_Q, so rounding it to 24 bits changes it by at most
// 2^-24 Q_P Q_Q <= tau_b, no more than a quartet that is not stored at all. In the sorted order these blocks are the end
// of every bra row, so one ket index per row (8 more index bytes per pair) says where they start, and the sizes are
// known before any quartet is computed. The choice depends on the basis, omega and tau_b only. contract() widens the
// values and computes in double. Without screening no block qualifies: the same object as Full. Measured at tau_b =
// 1e-12: 52 atoms (566 functions) 0.64 of the bytes of Full, 23 atoms (280 functions) 0.70.
//
// DIFFERENCE-DENSITY SKIPPING (on by default; ExecOptions::screening of the contraction call, threshold
// tau). Exactly as build_jk's density-weighted screening: a stored quartet is skipped if
//     Q_P Q_Q * min(1, w) < tau,  w = max |D| over the shell blocks the quartet touches (J: ab, cd;
//                                     K: ac, ad, bc, bd; over all densities of the call)
// so a small difference density dD skips most quartets. Every skipped (or not stored) term of the sums
// above is below max(tau, tau_b) * max(1, max|D|) in magnitude, and every term stored as float is wrong by at most
// tau_b * |D|. A term is either left out or rounded, never both, so for every element, accumulated over all nbf^2 terms
// and for Full and Mixed alike,
//     |J - J_exact|, |K - K_exact|  <=  nbf^2 * max(tau, tau_b) * max(1, max|D|).
// The rounding alone: |J_mixed - J_full|, |K_mixed - K_full| <= tau_b * sum_{la si} |D[la][si]|, proportional to the
// density, so it stays small for the difference densities of an incremental Fock build.
// A density that is exactly zero gives exactly zero J and K. Screening::off() at contraction time uses
// every stored quartet (exact up to the storage threshold tau_b; exact if the object was built with
// Screening::off()).
//
// SYMMETRY (optional ShellSymmetry of bytes_needed, create, load, ...; bite/fock.hpp, SYMMETRY). Only the
// symmetry-unique quartets are stored (bra rows that are the last pair of their orbit, holding the orbit weight), so
// bytes() is about 1 / order of the size above (index: 4 more bytes per pair); contract() then returns the skeleton J and
// K, which the caller has to average over the group, and needs invariant densities (the caller's duty; nonsymmetric_k is
// refused). Shell pairs are sorted by the largest Schwarz factor of their orbit, ties by orbit. Mixed: a block is stored
// as float if Q_P Q_Q |O(P)| <= 2^24 tau_b, |O(P)| the number of kept pairs in the orbit of P, so the rounding of the
// weighted value is at most tau_b too. The object keeps a copy of the images (4 * order * nshell bytes, not counted in
// bytes(), like the copy of the basis).
//
// FILE FORMAT (save / load, native binary, little or big endian as written), version 2:
//   "BITEJK" + two zero bytes | u32 version | u32 0x01020304 (endianness) | u32 sizeof(double), sizeof(size_t)
//   | u64 length + basis fingerprint (angular type, normalisation, per shell: l, ncontr, nprim, centre,
//     exponents, coefficients as given; the atom index is not part of it; with a symmetry followed by u64 order and
//     the u32 images, so a file is accepted only with the symmetry it was written with) | f64 omega | f64 tau_b
//   | u32 precision (0 Full, 1 Mixed) | u64 nbf, npair, nwords | payload (pairs, Q, nq, 8 nwords bytes of values)
//   | u64 checksum of everything before it.
// The values of a bra row are its double blocks, then its float blocks without gaps, then zero floats (at least 3 if the
// row has float blocks) up to a multiple of 8 bytes. A Mixed file is smaller than a Full one by the same factor as the
// object in memory. Version 1 (before Mixed existed) has no precision field and doubles only: read if Full is asked for.
// load() accepts a file only if every header field equals what the given basis and options give (a file of the other
// precision is rejected with that reason) and the checksum and length match. save() writes
// "<path>.<pid>-<n>.tmp", a new file of its own, and renames it, so an interrupted save never leaves a complete-looking
// file under <path>. A write that fails (disk full, exception) removes its temporary file; only a killed process leaves
// one behind. Several writers of one <path>, also in different processes, do not disturb each other: the last one to
// finish gives the file. A streaming object reads whatever is at <path>, so they must have the same basis and options.
//
// STREAMING (open_streaming / create_streaming). For a tensor larger than the memory budget the values stay
// in the file and each contract() reads them back, in windows of whole shell-quartet blocks in file order
// (= the order of the in-memory contraction), at most buffer_bytes in memory at once. Quartets that the
// difference-density screening skips are not read. Same accumulation order, so the same bits as in memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"
#include "bite/fock.hpp"

namespace bite {

/// Time limit for the file written by StoredJK::create_streaming (max_seconds, set by the caller), and what came of it
/// (the other members, set by the call).
struct StreamWrite {
  /// Longest time to spend writing, in seconds: the write calls and the flushes to the disk, not the computation of the
  /// integrals. 0 (default) or infinity: no limit. Negative or NaN: std::invalid_argument.
  double max_seconds = 0.0;
  bool limit_exceeded = false;      ///< writing was given up because of max_seconds: no object, no file
  double seconds = 0.0;             ///< time spent writing
  std::uint64_t bytes_written = 0;  ///< of bytes_total
  std::uint64_t bytes_total = 0;    ///< size of the complete file; 0 if the call ended before the file was planned
};

class StoredJK {
 public:
  /// Exact bytes the object will hold (stored integrals + index; what bytes() returns after create /
  /// load). Computes only the Schwarz factors (one (ab|ab) block per shell pair), no quartet.
  static std::size_t bytes_needed(const Basis& orb, const ExecOptions& opt = {}, const ShellSymmetry* sym = nullptr);

  /// Computes and stores the integrals. Returns std::nullopt WITHOUT allocating the storage (and without
  /// computing any quartet) if bytes_needed(orb, opt) > budget_bytes; *reason (if given) says why.
  /// Other failures throw (std::bad_alloc if the system cannot provide memory within the budget). The budget covers the
  /// object only, not the per-thread scratch of the build; ExecOptions::workspace_bytes_max is ignored.
  static std::optional<StoredJK> create(const Basis& orb, const ExecOptions& opt, std::size_t budget_bytes,
                                        std::string* reason = nullptr, const ShellSymmetry* sym = nullptr);

  /// J and/or K for ndens densities (D: ndens * nbf^2 doubles; J / K, if not null, receive ndens * nbf^2
  /// doubles, overwritten). See the header comment for the semantics and the screening.
  void contract(std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt = {}) const;

  /// Writes the object to `path` (via a temporary file and a rename). Throws std::runtime_error on I/O failure.
  void save(const std::filesystem::path& path) const;

  /// Reads a file written by save(). Returns std::nullopt with *reason (if given) if the file is missing,
  /// truncated, corrupted (checksum), written on an incompatible platform or for another basis / omega /
  /// threshold than (orb, opt), or if it would exceed budget_bytes (checked before the payload is allocated).
  static std::optional<StoredJK> load(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                      std::size_t budget_bytes, std::string* reason = nullptr,
                                      const ShellSymmetry* sym = nullptr);

  /// Like load(), but the stored values stay in `path` and every contract() reads them back from it, holding
  /// at most buffer_bytes of them in memory at once (spread over the threads; fewer threads read if the
  /// buffer is small). Results are BIT-IDENTICAL to the in-memory object. The whole file is read once here
  /// to verify the checksum. Returns std::nullopt with *reason for every file load() rejects and if
  /// buffer_bytes is smaller than the largest single shell-quartet block (the reason gives that size).
  /// The file must not change while the object exists; contract() throws std::runtime_error on a read error.
  static std::optional<StoredJK> open_streaming(const std::filesystem::path& path, const Basis& orb,
                                                const ExecOptions& opt, std::size_t buffer_bytes,
                                                std::string* reason = nullptr, const ShellSymmetry* sym = nullptr);

  /// Smallest buffer_bytes open_streaming / create_streaming accept: the bytes of the largest shell-quartet
  /// block. Computes only the Schwarz factors, like bytes_needed.
  static std::size_t min_stream_buffer_bytes(const Basis& orb, const ExecOptions& opt = {},
                                             const ShellSymmetry* sym = nullptr);

  /// create() + save() + open_streaming() without ever holding the tensor: computes the quartets in windows
  /// of at most buffer_bytes and writes them to `path` (via a temporary file and a rename; the file equals
  /// save()'s byte for byte), so a tensor larger than RAM can be built. std::nullopt with *reason if
  /// buffer_bytes is smaller than the largest shell-quartet block; throws std::runtime_error on I/O failure.
  static std::optional<StoredJK> create_streaming(const std::filesystem::path& path, const Basis& orb,
                                                  const ExecOptions& opt, std::size_t buffer_bytes,
                                                  std::string* reason = nullptr, const ShellSymmetry* sym = nullptr);

  /// The same with a limit on the time spent writing, for disks that may be too slow for the file to pay off. Writing
  /// ends early as soon as the limit is reached or, once a tenth of it is used, the measured rate (of at least 1 % of
  /// the file or 16 MiB, after the first piece) says that the whole file would take longer. Then the temporary file is
  /// removed (a file already at `path` stays as it was), all memory of the
  /// attempt is freed, and the result is std::nullopt with write.limit_exceeded = true and *reason naming the rate; go
  /// on with build_jk, whose J and K agree as described at the top of this header. nullopt with limit_exceeded = false
  /// is the buffer_bytes case above. With a limit the data are flushed to the disk every 1 to 16 MiB, since the page
  /// cache would hide the speed of the disk until the file is closed; the file is the same byte for byte. The check
  /// comes after each of these pieces: a call into a file system that does not answer at all cannot be interrupted.
  /// Without a limit this is the call above.
  static std::optional<StoredJK> create_streaming(const std::filesystem::path& path, const Basis& orb,
                                                  const ExecOptions& opt, std::size_t buffer_bytes, StreamWrite& write,
                                                  std::string* reason = nullptr, const ShellSymmetry* sym = nullptr);

  /// Bytes held in RAM: stored integrals + index; for a streaming object the index only (each contract()
  /// adds at most its buffer_bytes).
  std::size_t bytes() const noexcept;
  std::size_t nbf() const noexcept;
  bool streaming() const noexcept;  ///< opened with open_streaming / create_streaming
  /// Largest number of stored-value bytes held at once during the last contract() of a streaming object
  /// (<= buffer_bytes; 0 for an in-memory object). Meaningless if contract() runs concurrently on one object.
  std::size_t peak_buffer_bytes() const noexcept;

  StoredJK(StoredJK&&) noexcept;
  StoredJK& operator=(StoredJK&&) noexcept;
  ~StoredJK();

  struct Impl;  ///< implementation detail (opaque)

 private:
  explicit StoredJK(std::unique_ptr<Impl> p);
  static std::optional<StoredJK> open_file(const std::filesystem::path& path, const Basis& orb, const ExecOptions& opt,
                                           std::size_t bytes, bool stream, std::string* reason,
                                           const ShellSymmetry* sym);
  std::unique_ptr<Impl> p_;
};

}  // namespace bite
