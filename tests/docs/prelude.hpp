// Shared setup of the documentation examples (tools/check_doc_examples.py, ctest docs.examples_compile).
// Every snippet of README.md and docs/*.md that is not a complete program is compiled as the body of a function
// that sees the variables listed in DOCENV_USE: a water molecule in def2-SVP (n = 24 functions), its
// def2-universal-jkfit auxiliary basis, and a few matrices and options. Snippets may redeclare any of these names.
// Complete programs include this header only for the standard headers.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <bite/bite.hpp>

namespace docenv {

inline std::vector<bite::Atom> water_atoms() {
  const double f = bite::bohr_per_angstrom;
  return {{8, {0, 0, 0.1173 * f}}, {1, {0, 0.7572 * f, -0.4692 * f}}, {1, {0, -0.7572 * f, -0.4692 * f}}};
}

struct Env {
  std::vector<bite::Atom> atoms = water_atoms();
  std::string path = "data/basis/def2-svp.gbs";
  bite::BasisSet set = bite::load_gaussian94(path);
  bite::Basis basis = bite::make_basis(atoms, set, bite::Angular::Spherical);
  bite::Basis aux = bite::make_basis(atoms, bite::load_gaussian94("data/basis/def2-universal-jkfit.gbs"),
                                     bite::Angular::Spherical);
  std::vector<bite::PointCharge> nuclei;
  std::size_t n = basis.nbf(), naux = aux.nbf(), natom = atoms.size();
  std::vector<double> D, W;  // n x n symmetric matrices (diagonal), not an SCF density
  std::vector<int> batch{0, 1, 2};

  Env() {
    for (const bite::Atom& a : atoms) nuclei.push_back({double(a.Z), a.position});
    D.assign(n * n, 0.0);
    W.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      D[i * n + i] = 0.4;
      W[i * n + i] = -0.2;
    }
  }
};

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) s += a[i] * b[i];
  return s;
}

/// Runs one snippet; returns 1 if it threw.
template <class F>
int run(const char* name, F&& f) {
  try {
    const Env env;
    f(env);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "snippet %s threw: %s\n", name, e.what());
    return 1;
  }
}

}  // namespace docenv

// The names a snippet may use. Copies, so that a snippet can modify them.
#define DOCENV_USE(e)                                                                                       \
  [[maybe_unused]] std::vector<bite::Atom> atoms = (e).atoms, water = (e).atoms;                            \
  [[maybe_unused]] const std::string path = (e).path;                                                       \
  [[maybe_unused]] const bite::BasisSet set = (e).set;                                                      \
  [[maybe_unused]] const bite::Basis basis = (e).basis, orb = (e).basis, aux = (e).aux;                     \
  [[maybe_unused]] const std::vector<bite::PointCharge> nuclei = (e).nuclei, q = (e).nuclei,                \
                                                        charges = (e).nuclei;                               \
  [[maybe_unused]] const std::size_t n = (e).n, naux = (e).naux, natom = (e).natom;                         \
  [[maybe_unused]] std::vector<double> D = (e).D, W = (e).W;                                                \
  [[maybe_unused]] const std::vector<int> batch = (e).batch;                                                \
  [[maybe_unused]] bite::ExecOptions loose;                                                                 \
  [[maybe_unused]] const bool conserve = true;                                                              \
  [[maybe_unused]] const std::array<double, 3> F = {0.0, 0.0, 0.01};                                        \
  using docenv::dot
