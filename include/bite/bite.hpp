// bite - Gaussian molecular integrals. Public umbrella header.
#pragma once

#include "bite/config.hpp"
#include "bite/basis.hpp"
#include "bite/basis_io.hpp"
#include "bite/engine.hpp"
#include "bite/drivers.hpp"
#include "bite/derivatives.hpp"
#include "bite/hessians.hpp"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "bite/fourier.hpp"
#include "bite/ecp.hpp"
#include "bite/grid.hpp"
#include "bite/point_potential.hpp"
#include "bite/relativistic.hpp"
#include "bite/ri_exchange.hpp"
#include "bite/stored_jk.hpp"

namespace bite {

struct Version {
  int major;
  int minor;
  int patch;
};

/// Library version as numbers.
Version version() noexcept;

/// Library version as "major.minor.patch" (never null, never empty).
const char* version_string() noexcept;

/// One-line description of the build configuration (OpenMP / BLAS / arch).
const char* build_info() noexcept;

/// True if this CPU and OS have every instruction-set extension the library was compiled for (AVX, AVX2, FMA, BMI,
/// AVX-512, ...: BITE_ARCH=x86-64-v3 / native or a parent's -mavx2). Always true in a running process: a library
/// that is not supported prints a message and abort()s when it is loaded (src/core/cpu_guard.cpp), before main().
bool cpu_supported() noexcept;

}  // namespace bite
