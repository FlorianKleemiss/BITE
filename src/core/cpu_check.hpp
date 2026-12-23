// Run-time check that the CPU has the instruction-set extensions this library was COMPILED for.
// Internal header, not installed. Callers are the entry points of the library (Basis, Engine, DerivEngine,
// DensityFitter constructors and the C API guard); they are compiled with the flags of the build, so the required
// feature mask is taken from the compiler macros of the including translation unit (__AVX2__, __FMA__, ...), which
// also catches a parent project's -mavx2 and not only BITE_ARCH=x86-64-v3. The check itself lives in
// cpu_check.cpp, which CMake compiles with these features switched OFF, so no AVX2 instruction can run before it.
#pragma once

#include <atomic>

#include "bite/error.hpp"

namespace bite::detail {

enum CpuFeature : unsigned {
  kCpuAvx = 1u << 0,
  kCpuAvx2 = 1u << 1,
  kCpuFma = 1u << 2,
  kCpuBmi = 1u << 3,
  kCpuBmi2 = 1u << 4,
  kCpuF16c = 1u << 5,
};

/// Features this translation unit was compiled to use.
constexpr unsigned compiled_cpu_features() noexcept {
  unsigned m = 0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#ifdef __AVX__
  m |= kCpuAvx;
#endif
#ifdef __AVX2__
  m |= kCpuAvx2;
#endif
#ifdef __FMA__
  m |= kCpuFma;
#endif
#ifdef __BMI__
  m |= kCpuBmi;
#endif
#ifdef __BMI2__
  m |= kCpuBmi2;
#endif
#ifdef __F16C__
  m |= kCpuF16c;
#endif
#endif
  return m;
}

/// Bits of features already verified (or, in the test hook, the mask of features reported as present).
extern std::atomic<unsigned> g_cpu_verified;

/// Slow path (cpu_check.cpp): throws bite::UnsupportedCpuError naming the missing features.
[[gnu::noinline]] void require_cpu_features_slow(unsigned need);

/// Names of the features in `mask`, e.g. "AVX2 FMA" (cpu_check.cpp).
const char* cpu_feature_names(unsigned mask);

/// Features of the running CPU (cpu_check.cpp); bits of CpuFeature.
unsigned detect_cpu_features() noexcept;

/// Test hook: pretend that only `present` of the CpuFeature bits exist and clear the verified cache; the next
/// entry re-checks. Pass ~0u to restore the real CPU.
void cpu_check_set_present_for_test(unsigned present) noexcept;

/// First statement of every library entry point. One relaxed atomic load when the features are verified.
inline void require_cpu_features() {
  constexpr unsigned need = compiled_cpu_features();
  if constexpr (need != 0) {
    if ((need & ~g_cpu_verified.load(std::memory_order_relaxed)) != 0) require_cpu_features_slow(need);
  }
}

}  // namespace bite::detail
