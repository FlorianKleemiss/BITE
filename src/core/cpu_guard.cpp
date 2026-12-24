// Load-time check that the CPU has the instruction-set extensions this library was COMPILED for (AVX, AVX2, FMA, BMI,
// F16C, LZCNT, MOVBE, AVX-512), whichever flag asked for them: BITE_ARCH=x86-64-v3 / native or a parent project's
// -mavx2, -march=haswell, /arch:AVX2. On a mismatch it prints one line to stderr and abort()s, instead of the process
// dying later with an anonymous SIGILL inside some kernel.
//
// THIS FILE MUST CONTAIN NO AVX/BMI INSTRUCTION. CMake compiles it with the switches off (-mno-avx -mno-avx2 ...,
// after the parent's flags) and tests/cpu_guard_isa.cmake disassembles the object and fails on any VEX, EVEX, BMI,
// LZCNT or MOVBE instruction. Keep it plain C: only <cpuid.h> / <intrin.h>, <stdio.h>, <stdlib.h>, <string.h>; no
// std::string, no iostream, no templates (inline COMDAT copies of those would be taken from AVX-compiled objects).
// The constructor runs before main() and before any other initialiser of the library (priority 101), so it is the first
// BITE code of a process whether the program is linked statically or loads libbite.so / bite.dll.
#include "core/cpu_features.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define BITE_GUARD_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#ifdef BITE_GUARD_X86
namespace {

void cpuid_count(unsigned leaf, unsigned sub, unsigned* a, unsigned* b, unsigned* c, unsigned* d) {
#if defined(_MSC_VER)
  int r[4];
  __cpuidex(r, (int)leaf, (int)sub);
  *a = (unsigned)r[0]; *b = (unsigned)r[1]; *c = (unsigned)r[2]; *d = (unsigned)r[3];
#else
  __cpuid_count(leaf, sub, *a, *b, *c, *d);
#endif
}

unsigned max_leaf(unsigned ext) {
  unsigned a, b, c, d;
  cpuid_count(ext, 0, &a, &b, &c, &d);
  return a;
}

#if defined(_MSC_VER)
#if defined(__clang__)
__attribute__((target("xsave")))
#endif
unsigned long long xcr0() { return _xgetbv(0); }
#else
unsigned long long xcr0() {
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return ((unsigned long long)hi << 32) | lo;
}
#endif

unsigned detect() {
  unsigned a, b, c, d, f = 0;
  const unsigned m0 = max_leaf(0);
  if (m0 < 1) return 0;
  cpuid_count(1, 0, &a, &b, &c, &d);
  const bool osxsave = (c >> 27) & 1u;
  const unsigned long long x = osxsave ? xcr0() : 0ull;
  const bool ymm = ((c >> 28) & 1u) && osxsave && (x & 6u) == 6u;      // AVX usable: CPU bit + OS saves ymm state
  const bool zmm = ymm && (x & 0xE0u) == 0xE0u;                        // opmask + zmm_hi256 + hi16_zmm
  if (ymm) f |= BITE_CPU_AVX;
  if (ymm && ((c >> 12) & 1u)) f |= BITE_CPU_FMA;
  if (ymm && ((c >> 29) & 1u)) f |= BITE_CPU_F16C;
  if ((c >> 22) & 1u) f |= BITE_CPU_MOVBE;
  if (m0 >= 7) {
    cpuid_count(7, 0, &a, &b, &c, &d);
    if ((b >> 3) & 1u) f |= BITE_CPU_BMI1;
    if ((b >> 8) & 1u) f |= BITE_CPU_BMI2;
    if (ymm && ((b >> 5) & 1u)) f |= BITE_CPU_AVX2;
    if (zmm && ((b >> 16) & 1u)) f |= BITE_CPU_AVX512F;
    if (zmm && ((b >> 17) & 1u)) f |= BITE_CPU_AVX512DQ;
    if (zmm && ((b >> 28) & 1u)) f |= BITE_CPU_AVX512CD;
    if (zmm && ((b >> 30) & 1u)) f |= BITE_CPU_AVX512BW;
    if (zmm && ((b >> 31) & 1u)) f |= BITE_CPU_AVX512VL;
  }
  if (max_leaf(0x80000000u) >= 0x80000001u) {
    cpuid_count(0x80000001u, 0, &a, &b, &c, &d);
    if ((c >> 5) & 1u) f |= BITE_CPU_LZCNT;
  }
  return f;
}

const struct { unsigned bit; const char* name; } kNames[] = {
    {BITE_CPU_AVX, "AVX"},         {BITE_CPU_AVX2, "AVX2"},         {BITE_CPU_FMA, "FMA"},
    {BITE_CPU_BMI1, "BMI1"},       {BITE_CPU_BMI2, "BMI2"},         {BITE_CPU_F16C, "F16C"},
    {BITE_CPU_LZCNT, "LZCNT"},     {BITE_CPU_MOVBE, "MOVBE"},       {BITE_CPU_AVX512F, "AVX512F"},
    {BITE_CPU_AVX512CD, "AVX512CD"}, {BITE_CPU_AVX512BW, "AVX512BW"}, {BITE_CPU_AVX512DQ, "AVX512DQ"},
    {BITE_CPU_AVX512VL, "AVX512VL"}};

// Test hook (only compiled in with -DBITE_CPU_GUARD_TEST_HOOK, CMake option BITE_CPU_GUARD_TEST_HOOK): BITE_CPU_GUARD_TEST_HIDE=<hex mask> makes the guard behave as if the library were compiled for these
// features and the CPU lacked them (used by tests/unit/test_cpu_guard.cpp in a child process).
#ifdef BITE_CPU_GUARD_TEST_HOOK
unsigned test_hide() {
  const char* h = getenv("BITE_CPU_GUARD_TEST_HIDE");
  return h ? (unsigned)strtoul(h, nullptr, 16) : 0u;
}
#else
unsigned test_hide() { return 0u; }  // production build: the environment variable is ignored
#endif

void guard() {
  const unsigned hide = test_hide();
  const unsigned missing = bite_cpu_missing_features(bite_compiled_cpu_features | hide) | hide;
  if (missing == 0) return;
  char msg[512];
  strcpy(msg, "bite: this CPU or OS lacks");
  for (const auto& e : kNames)
    if (missing & e.bit) {
      strcat(msg, " ");
      strcat(msg, e.name);
    }
  strcat(msg, ", which this build of BITE was compiled for (BITE_ARCH=x86-64-v3/native or -mavx2/-march=... of the "
              "build). Rebuild BITE with -DBITE_ARCH=portable and without those flags, or run on a newer CPU.\n");
  fputs(msg, stderr);
  fflush(stderr);
  abort();
}

}  // namespace
#endif

extern "C" {

const char bite_cpu_guard_anchor = 0;

unsigned bite_cpu_missing_features(unsigned required) {
#ifdef BITE_GUARD_X86
  return required & ~detect();
#else
  (void)required;
  return 0;
#endif
}
}

#ifdef BITE_GUARD_X86
#if defined(_MSC_VER)
// .CRT$XCT, not .CRT$XCU: the CRT runs the C++ initialisers section by section in alphabetical order, and ordinary C++
// globals (a consumer's, in a static link) live in .CRT$XCU. XCT sorts before XCU, so the guard runs first. The /include
// keeps the linker from dropping the pointer.
extern "C" {
static void __cdecl bite_cpu_guard_init(void) { guard(); }
#pragma section(".CRT$XCT", read)
__declspec(allocate(".CRT$XCT")) void(__cdecl* bite_cpu_guard_init_p)(void) = bite_cpu_guard_init;
}
#pragma comment(linker, "/include:bite_cpu_guard_init_p")
#else
__attribute__((constructor(101))) static void bite_cpu_guard_init() { guard(); }
#endif
#endif
