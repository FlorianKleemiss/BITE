// Load-time check that the CPU has the instruction-set extensions this library was COMPILED for (SSE4.x, POPCNT, AVX,
// AVX2, FMA, BMI, F16C, LZCNT, MOVBE, AVX-512 and the other extensions of src/core/cpu_isa_table.txt), whichever flag
// asked for them: BITE_ARCH=x86-64-v2/v3/v4/native or a parent project's -mavx2, -march=haswell, /arch:AVX2. On a
// mismatch it prints one line to stderr (the missing features and the build's BITE_ARCH) and abort()s, instead of the
// process dying later with an anonymous SIGILL inside some kernel.
//
// THIS FILE MUST CONTAIN NO AVX/BMI INSTRUCTION. CMake compiles it with the switches off (-mno-avx -mno-avx2 ...,
// after the parent's flags) and tests/cpu_guard_isa.cmake disassembles the object and fails on any VEX, EVEX, BMI,
// LZCNT or MOVBE instruction. Keep it plain C: only <cpuid.h> / <intrin.h>, <stdio.h>, <stdlib.h>, <string.h>; no
// std::string, no iostream, no templates (inline COMDAT copies of those would be taken from AVX-compiled objects).
// The constructor runs before main() and before any other initialiser of the library (priority 101), so it is the first
// BITE code of a process whether the program is linked statically or loads libbite.so / bite.dll.
#include "bite/config.hpp"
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

struct Isa {
  const char* name;
  unsigned leaf, sub;
  unsigned char reg, bit, xcr0;
};
const Isa kIsa[BITE_ISA_COUNT] = {
#define BITE_ISA_DET(name, leaf, sub, reg, bit, xcr0) {#name, leaf, sub, reg, bit, xcr0},
#include "core/cpu_isa_detect.inc"
#undef BITE_ISA_DET
};

// have[i] = 1 if extension i is usable: CPUID bit set and, for the AVX / AVX-512 / AMX families, the OS saves the state
// (XCR0: ymm = bits 1-2, opmask + zmm = bits 5-7, tile = bits 17-18).
void detect(unsigned char* have) {
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) have[i] = 0;
  unsigned a, b, c, d;
  const unsigned m0 = max_leaf(0);
  if (m0 < 1) return;
  cpuid_count(1, 0, &a, &b, &c, &d);
  const bool osxsave = (c >> 27) & 1u;
  const unsigned long long x = osxsave ? xcr0() : 0ull;
  const bool ymm = (x & 6u) == 6u;
  const bool state[4] = {true, ymm, ymm && (x & 0xE0u) == 0xE0u, ymm && (x & 0x60000u) == 0x60000u};
  const unsigned mext = max_leaf(0x80000000u);
  unsigned sub7 = 0;  // highest subleaf of leaf 7
  if (m0 >= 7) {
    cpuid_count(7, 0, &a, &b, &c, &d);
    sub7 = a;
  }
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) {
    const Isa& e = kIsa[i];
    if (!state[e.xcr0]) continue;
    if ((e.leaf & 0x80000000u) ? e.leaf > mext : e.leaf > m0) continue;
    if (e.leaf == 7 && e.sub > sub7) continue;
    cpuid_count(e.leaf, e.sub, &a, &b, &c, &d);
    const unsigned r[4] = {a, b, c, d};
    have[i] = (unsigned char)((r[e.reg] >> e.bit) & 1u);
  }
}

// Test hook, compiled in only with -DBITE_CPU_GUARD_TEST_HOOK. CMake sets that define only for the test build of a
// standalone BITE checkout (BITE_BUILD_TESTS in the top-level project; install() of such a tree is refused), never
// through the environment: a release library ignores BITE_CPU_GUARD_TEST_HIDE entirely.
// BITE_CPU_GUARD_TEST_HIDE=<name,name,...> (e.g. "AVX2,FMA") makes the guard behave as if the library were compiled
// for these features and the CPU lacked them (tests/unit/test_cpu_guard.cpp, in a child process).
#ifdef BITE_CPU_GUARD_TEST_HOOK
void test_hide(unsigned char* hide) {
  const char* h = getenv("BITE_CPU_GUARD_TEST_HIDE");
  if (!h) return;
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) {
    const size_t n = strlen(kIsa[i].name);
    for (const char* p = h; (p = strstr(p, kIsa[i].name)) != nullptr; ++p)
      if ((p == h || p[-1] == ',') && (p[n] == 0 || p[n] == ',')) hide[i] = 1;
  }
}
#else
void test_hide(unsigned char*) {}  // production build: the environment variable is ignored
#endif

// bounded append
void put(char* msg, size_t cap, const char* s) {
  const size_t n = strlen(msg);
  if (n + 1 < cap) {
    strncpy(msg + n, s, cap - n - 1);
    msg[cap - 1] = 0;
  }
}

void guard() {
  unsigned char req[BITE_ISA_COUNT], hide[BITE_ISA_COUNT], miss[BITE_ISA_COUNT];
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) hide[i] = 0;
  test_hide(hide);
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) req[i] = (unsigned char)(bite_compiled_isa[i] | hide[i]);
  unsigned n = bite_cpu_missing_isa(req, miss);
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i)
    if (hide[i] && !miss[i]) {
      miss[i] = 1;
      ++n;
    }
  if (n == 0) return;
  char msg[1536];
  msg[0] = 0;
  put(msg, sizeof msg, "bite: this CPU or OS lacks");
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i)
    if (miss[i]) {
      put(msg, sizeof msg, " ");
      put(msg, sizeof msg, kIsa[i].name);
    }
  put(msg, sizeof msg,
      ", which this build of BITE (BITE_ARCH=" BITE_ARCH_KIND
      ", and the compiler flags of the project that built it) was compiled for. Rebuild BITE with -DBITE_ARCH=portable "
      "and without -march / -mavx2 style flags, or run on a newer CPU.\n");
  fputs(msg, stderr);
  fflush(stderr);
  abort();
}

}  // namespace
#endif

extern "C" {

const char bite_cpu_guard_anchor = 0;

const char* bite_isa_name(unsigned i) {
#ifdef BITE_GUARD_X86
  return i < BITE_ISA_COUNT ? kIsa[i].name : "?";
#else
  (void)i;
  return "?";
#endif
}

unsigned bite_cpu_missing_isa(const unsigned char* required, unsigned char* missing) {
  unsigned n = 0;
#ifdef BITE_GUARD_X86
  unsigned char have[BITE_ISA_COUNT];
  detect(have);
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) {
    missing[i] = (unsigned char)(required[i] && !have[i]);
    n += missing[i];
  }
#else
  (void)required;
  for (unsigned i = 0; i < BITE_ISA_COUNT; ++i) missing[i] = 0;
#endif
  return n;
}
}

#ifdef BITE_GUARD_X86
#if defined(_MSC_VER)
// .CRT$XCAA, not .CRT$XCU: the CRT runs the C++ initialisers (.CRT$XCA ... .CRT$XCZ) in alphabetical order of the
// section name. Ordinary C++ globals (a consumer's, in a static link) are in .CRT$XCU, `#pragma init_seg(compiler)` is
// .CRT$XCC, init_seg(lib) .CRT$XCL, and .CRT$XCT sat between the library and user segments. XCAA is the first slot after
// the start marker .CRT$XCA, so the guard runs before every one of them (only the C initialisers .CRT$XI* and the CRT's
// own start-up precede it; the guard needs nothing but CPUID, XGETBV, stderr and abort). The /include keeps the linker
// from dropping the pointer from a static library. For a DLL the section runs from the CRT's DLL entry point, i.e. at
// load time, before DllMain.
extern "C" {
static void __cdecl bite_cpu_guard_init(void) { guard(); }
#pragma section(".CRT$XCAA", read)
__declspec(allocate(".CRT$XCAA")) void(__cdecl* bite_cpu_guard_init_p)(void) = bite_cpu_guard_init;
}
#pragma comment(linker, "/include:bite_cpu_guard_init_p")
#else
__attribute__((constructor(101))) static void bite_cpu_guard_init() { guard(); }
#endif
#endif
