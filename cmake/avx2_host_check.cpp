// Configure-time probe (try_run, built WITHOUT any AVX flag): does this machine run AVX2 + FMA code?
// CPUID: FMA (leaf 1 ECX bit 12), OSXSAVE + AVX (leaf 1 ECX bits 27, 28), AVX2 (leaf 7 EBX bit 5), and XCR0 bits 1 + 2
// (the OS saves XMM and YMM state). Exit status 0 = yes; otherwise the missing items are printed to stdout.
#include <cstdio>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

int main() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
  unsigned max_leaf = 0, ecx1 = 0, ebx7 = 0;
  unsigned long long xcr0 = 0;
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 0);
  max_leaf = (unsigned)r[0];
  __cpuid(r, 1);
  ecx1 = (unsigned)r[2];
  if (max_leaf >= 7) { __cpuidex(r, 7, 0); ebx7 = (unsigned)r[1]; }
  if (ecx1 >> 27 & 1) xcr0 = _xgetbv(0);
#else
  unsigned a, b, c, d;
  if (__get_cpuid(0, &a, &b, &c, &d)) max_leaf = a;
  if (__get_cpuid(1, &a, &b, &c, &d)) ecx1 = c;
  if (max_leaf >= 7) { __cpuid_count(7, 0, a, b, c, d); ebx7 = b; }
  if (ecx1 >> 27 & 1) {
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    xcr0 = lo | (unsigned long long)hi << 32;
  }
#endif
  bool avx2 = (ebx7 >> 5 & 1) != 0, fma = (ecx1 >> 12 & 1) != 0;
  bool ymm = (ecx1 >> 27 & 1) && (ecx1 >> 28 & 1) && (xcr0 & 6) == 6;
  if (avx2 && fma && ymm) return 0;
  std::printf("missing:%s%s%s\n", avx2 ? "" : " AVX2", fma ? "" : " FMA", ymm ? "" : " OS-YMM-state");
  return 1;
#else
  std::printf("not an x86 CPU\n");
  return 1;
#endif
}
