/* ISA extensions that a build of BITE may be compiled for. Plain C, internal (not installed).
   The list is src/core/cpu_isa_table.txt (generated into core/cpu_isa_detect.inc by cmake/CpuIsa.cmake): one index per
   extension, BITE_ISA_<NAME>. Shared by cpu_features.cpp (what the library was compiled for), cpu_guard.cpp (the
   load-time check), isa.cpp and version.cpp. */
#ifndef BITE_CPU_FEATURES_H
#define BITE_CPU_FEATURES_H

enum {
#define BITE_ISA_DET(name, leaf, sub, reg, bit, xcr0) BITE_ISA_##name,
#include "core/cpu_isa_detect.inc"
#undef BITE_ISA_DET
  BITE_ISA_COUNT
};

/* Internal to the library: hidden from the dynamic symbol table of libbite.so (they are not declared in bite.h and
   must not become ABI by accident; XREV2_W10 F5). A static libbite.a and the unit-test executable (which compiles its
   own copy of cpu_guard.cpp with the test hook) still link them as ordinary global symbols. */
#if defined(__GNUC__) && !defined(_WIN32)
#define BITE_ISA_INTERNAL __attribute__((visibility("hidden")))
#else
#define BITE_ISA_INTERNAL
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* bite_compiled_isa[i] = 1 if the library was compiled for extension i (cpu_features.cpp, normal flags of the build:
   data only, no code). */
BITE_ISA_INTERNAL extern const unsigned char bite_compiled_isa[BITE_ISA_COUNT];
/* Name of extension i ("AVX2"), or "?" if out of range (cpu_guard.cpp). */
BITE_ISA_INTERNAL const char* bite_isa_name(unsigned i);
/* required[i] != 0 selects extensions; sets missing[i] = 1 for those this CPU / OS lacks (0 otherwise) and returns how
   many are missing (cpu_guard.cpp, compiled without AVX). Both arrays have BITE_ISA_COUNT entries. */
BITE_ISA_INTERNAL unsigned bite_cpu_missing_isa(const unsigned char* required, unsigned char* missing);
/* Referenced from the main translation units so that a static libbite.a always pulls in cpu_guard.cpp. */
BITE_ISA_INTERNAL extern const char bite_cpu_guard_anchor;
#ifdef __cplusplus
}
#endif

/* Put in a .cpp whose object must drag in the guard. */
#define BITE_CPU_GUARD_ANCHOR \
  namespace { __attribute__((used)) const char* const bite_cpu_guard_anchor_use = &bite_cpu_guard_anchor; }

#endif
