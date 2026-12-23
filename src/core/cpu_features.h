/* CPU features that a build of BITE may be compiled for, as bit masks. Plain C, internal (not installed).
   Shared by cpu_features.cpp (what the library was compiled for), cpu_guard.cpp (the load-time check) and version.cpp. */
#ifndef BITE_CPU_FEATURES_H
#define BITE_CPU_FEATURES_H

enum {
  BITE_CPU_AVX = 1u << 0,
  BITE_CPU_AVX2 = 1u << 1,
  BITE_CPU_FMA = 1u << 2,
  BITE_CPU_BMI1 = 1u << 3,
  BITE_CPU_BMI2 = 1u << 4,
  BITE_CPU_F16C = 1u << 5,
  BITE_CPU_LZCNT = 1u << 6,
  BITE_CPU_MOVBE = 1u << 7,
  BITE_CPU_AVX512F = 1u << 8,
  BITE_CPU_AVX512CD = 1u << 9,
  BITE_CPU_AVX512BW = 1u << 10,
  BITE_CPU_AVX512DQ = 1u << 11,
  BITE_CPU_AVX512VL = 1u << 12
};

#ifdef __cplusplus
extern "C" {
#endif
/* Feature mask the library was compiled for (cpu_features.cpp, normal flags of the build: data only, no code). */
extern const unsigned bite_compiled_cpu_features;
/* Features of `required` that this CPU / OS lacks (cpu_guard.cpp, compiled without AVX); 0 = all present. */
unsigned bite_cpu_missing_features(unsigned required);
/* Referenced from the main translation units so that a static libbite.a always pulls in cpu_guard.cpp. */
extern const char bite_cpu_guard_anchor;
#ifdef __cplusplus
}
#endif

/* Put in a .cpp whose object must drag in the guard. */
#define BITE_CPU_GUARD_ANCHOR \
  namespace { __attribute__((used)) const char* const bite_cpu_guard_anchor_use = &bite_cpu_guard_anchor; }

#endif
