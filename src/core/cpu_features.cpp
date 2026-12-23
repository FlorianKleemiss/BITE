// The features this library is compiled for, taken from the compiler macros of the BUILD flags (BITE_ARCH=x86-64-v3,
// native, or a parent project's -mavx2 / -march=...). Data only: constant-initialised, so no instruction of this file
// can run before the load-time check in cpu_guard.cpp.
#include "core/cpu_features.h"

extern "C" {
extern const unsigned bite_compiled_cpu_features;
const unsigned bite_compiled_cpu_features = 0u
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#ifdef __AVX__
    | BITE_CPU_AVX
#endif
#ifdef __AVX2__
    | BITE_CPU_AVX2
#endif
#ifdef __FMA__
    | BITE_CPU_FMA
#endif
#ifdef __BMI__
    | BITE_CPU_BMI1
#endif
#ifdef __BMI2__
    | BITE_CPU_BMI2
#endif
#ifdef __F16C__
    | BITE_CPU_F16C
#endif
#ifdef __LZCNT__
    | BITE_CPU_LZCNT
#endif
#ifdef __MOVBE__
    | BITE_CPU_MOVBE
#endif
#ifdef __AVX512F__
    | BITE_CPU_AVX512F
#endif
#ifdef __AVX512CD__
    | BITE_CPU_AVX512CD
#endif
#ifdef __AVX512BW__
    | BITE_CPU_AVX512BW
#endif
#ifdef __AVX512DQ__
    | BITE_CPU_AVX512DQ
#endif
#ifdef __AVX512VL__
    | BITE_CPU_AVX512VL
#endif
#endif
    ;
}
