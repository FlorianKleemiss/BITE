// The features this library is compiled for, taken from the compiler macros of the BUILD flags (BITE_ARCH=x86-64-v2 /
// v3 / v4 / native, or a parent project's -mavx2 / -march=...), through the table src/core/cpu_isa_table.txt. Data only:
// constant-initialised, so no instruction of this file can run before the load-time check in cpu_guard.cpp.
#include "core/cpu_features.h"

extern "C" {
extern const unsigned char bite_compiled_isa[BITE_ISA_COUNT];
const unsigned char bite_compiled_isa[BITE_ISA_COUNT] = {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define BITE_ISA_COMPILED(name, v) v,
#include "core/cpu_isa_compiled.inc"
#undef BITE_ISA_COMPILED
#endif
};
}
