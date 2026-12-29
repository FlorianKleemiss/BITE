# BITE_AVX2: the obvious switch for an AVX2 + FMA build (same code as BITE_ARCH=x86-64-v3). Included by Options.cmake
# right after BITE_ARCH is validated; it may replace BITE_ARCH by a NORMAL variable (the cache keeps what the user
# passed, so switching BITE_AVX2 off again restores the portable default).
#
#   BITE_AVX2=OFF (default)  nothing happens, no check, no try_run.
#   BITE_AVX2=ON             BITE_ARCH portable (unset) -> x86-64-v3; x86-64-v3 / v4 / native kept; anything else
#                            (x86-64, x86-64-v2) -> FATAL_ERROR. The run-time dispatch copies are then off by themselves
#                            (CMakeLists.txt: they exist for BITE_ARCH=portable only).
# Checks only when ON: (a) the compiler accepts the flags; (b) the build host runs AVX2 + FMA (try_run of
# cmake/avx2_host_check.cpp), WARNING if not (cross builds for another machine are legitimate), FATAL_ERROR with
# BITE_AVX2_STRICT=ON; skipped when cross-compiling. The library itself checks the CPU again when it is loaded.
option(BITE_AVX2 "Default portable; pass -DBITE_AVX2=ON for AVX2 + FMA speed (same as BITE_ARCH=x86-64-v3; recommended for DUSK builds on modern x86). With clang the portable build already selects AVX2 kernels at run time. x86 only; checks compiler and build machine at configure time" OFF)
option(BITE_AVX2_STRICT "With BITE_AVX2=ON: a build machine without AVX2 + FMA is an error, not a warning" OFF)

if(BITE_AVX2)
  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _bite_avx2_cpu)
  if(NOT _bite_avx2_cpu MATCHES "^(x86_64|amd64|x64|x86|i[3-6]86)$")
    message(FATAL_ERROR "BITE_AVX2=ON needs an x86 target; CMAKE_SYSTEM_PROCESSOR is . Leave BITE_AVX2 OFF.")
  endif()
  if(BITE_ARCH STREQUAL "portable")
    set(BITE_ARCH x86-64-v3)
  elseif(NOT BITE_ARCH MATCHES "^(x86-64-v[34]|native)$")
    message(FATAL_ERROR "BITE_AVX2=ON conflicts with BITE_ARCH=${BITE_ARCH}, which has no AVX2 + FMA. Use BITE_ARCH=portable "
      "(the default, then BITE_AVX2 selects x86-64-v3), x86-64-v3, x86-64-v4 or native, or drop BITE_AVX2.")
  endif()

  # (a) the compiler accepts the flags of the build
  include(CheckCXXSourceCompiles)
  if(BITE_ARCH STREQUAL "native")
    set(_bite_avx2_flags -march=native)
  else()
    set(_bite_avx2_flags -march=${BITE_ARCH})
  endif()
  if(MSVC AND NOT BITE_CLANG_CL)
    set(_bite_avx2_flags /arch:AVX2)
  elseif(BITE_CLANG_CL)
    set(_bite_avx2_flags /clang:${_bite_avx2_flags})
  endif()
  set(_bite_save_req "${CMAKE_REQUIRED_FLAGS}")
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${_bite_save_req} ${_bite_avx2_flags})
  unset(BITE_AVX2_COMPILER_OK CACHE)
  # cl.exe defines no __FMA__: its /arch:AVX2 includes FMA
  check_cxx_source_compiles("#if !defined(__AVX2__) || (!defined(__FMA__) && !(defined(_MSC_VER) && !defined(__clang__)))\n#error no AVX2 + FMA\n#endif\nint main() { return 0; }" BITE_AVX2_COMPILER_OK)
  set(CMAKE_REQUIRED_FLAGS "${_bite_save_req}")
  if(NOT BITE_AVX2_COMPILER_OK)
    message(FATAL_ERROR "BITE_AVX2=ON: the compiler ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} does not accept "
      "${_bite_avx2_flags} (or does not define __AVX2__ / __FMA__ with it). Use a newer compiler, or leave BITE_AVX2 OFF.")
  endif()
  set(_bite_avx2_msg "compiler OK (${_bite_avx2_flags})")

  # (b) this machine runs AVX2 + FMA code (cpuid + xgetbv, probe compiled without AVX flags)
  if(CMAKE_CROSSCOMPILING)
    message(STATUS "BITE: cross-compiling, host CPU check for AVX2 + FMA skipped")
    string(APPEND _bite_avx2_msg "; host CPU not checked (cross-compiling)")
  else()
    unset(BITE_AVX2_HOST_RUN CACHE)
    unset(BITE_AVX2_HOST_COMPILED CACHE)
    try_run(BITE_AVX2_HOST_RUN BITE_AVX2_HOST_COMPILED
      "${CMAKE_BINARY_DIR}/CMakeFiles/bite_avx2_host" "${CMAKE_CURRENT_LIST_DIR}/avx2_host_check.cpp"
      RUN_OUTPUT_VARIABLE _bite_avx2_host_out)
    if(NOT BITE_AVX2_HOST_COMPILED)
      message(WARNING "BITE: could not build the AVX2 host probe; the CPU of this machine was not checked")
      string(APPEND _bite_avx2_msg "; host CPU not checked (probe did not build)")
    elseif(BITE_AVX2_HOST_RUN EQUAL 0)
      string(APPEND _bite_avx2_msg "; host CPU has AVX2+FMA")
    else()
      string(STRIP "${_bite_avx2_host_out}" _bite_avx2_host_out)
      string(CONCAT _bite_avx2_host_text "BITE_AVX2=ON, but the CPU of this build machine lacks AVX2 + FMA support (${_bite_avx2_host_out}): "
        "the library will NOT run on this machine (it aborts at load with a message naming the missing features). Fine only if "
        "you build for another machine; otherwise leave BITE_AVX2 OFF (portable; with clang it still selects AVX2 kernels at run time).")
      if(BITE_AVX2_STRICT)
        message(FATAL_ERROR "${_bite_avx2_host_text} (BITE_AVX2_STRICT=ON)")
      endif()
      message(WARNING "${_bite_avx2_host_text}")
      string(APPEND _bite_avx2_msg "; host CPU LACKS AVX2+FMA (${_bite_avx2_host_out})")
    endif()
  endif()
  message(STATUS "BITE: AVX2 requested; ${_bite_avx2_msg}; BITE_ARCH=${BITE_ARCH}")
endif()
