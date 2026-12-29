cmake_minimum_required(VERSION 3.25)
project(bite VERSION 0.1.0 LANGUAGES CXX DESCRIPTION "Gaussian molecular integrals")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(Options)

# ---- library -------------------------------------------------------------
set(_bite_src_dirs core math md integrals drivers capi)
set(BITE_SOURCES "")
foreach(_d IN LISTS _bite_src_dirs)
  file(GLOB _s CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${_d}/*.cpp")
  list(APPEND BITE_SOURCES ${_s})
endforeach()

configure_file(include/bite/config.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/generated/bite/config.hpp" @ONLY)

if(BITE_BUILD_SHARED)
  add_library(bite SHARED ${BITE_SOURCES})
  # The C ABI is marked with BITE_API (include/bite/bite.h). The C++ API is exported too: on Windows
  # through WINDOWS_EXPORT_ALL_SYMBOLS, elsewhere because symbols have default visibility.
  target_compile_definitions(bite PRIVATE BITE_BUILDING_SHARED PUBLIC BITE_SHARED)
  set_target_properties(bite PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON CXX_VISIBILITY_PRESET default
    VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
  # executables, DLLs and the import library of the build tree in one place: the tests find bite.dll
  if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endif()
else()
  add_library(bite STATIC ${BITE_SOURCES})
endif()
add_library(bite::bite ALIAS bite)
target_include_directories(bite
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(bite PUBLIC cxx_std_20)
if(BITE_HAVE_OPENBLAS)
  target_include_directories(bite PRIVATE "${BITE_LAPACKE_INCLUDE_DIR}")
endif()
bite_apply_options(bite)
# cpu_guard.cpp is the load-time check that the CPU has what the rest of the library is compiled for (BITE_ARCH
# x86-64-v2/v3/v4/native, or a parent's -mavx2 / -march=...): the extensions and their CPUID bits are the table
# src/core/cpu_isa_table.txt, turned into include files here. The file must itself contain no AVX/BMI instruction, so it
# is compiled with those switched off, AFTER the target and parent flags (CMake appends source-file options last;
# tests/cpu_guard_isa.cmake checks the object).
include(CpuIsa)
bite_generate_cpu_isa("${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_isa_table.txt" "${CMAKE_CURRENT_BINARY_DIR}/generated")
bite_warn_unchecked_isa("${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_isa_table.txt" "${BITE_ARCH}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|x64|x86|i[3-6]86)$")
  if(MSVC AND NOT BITE_CLANG_CL)
    set(_nofeat /arch:SSE2)
  else()
    # every extension of the table that has a -m switch, off again for this one file
    set(_nofeat -mno-avx512f -mno-avx -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-f16c -mno-lzcnt -mno-movbe
      -mno-sse3 -mno-popcnt)  # -mno-sse3 also drops SSSE3 / SSE4.x: the guard must run on any x86-64 CPU
  endif()
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_guard.cpp" PROPERTIES COMPILE_OPTIONS "${_nofeat}")
endif()
# The forced-fail hook of the guard (env var BITE_CPU_GUARD_TEST_HIDE) is compile-time only and is NOT part of libbite:
# it exists in one extra copy of cpu_guard.cpp (generated wrapper that defines BITE_CPU_GUARD_TEST_HOOK), linked into the
# unit-test executable alone (see bite_add_test_exe), so no library that is built, installed or used by a consumer reads
# that variable, whatever the configuration.
set(BITE_CPU_GUARD_HOOK_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/core/cpu_guard_hook.cpp")
file(WRITE "${BITE_CPU_GUARD_HOOK_SOURCE}.tmp" "// Generated: the CPU guard with the test hook, for the unit-test executable only.\n#define BITE_CPU_GUARD_TEST_HOOK 1\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_guard.cpp\"\n")
configure_file("${BITE_CPU_GUARD_HOOK_SOURCE}.tmp" "${BITE_CPU_GUARD_HOOK_SOURCE}" COPYONLY)
file(REMOVE "${BITE_CPU_GUARD_HOOK_SOURCE}.tmp")
if(_nofeat)
  set_source_files_properties("${BITE_CPU_GUARD_HOOK_SOURCE}" PROPERTIES COMPILE_OPTIONS "${_nofeat}")
endif()

# ---- run-time AVX2 + FMA dispatch of the integral kernels (src/core/isa.hpp) ----
# A portable x86-64 build compiles these kernel sources a second time as AVX2 + FMA copies (generated wrappers from
# cmake/isa_avx2_tu.cpp.in: the source inside a target("avx2,fma") region, its functions in the inline namespace avx2)
# and runs the copies on CPUs with AVX2 + FMA. Needs clang (the region is a `#pragma clang attribute`). Off for
# x86-64-v3 / native and for a parent's -mavx2 -mfma (the kernels are AVX2 code already), MSVC / clang-cl and GCC.
option(BITE_AVX2_DISPATCH "Portable x86-64 builds (clang): add AVX2 + FMA copies of the hot integral kernels, chosen at run time" ON)
set(BITE_AVX2_DISPATCH_SOURCES
  math/boys.cpp math/boys_simd.cpp math/boys_erfc.cpp
  md/hermite_batch.cpp md/hermite_box.cpp md/hermite_scaled_batch.cpp
  integrals/coulomb_2c3c.cpp integrals/coulomb_3c_batch.cpp integrals/coulomb_4c.cpp integrals/overlap_3c.cpp
  integrals/coulomb_4c_small_x0.cpp integrals/coulomb_4c_small_x1.cpp integrals/coulomb_4c_small_x2.cpp
  integrals/coulomb_4c_small_x3.cpp integrals/coulomb_4c_tile.cpp integrals/coulomb_4c_tile_grad.cpp
  integrals/coulomb_4c_tile_l3.cpp
  integrals/deriv_fast_coulomb.cpp integrals/one_body_gh.cpp integrals/hess_4c_contract.cpp
  integrals/ecp_kernel.cpp md/hermite_point_batch.cpp drivers/point_potential.cpp drivers/stored_jk.cpp)
# without a BLAS the built-in dense linear algebra (drivers/linalg.cpp) as well (with one, the BLAS dispatches itself)
if(BITE_BLAS STREQUAL "NONE")
  list(APPEND BITE_AVX2_DISPATCH_SOURCES drivers/linalg.cpp)
endif()
# Internal headers included by a copy before its target region (cmake/isa_avx2_tu.cpp.in): those that define types
# or inline functions the source shares with the baseline objects (a class defined inside the region would get AVX2
# inline members under the baseline's names).
set(BITE_AVX2_PRE_ecp_kernel integrals/ecp_kernel.hpp)
set(BITE_AVX2_PRE_point_potential core/result_buffer.hpp drivers/contracted_detail.hpp drivers/hessian_bounds.hpp
  drivers/linalg.hpp drivers/parallel.hpp drivers/options_check.hpp drivers/screening.hpp
  drivers/point_potential_impl.hpp)
set(BITE_AVX2_PRE_stored_jk drivers/contracted_detail.hpp drivers/parallel.hpp drivers/options_check.hpp
  drivers/stored_jk_impl.hpp)
set(BITE_AVX2_PRE_linalg drivers/linalg.hpp drivers/parallel.hpp)
set(BITE_AVX2_DISPATCH_ACTIVE OFF)
set(_bite_portable_sse OFF)  # portable x86-64 build whose own flags give no AVX2 + FMA
if(BITE_ARCH STREQUAL "portable" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND NOT MSVC)
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("#if defined(__AVX2__) && defined(__FMA__)
#error the build flags give AVX2 + FMA already
#endif
int main() { return 0; }" BITE_BASELINE_WITHOUT_AVX2)
  if(BITE_BASELINE_WITHOUT_AVX2)
    set(_bite_portable_sse ON)
  endif()
endif()
if(BITE_AVX2_DISPATCH AND _bite_portable_sse AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(BITE_AVX2_DISPATCH_ACTIVE ON)
  foreach(_s IN LISTS BITE_AVX2_DISPATCH_SOURCES)
    string(REGEX REPLACE "^.*/([^/]+)\\.cpp$" "\\1" _stem "${_s}")
    set(_n "${_stem}_avx2.cpp")
    set(BITE_ISA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/${_s}")
    set(BITE_ISA_PRE "")
    foreach(_h IN LISTS BITE_AVX2_PRE_${_stem})
      string(APPEND BITE_ISA_PRE "#include \"${_h}\"\n")
    endforeach()
    set(_g "${CMAKE_CURRENT_BINARY_DIR}/generated/isa_avx2/${_n}")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/isa_avx2_tu.cpp.in" "${_g}" @ONLY)
    target_sources(bite PRIVATE "${_g}")
    set_property(SOURCE "${_g}" APPEND PROPERTY COMPILE_DEFINITIONS BITE_ISA_AVX2_TU)
  endforeach()
  target_compile_definitions(bite PRIVATE BITE_AVX2_DISPATCH_ENABLED)
  message(STATUS "BITE: run-time AVX2 + FMA dispatch of the integral kernels on (BITE_AVX2_DISPATCH)")
endif()

# ---- optional libcint reference (another task provides this file) --------
if(BITE_WITH_LIBCINT_REF AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LibcintRef.cmake")
endif()

# ---- libFuzzer harness of the C API (tests/fuzz/fuzz_capi.cpp, docs/robustness.md) ----------------------
# clang only; configure with -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined,fuzzer-no-link -fno-sanitize-recover=undefined"
option(BITE_BUILD_FUZZ "Build bite_fuzz, the libFuzzer harness of the C API (clang -fsanitize=fuzzer)" OFF)
if(BITE_BUILD_FUZZ)
  add_executable(bite_fuzz tests/fuzz/fuzz_capi.cpp)
  target_link_libraries(bite_fuzz PRIVATE bite::bite)
  target_compile_options(bite_fuzz PRIVATE -fsanitize=fuzzer-no-link)
  target_link_options(bite_fuzz PRIVATE -fsanitize=fuzzer)
  bite_apply_options(bite_fuzz)
endif()

# ---- tests ---------------------------------------------------------------
if(BITE_BUILD_TESTS)
  enable_testing()
  add_library(bite_test_common INTERFACE)
  # tests may include internal headers ("math/boys.hpp") and shared test helpers ("tests/...")
  target_include_directories(bite_test_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}/reference")
  target_compile_definitions(bite_test_common INTERFACE
    BITE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT BITE_CLANG_CL)
    # doctest.h includes <ciso646>, which libstdc++ 15 answers with a #warning in every test file; clang shows
    # #warning even from system headers, so -isystem does not help
    target_compile_options(bite_test_common INTERFACE "-Wno-#warnings")
  endif()

  function(bite_add_test_exe kind)
    file(GLOB _t CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${kind}/*.cpp")
    set(_name bite_tests_${kind})
    add_executable(${_name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/main.cpp" ${_t})
    if(kind STREQUAL "unit" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|x64|x86|i[3-6]86)$")
      # the guard with the test hook (tests/unit/test_cpu_guard.cpp); it replaces libbite's copy in this executable
      target_sources(${_name} PRIVATE "${BITE_CPU_GUARD_HOOK_SOURCE}")
      target_compile_definitions(${_name} PRIVATE BITE_CPU_GUARD_HOOK_LINKED)
      if(BITE_BUILD_SHARED)
        # libbite.so hides its internal ISA symbols (src/core/cpu_features.h), and WINDOWS_EXPORT_ALL_SYMBOLS does not
        # export the const table bite_compiled_isa from bite.dll: the guard copy and test_cpu_guard.cpp take the
        # compiled-for table from a copy of their own, compiled with the library's flags (bite_apply_options)
        target_sources(${_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_features.cpp")
        target_link_libraries(${_name} PRIVATE ${CMAKE_DL_LIBS})  # dlopen / dlsym of that test
      endif()
    endif()
    target_link_libraries(${_name} PRIVATE bite::bite bite_test_common ${ARGN})
    bite_apply_options(${_name})
    if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
      # the app directory wins the DLL search: guarantees libiomp5md from the env, never another runtime
      add_custom_command(TARGET ${_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:${_name}>")
    endif()
    if(WIN32 AND CMAKE_CXX_FLAGS MATCHES "fsanitize=address")
      # VS puts its own (different) ASan DLL on PATH; use the one matching clang
      get_filename_component(_llvm_root "${CMAKE_CXX_COMPILER}/../../.." ABSOLUTE)
      file(GLOB _asan_dll "${_llvm_root}/lib/clang/*/lib/windows/clang_rt.asan_dynamic-x86_64.dll")
      if(_asan_dll)
        add_custom_command(TARGET ${_name} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_asan_dll} "$<TARGET_FILE_DIR:${_name}>")
      endif()
    endif()
    # one ctest entry per test source file: "<kind>.<file stem>", e.g. unit.test_boys
    if(_t)
      foreach(_f IN LISTS _t)
        get_filename_component(_stem "${_f}" NAME_WE)
        get_filename_component(_fname "${_f}" NAME)
        add_test(NAME ${kind}.${_stem} COMMAND ${_name} "--source-file=*${_fname}")
        set_tests_properties(${kind}.${_stem} PROPERTIES LABELS ${kind})
      endforeach()
    else()
      add_test(NAME ${kind}.empty COMMAND ${_name})
      set_tests_properties(${kind}.empty PROPERTIES LABELS ${kind})
    endif()
  endfunction()

  bite_add_test_exe(unit)
  # a hang of the build_jk buffer window must fail, not stall ctest (the test's own watchdog, 900 s x BITE_TEST_TIME_SCALE, is above this limit: under load ctest decides; idle run ~65 s)
  if(TEST unit.test_jk_window_stress)
    set_tests_properties(unit.test_jk_window_stress PROPERTIES TIMEOUT 600)
  endif()
  # the load-time CPU guard object must be free of AVX/BMI/AVX-512 code (disassembly check). Not under LTO / IPO:
  # the objects are then LLVM bitcode or GIMPLE, which objdump cannot disassemble (the machine code exists only in
  # the linked binary), so both checks below would fail without testing anything.
  get_target_property(_bite_ipo bite INTERPROCEDURAL_OPTIMIZATION)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _bite_bt)
  get_target_property(_bite_ipo_cfg bite INTERPROCEDURAL_OPTIMIZATION_${_bite_bt})
  if(_bite_ipo OR _bite_ipo_cfg OR "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bite_bt}}" MATCHES "-flto")
    set(_bite_lto ON)
    message(STATUS "BITE: LTO / IPO build: unit.cpu_guard_isa and unit.isa_dispatch_objs not registered (objdump cannot read bitcode objects)")
  else()
    set(_bite_lto OFF)
  endif()
  # the ISA table of the guard covers every ISA macro of the usual -march values and the generated masks are as expected
  if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_test(NAME unit.cpu_isa_table COMMAND ${CMAKE_COMMAND} "-DCXX=${CMAKE_CXX_COMPILER}"
      "-DTABLE=${CMAKE_CURRENT_SOURCE_DIR}/src/core/cpu_isa_table.txt" "-DGEN=${CMAKE_CURRENT_BINARY_DIR}/generated"
      "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/cpu_isa_table_test" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_isa_table.cmake")
    set_tests_properties(unit.cpu_isa_table PROPERTIES LABELS unit)
  endif()
  # configure matrix of BITE_AVX2 / BITE_AVX2_STRICT (each case configures a copy of the project in a scratch directory)
  if(NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_test(NAME unit.avx2_option_matrix COMMAND ${CMAKE_COMMAND} "-DSRC=${CMAKE_CURRENT_SOURCE_DIR}"
      "-DCXX=${CMAKE_CXX_COMPILER}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/avx2_option_matrix"
      "-DGEN=${CMAKE_GENERATOR}" "-DMAKE=${CMAKE_MAKE_PROGRAM}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/avx2_option_matrix.cmake")
    set_tests_properties(unit.avx2_option_matrix PROPERTIES LABELS unit)
  endif()
  # Linux: objdump / llvm-objdump; Windows with clang-cl: llvm-objdump from the compiler's directory (reads COFF objects;
  # verified on a clang-cl-compiled cpu_guard.obj from Linux). cl.exe objects are not covered (its /arch:SSE2 flag is).
  if(((UNIX AND NOT APPLE) OR (WIN32 AND BITE_CLANG_CL)) AND NOT _bite_lto AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    get_filename_component(_bite_cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(BITE_OBJDUMP NAMES objdump llvm-objdump HINTS "${_bite_cxx_dir}")
    if(BITE_OBJDUMP)
      add_test(NAME unit.cpu_guard_isa COMMAND ${CMAKE_COMMAND} -DOBJDUMP=${BITE_OBJDUMP}
        "-DOBJS=$<JOIN:$<TARGET_OBJECTS:bite>,|>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpu_guard_isa.cmake")
      set_tests_properties(unit.cpu_guard_isa PROPERTIES LABELS unit)
      # portable builds: no VEX code outside the AVX2 copies of the dispatched kernels (src/core/isa.hpp)
      if(_bite_portable_sse)
        if(BITE_AVX2_DISPATCH_ACTIVE)  # the expected copies, by source name
          set(_disp "")
          foreach(_s IN LISTS BITE_AVX2_DISPATCH_SOURCES)
            string(REGEX REPLACE "^.*/([^/]+)\\.cpp$" "\\1" _stem "${_s}")
            string(APPEND _disp ",${_stem}")
          endforeach()
          string(SUBSTRING "${_disp}" 1 -1 _disp)
        else()
          set(_disp 0)
        endif()
        # unoptimised build (last -O option is -O0, or none, e.g. Debug): the script skips its symbol-name allow-list only
        set(_isa_unopt "")
        get_property(_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        string(REGEX MATCHALL "(^| )-O[^ ]*" _oflags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bite_bt}}")
        if(NOT _multi AND "${_oflags}" MATCHES "(^|-O0)$")
          set(_isa_unopt unoptimised)
        endif()
        add_test(NAME unit.isa_dispatch_objs COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/isa_dispatch_objs.sh"
          ${BITE_OBJDUMP} ${_disp} "$<JOIN:$<TARGET_OBJECTS:bite>,|>" ${_isa_unopt})
        set_tests_properties(unit.isa_dispatch_objs PROPERTIES LABELS unit)
      endif()
    endif()
  endif()
  bite_add_test_exe(properties)
  bite_add_test_exe(golden)
  # allocation-failure tests: replace the global operator new, hence their own executable
  bite_add_test_exe(alloc)
  if(BITE_WITH_LIBCINT_REF AND TARGET cint_ref)
    bite_add_test_exe(ref cint_ref)
    # arbiter for disagreements with libcint: the frozen prototype kernels of the stress tool (tests/ref/oracle_arbiter.hpp)
    file(GLOB _oracle CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/oracle/*.cpp")
    target_sources(bite_tests_ref PRIVATE ${_oracle})
    target_include_directories(bite_tests_ref PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress")
    # shared libcint adapter / comparison helpers live in reference/*.cpp
    file(GLOB _refsrc CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/*.cpp")
    if(_refsrc)
      target_sources(bite_tests_ref PRIVATE ${_refsrc})
    endif()
    # golden-data generator (not part of the library, not built by default: target bite_refgen)
    file(GLOB _refgen CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/refgen/*.cpp")
    if(_refgen)
      add_executable(bite_refgen EXCLUDE_FROM_ALL ${_refgen}
        "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(bite_refgen PRIVATE bite::bite bite_test_common cint_ref)
      bite_apply_options(bite_refgen)
      if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
        add_custom_command(TARGET bite_refgen POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:bite_refgen>")
      endif()
    endif()
  endif()

  # differential stress tool (tests/stress, docs/verification.md); only the short smoke run is a ctest entry
  file(GLOB _stress CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/*.cpp"
                                      "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress/oracle/*.cpp")
  if(_stress)
    add_executable(bite_stress ${_stress})
    target_include_directories(bite_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress")
    target_link_libraries(bite_stress PRIVATE bite::bite bite_test_common)
    if(BITE_WITH_LIBCINT_REF AND TARGET cint_ref)
      target_sources(bite_stress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/reference/libcint_adapter.cpp")
      target_link_libraries(bite_stress PRIVATE cint_ref)
      target_compile_definitions(bite_stress PRIVATE BITE_STRESS_LIBCINT=1)
    endif()
    bite_apply_options(bite_stress)
    if(WIN32 AND BITE_OPENMP STREQUAL "IOMP")
      add_custom_command(TARGET bite_stress POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${BITE_OPENMP_RUNTIME_DLL}" "$<TARGET_FILE_DIR:bite_stress>")
    endif()
    add_test(NAME stress.smoke COMMAND bite_stress --smoke --seed 1 --count 60 --maxl 4)
    set_tests_properties(stress.smoke PROPERTIES LABELS stress TIMEOUT 60)
  endif()
endif()

# ---- bench / tools / reference: only when they carry a CMakeLists.txt ------
if(BITE_BUILD_BENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
  add_subdirectory(bench)
endif()
foreach(_d tools reference)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_d}/CMakeLists.txt")
    add_subdirectory(${_d})
  endif()
endforeach()

# ---- install / package config -------------------------------------------
install(TARGETS bite bite_openmp bite_blas EXPORT biteTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/bite DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/bite/config.hpp"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/bite)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/licenses/bite)
install(EXPORT biteTargets NAMESPACE bite:: FILE biteTargets.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
# BITE_OPENMP_RUNTIME_DLL (cmake/Options.cmake): in the package as bite_OPENMP_RUNTIME, for a parent project here
set_target_properties(bite PROPERTIES BITE_OPENMP_RUNTIME_DLL "${BITE_OPENMP_RUNTIME_DLL}")
configure_package_config_file(cmake/biteConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/biteConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/biteConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/biteConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/biteConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
if(BITE_HAVE_OPENBLAS)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BiteOpenBLAS.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/bite)
endif()

# ---- install consumer test: install, then build + run the examples against the installation ------
# Registered after the install rules so that `cmake --install` of this tree is what is tested.
if(BITE_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake")
  # The Fortran example links with the C++ compiler, so it needs a Fortran compiler of the same toolchain.
  # Only GNU and Intel are paired that way here: a gfortran next to clang++ or clang-cl brings another C++ runtime
  # (system gfortran 11 with conda clang++ 22 linked the old libstdc++ and failed on AKL007).
  set(_bite_fortran "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|IntelLLVM)$")
    include(CheckLanguage)
    check_language(Fortran)
    set(_bite_fortran "${CMAKE_Fortran_COMPILER}")
  endif()
  add_test(NAME install.consumer
    COMMAND ${CMAKE_COMMAND}
      -DBUILD_DIR=${CMAKE_BINARY_DIR}
      -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
      -DINSTALL_DIR=${CMAKE_BINARY_DIR}/install-test
      -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DFORTRAN_COMPILER=${_bite_fortran}
      -DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
      -DGENERATOR=${CMAKE_GENERATOR}
      -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
      -DLINKER=${CMAKE_LINKER}
      -DARCHIVER=${CMAKE_AR}
      -DENV_PREFIX=${BITE_ENV_PREFIX}
      -DOPENMP_ROOT=${OpenMP_ROOT}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/examples/run_install_test.cmake)
  set_tests_properties(install.consumer PROPERTIES LABELS install TIMEOUT 300)
endif()

# ---- random draws in the tests must not depend on the compiler's evaluation order --------------------
if(BITE_BUILD_TESTS)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME tools.rng_order_selftest
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_rng_order.py" --self-test)
    add_test(NAME tools.rng_order
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_rng_order.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_tests_properties(tools.rng_order_selftest tools.rng_order PROPERTIES LABELS tools TIMEOUT 120)
    add_test(NAME tools.bench_ab_selftest
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_ab.py"
              --self-test "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/bench_ab_sample")
    set_tests_properties(tools.bench_ab_selftest PROPERTIES LABELS tools TIMEOUT 60)
  endif()
endif()

# ---- C/C++ examples in README.md and docs/*.md must compile (and the complete programs run) ------------
# tools/check_doc_examples.py extracts them at configure time (re-run when a document changes) into
# <build>/docs_examples; snippets share tests/docs/prelude.hpp. Compile errors fail the build, a stale
# extraction, a failing program or a C syntax error fails the ctest `docs.examples_compile`.
if(BITE_BUILD_TESTS)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    set(_docex_out "${CMAKE_BINARY_DIR}/docs_examples")
    set(_docex_tool "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_doc_examples.py")
    file(GLOB _docex_docs CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/docs/*.md")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/README.md" ${_docex_docs} "${_docex_tool}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/docs/prelude.hpp")
    execute_process(COMMAND ${Python3_EXECUTABLE} "${_docex_tool}" generate
      --root "${CMAKE_CURRENT_SOURCE_DIR}" --out "${_docex_out}"
      RESULT_VARIABLE _docex_rc OUTPUT_VARIABLE _docex_msg ERROR_VARIABLE _docex_msg)
    if(NOT _docex_rc EQUAL 0)
      message(FATAL_ERROR "documentation example extraction failed:\n${_docex_msg}")
    endif()
    include("${_docex_out}/manifest.cmake")
    set(_docex_exes bite_docex_snippets)
    add_executable(bite_docex_snippets "${_docex_out}/snippets.cpp")
    foreach(_p IN LISTS BITE_DOCEX_PROGRAMS)
      add_executable(bite_docex_${_p} "${_docex_out}/${_p}.cpp")
      list(APPEND _docex_exes bite_docex_${_p})
    endforeach()
    foreach(_t IN LISTS _docex_exes)
      target_link_libraries(${_t} PRIVATE bite::bite)
      target_include_directories(${_t} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/docs")
      bite_apply_options(${_t})
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${_t} PRIVATE "-Wno-unused-variable")
      endif()
    endforeach()
    set(_docex_run "")
    foreach(_t IN LISTS _docex_exes)
      list(APPEND _docex_run "$<TARGET_FILE:${_t}>")
    endforeach()
    add_test(NAME docs.examples_compile
      COMMAND ${Python3_EXECUTABLE} "${_docex_tool}" check
        --root "${CMAKE_CURRENT_SOURCE_DIR}" --out "${_docex_out}"
        --cxx "${CMAKE_CXX_COMPILER}" --cxx-id "${CMAKE_CXX_COMPILER_ID}"
        "--includes=$<JOIN:$<TARGET_PROPERTY:bite,INTERFACE_INCLUDE_DIRECTORIES>,|>"
        --run ${_docex_run})
    set_tests_properties(docs.examples_compile PROPERTIES LABELS docs TIMEOUT 600)
  else()
    message(STATUS "Python 3 not found: docs.examples_compile not registered")
  endif()
endif()

# ---- shared build: the Python ctypes example runs against the built library -------------------------
if(BITE_BUILD_TESTS AND BITE_BUILD_SHARED)
  find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME examples.python_ctypes
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/examples/python_ctypes/bite_water.py"
              "$<TARGET_FILE:bite>" "${CMAKE_CURRENT_SOURCE_DIR}/data/basis")
    set_tests_properties(examples.python_ctypes PROPERTIES LABELS examples TIMEOUT 120
      ENVIRONMENT "BITE_DLL_DIRS=${BITE_ENV_PREFIX}/Library/bin"
      PASS_REGULAR_EXPRESSION "ctypes example OK: nbf = 24, trace\\(S\\) = 24\\.0000000000, trace\\(T\\) = 81\\.3286519308"
      FAIL_REGULAR_EXPRESSION "Traceback")
  else()
    message(STATUS "Python 3 not found: examples.python_ctypes not registered")
  endif()
endif()
