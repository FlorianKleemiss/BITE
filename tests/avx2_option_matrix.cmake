# Configure matrix of BITE_AVX2 (run as: cmake -DSRC=<source dir> -DCXX=<compiler> -DWORK=<scratch dir>
# -DGEN=<generator> -DMAKE=<make program> -P this file; the default generator on Windows, Visual Studio, ignores CXX).
# Every case configures the project in its own directory (no tests, no BLAS, no OpenMP) and checks the exit status, the
# messages and the BITE_ARCH the library is built with (generated/bite/config.hpp).
if(NOT SRC OR NOT CXX OR NOT WORK OR NOT GEN OR NOT MAKE)
  message(FATAL_ERROR "usage: cmake -DSRC=... -DCXX=... -DWORK=... -DGEN=... -DMAKE=... -P avx2_option_matrix.cmake")
endif()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
set(_fails 0)

function(configure name expect_ok)   # remaining args: extra -D options; sets _out, _arch in the caller
  set(_bd "${WORK}/${name}")
  execute_process(COMMAND ${CMAKE_COMMAND} -G "${GEN}" "-DCMAKE_MAKE_PROGRAM=${MAKE}" -S "${SRC}" -B "${_bd}" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_COMPILER=${CXX}"
    -DBITE_BUILD_TESTS=OFF -DBITE_OPENMP=OFF -DBITE_BLAS=NONE ${ARGN}
    RESULT_VARIABLE _rc OUTPUT_VARIABLE _o ERROR_VARIABLE _e)
  set(_out "${_o}\n${_e}")
  set(_arch "")
  if(EXISTS "${_bd}/generated/bite/config.hpp")
    file(STRINGS "${_bd}/generated/bite/config.hpp" _l REGEX "BITE_ARCH_KIND")
    string(REGEX REPLACE "^.*\"(.*)\".*$" "\\1" _arch "${_l}")
  endif()
  if(expect_ok AND NOT _rc EQUAL 0)
    message(SEND_ERROR "case ${name}: configure failed (rc ${_rc}):\n${_out}")
  elseif(NOT expect_ok AND _rc EQUAL 0)
    message(SEND_ERROR "case ${name}: configure succeeded but should have failed")
  endif()
  set(_out "${_out}" PARENT_SCOPE)
  set(_arch "${_arch}" PARENT_SCOPE)
endfunction()

function(expect_arch name arch)
  if(_arch STREQUAL "${arch}")
    message(STATUS "case ${name}: BITE_ARCH ${arch}: ok")
  else()
    message(SEND_ERROR "case ${name}: expected BITE_ARCH ${arch}, got \"${_arch}\"\n${_out}")
  endif()
endfunction()
function(expect_out name regex want)   # want: TRUE = output matches, FALSE = it does not
  string(REGEX REPLACE "[ \n]+" " " _flat "${_out}")
  if(_flat MATCHES "${regex}")
    set(_m TRUE)
  else()
    set(_m FALSE)
  endif()
  if(_m STREQUAL want)
    message(STATUS "case ${name}: output ${want} /${regex}/: ok")
  else()
    message(SEND_ERROR "case ${name}: expected output match = ${want} for /${regex}/\n--- output ---\n${_out}")
  endif()
endfunction()

# 1 default: portable, no check at all
configure(off TRUE)
expect_arch(off portable)
expect_out(off "AVX2 requested|BITE_AVX2_COMPILER_OK|avx2_host" FALSE)

# 2 ON: x86-64-v3 and the check summary
configure(on TRUE -DBITE_AVX2=ON)
expect_arch(on x86-64-v3)
expect_out(on "BITE: AVX2 requested. compiler OK" TRUE)
expect_out(on "dispatch of the integral kernels on" FALSE)
string(REGEX REPLACE "[ \n]+" " " _flat "${_out}")
set(_host_ok OFF)
if(_flat MATCHES "host CPU has AVX2\\+FMA")
  set(_host_ok ON)
endif()
message(STATUS "build machine has AVX2 + FMA: ${_host_ok}")
if(NOT _host_ok)
  expect_out(on "lacks AVX2 \\+ FMA" TRUE)
endif()

# 2b the same directory with BITE_AVX2=OFF again: portable
configure(on TRUE -DBITE_AVX2=OFF)
expect_arch(on_then_off portable)

# 3 / 4 ON with an architecture lacking AVX2
configure(on_x86_64 FALSE -DBITE_AVX2=ON -DBITE_ARCH=x86-64)
expect_out(on_x86_64 "BITE_AVX2=ON conflicts with BITE_ARCH=x86-64," TRUE)
configure(on_v2 FALSE -DBITE_AVX2=ON -DBITE_ARCH=x86-64-v2)
expect_out(on_v2 "BITE_AVX2=ON conflicts with BITE_ARCH=x86-64-v2," TRUE)

# 5 ON with an arch that includes AVX2: kept
configure(on_v3 TRUE -DBITE_AVX2=ON -DBITE_ARCH=x86-64-v3)
expect_arch(on_v3 x86-64-v3)
configure(on_v4 TRUE -DBITE_AVX2=ON -DBITE_ARCH=x86-64-v4)
expect_arch(on_v4 x86-64-v4)
configure(on_native TRUE -DBITE_AVX2=ON -DBITE_ARCH=native)
expect_arch(on_native native)

# 6 STRICT: OK on an AVX2 host, fatal on a host without
if(_host_ok)
  configure(strict TRUE -DBITE_AVX2=ON -DBITE_AVX2_STRICT=ON)
  expect_out(strict "host CPU has AVX2" TRUE)
else()
  configure(strict FALSE -DBITE_AVX2=ON -DBITE_AVX2_STRICT=ON)
  expect_out(strict "BITE_AVX2_STRICT" TRUE)
endif()
# STRICT alone (BITE_AVX2 OFF) does nothing
configure(strict_alone TRUE -DBITE_AVX2_STRICT=ON)
expect_arch(strict_alone portable)
expect_out(strict_alone "AVX2 requested" FALSE)
