#!/bin/sh
# ctest unit.isa_dispatch_objs (portable x86-64 builds): instruction-level check of the run-time AVX2 dispatch
# (src/core/isa.hpp) on every object file of the library.
#   * Baseline objects (all but *_avx2.cpp.o): no VEX / EVEX instruction and no ymm / zmm / k register at all, except
#     in the AVX-512 clones of src/drivers/stored_jk.cpp (functions named *_v4*, behind their own CPUID check). This is
#     the proof that nothing that runs before the dispatch decision (or without AVX2) needs AVX.
#   * AVX2 copies (*_avx2.cpp.o): every function that contains VEX code is local (anonymous namespace) or in the
#     namespace avx2; a weak or global symbol with VEX code outside it could be picked by the linker for the baseline
#     (COMDAT folding of inline functions / template instantiations). No static initialiser section.
#     The copies together must contain FMA instructions (they really are the AVX2 + FMA code).
#   * Dispatch on: exactly the expected copies exist (one <name>_avx2.cpp.o per source of BITE_AVX2_DISPATCH_SOURCES).
# Usage: isa_dispatch_objs.sh <objdump> <0 | comma-separated source names of the copies> '<obj>|<obj>|...'
set -u
OBJDUMP=$1
DISPATCH=$2
OLDIFS=$IFS
IFS="|"
# shellcheck disable=SC2086
set -- $3
IFS=$OLDIFS
tmp=${TMPDIR:-/tmp}/bite_isa_objs.$$
trap 'rm -f "$tmp".sym "$tmp".dis' EXIT INT TERM
bad=0
navx2=0
nfma=0
for o in "$@"; do
  case "$o" in
    *_avx2.cpp.o) kind=avx2; navx2=$((navx2 + 1)) ;;
    *) kind=base ;;
  esac
  "$OBJDUMP" -t -C "$o" > "$tmp".sym || { echo "objdump -t failed on $o"; exit 1; }
  "$OBJDUMP" -d -C --no-show-raw-insn "$o" > "$tmp".dis || { echo "objdump -d failed on $o"; exit 1; }
  if [ $kind = avx2 ] && "$OBJDUMP" -h "$o" | grep -Eq '\.(init_array|ctors|preinit_array)'; then
    echo "FAIL $o: static initialiser section in an AVX2 copy"
    bad=1
  fi
  out=$(awk -v kind=$kind -v obj="$o" '
    FNR == NR {  # symbol table: binding character at column 18, name after the size field
      if (match($0, /^[0-9a-f]+ /) && index($0, "\t") > 0) {
        b = substr($0, 18, 1)
        rest = substr($0, index($0, "\t") + 1)
        name = substr(rest, index(rest, " ") + 1)
        sub(/^\.(hidden|protected|internal) /, "", name)
        if (!(name in bind) || b != "l") bind[name] = b
      }
      next
    }
    /^[0-9a-f]+ <.*>:$/ { fn = substr($0, index($0, "<") + 1); fn = substr(fn, 1, length(fn) - 2); next }
    /^ *[0-9a-f]+:\t/ {
      split($0, f, "\t"); m = f[2]; sub(/ .*/, "", m)
      vex = (m ~ /^v[a-z0-9]+$/) || ($0 ~ /%[yz]mm[0-9]|%k[0-7]/)
      if (vex) {
        nv[fn]++
        if (m ~ /^vfn?m(add|sub)/) fma++
      }
    }
    END {
      for (fn in nv) {
        b = (fn in bind) ? bind[fn] : "?"
        if (kind == "base") {
          if (!(obj ~ /stored_jk\.cpp\.o$/ && fn ~ /_v4/)) printf "FAIL %s: %d VEX instructions in baseline function %s\n", obj, nv[fn], fn
        } else if (b != "l" && index(fn, "::avx2::") == 0) {
          printf "FAIL %s: non-local function outside namespace avx2 with %d VEX instructions (binding %s): %s\n", obj, nv[fn], b, fn
        }
      }
      printf "FMA %d\n", fma + 0
    }' "$tmp".sym "$tmp".dis)
  echo "$out" | grep '^FAIL' && bad=1
  [ $kind = avx2 ] && nfma=$((nfma + $(echo "$out" | sed -n 's/^FMA //p')))
done
if [ "$DISPATCH" != 0 ]; then
  [ $navx2 -gt 0 ] || { echo "FAIL: dispatch on but no *_avx2.cpp.o object"; bad=1; }
  [ $nfma -gt 0 ] || { echo "FAIL: the AVX2 copies contain no FMA instruction"; bad=1; }
  nexp=0
  OLDIFS=$IFS
  IFS=","
  for name in $DISPATCH; do
    nexp=$((nexp + 1))
    found=0
    for o in "$@"; do
      case "$o" in */"$name"_avx2.cpp.o) found=1 ;; esac
    done
    [ $found = 1 ] || { echo "FAIL: no AVX2 copy of $name (expected ${name}_avx2.cpp.o)"; bad=1; }
  done
  IFS=$OLDIFS
  [ $navx2 -eq $nexp ] || { echo "FAIL: $navx2 *_avx2.cpp.o objects, $nexp expected ($DISPATCH)"; bad=1; }
else
  [ $navx2 -eq 0 ] || { echo "FAIL: dispatch off but $navx2 *_avx2.cpp.o objects"; bad=1; }
fi
[ $bad = 0 ] && echo "isa dispatch objects OK: $# objects, $navx2 AVX2 copies ($nfma FMA instructions), baseline VEX-free"
exit $bad
