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
#     Also, independent of VEX content (a newer compiler may vectorise what is scalar today): every weak / global /
#     unique DEFINED symbol of a copy outside the namespace avx2 must match the allow-list below, else FAIL.
#     OpenMP regions of the copy's own functions (clang outlines them into functions named "... .omp_outlined", which
#     do not get the target of the wrapper's pragma region): no SSE (non-VEX) instruction on an xmm register; such a
#     region must only call a function (lambda) of the copy, which has the target (XREV_W8 F1).
#   * Every global function of a copy in the namespace avx2 is referenced (undefined symbol) by another object, i.e.
#     its baseline starts with BITE_ISA_TRY_AVX2 (or another copy calls it); an unreferenced one is a dead copy and the
#     baseline runs the SSE2 code on AVX2 CPUs (XREV_W8 F2: a definition inside BITE_ISA_BEGIN / END whose header
#     declaration is outside).
#   * Dispatch on: exactly the expected copies exist (one <name>_avx2.cpp.o per source of BITE_AVX2_DISPATCH_SOURCES).
# Usage: isa_dispatch_objs.sh <objdump> <0 | comma-separated source names of the copies> '<obj>|<obj>|...' [unoptimised]
#   unoptimised (4th argument, set by CMakeLists.txt when the compile flags have no -O option or end with -O0): skip the
#   allow-list check of the symbol NAMES only. Without optimisation every inline function of the baseline headers is
#   emitted as a weak symbol. All other checks stay on, also the one for weak / global symbols with VEX code.
set -u
# Allow-list (extended regular expressions on the demangled symbol name) of the weak / global symbols an AVX2 copy may
# define outside the namespace avx2. All of them are code or data that comes from headers (or the standard library)
# included BEFORE the target region of cmake/isa_avx2_tu.cpp.in, i.e. baseline code that the linker may merge with the
# identical copies in the baseline objects. Anything else (a new type, a template instantiation over a type declared in
# a dispatched source or header such as bite::ecpk::AngKey, a free function) fails: give such things a distinct or
# internal symbol (anonymous / avx2 namespace, extern template + one baseline instantiation) instead of listing them.
#  1. C++ ABI helpers emitted per object.
#  2. Inline members and function-local statics of the shared internal headers: namespaces kernel (workspace.hpp,
#     kernels), drv (driver state, arena pool, thread state), la, detail, md (Gauss-Hermite tables, inline constexpr),
#     and of the shared Impl structs (stored_jk_impl.hpp, two in point_potential_impl.hpp).
#  3. Standard-library instantiations (vector, string, optional, unique_ptr, ...), unless they involve bite::ecpk
#     (AngKey, see DENY). Their element types are baseline types; they carry no target attribute.
ALLOW_ABI='^(DW[.]ref[.]__gxx_personality_v0|__clang_call_terminate)$'
ALLOW_BITE='^(guard variable for )?bite::((kernel|drv|la|detail|md)|(StoredJK|PointPotentialPlan|PointPotentialStore)::Impl)::'
ALLOW_STD='^(void |[^ (]+ )?(std|__gnu_cxx)::'
DENY='bite::ecpk::'
OBJDUMP=$1
DISPATCH=$2
NAMES=1
case "${4:-}" in
  '') ;;
  unoptimised) NAMES=0; echo "isa dispatch objects: unoptimised build, allow-list check of the symbol names skipped (all other checks active)" ;;
  *) echo "FAIL: unknown argument '$4' (expected: unoptimised)"; exit 1 ;;
esac
OLDIFS=$IFS
IFS="|"
# shellcheck disable=SC2086
set -- $3
IFS=$OLDIFS
tmp=${TMPDIR:-/tmp}/bite_isa_objs.$$
trap 'rm -f "$tmp".sym "$tmp".dis "$tmp".def "$tmp".und' EXIT INT TERM
: > "$tmp".def
: > "$tmp".und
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
  # global functions of the copies in the namespace avx2 (defined) and every object's undefined symbols
  [ $kind = avx2 ] && awk -v obj="$o" -F '\t' '$1 ~ /^[0-9a-f]+ g +F / && $1 !~ /\*UND\*/ {
      name = substr($2, index($2, " ") + 1); sub(/^\.(hidden|protected|internal) /, "", name)
      if (index(name, "::avx2::") > 0) print obj "\t" name }' "$tmp".sym >> "$tmp".def
  awk -F '\t' '$1 ~ /\*UND\*/ { name = substr($2, index($2, " ") + 1); sub(/^\.(hidden|protected|internal) /, "", name); print name }' "$tmp".sym >> "$tmp".und
  if [ $kind = avx2 ] && "$OBJDUMP" -h "$o" | grep -Eq '\.(init_array|ctors|preinit_array)'; then
    echo "FAIL $o: static initialiser section in an AVX2 copy"
    bad=1
  fi
  out=$(awk -v kind=$kind -v names=$NAMES -v obj="$o" -v aabi="$ALLOW_ABI" -v abite="$ALLOW_BITE" -v astd="$ALLOW_STD" -v deny="$DENY" '
    FNR == NR {  # symbol table: binding character at column 18, name after the size field
      if (match($0, /^[0-9a-f]+ /) && index($0, "\t") > 0) {
        b = substr($0, 18, 1)
        rest = substr($0, index($0, "\t") + 1)
        name = substr(rest, index(rest, " ") + 1)
        sub(/^\.(hidden|protected|internal) /, "", name)
        if (!(name in bind) || b != "l") bind[name] = b
        if (substr($0, 1, index($0, "\t")) !~ /\*UND\*/ && b != "l") def[name] = 1
      }
      next
    }
    /^[0-9a-f]+ <.*>:$/ { fn = substr($0, index($0, "<") + 1); fn = substr(fn, 1, length(fn) - 2); next }
    /^ *[0-9a-f]+:\t/ {
      split($0, f, "\t"); m = f[2]; sub(/ .*/, "", m)
      vex = (m ~ /^v[a-z0-9]+$/) || ($0 ~ /%[yz]mm[0-9]|%k[0-7]/)
      if (!vex && $0 ~ /%xmm[0-9]/ && index(fn, ".omp_outlined") > 0) sse[fn]++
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
      if (kind == "avx2")
        for (fn in sse) {  # qualified name of the outlined function: without template arguments and parameters
          q = fn; gsub(/\(anonymous namespace\)/, "anon", q)
          while (gsub(/<[^<>]*>/, "", q) > 0) {}
          sub(/\(.*/, "", q)
          if (index(q, "::avx2::") > 0)
            printf "FAIL %s: %d SSE (non-VEX) instructions in an OpenMP region of the copy (no AVX2 target): %s\n", obj, sse[fn], substr(fn, 1, 160)
        }
      if (kind == "avx2" && names)
        for (nm in def) {
          if (index(nm, "::avx2::") > 0 || bind[nm] == "l") continue
          if ((nm ~ aabi || nm ~ abite || nm ~ astd) && index(nm, deny) == 0) continue
          printf "FAIL %s: weak/global symbol outside namespace avx2 not on the allow-list: %s\n", obj, substr(nm, 1, 160)
        }
      printf "FMA %d\n", fma + 0
    }' "$tmp".sym "$tmp".dis)
  echo "$out" | grep '^FAIL' && bad=1
  [ $kind = avx2 ] && nfma=$((nfma + $(echo "$out" | sed -n 's/^FMA //p')))
done
# dead copies: a global avx2:: function of a copy that no object references
dead=$(awk -F '\t' 'FNR == NR { und[$0] = 1; next } !($2 in und) { print "FAIL " $1 ": AVX2 copy never called (no object references it; does its baseline start with BITE_ISA_TRY_AVX2?): " substr($2, 1, 160) }' "$tmp".und "$tmp".def)
[ -n "$dead" ] && { echo "$dead"; bad=1; }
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
