#!/usr/bin/env python3
"""Extract, compile-check and run the C/C++ examples of README.md and docs/*.md (Python >= 3.8, stdlib only).

Fence rules (the first word of the info string is the language, the rest are flags):
    ```cpp               compiled. A block with `int main(` is a complete program (built and run). A block that
                         starts with `inline` or `template` is
                         a declaration (placed at file scope). Anything else is a snippet: its `#include` lines go
                         to the top of the file, the rest into a function that sees the shared setup of
                         tests/docs/prelude.hpp (water / def2-SVP: atoms, basis, aux, D, W, ...), and runs.
    ```cpp compile-only  as above but not run.
    ```cpp nocompile     pseudo-code or fragments of a larger program; skipped. (`cpp-nocompile` also accepted.)
    ```c                 complete C programs; syntax-checked with the C compiler front end (-x c) against bite.h.
A ```cpp block directly below a `Source: `path` lines a-b` line is a verbatim excerpt of the library source; those
are verified by tools/report/check_excerpts.py and skipped here.

modes:
    generate --root R --out DIR     writes DIR/snippets.cpp, DIR/prog_*.cpp, DIR/*.c, DIR/manifest.json, DIR/manifest.cmake
    check    --root R --out DIR --cxx C --cxx-id ID --includes 'a|b' --run exe [exe ...]
             verifies that DIR is up to date with the documents, syntax-checks the C programs, runs the executables
             from R (exit status 0; a `// prints: text` comment in a program must appear in its output).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

DOCS = ["README.md", "docs/*.md"]
DECL = re.compile(r"^(inline|template)\b")
SOURCE = re.compile(r"^Source:\s*`")
MAIN = re.compile(r"\bint\s+main\s*\(")
PRINTS = re.compile(r"//\s*prints:\s*(.+?)\s*$", re.M)


def doc_files(root):
    out = [root / "README.md"]
    out += sorted((root / "docs").glob("*.md"))
    return [f for f in out if f.is_file()]


def blocks(root):
    """Yield dicts: file, line (of the first body line, 1-based), lang, flags, body, excerpt."""
    for f in doc_files(root):
        rel = f.relative_to(root).as_posix()
        lines = f.read_text(encoding="utf-8").split("\n")
        i = 0
        while i < len(lines):
            s = lines[i].strip()
            if s.startswith("```") and len(s) > 3:
                info = s[3:].replace("-", " ", 1) if s[3:].startswith(("cpp-", "c-")) else s[3:]
                words = info.split()
                end = i + 1
                while end < len(lines) and not lines[end].strip().startswith("```"):
                    end += 1
                j = i - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                excerpt = j >= 0 and bool(SOURCE.match(lines[j].strip()))
                yield dict(file=rel, line=i + 2, lang=words[0] if words else "", flags=words[1:],
                           body=lines[i + 1:end], excerpt=excerpt, fence=i + 1)
                i = end
            elif s.startswith("```"):  # closing fence of a block we did not enter: cannot happen, skip
                i += 1
                continue
            i += 1


def classify(b):
    if b["lang"] not in ("cpp", "c"):
        return "other"
    if b["excerpt"]:
        return "excerpt"
    if "nocompile" in b["flags"]:
        return "nocompile"
    text = "\n".join(b["body"])
    if b["lang"] == "c":
        return "c-program" if MAIN.search(text) else "nocompile"
    if MAIN.search(text):
        return "program"
    code = [l.strip() for l in b["body"] if l.strip() and not l.strip().startswith("//") and not l.strip().startswith("#")]
    if code and DECL.match(code[0]):
        return "decl"
    return "snippet"


def line_directive(b, k):
    return f'#line {b["line"] + k} "{b["file"]}"'


def generate(root, out):
    out.mkdir(parents=True, exist_ok=True)
    kinds = {}
    items = []
    includes, decls, funcs = [], [], []
    manifest = []
    for b in blocks(root):
        kind = classify(b)
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind in ("other", "excerpt", "nocompile"):
            continue
        tag = f'{b["file"].replace("/", "_").replace(".", "_").replace("-", "_")}_{b["line"]}'
        if kind == "program":
            (out / f"prog_{tag}.cpp").write_text(
                '#include "prelude.hpp"\n' + line_directive(b, 0) + "\n" + "\n".join(b["body"]) + "\n", encoding="utf-8")
            body = "\n".join(b["body"])
            m = PRINTS.search(body)
            manifest.append(dict(kind="program", name=f"prog_{tag}", src=f'{b["file"]}:{b["line"]}',
                                 prints=m.group(1) if m else None))
        elif kind == "c-program":
            (out / f"cprog_{tag}.c").write_text(line_directive(b, 0) + "\n" + "\n".join(b["body"]) + "\n", encoding="utf-8")
            manifest.append(dict(kind="c", name=f"cprog_{tag}", src=f'{b["file"]}:{b["line"]}'))
        elif kind == "decl":
            body = []
            for k, l in enumerate(b["body"]):
                if l.startswith("#include"):
                    includes.append(l)
                    body.append("")
                else:
                    body.append(l)
            decls.append(line_directive(b, 0) + "\n" + "\n".join(body))
            manifest.append(dict(kind="decl", name=tag, src=f'{b["file"]}:{b["line"]}'))
        else:  # snippet
            body = []
            for l in b["body"]:
                if l.startswith("#include"):
                    includes.append(l)
                    body.append("")
                else:
                    body.append(l)
            funcs.append((tag, "compile-only" in b["flags"], line_directive(b, 0) + "\n" + "\n".join(body)))
            manifest.append(dict(kind="snippet", name=tag, src=f'{b["file"]}:{b["line"]}',
                                 run="compile-only" not in b["flags"]))
    src = ['// generated by tools/check_doc_examples.py from README.md and docs/*.md; do not edit', '#include "prelude.hpp"']
    src += sorted(set(includes)) + decls
    for tag, _, body in funcs:
        src.append(f"static void doc_snippet_{tag}(const docenv::Env& e_) {{\n  DOCENV_USE(e_);\n  {{\n{body}\n  }}\n}}")
    src.append("int main() {\n  int failed = 0;")
    for tag, compile_only, _ in funcs:
        if compile_only:
            src.append(f"  (void)&doc_snippet_{tag};")
        else:
            src.append(f'  failed += docenv::run("{tag}", [&](const docenv::Env& e) {{ doc_snippet_{tag}(e); }});')
    src.append('  std::printf("%d snippet(s) failed\\n", failed);\n  return failed ? 1 : 0;\n}')
    (out / "snippets.cpp").write_text("\n".join(src) + "\n", encoding="utf-8")
    digest = doc_digest(root)
    (out / "manifest.json").write_text(json.dumps(dict(digest=digest, kinds=kinds, items=manifest), indent=1), encoding="utf-8")
    progs = [m["name"] for m in manifest if m["kind"] == "program"]
    (out / "manifest.cmake").write_text(
        "set(BITE_DOCEX_PROGRAMS " + " ".join(progs) + ")\n"
        "set(BITE_DOCEX_HAVE_SNIPPETS " + ("1" if funcs else "0") + ")\n", encoding="utf-8")
    print("doc examples: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))


def doc_digest(root):
    h = hashlib.sha256()
    for b in blocks(root):
        k = classify(b)
        if k in ("program", "c-program", "decl", "snippet"):
            h.update(repr((b["file"], b["line"], k, b["flags"], b["body"])).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def check(args):
    root, out = Path(args.root), Path(args.out)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    bad = 0
    if man["digest"] != doc_digest(root):
        print("FAIL: the generated examples are stale; re-run cmake (docs changed after configure)")
        bad += 1
    incs = [x for x in args.includes.split("|") if x]
    for m in man["items"]:
        if m["kind"] != "c":
            continue
        if args.cxx_id == "MSVC":
            print(f'skip C syntax check of {m["src"]} (MSVC)')
            continue
        cmd = [args.cxx, "-x", "c", "-std=c11", "-fsyntax-only", "-Wall", "-Werror=implicit-function-declaration"]
        cmd += [f"-I{p}" for p in incs] + [str(out / (m["name"] + ".c"))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f'C syntax check {m["src"]}: ' + ("ok" if r.returncode == 0 else "FAILED"))
        if r.returncode:
            print(r.stderr[-3000:])
            bad += 1
    prints = {m["name"]: m["prints"] for m in man["items"] if m["kind"] == "program"}
    for exe in args.run:
        name = Path(exe).stem.replace("bite_docex_", "")
        try:
            r = subprocess.run([exe], cwd=root, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            print(f"FAIL: {name} timed out")
            bad += 1
            continue
        status = "ok"
        if r.returncode:
            status = f"FAILED (exit {r.returncode})"
        want = prints.get(name)
        if not r.returncode and want and want not in r.stdout:
            status = f"FAILED (output differs from the documented '{want}')"
        print(f"run {name}: {status}")
        if status != "ok":
            print((r.stdout + r.stderr)[-3000:])
            bad += 1
    n = sum(1 for m in man["items"])
    print(f"docs.examples_compile: {n} example(s) checked, {bad} problem(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["generate", "check"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cxx", default="c++")
    ap.add_argument("--cxx-id", default="")
    ap.add_argument("--includes", default="")
    ap.add_argument("--run", nargs="*", default=[])
    a = ap.parse_args()
    if a.mode == "generate":
        generate(Path(a.root), Path(a.out))
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main())
