#!/usr/bin/env python3
"""bench_ab.py: interleaved A/B timing of two `bite_bench` builds (Python >= 3.8, standard library only).

Runs  A B A B ...  (the order alternates every round, so slow drift of the machine hits both builds alike),
parses the bench output of every run, and reports per case the median time of each build, the ratio
new/old, a 95 % interval of the ratio and a verdict.  Below 1 means "new" is faster.

  tools/bench_ab.py OLD NEW --suite 3c --filter water --n 15 --threads 8 --pin 0
  tools/bench_ab.py --summarize DIR          # re-analyse old-rNN.json/.log + new-rNN.json/.log (cluster ab.sh dirs)
  tools/bench_ab.py --self-test tests/tools/bench_ab_sample

OLD and NEW are bench executables or build directories (searched for bite_bench[.exe] in DIR, DIR/bench, DIR/bin).
Per round and case the time is the bench's own minimum over its repeated passes ("bite_s_min" in the JSON, the
first time on a text line); the statistic is the ratio new/old of the SAME round (paired), summarised by
its median.  Interval: exact distribution-free (sign-test order statistics, needs n >= 6) or --ci bootstrap
(percentile bootstrap of the median, 10000 resamples, fixed seed).  Verdict: interval entirely below 1 "faster",
above 1 "slower", otherwise "no difference".  Cases that one build lacks in a round, failed runs and
zero times are dropped for that round only and listed in the notes, never fatal.

Exit status: 0 finished and no case is slower, 1 at least one case is slower, 2 error or no usable data.
"""
import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------- parsing of the bench output

_SCF = re.compile(r"^\[(\w+)\s*\]\s+(.+?)\s+(\d+) thr\s+([0-9.eE+-]+) s \[med\s+([0-9.eE+-]+)\]")
_THR = re.compile(r"^\[(\w+)\s*\]\s+(.+?)\s+(\d+) thr\s+(?:bite|gt)\s+([0-9.eE+-]+) s\b")
_MS = re.compile(r"^\[(\w+)\s*\]\s+(.+?)\s+gt\s+([0-9.eE+-]+) ms\s+lc\s")


def parse_text(text):
    """stdout of bite_bench -> {key: seconds}; key = 'suite/name' (+ ' @Nt' when the line has a thread count).
    Later lines of the same key win; unmatched lines (headers, tables, summaries, FAILED) are ignored."""
    out = {}
    for line in text.splitlines():
        m = _SCF.match(line) or _THR.match(line)
        if m:
            suite, name, nt, t = m.group(1), m.group(2).strip(), m.group(3), m.group(4)
            key = f"{suite}/{name} @{nt}t"
            scale = 1.0
        else:
            m = _MS.match(line)
            if not m:
                continue
            suite, name, t = m.group(1), m.group(2).strip(), m.group(3)
            key = f"{suite}/{name}"
            scale = 1e-3
        try:
            t = float(t) * scale
        except ValueError:
            continue
        if t > 0 and math.isfinite(t):
            out[key] = t
    return out


def parse_json(text):
    """bite_bench --json file -> {key: seconds} (bite_s_min); empty on any damage or zero cases."""
    try:
        cases = json.loads(text).get("cases", [])
    except (ValueError, AttributeError):
        return {}
    out = {}
    for c in cases if isinstance(cases, list) else []:
        try:
            t = float(c.get("bite_s_min", c.get("gtoint_s_min", 0.0)))
            if t > 0 and math.isfinite(t):
                out[f"{c['suite']}/{c['name']}"] = t
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def parse_run(stdout_text, json_text=None):
    """One run -> {key: seconds}: the JSON when it has cases (more digits), else the text lines."""
    j = parse_json(json_text) if json_text else {}
    return j if j else parse_text(stdout_text)


# ---------------------------------------------------------------- statistics

def _binom_cdf(k, n):
    return sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n


def exact_interval(ratios, alpha=0.05):
    """Distribution-free interval for the median: order statistics r_(k), r_(n+1-k), largest k with
    coverage >= 1 - alpha.  None when n < 6 (even [min, max] covers less than 95 %)."""
    n = len(ratios)
    s = sorted(ratios)
    k = 0
    while k + 1 <= n // 2 and 2 * _binom_cdf(k, n) <= alpha:  # P(Bin <= k) = P(median < r_(k+1))
        k += 1
    if k == 0:
        return None
    return s[k - 1], s[n - k]


def bootstrap_interval(ratios, reps=10000, seed=12345):
    n = len(ratios)
    if n < 3:
        return None
    rng = random.Random(seed)
    meds = sorted(statistics.median([ratios[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return meds[int(0.025 * reps)], meds[int(0.975 * reps) - 1]


def analyse(old_rounds, new_rounds, ci="exact"):
    """old_rounds/new_rounds: {round: {key: seconds}}.  Returns (rows, notes, paired rounds); a row is a dict."""
    notes = []
    common = sorted(set(old_rounds) & set(new_rounds))
    for r in sorted(set(old_rounds) ^ set(new_rounds)):
        notes.append(f"round {r}: only one build produced data, dropped")
    olds, news, ratios = {}, {}, {}
    for r in common:
        for k, to in old_rounds[r].items():
            tn = new_rounds[r].get(k)
            if tn and to and tn > 0 and to > 0:
                olds.setdefault(k, []).append(to)
                news.setdefault(k, []).append(tn)
                ratios.setdefault(k, []).append(tn / to)
    all_old = {k for r in old_rounds.values() for k in r}
    all_new = {k for r in new_rounds.values() for k in r}
    for k in sorted(all_old - all_new):
        notes.append(f"case only in old: {k}")
    for k in sorted(all_new - all_old):
        notes.append(f"case only in new: {k}")
    rows = []
    for k in sorted(ratios):
        rs = ratios[k]
        n = len(rs)
        iv = (exact_interval(rs) if ci == "exact" else bootstrap_interval(rs)) if n >= 2 else None
        if iv is None:
            verdict = f"n={n}: too few rounds for a 95 % interval"
        elif iv[1] < 1:
            verdict = "faster"
        elif iv[0] > 1:
            verdict = "slower"
        else:
            verdict = "no difference"
        if n < len(common):
            notes.append(f"{k}: only {n} of {len(common)} rounds had it in both builds")
        rows.append({"case": k, "n": n, "old_median_s": statistics.median(olds[k]),
                     "new_median_s": statistics.median(news[k]), "ratio": statistics.median(rs),
                     "lo": iv[0] if iv else None, "hi": iv[1] if iv else None, "verdict": verdict})
    return rows, notes, len(common)


# ---------------------------------------------------------------- running

def find_exe(p):
    p = Path(p)
    if p.is_file():
        return p.resolve()
    for sub in ("", "bench", "bin", "bench/Release", "Release"):
        for nm in ("bite_bench", "bite_bench.exe"):
            c = p / sub / nm
            if c.is_file():
                return c.resolve()
    raise SystemExit(f"error: no bite_bench executable at {p}")


def run_once(exe, args, env, timeout):
    """-> (returncode, stdout, json_text)"""
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "r.json")
        try:
            p = subprocess.run([str(exe)] + args + ["--json", jp], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return -1, "", None
        jt = Path(jp).read_text(encoding="utf-8", errors="replace") if os.path.exists(jp) else None
        return p.returncode, p.stdout, jt


def run_ab(a, b, args, env, n, warmup, timeout, keep, log):
    rounds = {"old": {}, "new": {}}
    exes = {"old": a, "new": b}
    for r in range(1 - warmup, n + 1):  # rounds <= 0 are warm-up and discarded
        order = ("old", "new") if r % 2 == 1 else ("new", "old")
        for side in order:
            t0 = time.time()
            rc, out, jt = run_once(exes[side], args, env, timeout)
            tag = f"{side}-r{r:02d}" if r > 0 else f"{side}-warmup{1 - r}"
            if keep:
                (keep / f"{tag}.log").write_text(out, encoding="utf-8")
                if jt:
                    (keep / f"{tag}.json").write_text(jt, encoding="utf-8")
            data = parse_run(out, jt)
            if rc != 0 or not data:
                log(f"{tag}: exit {rc}, {len(data)} cases parsed: run dropped")
                continue
            if r > 0:
                rounds[side][r] = data
            log(f"{tag}: {len(data)} cases, {time.time() - t0:.1f} s")
    return rounds["old"], rounds["new"]


def load_dir(d):
    """ab.sh-style directory: old-rNN.{json,log}, new-rNN.{json,log}"""
    d = Path(d)
    res = {"old": {}, "new": {}}
    for side in res:
        for lf in sorted(d.glob(f"{side}-r*.log")):
            m = re.match(rf"{side}-r(\d+)\.log$", lf.name)
            if not m:
                continue
            jf = lf.with_suffix(".json")
            jt = jf.read_text(encoding="utf-8", errors="replace") if jf.exists() else None
            data = parse_run(lf.read_text(encoding="utf-8", errors="replace"), jt)
            if data:
                res[side][int(m.group(1))] = data
    return res["old"], res["new"]


# ---------------------------------------------------------------- output

def fmt_t(t):
    return f"{t:.4g}s" if t >= 0.1 else f"{t * 1e3:.4g}ms" if t >= 1e-4 else f"{t * 1e6:.4g}us"


def report(rows, notes, nrounds, header):
    lines = [header, f"{'case':<62}{'n':>3} {'old med':>10} {'new med':>10} {'new/old':>8}  95% interval     verdict"]
    for r in sorted(rows, key=lambda r: r["ratio"]):
        iv = f"{r['lo']:.3f} .. {r['hi']:.3f}" if r["lo"] is not None else "-"
        lines.append(f"{r['case'][:61]:<62}{r['n']:>3} {fmt_t(r['old_median_s']):>10} {fmt_t(r['new_median_s']):>10}"
                     f" {r['ratio']:>8.3f}  {iv:<16} {r['verdict']}")
    nf = sum(r["verdict"] == "faster" for r in rows)
    ns = sum(r["verdict"] == "slower" for r in rows)
    lines.append(f"RESULT: {nf} faster / {ns} slower / {len(rows) - nf - ns} no difference or undetermined "
                 f"({len(rows)} cases, {nrounds} paired rounds); ratio below 1: new is faster")
    for t in notes[:20]:
        lines.append("note: " + t)
    if len(notes) > 20:
        lines.append(f"note: ... {len(notes) - 20} more")
    return "\n".join(lines)


# ---------------------------------------------------------------- self test

def self_test(sample):
    """Parser and statistics on canned data; no benchmark runs, no timing."""
    d = Path(sample)
    txt = (d / "bench_out.txt").read_text(encoding="utf-8")
    js = (d / "bench_out.json").read_text(encoding="utf-8")
    exp = json.loads((d / "expected.json").read_text(encoding="utf-8"))
    bad = []

    def check(cond, what):
        if not cond:
            bad.append(what)

    def close(a, b):
        return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-12 * b[k] for k in a)

    got = parse_text(txt)
    check(close(got, exp["text"]), f"parse_text: {got} != {exp['text']}")
    gj = parse_json(js)
    check(close(gj, exp["json"]), f"parse_json: {gj} != {exp['json']}")
    check(close(parse_run(txt, js), exp["json"]), "parse_run prefers json")
    check(close(parse_run(txt, "{ broken"), exp["text"]), "parse_run falls back to text on a damaged json")
    check(close(parse_run(txt, '{"cases": []}'), exp["text"]), "parse_run falls back to text on zero json cases")
    check(parse_run("total 0.3 s, 0 cases, 0 failed\n", None) == {}, "empty run parses to {}")
    # 10 rounds, ratios 0.95 .. 1.04: exact interval = order statistics 2 and 9
    rs = [0.95 + 0.01 * i for i in range(10)]
    iv = exact_interval(rs)
    check(iv is not None and abs(iv[0] - 0.96) < 1e-12 and abs(iv[1] - 1.03) < 1e-12, f"exact_interval n=10: {iv}")
    check(exact_interval([1, 2, 3, 4, 5, 6]) == (1, 6), "exact_interval n=6")
    check(exact_interval([1, 2, 3, 4, 5]) is None, "exact_interval n=5 is None")
    bi = bootstrap_interval(rs)
    check(bi is not None and 0.95 <= bi[0] <= bi[1] <= 1.04, f"bootstrap_interval: {bi}")
    # 'a' clearly faster, 'b' equal, 'c' in 6 rounds only, 'd' only in old; round 11 only in old
    old = {r: {"s/a": 2.0, "s/b": 1.0 + 0.01 * (r % 2), "s/d": 1.0} for r in range(1, 11)}
    new = {r: {"s/a": 1.0, "s/b": 1.0 + 0.01 * ((r + 1) % 2)} for r in range(1, 11)}
    for r in range(1, 7):
        old[r]["s/c"], new[r]["s/c"] = 1.0, 1.0
    old[11] = {"s/a": 2.0}
    rows, notes, nr = analyse(old, new)
    by = {r["case"]: r for r in rows}
    check(nr == 10 and set(by) == {"s/a", "s/b", "s/c"}, f"analyse cases {set(by)} rounds {nr}")
    check(by["s/a"]["verdict"] == "faster" and abs(by["s/a"]["ratio"] - 0.5) < 1e-12, "analyse faster")
    check(by["s/b"]["verdict"] == "no difference", f"analyse no difference: {by['s/b']}")
    check(by["s/c"]["n"] == 6 and by["s/c"]["verdict"] == "no difference", "analyse partial case")
    check(any("only in old: s/d" in t for t in notes) and any("round 11" in t for t in notes), "analyse notes")
    check(analyse({}, {})[0] == [], "analyse of empty input")
    r1 = analyse({1: {"s/a": 1.0}}, {1: {"s/a": 1.0}})[0]
    check("too few" in r1[0]["verdict"], "n=1 verdict")
    if bad:
        print("bench_ab self-test FAILED:\n  " + "\n  ".join(bad))
        return 1
    print("bench_ab self-test ok")
    return 0


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Interleaved A/B timing of two bite_bench builds (see module doc).",
                                 epilog="Exit status: 0 no case slower, 1 some case slower, 2 error/no data.")
    ap.add_argument("old", nargs="?", help="bench executable or build dir of the reference build")
    ap.add_argument("new", nargs="?", help="bench executable or build dir of the build under test")
    ap.add_argument("--suite", help="bite_bench --suite (comma list)")
    ap.add_argument("--filter", help="bite_bench --filter (substring of suite/name)")
    ap.add_argument("--quick", action="store_true", help="bite_bench --quick")
    ap.add_argument("--min-time", help="bite_bench --min-time seconds")
    ap.add_argument("--bench-arg", action="append", default=[], metavar="ARG", help="extra bite_bench argument (repeatable)")
    ap.add_argument("--n", type=int, default=15, help="measured rounds (default 15; >= 10 for a claim, 6 is the minimum for an interval)")
    ap.add_argument("--warmup", type=int, default=0, help="extra leading rounds, discarded (default 0)")
    ap.add_argument("--threads", type=int, help="OMP_NUM_THREADS for both builds")
    ap.add_argument("--pin", type=int, help="CPU for bite_bench --pin (single-thread suites)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="extra environment variable (repeatable)")
    ap.add_argument("--timeout", type=float, help="seconds per bench run")
    ap.add_argument("--ci", choices=("exact", "bootstrap"), default="exact")
    ap.add_argument("--json", metavar="FILE", help="write the result as JSON ('-' for stdout)")
    ap.add_argument("--keep", metavar="DIR", help="keep the raw output of every run in DIR")
    ap.add_argument("--summarize", metavar="DIR", help="analyse an existing directory (old-rNN.log/.json, new-rNN.*) instead of running")
    ap.add_argument("--self-test", metavar="SAMPLE_DIR", help="check parser and statistics on canned data and exit")
    a = ap.parse_args(argv)

    if a.self_test:
        return self_test(a.self_test)

    def log(s):
        print(s, file=sys.stderr, flush=True)

    if a.summarize:
        old, new = load_dir(a.summarize)
        header = f"A/B {a.summarize}: re-analysed ({a.ci} interval)"
        meta = {"source": str(a.summarize)}
    else:
        if not (a.old and a.new):
            ap.error("OLD and NEW are required (or --summarize / --self-test)")
        if a.n < 1 or a.warmup < 0:
            ap.error("--n must be >= 1 and --warmup >= 0")
        exe_old, exe_new = find_exe(a.old), find_exe(a.new)
        args = []
        for opt, v in (("--suite", a.suite), ("--filter", a.filter), ("--min-time", a.min_time), ("--pin", a.pin)):
            if v is not None:
                args += [opt, str(v)]
        if a.quick:
            args.append("--quick")
        args += a.bench_arg
        env = dict(os.environ)
        if a.threads:
            env["OMP_NUM_THREADS"] = str(a.threads)
        for kv in a.env:
            k, _, v = kv.partition("=")
            env[k] = v
        keep = Path(a.keep) if a.keep else None
        if keep:
            keep.mkdir(parents=True, exist_ok=True)
        log(f"old {exe_old}\nnew {exe_new}\nargs {' '.join(args)}  OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '(unset)')}  n={a.n}")
        old, new = run_ab(exe_old, exe_new, args, env, a.n, a.warmup, a.timeout, keep, log)
        header = f"A/B {exe_old} -> {exe_new}: n={a.n} ({a.ci} interval)"
        meta = {"old": str(exe_old), "new": str(exe_new), "args": args, "threads": a.threads, "n": a.n,
                "warmup": a.warmup, "pin": a.pin}
    rows, notes, nrounds = analyse(old, new, a.ci)
    if not rows:
        log("error: no case with data in both builds (use --keep DIR to inspect the raw output)")
        return 2
    print(report(rows, notes, nrounds, header))
    if a.json:
        doc = {"meta": meta, "ci": a.ci, "paired_rounds": nrounds, "cases": rows, "notes": notes}
        txt = json.dumps(doc, indent=1)
        if a.json == "-":
            print(txt)
        else:
            Path(a.json).write_text(txt + "\n", encoding="utf-8")
    return 1 if any(r["verdict"] == "slower" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
