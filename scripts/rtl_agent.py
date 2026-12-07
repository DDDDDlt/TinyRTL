#!/usr/bin/env python
"""TinyRTL agent CLI: a spec file in, Verilog out, using loop v2 on the local vLLM servers.

  1.5B generator writes 5 samples -> iverilog compile -> group by formal equivalence (Yosys) ->
  if the samples do not all agree: 14B writes 2 more, 14B samples count double in the vote,
  and the 14B judges the top groups pairwise in both orders (answer-only) -> write the winner.

  tinyrtl spec.txt -o out        (servers: JOINT=grpo2_c15 tinyrtl/scripts/serve_loop.sh start-joint)
"""
from __future__ import annotations

import argparse, collections, os, re, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from tinyrtl import equiv, harness, prompts  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("spec")
ap.add_argument("-o", "--out", default="out")
ap.add_argument("--top", default="TopModule")
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--tau", type=float, default=1.0, help="escalate when the largest group is below tau*k")
ap.add_argument("--big-n", type=int, default=2)
ap.add_argument("--top-m", type=int, default=3)
a = ap.parse_args()

B, D, R = "\x1b[1m", "\x1b[2m", "\x1b[0m"
COL = {"A": "\x1b[94m", "B": "\x1b[95m", "C": "\x1b[33m", "D": "\x1b[36m", "E": "\x1b[96m", "F": "\x1b[93m"}
GRN, RED, CYN = "\x1b[32m", "\x1b[31m", "\x1b[36m"
cli = {n: OpenAI(base_url=f"http://localhost:{p}/v1", api_key="local", timeout=600, max_retries=0)
       for n, p in [("gen", 8001), ("big", 8003)]}
spec = open(a.spec).read().strip()
T0 = time.time()


def out(s=""):
    sys.stdout.write(s + "\n"); sys.stdout.flush()


def stream(name, n, label):
    """n samples from one request, with a live token counter per sample."""
    texts, toks, lock, t = [""] * n, [0] * n, threading.Lock(), time.time()
    def draw(first=False):
        if not first:
            sys.stdout.write(f"\x1b[{n}A")
        for i in range(n):
            bar = "█" * min(40, toks[i] // 6)
            sys.stdout.write(f"\r\x1b[K      {label} sample {i + 1}  {CYN}{bar}{R} {toks[i]} tok\n")
        sys.stdout.flush()
    draw(True)
    r = cli[name].chat.completions.create(model=name, messages=prompts.messages(spec, a.top), n=n, temperature=0.2,
                                          top_p=0.95, max_tokens=1400, seed=0, stream=True)
    last = 0
    for ch in r:
        for c in ch.choices:
            if c.delta and c.delta.content:
                texts[c.index] += c.delta.content; toks[c.index] += 1
        if time.time() - last > 0.04:
            draw(); last = time.time()
    draw()
    return [harness.extract_rtl(x) for x in texts], time.time() - t, sum(toks)


def compiles(code):
    if not code or not code.strip():
        return False
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "design.sv"); open(f, "w").write(code)
        return subprocess.run([harness.IVERILOG12, "-g2012", "-s", a.top, "-o", os.devnull, f],
                              capture_output=True).returncode == 0


def group(rtl, idx, known):
    pairs = [(i, j) for x, i in enumerate(idx) for j in idx[x + 1:] if (i, j) not in known]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda p: equiv.check(rtl[p[0]], rtl[p[1]], a.top, timeout_s=10), pairs))
    known.update({p: r["verdict"] == "equivalent" for p, r in zip(pairs, res)})
    parent = {i: i for i in idx}
    def f(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for (i, j), e in known.items():
        if e and i in parent and j in parent:
            parent[f(i)] = f(j)
    g = collections.defaultdict(list)
    for i in idx:
        g[f(i)].append(i)
    return sorted(g.values(), key=lambda m: (-len(m), m[0])), len(pairs)


def nums(g):
    return " ".join(str(i + 1) for i in g)


out(f"{B}TinyRTL{R}  ·  1.5B generator (grpo2_c15) + Qwen2.5-Coder-14B-AWQ  ·  one RTX 4090")
out(f"{D}spec: {a.spec}  ({len(spec.splitlines())} lines)   top module: {a.top}{R}")
out()

out(f"{B}[1/5] generate{R}  1.5B × {a.k} samples")
rtl, dt, nt = stream("gen", a.k, "1.5B")
out(f"      {D}{dt:.2f} s, {nt} tokens{R}")

with ThreadPoolExecutor(8) as ex:
    ok_flags = list(ex.map(compiles, rtl))
ok = [i for i in range(a.k) if ok_flags[i]]
marks = " ".join(f"{GRN}✓{R}" if f else f"{RED}✗{R}" for f in ok_flags)
out(f"{B}[2/5] compile{R}   iverilog   {marks}   {len(ok)}/{a.k} compile")

t = time.time(); known = {}
groups, npairs = group(rtl, ok, known)
letters = {}
for n, g in zip("ABCDEF", groups):
    letters[n] = g
out(f"{B}[3/5] check{R}     formal equivalence (Yosys SAT, 20 cycles), {npairs} pairs, {time.time() - t:.2f} s")
for n, g in letters.items():
    out(f"      {COL[n]}group {n}{R}: samples {nums(g):<10} ({len(g)}/{a.k})")
conf = len(groups[0]) / a.k if groups else 0.0
pick = groups[0][0] if groups else 0
if conf >= a.tau:
    out(f"      agreement {conf:.0%}  →  {GRN}confident, no 14B call{R}")
    out(f"{D}[4/5] escalate  skipped{R}")
    out(f"{D}[5/5] judge     skipped{R}")
    final = "A"
else:
    out(f"      agreement {conf:.0%} < {a.tau:.0%}  →  {B}not confident, escalate to the 14B{R}")
    out(f"{B}[4/5] escalate{R}  14B × {a.big_n} samples")
    new, dt, nt = stream("big", a.big_n, " 14B")
    base = len(rtl); rtl += new
    ok2 = ok + [base + q for q in range(len(new)) if compiles(new[q])]
    groups, _ = group(rtl, ok2, known)
    name = {}
    nxt = iter([c for c in "ABCDEF" if c not in letters])
    for g in groups:
        old = [n for n, sg in letters.items() if set(sg) & set(g)]
        name[tuple(g)] = old[0] if old else next(nxt)
    score = lambda g: sum(1 if i < base else 2 for i in g)
    ranked = sorted(groups, key=lambda g: (score(g), any(i >= base for i in g)), reverse=True)
    for g in ranked:
        n = name[tuple(g)]
        if any(i >= base for i in g):
            out(f"      {COL[n]}group {n}{R}: samples {nums(g):<10} {D}(has 14B samples){R}")
    out(f"      {D}{dt:.2f} s, {nt} tokens{R}   vote (14B counts ×2): "
        + "  ".join(f"{COL[name[tuple(g)]]}{name[tuple(g)]}{R}={score(g)}" for g in ranked))
    reps = [g[0] for g in ranked[: a.top_m]]
    gn = {g[0]: name[tuple(g)] for g in ranked}
    out(f"{B}[5/5] judge{R}     14B compares the top {len(reps)} groups, both orders, answer-only")
    t = time.time()
    jobs = [(i, j, flip) for x, i in enumerate(reps) for j in reps[x + 1:] for flip in (False, True)]
    def judge(job):
        i, j, flip = job
        x, y = (j, i) if flip else (i, j)
        msg = [{"role": "system", "content": "You are an expert digital design verification engineer."},
               {"role": "user", "content": f"Specification:\n{spec.strip()}\n\nDesign A:\n```verilog\n{rtl[x].strip()}\n```\n\n"
                f"Design B:\n```verilog\n{rtl[y].strip()}\n```\n\nAccording to the specification, which design is correct? "
                "Reply with only 'Answer: A' or 'Answer: B'."}]
        r = cli["big"].chat.completions.create(model="big", messages=msg, temperature=0.0, max_tokens=8, seed=0)
        m = re.findall(r"Answer:\s*\**\s*([AB])\b", r.choices[0].message.content or "")
        return None if not m else (x if m[-1] == "A" else y)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(judge, jobs)) if len(reps) > 1 else []
    wins = collections.Counter()
    for k in range(0, len(res), 2):
        i, j = jobs[k][0], jobs[k][1]
        w1, w2 = res[k], res[k + 1]
        agree = w1 is not None and w1 == w2
        if agree:
            wins[w1] += 1
        fmt = lambda w: f"{COL[gn[w]]}{gn[w]}{R}" if w is not None else "?"
        out(f"      {gn[i]} vs {gn[j]}:  {fmt(w1)} {fmt(w2)}  →  " + (f"{B}{fmt(w1)}{R} wins" if agree else "no decision"))
    order = {r: q for q, r in enumerate(reps)}
    pick = max(reps, key=lambda r: (wins[r], -order[r])) if reps else pick
    final = gn.get(pick, "A")
    out(f"      {D}{len(jobs)} calls, {time.time() - t:.2f} s{R}")

os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, f"{a.top}.sv")
src = "14B" if pick >= a.k else "1.5B"
open(path, "w").write(f"// TinyRTL: group {final}, sample {pick + 1} ({src})\n" + rtl[pick].strip() + "\n")
out()
out(f"{GRN}{B}done{R} in {time.time() - T0:.1f} s  →  final design: {COL.get(final, '')}group {final}{R} "
    f"(sample {pick + 1}, {src})  →  {B}{path}{R}")
