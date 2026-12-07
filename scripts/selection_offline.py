#!/usr/bin/env python
"""Offline study of how the loop should pick its final design (VerilogEval v2, no testbench at selection time).

Candidates per task: the small model's 5 samples and the 14B's 5 samples from their eval runs. All pairs of compiled
candidates are checked for formal equivalence once (cached); selection strategies are then scored against the
testbench labels for free. This isolates the selection question from generation and serving.

  rtlagent python tinyrtl/scripts/selection_offline.py --small jrl2_c15 --big qwen14b
"""
from __future__ import annotations

import argparse, collections, itertools, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--small", default="jrl2_c15")
ap.add_argument("--big", default="qwen14b")
ap.add_argument("--timeout", type=int, default=10)
ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "../results"))
a = ap.parse_args()


def load(tag):
    d = collections.defaultdict(list)
    for l in open(f"{a.dir}/verilogeval/{tag}.samples.jsonl"):
        r = json.loads(l)
        d[r["task_id"]].append(r)
    return d


S, B = load(a.small), load(a.big)
tasks = sorted(S)
os.makedirs(f"{a.dir}/selection", exist_ok=True)
cache_f = f"{a.dir}/selection/pairs_{a.small}_{a.big}.json"
cands = {t: [("s", r) for r in S[t]] + [("b", r) for r in B[t]] for t in tasks}

if os.path.exists(cache_f):
    eq = json.load(open(cache_f))
else:
    jobs, keys = [], []
    for t in tasks:
        c = cands[t]
        ok = [i for i, (_, r) in enumerate(c) if r["compiled"]]
        for i, j in itertools.combinations(ok, 2):
            jobs.append((c[i][1]["rtl"], c[j][1]["rtl"], "TopModule", None, a.timeout)); keys.append(f"{t}|{i}|{j}")
    print("pairs", len(jobs), flush=True)
    res = equiv.check_many(jobs, workers=30)
    eq = {k: r["verdict"] for k, r in zip(keys, res)}
    json.dump(eq, open(cache_f, "w"))


def clusters(t, idx):
    """Union-find over candidate indices idx using cached equivalence; returns list of member lists."""
    parent = {i: i for i in idx}
    def f(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, j in itertools.combinations(sorted(idx), 2):
        if eq.get(f"{t}|{i}|{j}") == "equivalent":
            parent[f(i)] = f(j)
    g = collections.defaultdict(list)
    for i in idx:
        g[f(i)].append(i)
    return list(g.values())


def passed(t, i):
    return cands[t][i][1]["passed"]


def strategy(t, k_small=5, n_big=0, w_big=1.0, tau=None, tie="big"):
    """Pick a design. Small samples 0..k_small-1 always; the 14B's first n_big samples are added (if tau is set,
    only when the largest small cluster has < tau*k_small members). Cluster score = small members + w_big * big
    members; ties prefer clusters containing a 14B sample (tie='big')."""
    c = cands[t]
    small = [i for i in range(k_small) if c[i][1]["compiled"]]
    if not small:
        small_best = 0
    big = [5 + i for i in range(n_big) if c[5 + i][1]["compiled"]]
    if tau is not None:
        cl = clusters(t, small)
        top = max((len(g) for g in cl), default=0)
        if top >= tau * k_small:
            return max(cl, key=len)[0]
        if n_big == 0:
            return 5
    idx = small + big
    if not idx:
        return 0
    cl = clusters(t, idx)
    score = lambda g: (sum(1 if i < 5 else w_big for i in g), (tie == "big") * any(i >= 5 for i in g))
    return max(cl, key=score)[0]


rows = []
def run(name, **kw):
    p = sum(passed(t, strategy(t, **kw)) for t in tasks) / len(tasks)
    big_calls = kw.get("n_big", 0) if kw.get("tau") is None else None
    rows.append((name, round(100 * p, 1)))

n = len(tasks)
rows.append(("oracle: any small sample", round(100 * sum(any(r["passed"] for r in S[t]) for t in tasks) / n, 1)))
rows.append(("oracle: any small or 14B sample 0", round(100 * sum(any(r["passed"] for r in S[t]) or B[t][0]["passed"] for t in tasks) / n, 1)))
rows.append(("small sample 0", round(100 * sum(S[t][0]["passed"] for t in tasks) / n, 1)))
rows.append(("14B sample 0", round(100 * sum(B[t][0]["passed"] for t in tasks) / n, 1)))
run("small: largest cluster", n_big=0)
run("loop today: small cluster, escalate (tau .6) -> 14B replaces", tau=0.6)
run("escalate (tau .6) -> 14B joins the vote", tau=0.6, n_big=1)
run("escalate (tau .8) -> 14B joins the vote", tau=0.8, n_big=1)
for nb in (1, 2, 3):
    for w in (1.0, 2.0, 3.0):
        run(f"always pool: small 5 + 14B {nb}, 14B weight {w}", n_big=nb, w_big=w)
for nb in (2, 3):
    run(f"escalate (tau .6) -> 14B x{nb} joins, weight 2", tau=0.6, n_big=nb, w_big=2.0)
out = {"small": a.small, "big": a.big, "tasks": n, "rows": rows}
json.dump(out, open(f"{a.dir}/selection/summary_{a.small}_{a.big}.json", "w"), indent=1)
for name, p in rows:
    print(f"{p:5.1f}  {name}")
