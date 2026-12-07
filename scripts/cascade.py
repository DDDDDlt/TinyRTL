#!/usr/bin/env python
"""Routing experiment: tiny generator first, escalate to the 14B only when the tiny model is unsure.

No testbench is used for the routing decision. For each task, the tiny model's k samples are
  1. filtered to those that compile (iverilog),
  2. clustered by functional equivalence with each other (tinyrtl.equiv, bounded formal check),
and the confidence is the size of the largest cluster / k. The tiny answer is one sample from that
cluster. If confidence < tau the task is escalated and the 14B's first sample is used instead.
The testbench is consulted only afterwards, to score the final answer.

Inputs are the per-sample files written by eval_verilogeval.py (<tag>.samples.jsonl).
  jevlite python tinyrtl/scripts/cascade.py --tiny vt_c15 --big qwen14b
"""
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tiny", required=True)
ap.add_argument("--big", required=True)
ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "../results/verilogeval"))
ap.add_argument("--bench", default="verilogeval", help="label used in the output file name")
a = ap.parse_args()


def load(tag):
    by = collections.defaultdict(list)
    for l in open(f"{a.dir}/{tag}.samples.jsonl"):
        r = json.loads(l); by[r["task_id"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["sample"])
    return by


tiny, big = load(a.tiny), load(a.big)
tasks = sorted(set(tiny) & set(big))

# Pairwise equivalence among compiled tiny samples (union-find into clusters).
jobs, index = [], []
for t in tasks:
    ok = [r for r in tiny[t] if r["compiled"]]
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            jobs.append((ok[i]["rtl"], ok[j]["rtl"], ok[i].get("top", "TopModule"))); index.append((t, ok[i]["sample"], ok[j]["sample"]))
res = equiv.check_many(jobs, workers=30) if jobs else []
same = collections.defaultdict(set)
for (t, i, j), r in zip(index, res):
    if r["verdict"] == "equivalent":
        same[t].add((i, j))

decisions = []
for t in tasks:
    k = len(tiny[t])
    ok = [r["sample"] for r in tiny[t] if r["compiled"]]
    parent = {s: s for s in ok}
    def f(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, j in same[t]:
        parent[f(i)] = f(j)
    clusters = collections.Counter(f(s) for s in ok)
    if clusters:
        root, size = clusters.most_common(1)[0]
        pick = next(r for r in tiny[t] if r["sample"] == root)
    else:
        size, pick = 0, tiny[t][0]
    decisions.append({"task_id": t, "conf": size / k, "tiny_pass": pick["passed"],
                      "tiny_first_pass": tiny[t][0]["passed"], "big_pass": big[t][0]["passed"]})

n = len(decisions)
curve = []
for tau in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.01]:
    esc = [d for d in decisions if d["conf"] < tau]
    acc = sum(d["big_pass"] if d["conf"] < tau else d["tiny_pass"] for d in decisions) / n
    # Random routing at the same escalation rate, averaged over 200 draws.
    rnd = []
    rng = random.Random(0)
    for _ in range(200):
        pick = set(rng.sample(range(n), len(esc)))
        rnd.append(sum(decisions[i]["big_pass"] if i in pick else decisions[i]["tiny_first_pass"] for i in range(n)) / n)
    curve.append({"tau": tau, "escalated": len(esc) / n, "pass": acc, "random_routing_pass": sum(rnd) / len(rnd)})

out = {"tiny": a.tiny, "big": a.big, "n_tasks": n,
       "tiny_alone_first_sample": sum(d["tiny_first_pass"] for d in decisions) / n,
       "tiny_alone_majority_cluster": sum(d["tiny_pass"] for d in decisions) / n,
       "big_alone": sum(d["big_pass"] for d in decisions) / n,
       "conf_vs_correct": {c: [sum(d["tiny_pass"] for d in decisions if d["conf"] == c),
                               sum(1 for d in decisions if d["conf"] == c)]
                           for c in sorted({d["conf"] for d in decisions})},
       "curve": curve}
json.dump(out, open(f"{a.dir}/../cascade_{a.bench}_{a.tiny}_{a.big}.json", "w"), indent=1)
print(json.dumps(out, indent=1))
