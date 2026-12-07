#!/usr/bin/env python
"""Run the loop v2 (small generator + 14B, answer-only judge) and keep every intermediate step, for the demo video.

Same steps as loop_profile.py --big-n 2 --judge codefast, but per task it records the candidates' code, compile results,
equivalence clusters, the 14B's samples, every judge call and the final pick. After the loop has decided, each
candidate is also run against the testbench (the loop never sees this; it only labels the trace for the video).

Needs the servers from:  JOINT=grpo2_c15 tinyrtl/scripts/serve_loop.sh start-joint

  python tinyrtl/scripts/demo_trace.py --tasks all --concurrency 32     # find good demo tasks
  python tinyrtl/scripts/demo_trace.py --tasks Prob100_xxx              # one task, printed step by step
"""
from __future__ import annotations

import argparse, collections, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="all", help="'all' or comma-separated task ids")
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--tau", type=float, default=1.0)
ap.add_argument("--big-n", type=int, default=2)
ap.add_argument("--top-m", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=1400)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "../results/demo/trace.jsonl"))
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)

tasks = harness.verilog_eval_tasks()
if a.tasks != "all":
    want = a.tasks.split(",")
    tasks = [t for t in tasks if t.task_id in want]
cli = {n: OpenAI(base_url=f"http://localhost:{p}/v1", api_key="local", timeout=600, max_retries=0)
       for n, p in [("gen", 8001), ("big", 8003)]}
run = harness.runner()
TOP = "TopModule"


def chat(name, messages, n=1, temperature=0.2, max_tokens=None):
    r = cli[name].chat.completions.create(model=name, messages=messages, n=n, temperature=temperature, top_p=0.95,
                                          max_tokens=max_tokens or a.max_tokens, seed=0)
    return [c.message.content or "" for c in r.choices]


def compile_err(code):
    import subprocess, tempfile
    if not code or not code.strip():
        return "error: no module was produced"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "design.sv"); open(f, "w").write(code)
        p = subprocess.run([harness.IVERILOG12, "-g2012", "-Wall", "-s", TOP, "-o", os.devnull, f],
                           capture_output=True, text=True, timeout=30)
        return None if p.returncode == 0 else (p.stderr + p.stdout).replace(d + "/", "")


def clusters(rtl, idx, known):
    pairs = [(i, j) for x, i in enumerate(idx) for j in idx[x + 1:] if (i, j) not in known]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda p: equiv.check(rtl[p[0]], rtl[p[1]], TOP, timeout_s=10), pairs))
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
    return sorted(g.values(), key=lambda m: (-len(m), m[0]))


def solve(t):
    tr = {"task": t.task_id, "spec": t.prompt, "times": {}}
    s = time.time()
    rtl = [harness.extract_rtl(x) for x in chat("gen", prompts.messages(t.prompt, TOP), n=a.k)]
    tr["times"]["gen"] = time.time() - s
    s = time.time()
    errs = [compile_err(c) for c in rtl]
    tr["times"]["compile"] = time.time() - s
    ok = [i for i in range(a.k) if errs[i] is None]
    known = {}
    s = time.time()
    groups = clusters(rtl, ok, known)
    tr["times"]["cluster"] = time.time() - s
    tr["small_clusters"] = groups
    majority = groups[0][0] if groups else 0
    tr["majority_pick"] = majority
    tr["conf"] = len(groups[0]) / a.k if groups else 0.0
    pick = majority
    tr["escalated"] = tr["conf"] < a.tau
    if tr["escalated"]:
        s = time.time()
        new = [harness.extract_rtl(x) for x in chat("big", prompts.messages(t.prompt, TOP), n=a.big_n)]
        tr["times"]["big"] = time.time() - s
        base = len(rtl); rtl.extend(new); errs.extend(compile_err(c) for c in new)
        ok2 = ok + [base + q for q in range(len(new)) if errs[base + q] is None]
        s = time.time()
        groups = clusters(rtl, ok2, known)
        tr["times"]["cluster"] += time.time() - s
        score = lambda g: (sum(1 if i < base else 2 for i in g), any(i >= base for i in g))
        ranked = sorted(groups, key=score, reverse=True)
        tr["pool_clusters"] = ranked
        tr["pool_scores"] = [score(g)[0] for g in ranked]
        reps = [g[0] for g in ranked[: a.top_m]]
        tr["vote_pick"] = reps[0] if reps else majority
        tr["judge"] = []
        if len(reps) > 1:
            jobs = [(i, j, flip) for x, i in enumerate(reps) for j in reps[x + 1:] for flip in (False, True)]
            def judge(job):
                i, j, flip = job
                x, y = (j, i) if flip else (i, j)
                msg = [{"role": "system", "content": "You are an expert digital design verification engineer."},
                       {"role": "user", "content": f"Specification:\n{t.prompt.strip()}\n\nDesign A:\n```verilog\n{rtl[x].strip()}\n```\n\n"
                        f"Design B:\n```verilog\n{rtl[y].strip()}\n```\n\nAccording to the specification, which design is correct? "
                        "Reply with only 'Answer: A' or 'Answer: B'."}]
                out = chat("big", msg, temperature=0.0, max_tokens=8)[0]
                m = re.findall(r"Answer:\s*\**\s*([AB])\b", out)
                return {"A": x, "B": y, "raw": out.strip(), "winner": None if not m else (x if m[-1] == "A" else y)}
            s = time.time()
            with ThreadPoolExecutor(8) as ex:
                tr["judge"] = list(ex.map(judge, jobs))
            tr["times"]["judge"] = time.time() - s
            wins = collections.Counter()
            for k in range(0, len(tr["judge"]), 2):
                w1, w2 = tr["judge"][k]["winner"], tr["judge"][k + 1]["winner"]
                if w1 is not None and w1 == w2:
                    wins[w1] += 1
            order = {r: q for q, r in enumerate(reps)}
            pick = max(reps, key=lambda r: (wins[r], -order[r]))
            tr["wins"] = {str(r): wins[r] for r in reps}
        else:
            pick = reps[0] if reps else majority
    tr["pick"] = pick
    s = time.time()
    tr["passed"] = run.verify(t, rtl[pick]).passed
    tr["times"]["sim"] = time.time() - s
    # labels for the video only: the loop has already decided
    tr["cands"] = [{"src": "small" if i < a.k else "14B", "rtl": c, "compile_error": e,
                    "tb_pass": run.verify(t, c).passed if e is None else False} for i, (c, e) in enumerate(zip(rtl, errs))]
    return tr


t0 = time.time()
with ThreadPoolExecutor(a.concurrency) as ex:
    traces = list(ex.map(solve, tasks))
with open(a.out, "w") as f:
    for tr in traces:
        f.write(json.dumps(tr) + "\n")
n = len(traces)
print(f"{n} tasks in {time.time() - t0:.0f}s  pass {sum(t['passed'] for t in traces) / n:.3f}  "
      f"escalated {sum(t['escalated'] for t in traces) / n:.3f}  -> {a.out}")
rescued = [t for t in traces if t.get("judge") and t["passed"] and not t["cands"][t["majority_pick"]]["tb_pass"]]
print("judge rescued the small model's majority:", [t["task"] for t in rescued])
