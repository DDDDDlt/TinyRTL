#!/usr/bin/env python
"""Instrumented run of the full RTL loop on VerilogEval v2, against the vLLM servers from serve_loop.sh.

Per task (the system as built so far):
  gen      small generator, 5 samples (T=0.2)                      GPU
  compile  iverilog on each sample                                 CPU
  cluster  pairwise formal equivalence among compiled samples      CPU
  big      if largest cluster < tau*5: one sample from the 14B     GPU
  repair   while the chosen design does not compile (<= 3 rounds): GPU + CPU
           repair model gets spec + code + compiler errors
  sim      testbench simulation of the final design (the loop's simulate step; also the score)  CPU
Every stage is timed per task, and GPU utilization is sampled every 100 ms, so the output shows where the
time goes and how busy the GPU is. --concurrency 1 is a plain sequential agent; higher values run that
many tasks at once (each task still runs its stages in order).

  python tinyrtl/scripts/loop_profile.py --concurrency 1 --tag seq
"""
from __future__ import annotations

import argparse, collections, functools, json, os, re, subprocess, sys, tempfile, threading, time, types
sys.path.insert(0, os.path.dirname(__file__))
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--tau", type=float, default=0.6)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shared", action="store_true", help="gen and repair are LoRA adapters on one server (:8001)")
ap.add_argument("--big-n", type=int, default=1, help="14B samples on escalation")
ap.add_argument("--judge", choices=["none", "code", "codefast"], default="none",
                help="code: on escalation, pool small + 14B samples (14B votes x2) and let the 14B judge the top clusters")
ap.add_argument("--top-m", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=1400)
ap.add_argument("--bench", choices=["verilogeval", "rtllm"], default="verilogeval")
ap.add_argument("--cpu-workers", type=int, default=8, help="threads for compile/sim inside one task")
ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "../results/profile"))
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

if a.bench == "rtllm":
    import eval_rtllm  # noqa: E402  (same directory)
    _rt = eval_rtllm.tasks()
    with ThreadPoolExecutor(16) as _ex:
        _gold = list(_ex.map(lambda t: eval_rtllm.run_tb(t["ref"], t)[0], _rt))
    tasks = [types.SimpleNamespace(task_id=t["name"], prompt=t["spec"], top=t["top"], raw=t) for t, g in zip(_rt, _gold) if g]
else:
    tasks = harness.verilog_eval_tasks()
    for t in tasks:
        t.top = "TopModule"
if a.limit:
    tasks = tasks[: a.limit]
cli = {n: OpenAI(base_url=f"http://localhost:{p}/v1", api_key="local", timeout=600, max_retries=0)
       for n, p in [("gen", 8001), ("repair", 8001 if a.shared else 8002), ("big", 8003)]}
run = harness.runner()
T0 = time.time()
events = []  # (task, stage, start, end, extra)
lock = threading.Lock()


def timed(task_id, stage, fn, **extra):
    s = time.time()
    out = fn()
    with lock:
        events.append({"task": task_id, "stage": stage, "start": s - T0, "end": time.time() - T0, **extra})
    return out


def chat(name, messages, n=1, seed=0, temperature=0.2, max_tokens=None):
    max_tokens = max_tokens or a.max_tokens
    r = cli[name].chat.completions.create(model=name, messages=messages, n=n, temperature=temperature, top_p=0.95,
                                          max_tokens=max_tokens, seed=seed)
    return [c.message.content or "" for c in r.choices], r.usage.completion_tokens


def compile_err(code, top="TopModule"):
    if not code or not code.strip():
        return "error: no module was produced"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "design.sv"); open(f, "w").write(code)
        try:
            p = subprocess.run([harness.IVERILOG12, "-g2012", "-Wall", "-s", top, "-o", os.devnull, f],
                               capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "error: compiler timed out"
        return None if p.returncode == 0 else (p.stderr + p.stdout).replace(d + "/", "")


def solve(t):
    tid = t.task_id
    rec = {"task": tid}
    ce = functools.partial(compile_err, top=t.top)
    texts, ntok = timed(tid, "gen", lambda: chat("gen", prompts.messages(t.prompt, t.top), n=a.k), )
    rec["gen_tokens"] = ntok
    rtl = [harness.extract_rtl(x) for x in texts]
    with ThreadPoolExecutor(a.cpu_workers) as ex:
        errs = timed(tid, "compile", lambda: list(ex.map(ce, rtl)))
    ok = [i for i in range(a.k) if errs[i] is None]

    def cluster(idx, known=None):
        """Union-find over candidate indices by formal equivalence; returns {root: [members]}."""
        known = dict(known or {})
        pairs = [(i, j) for x, i in enumerate(idx) for j in idx[x + 1:] if (i, j) not in known]
        with ThreadPoolExecutor(a.cpu_workers) as ex:
            res = list(ex.map(lambda p: equiv.check(rtl[p[0]], rtl[p[1]], t.top, timeout_s=10), pairs))
        known.update({p: r["verdict"] == "equivalent" for p, r in zip(pairs, res)})
        parent = {i: i for i in idx}
        def f(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for (i, j), e in known.items():
            if e and i in parent and j in parent:
                parent[f(i)] = f(j)
        groups = collections.defaultdict(list)
        for i in idx:
            groups[f(i)].append(i)
        return groups, known
    groups, known = timed(tid, "cluster", lambda: cluster(ok), pairs=len(ok) * (len(ok) - 1) // 2)
    best = max(groups.values(), key=len, default=[0])
    root, size = best[0], len(best) if groups else 0
    rec["conf"] = size / a.k
    code, err = rtl[root], errs[root]
    if size < a.tau * a.k and a.judge != "none":
        rec["escalated"] = True
        texts, ntok = timed(tid, "big", lambda: chat("big", prompts.messages(t.prompt, t.top), n=a.big_n))
        rec["big_tokens"] = ntok
        new = [harness.extract_rtl(x) for x in texts]
        nerr = timed(tid, "compile", lambda: [ce(c) for c in new])
        base = len(rtl); rtl.extend(new); errs.extend(nerr)
        ok2 = ok + [base + q for q in range(len(new)) if nerr[q] is None]
        groups, known = timed(tid, "cluster", lambda: cluster(ok2, known), pairs=len(ok2) * (len(ok2) - 1) // 2 - len(known))
        score = lambda g: (sum(1 if i < base else 2 for i in g), any(i >= base for i in g))
        ranked = sorted(groups.values(), key=score, reverse=True)
        reps = [g[0] for g in ranked[: a.top_m]]
        if len(reps) > 1:
            jobs = [(i, j, flip) for x, i in enumerate(reps) for j in reps[x + 1:] for flip in (False, True)]
            def judge(job):
                i, j, flip = job
                x, y = (j, i) if flip else (i, j)
                msg = [{"role": "system", "content": "You are an expert digital design verification engineer."},
                       {"role": "user", "content": f"Specification:\n{t.prompt.strip()}\n\nDesign A:\n```verilog\n{rtl[x].strip()}\n```\n\n"
                        f"Design B:\n```verilog\n{rtl[y].strip()}\n```\n\nAccording to the specification, which design is correct? "
                        + ("Reply with only 'Answer: A' or 'Answer: B'." if a.judge == "codefast" else
                           "Reason briefly, then end with a final line 'Answer: A' or 'Answer: B'.")}]
                out, nt = chat("big", msg, temperature=0.0, max_tokens=8 if a.judge == "codefast" else 768)
                m = re.findall(r"Answer:\s*\**\s*([AB])\b", out[0])
                pick = (m[-1] == "A") if m else None
                return (None if pick is None else (x if pick else y)), nt
            with ThreadPoolExecutor(8) as ex:
                res = timed(tid, "judge", lambda: list(ex.map(judge, jobs)), calls=len(jobs))
            rec["judge_tokens"] = sum(nt for _, nt in res); rec["judge_calls"] = len(jobs)
            wins = collections.Counter()
            for k in range(0, len(res), 2):
                if res[k][0] is not None and res[k][0] == res[k + 1][0]:
                    wins[res[k][0]] += 1
            order = {r: q for q, r in enumerate(reps)}
            pick = max(reps, key=lambda r: (wins[r], -order[r]))
        else:
            pick = reps[0] if reps else root
        code, err = rtl[pick], errs[pick]
    elif size < a.tau * a.k:
        texts, ntok = timed(tid, "big", lambda: chat("big", prompts.messages(t.prompt, t.top)))
        rec["big_tokens"] = ntok; rec["escalated"] = True
        code = harness.extract_rtl(texts[0]); err = timed(tid, "compile", lambda: ce(code))
    rec["repair_rounds"] = 0
    for rnd in range(a.rounds):
        if err is None:
            break
        texts, ntok = timed(tid, "repair", lambda: chat("repair", prompts.repair_messages(t.prompt, code or "", err, t.top), seed=rnd))
        rec["repair_rounds"] += 1; rec["repair_tokens"] = rec.get("repair_tokens", 0) + ntok
        code = harness.extract_rtl(texts[0]) or code
        err = timed(tid, "compile", lambda: ce(code))
    if a.bench == "rtllm":
        rec["passed"] = timed(tid, "sim", lambda: eval_rtllm.run_tb(code or "", t.raw)[0])
    else:
        rec["passed"] = timed(tid, "sim", lambda: run.verify(t, code)).passed
    return rec


# GPU utilization sampler
gpu = []
stop = threading.Event()
def sampler():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                          "-lms", "100"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        if stop.is_set():
            break
        u, m = line.strip().split(",")
        gpu.append((time.time() - T0, int(u), int(m)))
    p.kill()
th = threading.Thread(target=sampler, daemon=True); th.start()

T0 = time.time()
with ThreadPoolExecutor(a.concurrency) as ex:
    recs = list(ex.map(solve, tasks))
wall = time.time() - T0
stop.set(); time.sleep(0.3)

# Summaries
by_stage = collections.defaultdict(float)
for e in events:
    by_stage[e["stage"]] += e["end"] - e["start"]
lat = sorted(max(e["end"] for e in events if e["task"] == r["task"]) - min(e["start"] for e in events if e["task"] == r["task"])
             for r in recs)
util = [u for t, u, _ in gpu if t <= wall]
out = {"tag": a.tag, "concurrency": a.concurrency, "n_tasks": len(tasks), "tau": a.tau,
       "pass": sum(r["passed"] for r in recs) / len(recs),
       "escalated": sum(bool(r.get("escalated")) for r in recs) / len(recs),
       "repaired_tasks": sum(r["repair_rounds"] > 0 for r in recs) / len(recs),
       "wall_s": round(wall, 1), "tasks_per_min": round(60 * len(recs) / wall, 2),
       "latency_s": {"p50": round(lat[len(lat) // 2], 2), "p90": round(lat[int(len(lat) * 0.9)], 2), "max": round(lat[-1], 2)},
       "stage_seconds_summed_over_tasks": {k: round(v, 1) for k, v in sorted(by_stage.items(), key=lambda kv: -kv[1])},
       "stage_share": {k: round(v / sum(by_stage.values()), 3) for k, v in sorted(by_stage.items(), key=lambda kv: -kv[1])},
       "gpu_util_mean": round(sum(util) / max(1, len(util)), 1),
       "gpu_busy_frac": round(sum(u > 0 for u in util) / max(1, len(util)), 3),
       "gpu_mem_peak_mib": max((m for _, _, m in gpu), default=0),
       "tokens": {k: sum(r.get(k, 0) for r in recs) for k in ("gen_tokens", "big_tokens", "repair_tokens", "judge_tokens")},
       "judge_calls": sum(r.get("judge_calls", 0) for r in recs)}
json.dump({**out, "tasks": recs, "events": events, "gpu": gpu}, open(f"{a.out_dir}/{a.tag}.json", "w"))
print(json.dumps(out, indent=1))
