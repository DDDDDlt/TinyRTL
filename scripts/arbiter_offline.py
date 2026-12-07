#!/usr/bin/env python
"""Counterexample-guided selection (offline, VerilogEval v2; the testbench is used only for scoring).

Candidates per task: small-model samples + the 14B's first n_big samples (from their eval runs). They are clustered
by formal equivalence (cached pairs from selection_offline.py), clusters are scored by votes (14B votes weigh w_big),
and the representatives of the top-M clusters play a round robin. For each pair the bounded model checker gives the
input sequence on which their outputs first differ (cex.py); a judge model sees the spec and that cycle table and
says which design's outputs follow the spec, asked in both A/B orders. A pair counts as a win only if both orders
agree. The winner is the representative with most wins (ties: cluster score). Judge variants:
  cex   spec + counterexample table (no code)
  code  spec + both designs' code (no counterexample)
  both  spec + code + counterexample

  rtlagent python tinyrtl/scripts/arbiter_offline.py --judge Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
"""
from __future__ import annotations

import argparse, collections, itertools, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import cex, harness  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--small", default="jrl2_c15")
ap.add_argument("--big", default="qwen14b")
ap.add_argument("--judge", required=True)
ap.add_argument("--judge-tag", default=None)
ap.add_argument("--quantization", default=None)
ap.add_argument("--gpu-util", type=float, default=0.9)
ap.add_argument("--top-m", type=int, default=3)
ap.add_argument("--variants", default="cex,code,both")
ap.add_argument("--pools", default="s5,s5b1,s5b2")
ap.add_argument("--w-big", type=float, default=2.0)
ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "../results"))
a = ap.parse_args()
jtag = a.judge_tag or a.judge.rstrip("/").split("/")[-1].replace("/", "_")

spec = {t.task_id: t.prompt for t in harness.verilog_eval_tasks()}
S = collections.defaultdict(list)
for tag in (a.small, a.big):
    for l in open(f"{a.dir}/verilogeval/{tag}.samples.jsonl"):
        r = json.loads(l)
        S[r["task_id"]].append(r)
tasks = sorted(S)
eq = json.load(open(f"{a.dir}/selection/pairs_{a.small}_{a.big}.json"))
POOLS = {"s5": 0, "s5b1": 1, "s5b2": 2}


def clusters(t, idx):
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


def ranked(t, n_big):
    idx = [i for i in list(range(5)) + [5 + k for k in range(n_big)] if S[t][i]["compiled"]]
    cl = clusters(t, idx)
    score = lambda g: (sum(1 if i < 5 else a.w_big for i in g), any(i >= 5 for i in g))
    return sorted(cl, key=score, reverse=True), score


# 1. Counterexamples for every pair of top-M representatives in every pool (CPU, parallel, cached).
cx_file = f"{a.dir}/selection/cex_{a.small}_{a.big}.json"
CX = json.load(open(cx_file)) if os.path.exists(cx_file) else {}
need = set()
for t in tasks:
    for nb in POOLS.values():
        cl, _ = ranked(t, nb)
        reps = [g[0] for g in cl[: a.top_m]]
        for i, j in itertools.combinations(sorted(reps), 2):
            if f"{t}|{i}|{j}" not in CX:
                need.add((t, i, j))
need = sorted(need)


def _cx(job):
    t, i, j = job
    return cex.find(S[t][i]["rtl"], S[t][j]["rtl"])


if need:
    t0 = time.time()
    with ProcessPoolExecutor(30) as ex:
        for (t, i, j), r in zip(need, ex.map(_cx, need, chunksize=2)):
            CX[f"{t}|{i}|{j}"] = r
    json.dump(CX, open(cx_file, "w"))
    print(f"counterexamples: {len(need)} pairs, {sum(CX[f'{t}|{i}|{j}'] is not None for t, i, j in need)} found, "
          f"{time.time() - t0:.0f}s", flush=True)

# 2. Judge prompts for each pair, both orders, each variant.
SYS = "You are an expert digital design verification engineer."
TIMING = ("Both designs start with every register at 0 before cycle 1. Each row is one clock cycle: inputs are held "
          "during the cycle and outputs are observed during the cycle, before the next rising clock edge (a "
          "combinational output depends only on the current row's inputs).")


def prompt(t, i, j, variant, flip):
    x, y = (j, i) if flip else (i, j)
    parts = [f"Specification:\n{spec[t].strip()}\n"]
    if variant in ("code", "both", "codefast"):
        parts.append(f"Design A:\n```verilog\n{S[t][x]['rtl'].strip()}\n```\n\nDesign B:\n```verilog\n{S[t][y]['rtl'].strip()}\n```\n")
    if variant in ("cex", "both"):
        c = CX[f"{t}|{i}|{j}"]
        if flip:  # swap A/B columns
            c = {**c, "rows": [{"in": r["in"], "a": r["b"], "b": r["a"]} for r in c["rows"]]}
        parts.append(f"The two designs (A and B) were simulated on the same input sequence. {TIMING}\n\n"
                     f"{cex.render(c)}\n\nTheir outputs first differ at cycle {c['diff_cycle']}.\n")
    if variant == "codefast":
        parts.append("According to the specification, which design is correct? Reply with only 'Answer: A' or 'Answer: B'.")
    else:
        parts.append("According to the specification, which design is correct" +
                     (" (whose outputs are right)" if variant != "code" else "") +
                     "? Reason briefly, then end with a final line 'Answer: A' or 'Answer: B'.")
    return [{"role": "system", "content": SYS}, {"role": "user", "content": "\n".join(parts)}]


jobs = []  # (variant, t, i, j, flip)
for t in tasks:
    pairs = set()
    for nb in POOLS.values():
        cl, _ = ranked(t, nb)
        reps = [g[0] for g in cl[: a.top_m]]
        pairs |= set(itertools.combinations(sorted(reps), 2))
    for i, j in sorted(pairs):
        has_cx = CX.get(f"{t}|{i}|{j}") is not None
        for v in a.variants.split(","):
            if v in ("cex", "both") and not has_cx:
                continue
            for flip in (False, True):
                jobs.append((v, t, i, j, flip))
print("judge prompts", len(jobs), flush=True)

from vllm import LLM, SamplingParams  # noqa: E402
llm = LLM(model=a.judge, quantization=a.quantization, max_model_len=8192, gpu_memory_utilization=a.gpu_util, seed=0,
          enable_prefix_caching=True)
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template(prompt(t, i, j, v, f), tokenize=False, add_generation_prompt=True, enable_thinking=False)
         for v, t, i, j, f in jobs]
t0 = time.time()
outs = llm.generate(texts, [SamplingParams(temperature=0.0, max_tokens=8 if v == "codefast" else 768) for v, *_ in jobs])
judge_s = time.time() - t0
ANS = re.compile(r"Answer:\s*\**\s*([AB])\b")
verdict = {}
ntok = 0
per_variant_tok = collections.Counter()
for (v, t, i, j, f), o in zip(jobs, outs):
    per_variant_tok[v] += len(o.outputs[0].token_ids)
    m = ANS.findall(o.outputs[0].text)
    ntok += len(o.outputs[0].token_ids)
    pick = m[-1] if m else None
    if pick and f:
        pick = "A" if pick == "B" else "B"
    verdict[(v, t, i, j, f)] = {"A": i, "B": j}.get(pick)


def select(t, nb, variant):
    cl, score = ranked(t, nb)
    if not cl:
        return 0, 0
    reps = [g[0] for g in cl[: a.top_m]]
    if variant is None or len(reps) == 1:
        return reps[0], 0
    wins = collections.Counter()
    calls = 0
    for i, j in itertools.combinations(sorted(reps), 2):
        w0, w1 = verdict.get((variant, t, i, j, False)), verdict.get((variant, t, i, j, True))
        calls += ((variant, t, i, j, False) in verdict) * 2
        if w0 is not None and w0 == w1:
            wins[w0] += 1
    order = {r: k for k, r in enumerate(reps)}
    return max(reps, key=lambda r: (wins[r], -order[r])), calls


rows = []
n = len(tasks)
for pool, nb in POOLS.items():
    for variant in [None] + a.variants.split(","):
        picks = [select(t, nb, variant) for t in tasks]
        p = sum(S[t][k]["passed"] for t, (k, _) in zip(tasks, picks)) / n
        oracle = sum(any(S[t][k]["passed"] for k in list(range(5)) + [5 + b for b in range(nb)]) for t in tasks) / n
        rows.append({"pool": pool, "judge": variant or "vote only", "pass": round(100 * p, 1),
                     "oracle": round(100 * oracle, 1), "judge_calls_per_task": round(sum(c for _, c in picks) / n, 2)})
# Judge accuracy on pairs where exactly one design passes.
acc = {}
for v in a.variants.split(","):
    ok = tot = agree = 0
    for (vv, t, i, j, f), w in verdict.items():
        if vv != v or f or S[t][i]["passed"] == S[t][j]["passed"]:
            continue
        w1 = verdict.get((v, t, i, j, True))
        tot += 1
        if w is not None and w == w1:
            agree += 1
            ok += S[t][w]["passed"]
    acc[v] = {"pairs_one_correct": tot, "both_orders_agree": agree, "agreed_and_right": ok}
out = {"judge": a.judge, "small": a.small, "big": a.big, "top_m": a.top_m, "w_big": a.w_big, "judge_seconds": round(judge_s, 1),
       "judge_tokens": ntok, "judge_tokens_by_variant": dict(per_variant_tok), "n_prompts": len(jobs), "rows": rows, "judge_accuracy": acc}
json.dump(out, open(f"{a.dir}/selection/arbiter_{a.small}_{a.big}_{jtag}.json", "w"), indent=1)
for r in rows:
    print(f"{r['pool']:6s} {r['judge']:10s} pass {r['pass']:5.1f}  oracle {r['oracle']:5.1f}  judge calls/task {r['judge_calls_per_task']}")
print(json.dumps(acc, indent=1))
print("judge seconds", round(judge_s, 1), "tokens", ntok)
