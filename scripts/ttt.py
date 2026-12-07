#!/usr/bin/env python
"""Test-time training (TTT) on VerilogEval v2, using only the model's own samples (no testbench, no reference).

Per task:
  1. sample K completions (T=0.8) from the base model,
  2. keep those that compile and cluster them by formal equivalence (tinyrtl.equiv),
  3. if the largest cluster has >= min_agree members, fine-tune a fresh LoRA on those members (spec -> code),
  4. generate n=5 at T=0.2 with the adapted model and grade with the testbench (grading only).
Tasks without agreement keep the base model. The LoRA is reset before every task (--mode per_task), or one
LoRA is trained on all tasks' pseudo-labels at once (--mode global).

Also reported, from the same K samples: base pass@1 at T=0.8 and majority-vote (pick one sample from the largest
cluster), which is the fair no-training baseline for TTT.

  VLLM_USE_V1=0 rtlagent python tinyrtl/scripts/ttt.py --model tinyrtl/runs/grpo2_c15/final --tag ttt_grpo2
"""
from __future__ import annotations

import os
os.environ.setdefault("VLLM_USE_V1", "0")

import argparse, collections, json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--mode", choices=["per_task", "global"], default="per_task")
ap.add_argument("--k", type=int, default=16)
ap.add_argument("--k-temp", type=float, default=0.8)
ap.add_argument("--min-agree", type=int, default=2)
ap.add_argument("--max-labels", type=int, default=8)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lora-r", type=int, default=16)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--max-tokens", type=int, default=1400)
ap.add_argument("--vllm-mem", type=float, default=0.35)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "../results/ttt"))
a = ap.parse_args()
random.seed(0); torch.manual_seed(0)
os.makedirs(a.out_dir, exist_ok=True)

tasks = harness.verilog_eval_tasks()
if a.limit:
    tasks = tasks[: a.limit]
tok = AutoTokenizer.from_pretrained(a.model)
ptxt = [tok.apply_chat_template(prompts.messages(t.prompt), tokenize=False, add_generation_prompt=True) for t in tasks]
run = harness.runner()
COMPILED = {"pass", "mismatch", "timeout", "no_output"}


def grade_many(pairs):  # [(task_index, text)] -> [(passed, failure_class)]
    def g(p):
        ti, text = p
        vr = run.verify(tasks[ti], harness.extract_rtl(text))
        return vr.passed, vr.failure_class.value
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(g, pairs))


llm = LLM(model=a.model, gpu_memory_utilization=a.vllm_mem, max_model_len=4096, seed=0, enforce_eager=True,
          enable_prefix_caching=False)
vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model

# ---- 1. K samples per task from the base model -------------------------------------------------------------
t0 = time.time()
outs = llm.generate(ptxt, SamplingParams(n=a.k, temperature=a.k_temp, top_p=0.95, max_tokens=a.max_tokens, seed=1),
                    use_tqdm=False)
cand = [[(c.text, list(c.token_ids)) for c in o.outputs] for o in outs]
prompt_ids = [list(o.prompt_token_ids) for o in outs]
print(f"sampled {a.k}/task in {time.time() - t0:.0f}s", flush=True)

# Compile check (iverilog alone, via equiv's compile probe) and pairwise equivalence among compiled samples.
rtl = [[harness.extract_rtl(t) for t, _ in cs] for cs in cand]
import tempfile  # noqa: E402


def compiles(r):
    if not r:
        return False
    with tempfile.TemporaryDirectory() as d:
        return equiv._compiles(r, "TopModule", d, "c") is None


with ThreadPoolExecutor(30) as ex:
    flat = list(ex.map(compiles, [r for rs in rtl for r in rs]))
comp = [flat[ti * a.k:(ti + 1) * a.k] for ti in range(len(rtl))]
jobs, idx = [], []
for ti in range(len(tasks)):
    ok = [i for i in range(a.k) if comp[ti][i]]
    for x in range(len(ok)):
        for y in range(x + 1, len(ok)):
            jobs.append((rtl[ti][ok[x]], rtl[ti][ok[y]], "TopModule", None, 10)); idx.append((ti, ok[x], ok[y]))
res = equiv.check_many(jobs, workers=30) if jobs else []
same = collections.defaultdict(list)
for (ti, i, j), r in zip(idx, res):
    if r["verdict"] == "equivalent":
        same[ti].append((i, j))
print(f"clustered with {len(jobs)} equivalence checks in {time.time() - t0:.0f}s", flush=True)

clusters = []
for ti in range(len(tasks)):
    ok = [i for i in range(a.k) if comp[ti][i]]
    parent = {i: i for i in ok}
    def f(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, j in same[ti]:
        parent[f(i)] = f(j)
    groups = collections.defaultdict(list)
    for i in ok:
        groups[f(i)].append(i)
    best = max(groups.values(), key=len) if groups else []
    clusters.append(best)

# Base pass@1 over the K samples, and majority vote, graded with the testbench.
g_all = grade_many([(ti, cand[ti][i][0]) for ti in range(len(tasks)) for i in range(a.k)])
base_k = [[g_all[ti * a.k + i][0] for i in range(a.k)] for ti in range(len(tasks))]
maj = [base_k[ti][clusters[ti][0]] if clusters[ti] else base_k[ti][0] for ti in range(len(tasks))]

# ---- 2. LoRA policy --------------------------------------------------------------------------------------------
from peft import LoraConfig, get_peft_model  # noqa: E402
policy = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
policy.enable_input_require_grads()
policy.config.use_cache = False
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
policy = get_peft_model(policy, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, target_modules=TARGETS))
for _, p_ in policy.named_parameters():
    if p_.requires_grad:
        p_.data = p_.data.float()
trainable = [p_ for p_ in policy.parameters() if p_.requires_grad]
init_state = [p_.detach().clone() for p_ in trainable]  # B = 0 at init, so the adapted model equals the base
head = policy.base_model.model.lm_head


def reset():
    with torch.no_grad():
        for p_, s in zip(trainable, init_state):
            p_.copy_(s)


@torch.no_grad()
def sync():
    def merged():
        for name, mod in policy.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                W = mod.base_layer.weight.float() + mod.scaling["default"] * (mod.lora_B["default"].weight @ mod.lora_A["default"].weight)
                yield name.replace("base_model.model.", "", 1) + ".weight", W.to(torch.bfloat16)
    vmodel.load_weights(merged())


def train(examples):  # examples: [(prompt_ids, completion_ids)]; one optimizer step per epoch, answer-only CE
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    n_tok = sum(len(c) for _, c in examples)
    for _ in range(a.epochs):
        random.shuffle(examples)
        for p, c in examples:
            ids = torch.tensor([p + c]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = policy.base_model.model.model(input_ids=ids).last_hidden_state[0, len(p) - 1:-1]
            tgt = ids[0, len(p):]
            loss = 0.0
            for q in range(0, len(tgt), 1024):
                loss = loss + torch.utils.checkpoint.checkpoint(
                    lambda x, y: -torch.log_softmax(head(x).float(), -1).gather(1, y[:, None]).sum(),
                    h[q:q + 1024], tgt[q:q + 1024], use_reentrant=False)
            (loss / n_tok).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)


def labels(ti):
    if len(clusters[ti]) < a.min_agree:
        return []
    seen, ex = set(), []
    for i in clusters[ti]:
        text, ids = cand[ti][i]
        if text not in seen:
            seen.add(text); ex.append((prompt_ids[ti], ids))
    return ex[: a.max_labels]


final_sp = SamplingParams(n=a.n, temperature=0.2, top_p=0.95, max_tokens=a.max_tokens, seed=0)
# Base model at the eval protocol (n=5, T=0.2), same engine and seed, so TTT is compared like for like.
base_outs = llm.generate(ptxt, final_sp, use_tqdm=False)
g_base = grade_many([(ti, c.text) for ti, o in enumerate(base_outs) for c in o.outputs])
base5 = [[g_base[ti * a.n + i][0] for i in range(a.n)] for ti in range(len(tasks))]

# ---- 3. TTT ----------------------------------------------------------------------------------------------------
t1 = time.time()
ttt_texts = [None] * len(tasks)
trained = [False] * len(tasks)
if a.mode == "per_task":
    for ti in range(len(tasks)):
        ex = labels(ti)
        if not ex:
            ttt_texts[ti] = [c.text for c in base_outs[ti].outputs]
            continue
        reset(); train(ex); sync(); trained[ti] = True
        ttt_texts[ti] = [c.text for c in llm.generate([ptxt[ti]], final_sp, use_tqdm=False)[0].outputs]
        if ti % 20 == 0:
            print(f"task {ti}/{len(tasks)} {time.time() - t1:.0f}s", flush=True)
    reset(); sync()
else:
    ex = [e for ti in range(len(tasks)) for e in labels(ti)]
    trained = [bool(labels(ti)) for ti in range(len(tasks))]
    train(ex); sync()
    ttt_texts = [[c.text for c in o.outputs] for o in llm.generate(ptxt, final_sp, use_tqdm=False)]
g_ttt = grade_many([(ti, t) for ti in range(len(tasks)) for t in ttt_texts[ti]])
ttt5 = [[g_ttt[ti * a.n + i][0] for i in range(a.n)] for ti in range(len(tasks))]
ttt_comp = sum(g[1] in COMPILED for g in g_ttt) / len(g_ttt)
base_comp = sum(g[1] in COMPILED for g in g_base) / len(g_base)

N = len(tasks)
mean = lambda xs: sum(xs) / len(xs)
tr = [ti for ti in range(N) if trained[ti]]
out = {"model": a.model, "mode": a.mode, "args": vars(a), "n_tasks": N,
       "base_pass_at_1": mean([mean(v) for v in base5]),
       "base_compile_rate": base_comp,
       f"base_pass_at_1_T{a.k_temp}_k{a.k}": mean([mean(v) for v in base_k]),
       "majority_vote_pass": mean(maj),
       "ttt_pass_at_1": mean([mean(v) for v in ttt5]),
       "ttt_compile_rate": ttt_comp,
       "tasks_trained": len(tr),
       "on_trained_tasks": {"base": mean([mean(base5[t]) for t in tr]) if tr else None,
                            "majority": mean([maj[t] for t in tr]) if tr else None,
                            "ttt": mean([mean(ttt5[t]) for t in tr]) if tr else None,
                            "pseudo_label_correct": mean([base_k[t][clusters[t][0]] for t in tr]) if tr else None},
       "ttt_wall_s": round(time.time() - t1), "total_wall_s": round(time.time() - t0),
       "per_task": [{"task_id": tasks[ti].task_id, "cluster": len(clusters[ti]), "trained": trained[ti],
                     "label_correct": bool(base_k[ti][clusters[ti][0]]) if clusters[ti] else None,
                     "base": mean(base5[ti]), "majority": maj[ti], "ttt": mean(ttt5[ti])} for ti in range(N)]}
json.dump(out, open(f"{a.out_dir}/{a.tag}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("per_task", "args")}, indent=1))
