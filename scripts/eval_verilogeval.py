#!/usr/bin/env python
"""VerilogEval v2 spec-to-rtl evaluation for any model (HF id or local checkpoint).

Protocol (TuRTLe): n=5 samples, T=0.2, top_p=0.95, pass@1 = mean over samples. Qwen3/3.5 run
non-thinking. Writes a summary JSON plus per-sample records (pass, failure class, completion
tokens, mean token logprob) that the repair and routing experiments reuse.

  rtlagent python tinyrtl/scripts/eval_verilogeval.py --model tinyrtl/runs/<run>/final --tag <run>
"""
from __future__ import annotations

import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", default=None)
ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
ap.add_argument("--quantization", default=None)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--temperature", type=float, default=0.2)
ap.add_argument("--max-tokens", type=int, default=1400)
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--gpu-util", type=float, default=0.85)
ap.add_argument("--hf-batch", type=int, default=16)
ap.add_argument("--max-num-seqs", type=int, default=256)
ap.add_argument("--lora", default=None, help="LoRA adapter dir served on top of --model (vLLM only)")
ap.add_argument("--reasoning-effort", default="low", help="gpt-oss only")
ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "../results/verilogeval"))
a = ap.parse_args()
tag = a.tag or a.model.rstrip("/").split("/")[-1]

tasks = harness.verilog_eval_tasks()
if a.limit:
    tasks = tasks[: a.limit]
msgs = [prompts.messages(t.prompt) for t in tasks]
t0 = time.time()

if a.backend == "vllm":
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util, seed=0,
              quantization=a.quantization, enable_prefix_caching=True, max_num_seqs=a.max_num_seqs,
              **({"enable_lora": True, "max_lora_rank": json.load(open(f"{a.lora}/adapter_config.json"))["r"]} if a.lora else {}))
    lreq = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest("adapter", 1, a.lora)
    tok = llm.get_tokenizer()
    gptoss = "gpt-oss" in a.model
    kw = {"reasoning_effort": a.reasoning_effort} if gptoss else {"enable_thinking": False}
    ptxt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw) for m in msgs]
    outs = llm.generate(ptxt, SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95,
                                             max_tokens=a.max_tokens, seed=0, logprobs=0,
                                             skip_special_tokens=not gptoss), lora_request=lreq)
    FINAL = "<|channel|>final<|message|>"  # gpt-oss (harmony): grade only the final channel, not the analysis
    texts = [[(c.text.rsplit(FINAL, 1)[1] if FINAL in c.text else "") if gptoss else c.text for c in o.outputs]
             for o in outs]
    ntok = [[len(c.token_ids) for c in o.outputs] for o in outs]
    mlp = [[(c.cumulative_logprob or 0.0) / max(1, len(c.token_ids)) for c in o.outputs] for o in outs]
else:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    ptxt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for m in msgs]
    texts, ntok, mlp = [], [], []
    for i in range(0, len(ptxt), a.hf_batch):
        enc = tok(ptxt[i:i + a.hf_batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=0.95,
                                 num_return_sequences=a.n, max_new_tokens=a.max_tokens,
                                 pad_token_id=tok.pad_token_id, output_scores=False)
        gen = out[:, enc["input_ids"].shape[1]:]
        for j in range(0, gen.shape[0], a.n):
            g = gen[j:j + a.n]
            texts.append(tok.batch_decode(g, skip_special_tokens=True))
            ntok.append([int((r != tok.pad_token_id).sum()) for r in g]); mlp.append([0.0] * a.n)
gen_s = time.time() - t0

run = harness.runner()
def grade(job):
    ti, si = job
    rtl = harness.extract_rtl(texts[ti][si])
    vr = run.verify(tasks[ti], rtl)
    return ti, si, rtl, vr.passed, vr.failure_class.value
with ThreadPoolExecutor(16) as ex:
    graded = list(ex.map(grade, [(ti, si) for ti in range(len(tasks)) for si in range(a.n)]))

COMPILED = {"pass", "mismatch", "timeout", "no_output"}
S = len(graded)
per_task = {}
recs = []
for ti, si, rtl, ok, fc in graded:
    per_task.setdefault(ti, []).append(ok)
    recs.append({"task_id": tasks[ti].task_id, "sample": si, "passed": ok, "failure_class": fc,
                 "compiled": fc in COMPILED, "completion_tokens": ntok[ti][si], "mean_logprob": mlp[ti][si],
                 "rtl": rtl})
fcs = {}
for r in recs:
    fcs[r["failure_class"]] = fcs.get(r["failure_class"], 0) + 1
res = {"model": a.model, "tag": tag, "backend": a.backend, "n_tasks": len(tasks), "n_samples": a.n,
       "temperature": a.temperature, "pass_at_1": sum(r["passed"] for r in recs) / S,
       f"pass_at_{a.n}": sum(any(v) for v in per_task.values()) / len(tasks),
       "compile_rate": sum(r["compiled"] for r in recs) / S,
       "hit_token_cap_rate": sum(r["completion_tokens"] >= a.max_tokens for r in recs) / S,
       "mean_completion_tokens": sum(r["completion_tokens"] for r in recs) / S,
       "failure_classes": dict(sorted(fcs.items(), key=lambda kv: -kv[1])), "generation_wall_s": gen_s}
os.makedirs(a.out_dir, exist_ok=True)
json.dump(res, open(f"{a.out_dir}/{tag}.json", "w"), indent=1)
with open(f"{a.out_dir}/{tag}.samples.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(json.dumps(res, indent=1))
