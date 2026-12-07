#!/usr/bin/env python
"""Compile-error repair loop on VerilogEval v2 (feedback = compiler errors only, never the testbench).

Start: sample 0 of each task from a generator's eval run (<gen>.samples.jsonl). For up to --rounds
rounds, every design that fails to compile under Icarus 12 is sent with its error log to the repair
model, whose answer replaces it. The final design is scored once with the VerilogEval testbench.

  rtlagent python tinyrtl/scripts/repair_loop.py --gen vt_c15 --repairer <model path> --tag vt_c15+self
"""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--repairer", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--quantization", default=None)
ap.add_argument("--lora", default=None, help="LoRA adapter dir on top of --repairer")
ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "../results/verilogeval"))
a = ap.parse_args()

tasks = {t.task_id: t for t in harness.verilog_eval_tasks()}
cur = {}
for l in open(f"{a.dir}/{a.gen}.samples.jsonl"):
    r = json.loads(l)
    if r["sample"] == 0:
        cur[r["task_id"]] = r["rtl"] or ""


def compile_errors(code):
    if not code.strip():
        return "error: no module was produced"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "design.sv"); open(f, "w").write(code)
        p = subprocess.run([harness.IVERILOG12, "-g2012", "-Wall", "-s", "TopModule", "-o", os.devnull, f],
                           capture_output=True, text=True, timeout=30)
        return None if p.returncode == 0 else (p.stderr + p.stdout).replace(d + "/", "")


from vllm import LLM, SamplingParams  # noqa: E402
llm = LLM(model=a.repairer, max_model_len=6144, gpu_memory_utilization=0.85, seed=0, quantization=a.quantization,
          **({"enable_lora": True, "max_lora_rank": json.load(open(f"{a.lora}/adapter_config.json"))["r"]} if a.lora else {}))
lreq = None
if a.lora:
    from vllm.lora.request import LoRARequest
    lreq = LoRARequest("adapter", 1, a.lora)
tok = llm.get_tokenizer()
log = {"rounds": []}
calls = 0
for rnd in range(a.rounds):
    with ThreadPoolExecutor(16) as ex:
        errs = dict(zip(cur, ex.map(compile_errors, cur.values())))
    bad = [t for t, e in errs.items() if e]
    log["rounds"].append({"round": rnd, "not_compiling": len(bad)})
    print(f"round {rnd}: {len(bad)} designs do not compile", flush=True)
    if not bad:
        break
    ptxt = [tok.apply_chat_template(prompts.repair_messages(tasks[t].prompt, cur[t], errs[t]), tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for t in bad]
    outs = llm.generate(ptxt, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=1400, seed=rnd), lora_request=lreq)
    calls += len(bad)
    for t, o in zip(bad, outs):
        fixed = harness.extract_rtl(o.outputs[0].text)
        if fixed:
            cur[t] = fixed

run = harness.runner()
with ThreadPoolExecutor(16) as ex:
    passed = dict(zip(cur, ex.map(lambda t: run.verify(tasks[t], cur[t]).passed, cur)))
with ThreadPoolExecutor(16) as ex:
    final_bad = sum(1 for e in ex.map(compile_errors, cur.values()) if e)
start = {}
for l in open(f"{a.dir}/{a.gen}.samples.jsonl"):
    r = json.loads(l)
    if r["sample"] == 0:
        start[r["task_id"]] = r["passed"]
res = {"gen": a.gen, "repairer": a.repairer, "tag": a.tag, "n_tasks": len(cur),
       "pass_before": sum(start.values()) / len(start), "pass_after": sum(passed.values()) / len(passed),
       "compile_fail_after": final_bad / len(cur), "repair_calls": calls, **log}
json.dump(res, open(f"{a.dir}/../repair_{a.tag}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
