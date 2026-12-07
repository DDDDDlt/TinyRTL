#!/usr/bin/env python
"""RTLLM held-out test (run once per final model). Icarus 12; a task counts only if its own verified
reference passes its testbench under this harness (the official flow needs Synopsys VCS).

Prompt: the task's design_description.txt through the same shared prompt, with top = its module name.
Pass: the testbench prints "Your Design Passed" (and not "Failed"). n=5, T=0.2, pass@1 = mean.

  rtlagent python tinyrtl/scripts/eval_rtllm.py --model <ckpt> --tag <name>
  (gpt-oss: run with the vllmtest env)
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import harness, prompts  # noqa: E402

ROOT = harness.RTLLM_ROOT
IVL = harness.IVERILOG12
VVP = os.path.join(os.path.dirname(IVL), "vvp")


def tasks():
    out = []
    for f in sorted(glob.glob(f"{ROOT}/**/design_description.txt", recursive=True)):
        d = os.path.dirname(f)
        ref = glob.glob(f"{d}/verified_*.v")
        tb = f"{d}/testbench.v"
        if not ref or not os.path.exists(tb):
            continue
        spec = open(f).read()
        m = re.search(r"Module name:\s*(\w+)", spec)
        top = m.group(1) if m else os.path.basename(d)
        out.append({"name": os.path.basename(d), "dir": d, "spec": spec, "top": top,
                    "ref": open(ref[0]).read().replace("verified_", ""), "tb": tb})
    return out


def run_tb(code, t):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "design.v"); open(f, "w").write(code)
        b = os.path.join(d, "sim")
        c = subprocess.run([IVL, "-g2012", "-o", b, f, t["tb"]], capture_output=True, text=True, timeout=60)
        if c.returncode:
            return False, "compile"
        try:
            r = subprocess.run([VVP, "-n", b], capture_output=True, text=True, timeout=60, cwd=t["dir"])
        except subprocess.TimeoutExpired:
            return False, "timeout"
        ok = "Your Design Passed" in r.stdout and "Failed" not in r.stdout
        return ok, "pass" if ok else "mismatch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--golden-only", action="store_true")
    a = ap.parse_args()

    T = tasks()
    with ThreadPoolExecutor(16) as ex:
        gold = list(ex.map(lambda t: run_tb(t["ref"], t)[0], T))
    valid = [t for t, g in zip(T, gold) if g]
    print(f"RTLLM: {len(T)} tasks, {len(valid)} with a passing golden reference", flush=True)
    if a.golden_only:
        print([t["name"] for t, g in zip(T, gold) if not g]); return

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.85, seed=0,
              quantization=a.quantization, max_num_seqs=64)
    tok = llm.get_tokenizer()
    gptoss = "gpt-oss" in a.model
    kw = {"reasoning_effort": "low"} if gptoss else {"enable_thinking": False}
    ptxt = [tok.apply_chat_template(prompts.messages(t["spec"], t["top"]), tokenize=False, add_generation_prompt=True, **kw)
            for t in valid]
    t0 = time.time()
    outs = llm.generate(ptxt, SamplingParams(n=a.n, temperature=0.2, top_p=0.95, max_tokens=a.max_tokens, seed=0,
                                             skip_special_tokens=not gptoss))
    FINAL = "<|channel|>final<|message|>"
    FENCE = re.compile(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", re.S)
    jobs = []
    for t, o in zip(valid, outs):
        for c in o.outputs:
            txt = (c.text.rsplit(FINAL, 1)[1] if FINAL in c.text else "") if gptoss else c.text
            m = FENCE.search(txt)
            jobs.append((t, (m.group(1) if m else txt)))
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: run_tb(j[1], j[0]), jobs))
    per = {}
    recs = []
    for (t, code), (ok, why) in zip(jobs, res):
        per.setdefault(t["name"], []).append(ok)
        recs.append({"task_id": t["name"], "top": t["top"], "sample": len(per[t["name"]]) - 1, "passed": ok,
                     "compiled": why != "compile", "failure_class": why, "rtl": code})
    out = {"model": a.model, "tag": a.tag, "n_tasks": len(valid), "n_samples": a.n,
           "pass_at_1": sum(ok for ok, _ in res) / len(res),
           f"pass_at_{a.n}": sum(any(v) for v in per.values()) / len(per),
           "compile_rate": sum(w != "compile" for _, w in res) / len(res),
           "generation_wall_s": time.time() - t0, "per_task": {k: sum(v) / len(v) for k, v in per.items()}}
    os.makedirs(os.path.join(os.path.dirname(__file__), "../results/rtllm"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), f"../results/rtllm/{a.tag}.json"), "w"), indent=1)
    with open(os.path.join(os.path.dirname(__file__), f"../results/rtllm/{a.tag}.samples.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
