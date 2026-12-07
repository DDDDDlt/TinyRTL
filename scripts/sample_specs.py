#!/usr/bin/env python
"""Sample a model on training specs (records {id, spec, top, ref}) with the shared prompt.

Used for teacher distillation (gpt-oss-20b, vllmtest env) and for collecting a tiny model's own
failures (rtlagent env). Output: one JSONL line per record with the extracted RTL of each sample.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import harness, prompts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--specs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--temperature", type=float, default=0.2)
ap.add_argument("--max-tokens", type=int, default=1400)
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--max-num-seqs", type=int, default=128)
ap.add_argument("--reasoning-effort", default="low")
ap.add_argument("--exclude", default=None, help="JSONL whose ids are skipped (e.g. the model's own training set)")
a = ap.parse_args()

skip = {json.loads(l)["id"] for l in open(a.exclude)} if a.exclude else set()
recs = [json.loads(l) for f in a.specs for l in open(f)]
recs = [r for r in recs if r["id"] not in skip]
from vllm import LLM, SamplingParams  # noqa: E402
llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.85, seed=0, max_num_seqs=a.max_num_seqs)
tok = llm.get_tokenizer()
gptoss = "gpt-oss" in a.model
kw = {"reasoning_effort": a.reasoning_effort} if gptoss else {"enable_thinking": False}
ptxt = [tok.apply_chat_template(prompts.messages(r["spec"], r["top"]), tokenize=False, add_generation_prompt=True, **kw)
        for r in recs]
outs = llm.generate(ptxt, SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens,
                                         seed=0, skip_special_tokens=not gptoss))
FINAL = "<|channel|>final<|message|>"
with open(a.out, "w") as f:
    for r, o in zip(recs, outs):
        texts = [(c.text.rsplit(FINAL, 1)[1] if FINAL in c.text else "") if gptoss else c.text for c in o.outputs]
        rtl = []
        for t in texts:  # the contract asks for `top`, not TopModule
            import re
            m = re.search(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", t, re.S)
            rtl.append((m.group(1) if m else t).strip())
        f.write(json.dumps({**r, "samples": rtl}) + "\n")
print("wrote", len(recs), "records to", a.out)
