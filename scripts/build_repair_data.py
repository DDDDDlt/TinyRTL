#!/usr/bin/env python
"""Compile-repair SFT data from a tiny model's own failures on held-out training specs.

Input: labeled samples (label_samples.py) of rc_c15 on RTLCoder specs it was NOT trained on.
Each sample that fails to compile becomes {spec, top, bad, errors, ref}: repair prompt -> reference.
Mixed with generation examples from the generator's own training set so generation is not forgotten.
"""
import json, random, re, sys
random.seed(0)
src, gen_src, out = sys.argv[1], sys.argv[2], sys.argv[3]
rep = []
for l in open(src):
    r = json.loads(l)
    seen = set()
    for s, v, e in zip(r["samples"], r["verdicts"], r["errors"]):
        if v == "cand_compile_error" and s not in seen:
            seen.add(s)
            e = re.sub(r"/tmp/\S+?/", "", e or "")
            rep.append({"id": r["id"] + f"#r{len(seen)}", "spec": r["spec"], "top": r["top"], "ref": r["ref"],
                        "bad": s, "errors": e})
gen = [json.loads(l) for l in open(gen_src)]
mix = rep + random.sample(gen, min(len(gen), len(rep)))
random.shuffle(mix)
with open(out, "w") as f:
    for r in mix:
        f.write(json.dumps(r) + "\n")
print(f"repair examples {len(rep)}, generation examples {len(mix) - len(rep)} -> {out}")
