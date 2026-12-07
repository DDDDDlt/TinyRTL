#!/usr/bin/env python
"""Does the testbench-free equivalence checker agree with VerilogEval's own testbench?

Re-grades the 14B and 1.5B zero-shot pilot samples (155 tasks x 5) with the audited testbench
runner, runs equiv.check() against each task's reference, and reports the confusion matrix.
  jevlite python tinyrtl/scripts/validate_equiv.py
"""
import collections, json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv, harness  # noqa: E402

R1 = harness.RTL_SYSTEM_ONE
D = f"{R1}/benchmarks/verilog-eval/dataset_spec-to-rtl"
tasks = {t.task_id: t for t in harness.verilog_eval_tasks()}
run = harness.runner()
rows = []
for model in ["Qwen2.5-Coder-14B-Instruct-AWQ", "Qwen2.5-Coder-1.5B-Instruct"]:
    for t in json.load(open(f"{R1}/results/pilot_small/{model}_samples.json")):
        if t["task_id"] in tasks:
            for i, s in enumerate(t["samples"]):
                rows.append({"model": model, "task_id": t["task_id"], "i": i, "rtl": harness.extract_rtl(s)})
with ThreadPoolExecutor(24) as ex:
    tb = list(ex.map(lambda r: run.verify(tasks[r["task_id"]], r["rtl"]).passed, rows))
jobs = [(open(f"{D}/{r['task_id']}_ref.sv").read(), r["rtl"], "TopModule", "RefModule") for r in rows]
eq = equiv.check_many(jobs, workers=30)
conf = collections.Counter()
for r, p, e in zip(rows, tb, eq):
    r.update(tb_pass=p, verdict=e["verdict"], seconds=e["seconds"], detail=e["detail"][-300:])
    conf[(e["verdict"], "tb_pass" if p else "tb_fail")] += 1
decided = [r for r in rows if r["verdict"] in ("equivalent", "not_equivalent", "cand_compile_error",
                                                "cand_yosys_error", "port_mismatch")]
agree = sum((r["verdict"] == "equivalent") == r["tb_pass"] for r in decided)
res = {"n": len(rows), "confusion": {f"{a}|{b}": n for (a, b), n in sorted(conf.items())},
       "decided": len(decided), "agreement_on_decided": agree / len(decided),
       "unknown_rate": 1 - len(decided) / len(rows),
       "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
       "disagreements": [{k: r[k] for k in ("model", "task_id", "i", "tb_pass", "verdict", "detail")}
                         for r in decided if (r["verdict"] == "equivalent") != r["tb_pass"]]}
os.makedirs(os.path.join(os.path.dirname(__file__), "../results"), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "../results/equiv_validation.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))
print("disagreement tasks:", collections.Counter((d["task_id"], d["tb_pass"]) for d in res["disagreements"]).most_common(15))
