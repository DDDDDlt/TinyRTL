#!/usr/bin/env python
"""Label sampled RTL against each record's reference with the formal equivalence checker.
Adds `verdicts` (one per sample) and, for compile failures, the Icarus error log (`errors`)."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from tinyrtl import equiv  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
recs = [json.loads(l) for l in open(src)]
jobs, where = [], []
for i, r in enumerate(recs):
    for j, s in enumerate(r["samples"]):
        jobs.append((r["ref"], s, r["top"])); where.append((i, j))
res = equiv.check_many(jobs, workers=30)
for r in recs:
    r["verdicts"] = [None] * len(r["samples"]); r["errors"] = [None] * len(r["samples"])
for (i, j), v in zip(where, res):
    recs[i]["verdicts"][j] = v["verdict"]
    if v["verdict"] == "cand_compile_error":
        recs[i]["errors"][j] = v["detail"]
with open(dst, "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
import collections
print(dst, collections.Counter(v["verdict"] for v in res))
