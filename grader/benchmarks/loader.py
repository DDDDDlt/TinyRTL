"""Load VerilogEval v2 tasks.

Two splits ship with the benchmark. They differ in the FORM of the prompt, not
in whether the interface is disclosed -- a point that is easy to get wrong:

  spec-to-rtl              the port list is given as a natural-language bullet
                           list inside the spec ("- input in (32 bits)").
                           Measured: 153/156 prompts contain such a list.
  code-complete-iccad2023  the same task plus `_ifc.txt`, a ready-made Verilog
                           module header to complete.

We use spec-to-rtl because the model must still translate an informal port
description into a correct declaration, which is where a good share of the
compile-stage failures come from.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

from verification.runner import Task

# Tasks whose shipped golden reference cannot pass the shipped testbench.
# Established by running every golden through the harness -- see
# grader/BENCHMARK_AUDIT.md. The set is SIMULATOR-DEPENDENT, so it is keyed by
# iverilog major version rather than hardcoded:
#
#   iverilog 12.0  spec-to-rtl 155/156, code-complete 156/156   <- use this
#   iverilog 11.0  spec-to-rtl 153/156, code-complete 154/156
#   iverilog 13.0  0/156 on BOTH -- every testbench dies with
#                  "Unable to bind wire/reg/memory 'tb_mismatch' in 'tb'".
#                  DO NOT UPGRADE past 12.
#
# Only Prob099 is a genuine upstream defect: its prompt and _ref.sv declare
# outputs Y1/Y3 while its testbench instantiates .Y2/.Y4, so no model can ever
# pass it. Prob151/Prob156 were iverilog 11 limitations, not benchmark bugs.
BROKEN_SPEC_TO_RTL = {"Prob099_m2014_q6c"}
BROKEN_CODE_COMPLETE: set[str] = set()

#: Additional exclusions needed only on the older simulator.
BROKEN_IVERILOG_11 = {"Prob151_review2015_fsm", "Prob156_review2015_fancytimer"}


def _iverilog_major(default: int = 12) -> int:
    """Major version of the iverilog on PATH; the broken-task set depends on it."""
    import re
    import subprocess
    try:
        out = subprocess.run(["iverilog", "-V"], capture_output=True, text=True,
                             timeout=10).stdout
        m = re.search(r"version (\d+)", out)
        return int(m.group(1)) if m else default
    except (OSError, subprocess.SubprocessError):
        return default


def load_verilog_eval(root: str, split: str = "spec-to-rtl",
                      exclude_broken: bool = True) -> list[Task]:
    dirname = {"spec-to-rtl": "dataset_spec-to-rtl",
               "code-complete": "dataset_code-complete-iccad2023"}[split]
    # Absolute: the runner compiles inside a scratch directory, so any relative
    # path here resolves against the wrong cwd and every task fails to compile.
    d = os.path.abspath(os.path.join(root, dirname))
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{d} not found -- clone NVlabs/verilog-eval into benchmarks/")
    broken = set()
    if exclude_broken:
        broken = set(BROKEN_SPEC_TO_RTL if split == "spec-to-rtl" else BROKEN_CODE_COMPLETE)
        if _iverilog_major() < 12:
            broken |= BROKEN_IVERILOG_11

    tasks = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith("_prompt.txt"):
            continue
        tid = fn[: -len("_prompt.txt")]
        if tid in broken:
            continue
        ref = os.path.join(d, f"{tid}_ref.sv")
        test = os.path.join(d, f"{tid}_test.sv")
        if not (os.path.exists(ref) and os.path.exists(test)):
            continue
        with open(os.path.join(d, fn)) as f:
            prompt = f.read().strip()
        ifc = None
        ifc_path = os.path.join(d, f"{tid}_ifc.txt")
        if os.path.exists(ifc_path):
            with open(ifc_path) as f:
                ifc = f.read().strip()
        tasks.append(Task(task_id=tid, prompt=prompt, ref_path=ref, test_path=test, ifc=ifc))
    return tasks


def save_manifest(tasks: list[Task], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(t) for t in tasks], f, indent=2)
