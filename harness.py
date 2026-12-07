"""Access to the audited VerilogEval v2 grader in grader/ (see grader/BENCHMARK_AUDIT.md).

The benchmark checkouts live under grader/benchmarks/ (verilog-eval, RTLLM); set RTL_SYSTEM_ONE to use another root.

Icarus Verilog 12 is pinned: the loader picks the broken-task set from the iverilog on PATH, and
the runner grades with an explicit binary, so both must be v12 (v13 fails all 156 goldens).
"""
from __future__ import annotations

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RTL_SYSTEM_ONE = os.environ.get("RTL_SYSTEM_ONE", os.path.join(HERE, "grader"))


def tool(env: str, default: str) -> str:
    """Binary from $env, else the conda path used in our runs, else whatever is on PATH."""
    p = os.environ.get(env) or os.path.expanduser(default)
    return p if os.path.exists(p) else (shutil.which(os.path.basename(default)) or p)


IVERILOG12 = tool("IVERILOG", "~/.conda/envs/rtlagent/bin/iverilog")
os.environ["PATH"] = os.path.dirname(IVERILOG12) + os.pathsep + os.environ.get("PATH", "")
if RTL_SYSTEM_ONE not in sys.path:
    sys.path.insert(0, RTL_SYSTEM_ONE)

from benchmarks.loader import load_verilog_eval  # noqa: E402
from verification.runner import VerilogEvalRunner, extract_rtl  # noqa: E402

VERILOG_EVAL_ROOT = os.path.join(RTL_SYSTEM_ONE, "benchmarks/verilog-eval")
RTLLM_ROOT = os.path.join(RTL_SYSTEM_ONE, "benchmarks/RTLLM")


def verilog_eval_tasks(split: str = "spec-to-rtl"):
    return load_verilog_eval(VERILOG_EVAL_ROOT, split)


def runner() -> VerilogEvalRunner:
    return VerilogEvalRunner(iverilog=IVERILOG12)


__all__ = ["verilog_eval_tasks", "runner", "extract_rtl", "IVERILOG12", "RTLLM_ROOT", "VERILOG_EVAL_ROOT"]
