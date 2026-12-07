"""Run one candidate RTL against one VerilogEval task.

Reimplements VerilogEval v2's grading semantics directly rather than shelling
out to its autoconf + recursive-make harness. Three reasons: that harness is
built for batch scoring and gives back a one-letter code, we need the raw
compiler diagnostics to feed the repair loop, and the upstream flags are a
one-line constant we can pin exactly:

    iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb -o <bin> \
             <candidate>.sv <task>_test.sv <task>_ref.sv
    timeout 30 ./<bin>            # exit 124 == TIMEOUT
    PASS iff the run log matches ^Mismatches: 0 in \\d+ samples$

Measured against all 156 golden references on Icarus Verilog 11.0: 153/156
pass (spec-to-rtl), 154/156 (code-complete). The gap is upstream task bugs,
not a limitation here -- see grader/BENCHMARK_AUDIT.md.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

from .result import FailureClass, VerifyResult, classify_log

IVERILOG_FLAGS = ["-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb"]

# The model is asked for a module named TopModule; this pulls it out of prose,
# markdown fences, or a full file, in that order of preference.
_FENCE_RE = re.compile(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", re.S | re.I)
_MODULE_RE = re.compile(r"\bmodule\s+TopModule\b.*?\bendmodule\b", re.S)


def extract_rtl(response: str, module: str = "TopModule") -> str | None:
    """Pull synthesizable RTL out of a raw model response.

    Tries fenced blocks first (most models), then a bare module declaration.
    Returns everything from the first `module` to the last `endmodule` so that
    helper modules defined alongside TopModule survive -- dropping them is a
    silent source of 'Unknown module type' failures.
    """
    candidates: list[str] = []
    for block in _FENCE_RE.findall(response):
        if "module" in block:
            candidates.append(block)
    if not candidates:
        candidates.append(response)

    for text in candidates:
        # Benchmarks disagree on the expected module name -- VerilogEval wants
        # `TopModule`, HardSecBench wants `topmodule` -- so it is a parameter,
        # not a constant. Hardcoding it produced a 100% compile-error rate on
        # HardSecBench by falling through to raw markdown with its fences.
        if f"module {module}" not in text:
            continue
        start = text.find("module")
        end = text.rfind("endmodule")
        if start != -1 and end != -1 and end > start:
            return text[start:end + len("endmodule")].strip()
    # Fall back to any single TopModule definition found anywhere.
    m = re.search(rf"\bmodule\s+{re.escape(module)}\b.*?\bendmodule\b", response, re.S)
    if m:
        return m.group(0).strip()
    # Last resort: any fenced block containing a module at all.
    for text in candidates:
        start, end = text.find("module"), text.rfind("endmodule")
        if start != -1 and end != -1 and end > start:
            return text[start:end + len("endmodule")].strip()
    return None


@dataclass
class Task:
    task_id: str
    prompt: str
    ref_path: str
    test_path: str
    ifc: str | None = None


class VerilogEvalRunner:
    def __init__(self, iverilog: str = "iverilog", timeout_s: int = 30,
                 compile_timeout_s: int = 60, workdir: str | None = None):
        self.iverilog = shutil.which(iverilog) or iverilog
        self.timeout_s = timeout_s
        self.compile_timeout_s = compile_timeout_s
        self.workdir = workdir

    def verify(self, task: Task, rtl: str | None) -> VerifyResult:
        if not rtl or "module" not in rtl:
            return VerifyResult(task.task_id, False, FailureClass.EMPTY_GENERATION,
                                compiled=False, timed_out=False)

        tmp = tempfile.mkdtemp(prefix=f"ve_{task.task_id}_", dir=self.workdir)
        try:
            cand = os.path.join(tmp, "cand.sv")
            binp = os.path.join(tmp, "sim")
            with open(cand, "w") as f:
                f.write(rtl if rtl.endswith("\n") else rtl + "\n")

            t0 = time.time()
            try:
                cp = subprocess.run(
                    [self.iverilog, *IVERILOG_FLAGS, "-o", binp,
                     cand, task.test_path, task.ref_path],
                    capture_output=True, text=True, timeout=self.compile_timeout_s, cwd=tmp)
                compile_log = cp.stdout + cp.stderr
                compiled = cp.returncode == 0 and os.path.exists(binp)
            except subprocess.TimeoutExpired:
                return VerifyResult(task.task_id, False, FailureClass.HARNESS_ERROR,
                                    compiled=False, timed_out=False,
                                    detail={"note": "iverilog itself timed out"},
                                    compile_s=time.time() - t0)
            compile_s = time.time() - t0

            run_log, timed_out, sim_s = "", False, 0.0
            if compiled:
                t1 = time.time()
                try:
                    rp = subprocess.run([binp], capture_output=True, text=True,
                                        timeout=self.timeout_s, cwd=tmp)
                    run_log = rp.stdout + rp.stderr
                except subprocess.TimeoutExpired as e:
                    timed_out = True
                    run_log = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) \
                        else (e.stdout or "")
                sim_s = time.time() - t1

            # Scrub the scratch path out of every diagnostic. It is different on
            # every run, so leaving it in makes the serialised decision state
            # non-reproducible and feeds the model a token of pure noise per line.
            compile_log = compile_log.replace(cand, "design.sv").replace(tmp + "/", "")
            run_log = run_log.replace(cand, "design.sv").replace(tmp + "/", "")
            compile_log = compile_log.replace(task.test_path, "testbench.sv") \
                                     .replace(task.ref_path, "reference.sv")

            fc, detail = classify_log(compile_log, run_log, timed_out, compiled)
            return VerifyResult(
                task_id=task.task_id, passed=fc is FailureClass.PASS, failure_class=fc,
                compiled=compiled, timed_out=timed_out, detail=detail,
                compile_log=compile_log[:8000], run_log=run_log[:8000],
                compile_s=compile_s, sim_s=sim_s)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
