"""Functional equivalence of two Verilog designs, without a testbench.

Used to (a) score validation samples against reference RTL, (b) compute an RL reward, and
(c) measure agreement between a model's own samples at test time (routing / self-consistency).

Method: Yosys bounded formal check, the VeriThoughts recipe. Both designs are read with every
module name prefixed (gold_/gate_) so helper modules never clash, turned into a miter, and
`sat -seq N -prove trigger 0 -set-init-zero` searches for an input sequence of length N on which
any output differs, starting from all-zero register state. "equivalent" therefore means
"no difference within N cycles from reset-to-zero", not an unbounded proof.

  check(ref, cand, top, ref_top=None) -> {"verdict", "detail", "seconds"}
    verdict: equivalent | not_equivalent | cand_compile_error | cand_yosys_error | port_mismatch | ref_error | unknown
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

def _tool(env: str, default: str) -> str:
    """Binary from $env, else the conda path used in our runs, else whatever is on PATH."""
    p = os.environ.get(env) or os.path.expanduser(default)
    return p if os.path.exists(p) else (shutil.which(os.path.basename(default)) or p)


YOSYS = _tool("YOSYS", "~/.conda/envs/yosys_eq/bin/yosys")
IVERILOG = _tool("IVERILOG", "~/.conda/envs/rtlagent/bin/iverilog")
SEQ = int(os.environ.get("EQUIV_SEQ", 20))

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MODDECL = re.compile(r"^\s*module\s+(\w+)", re.M)


def _prefix(code: str, pre: str) -> tuple[str, dict]:
    code = _COMMENT.sub("", code)
    names = _MODDECL.findall(code)
    mapping = {n: pre + n for n in names}
    for n in sorted(names, key=len, reverse=True):
        code = re.sub(rf"(?<![\w$.`]){re.escape(n)}(?![\w$])", mapping[n], code)
    return code, mapping


def _compiles(code: str, top: str, d: str, tag: str) -> str | None:
    f = os.path.join(d, f"{tag}_ivl.sv")
    open(f, "w").write(code)
    try:
        p = subprocess.run([IVERILOG, "-g2012", "-s", top, "-o", os.devnull, f], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "iverilog timed out (30 s)"
    return None if p.returncode == 0 else (p.stderr or p.stdout)[-600:]


def check(ref: str, cand: str | None, top: str, ref_top: str | None = None, timeout_s: int = 60) -> dict:
    t0 = time.time()
    ref_top = ref_top or top
    out = lambda v, d="": {"verdict": v, "detail": d[-800:], "seconds": round(time.time() - t0, 3)}
    if not cand or not cand.strip():
        return out("cand_compile_error", "empty candidate")
    with tempfile.TemporaryDirectory() as d:
        err = _compiles(cand, top, d, "cand")
        if err:
            return out("cand_compile_error", err)
        g, gm = _prefix(ref, "gold_")
        c, cm = _prefix(cand, "gate_")
        if ref_top not in gm:
            return out("ref_error", f"reference has no module {ref_top}")
        if top not in cm:
            return out("cand_compile_error", f"candidate has no module {top}")
        open(os.path.join(d, "gold.sv"), "w").write(g)
        open(os.path.join(d, "gate.sv"), "w").write(c)
        script = f"""
read_verilog -sv {d}/gold.sv
read_verilog -sv {d}/gate.sv
hierarchy -check
proc; opt_clean; memory -nomap; memory_map; opt_clean
async2sync
miter -equiv -flatten -make_outputs {gm[ref_top]} {cm[top]} miter
hierarchy -top miter
sat -verify -prove trigger 0 -seq {SEQ} -set-init-zero -timeout {timeout_s} miter
"""
        open(os.path.join(d, "eq.ys"), "w").write(script)
        try:
            p = subprocess.run([YOSYS, "-q", "-s", os.path.join(d, "eq.ys")], capture_output=True, text=True,
                               timeout=timeout_s + 30)
        except subprocess.TimeoutExpired:
            return out("unknown", "yosys timeout")
        log = p.stdout + p.stderr
        if p.returncode == 0:
            return out("equivalent", f"no difference within {SEQ} cycles")
        if "model found: FAIL" in log or "proof did fail" in log:
            return out("not_equivalent", log)
        if re.search(r"No matching port|Missing port|port .* not found|has no port|mismatch in port|"
                     r"Port .* (?:is missing|has different width)|different width", log, re.I):
            return out("port_mismatch", log)
        if "Interrupted SAT solver: TIMEOUT" in log or "timeout" in log.lower():
            return out("unknown", log)
        if "ERROR" in log and "gate" in log.split("ERROR", 1)[1][:300]:
            # Yosys rejects the candidate (e.g. latch in always_comb, non-1-bit edge): count as a failure.
            return out("cand_yosys_error", log)
        return out("unknown", log)


def _star(args):
    return check(*args)


def check_many(jobs: list[tuple], workers: int = 30) -> list[dict]:
    """jobs: tuples of check() positional args."""
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_star, jobs, chunksize=4))
