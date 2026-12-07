"""Counterexamples between two designs, for judging which one follows the spec (no testbench needed).

Same miter as equiv.check, but asks Yosys for the model: the input sequence (from all-zero register state) on which
the two designs' outputs first differ, with both designs' outputs at every cycle.

  find(a, b, top) -> {"inputs": [names], "outputs": [names], "rows": [{"in": {...}, "a": {...}, "b": {...}}],
                      "diff_cycle": int} | None   (None: no difference found, or Yosys could not decide)
  render(cx) -> text table for a prompt
"""
from __future__ import annotations

import os, re, subprocess, tempfile

from tinyrtl import equiv

_ROW = re.compile(r"^\s+(\d+)\s+\\(\S+)\s+(-?\d+|-)\s+(\S+)\s+(\S+)\s*$")
CLOCKS = {"clk", "clock", "CLK", "i_clk"}


def find(a: str, b: str, top: str = "TopModule", seq: int = 20, timeout_s: int = 10) -> dict | None:
    with tempfile.TemporaryDirectory() as d:
        if equiv._compiles(a, top, d, "a") or equiv._compiles(b, top, d, "b"):
            return None
        g, gm = equiv._prefix(a, "gold_")
        c, cm = equiv._prefix(b, "gate_")
        if top not in gm or top not in cm:
            return None
        open(os.path.join(d, "gold.sv"), "w").write(g)
        open(os.path.join(d, "gate.sv"), "w").write(c)
        open(os.path.join(d, "cx.ys"), "w").write(f"""
read_verilog -sv {d}/gold.sv
read_verilog -sv {d}/gate.sv
hierarchy -check
proc; opt_clean; memory -nomap; memory_map; opt_clean
async2sync
miter -equiv -flatten -make_outputs {gm[top]} {cm[top]} miter
hierarchy -top miter
sat -prove trigger 0 -seq {seq} -set-init-zero -show-ports -timeout {timeout_s} miter
""")
        try:
            p = subprocess.run([equiv.YOSYS, "-s", os.path.join(d, "cx.ys")], capture_output=True, text=True,
                               timeout=timeout_s + 30)
        except subprocess.TimeoutExpired:
            return None
    log = p.stdout
    if "model found: FAIL" not in log and "SAT proof finished - model found" not in log:
        return None
    steps: dict[int, dict] = {}
    width: dict[str, int] = {}
    for line in log.splitlines():
        m = _ROW.match(line)
        if not m:
            continue
        t, name, _dec, hx, bn = int(m.group(1)), m.group(2), m.group(3), m.group(4), m.group(5)
        width[name] = len(bn)
        steps.setdefault(t, {})[name] = (bn if len(bn) <= 16 else "0x" + hx)
    if not steps:
        return None
    names = sorted({n for s in steps.values() for n in s})
    ins = [n[3:] for n in names if n.startswith("in_") and n[3:] not in CLOCKS]
    outs = [n[5:] for n in names if n.startswith("gold_")]
    rows, diff = [], None
    for t in sorted(steps):
        s = steps[t]
        row = {"in": {i: s.get("in_" + i, "?") for i in ins},
               "a": {o: s.get("gold_" + o, "?") for o in outs},
               "b": {o: s.get("gate_" + o, "?") for o in outs}}
        rows.append(row)
        if row["a"] != row["b"]:
            diff = len(rows)
            break
    if diff is None:
        return None
    return {"inputs": ins, "outputs": outs, "rows": rows, "diff_cycle": diff}


def render(cx: dict, max_rows: int = 20) -> str:
    rows = cx["rows"][-max_rows:]
    first = len(cx["rows"]) - len(rows) + 1
    hdr = ["cycle"] + cx["inputs"] + [f"{o} (A)" for o in cx["outputs"]] + [f"{o} (B)" for o in cx["outputs"]]
    lines = [" | ".join(hdr)]
    for k, r in enumerate(rows):
        cells = [str(first + k)] + [r["in"][i] for i in cx["inputs"]] + [r["a"][o] for o in cx["outputs"]] + \
                [r["b"][o] for o in cx["outputs"]]
        lines.append(" | ".join(cells))
    return "\n".join(lines)
