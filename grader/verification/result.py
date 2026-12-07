"""Verification outcomes and the failure taxonomy.

The taxonomy is not invented here -- it is lifted from VerilogEval v2's own
`scripts/sv-iv-analyze`, which classifies Icarus Verilog logs into single-letter
codes. Reusing the upstream categories means our failure statistics are directly
comparable to published VerilogEval numbers, and it gives the eventual tiny
decision model a label space that already has evidence behind it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class FailureClass(str, Enum):
    """What went wrong, ordered roughly from "syntactic" to "semantic"."""

    PASS = "pass"                       # upstream 'p'
    SYNTAX_ERROR = "syntax_error"       # upstream 'S'
    COMPILE_ERROR = "compile_error"     # upstream 'C'
    EXPLICIT_CAST = "explicit_cast"     # upstream 'e' -- width/type mismatch
    ZERO_WIDTH_CONST = "zero_width"     # upstream '0'
    NO_SENSITIVITY = "no_sensitivity"   # upstream 'n' -- always_comb with no inputs
    WIRE_REDECLARED = "wire_redeclared" # upstream 'w' -- assigned a wire procedurally
    UNKNOWN_MODULE = "unknown_module"   # upstream 'm' -- instantiated something undefined
    TIMEOUT = "timeout"                 # upstream 'T' -- infinite loop / no $finish
    FUNCTIONAL_MISMATCH = "mismatch"    # compiles and runs, wrong behaviour
    NO_OUTPUT = "no_output"             # ran but produced no verdict line
    EMPTY_GENERATION = "empty"          # model produced no extractable module
    HARNESS_ERROR = "harness_error"     # our fault, not the model's

    @property
    def is_compile_stage(self) -> bool:
        return self in {
            FailureClass.SYNTAX_ERROR, FailureClass.COMPILE_ERROR,
            FailureClass.EXPLICIT_CAST, FailureClass.ZERO_WIDTH_CONST,
            FailureClass.NO_SENSITIVITY, FailureClass.WIRE_REDECLARED,
            FailureClass.UNKNOWN_MODULE,
        }

    @property
    def is_runtime_stage(self) -> bool:
        return self in {FailureClass.TIMEOUT, FailureClass.FUNCTIONAL_MISMATCH,
                        FailureClass.NO_OUTPUT}


# Ordered: first match wins, so the most specific diagnosis is reported. Order
# follows sv-iv-analyze, which checks syntax errors before generic ones.
_COMPILE_PATTERNS: list[tuple[re.Pattern, FailureClass]] = [
    (re.compile(r"syntax error"), FailureClass.SYNTAX_ERROR),
    (re.compile(r"error: This assignment requires an explicit cast"), FailureClass.EXPLICIT_CAST),
    (re.compile(r"error: Sized numeric constant must have a size greater than zero"),
     FailureClass.ZERO_WIDTH_CONST),
    (re.compile(r"warning: always_comb process has no sensitivities"), FailureClass.NO_SENSITIVITY),
    (re.compile(r"found no sensitivities so it will never trigger"), FailureClass.NO_SENSITIVITY),
    (re.compile(r"is declared here as wire"), FailureClass.WIRE_REDECLARED),
    (re.compile(r"Unknown module type"), FailureClass.UNKNOWN_MODULE),
]

MISMATCH_RE = re.compile(r"^Mismatches: (\d+) in (\d+) samples$", re.M)
ERROR_LINE_RE = re.compile(r"^.*?:\d+: (?:error|warning):.*$", re.M)


def classify_log(compile_log: str, run_log: str, timed_out: bool,
                 compiled: bool) -> tuple[FailureClass, dict[str, Any]]:
    """Map raw tool output to a failure class plus structured detail.

    `detail` is what gets shown to the LLM, so it carries the specific error
    lines rather than the whole log -- a 400-line iverilog dump teaches the
    model nothing and costs a thousand tokens per repair turn.
    """
    detail: dict[str, Any] = {}
    errors = ERROR_LINE_RE.findall(compile_log)
    if errors:
        detail["diagnostics"] = errors[:12]
        detail["n_diagnostics"] = len(errors)

    if timed_out:
        return FailureClass.TIMEOUT, detail

    if not compiled:
        for pat, cls in _COMPILE_PATTERNS:
            if pat.search(compile_log):
                return cls, detail
        return FailureClass.COMPILE_ERROR, detail

    # Compiled. Even so, upstream treats these as the diagnosis when present.
    for pat, cls in _COMPILE_PATTERNS:
        if pat.search(compile_log) and cls in {
            FailureClass.NO_SENSITIVITY, FailureClass.WIRE_REDECLARED
        }:
            detail["note"] = "compiled, but iverilog flagged a construct that usually means a bug"

    m = MISMATCH_RE.search(run_log)
    if m:
        n_mismatch, n_samples = int(m.group(1)), int(m.group(2))
        detail.update(mismatches=n_mismatch, samples=n_samples,
                      mismatch_rate=n_mismatch / max(n_samples, 1))
        if n_mismatch == 0:
            return FailureClass.PASS, detail
        return FailureClass.FUNCTIONAL_MISMATCH, detail

    if "TIMEOUT" in run_log:
        return FailureClass.TIMEOUT, detail
    return FailureClass.NO_OUTPUT, detail


@dataclass
class VerifyResult:
    """One verification attempt. Fully serialisable -- this lands in the trace."""

    task_id: str
    passed: bool
    failure_class: FailureClass
    compiled: bool
    timed_out: bool
    detail: dict[str, Any] = field(default_factory=dict)
    compile_log: str = ""
    run_log: str = ""
    compile_s: float = 0.0
    sim_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure_class"] = self.failure_class.value
        return d

    def feedback(self, max_chars: int = 2000) -> str:
        """The string handed back to the LLM. Terse on purpose."""
        if self.passed:
            return "All testbench samples matched the reference. The design is correct."
        fc = self.failure_class
        if fc is FailureClass.TIMEOUT:
            return ("SIMULATION TIMEOUT. The design never terminated -- usually a combinational "
                    "loop, a clock generated inside the DUT, or a blocking wait that never "
                    "resolves. Check for latches and unintended feedback paths.")
        if fc.is_compile_stage:
            diags = self.detail.get("diagnostics", [])
            head = f"COMPILATION FAILED ({fc.value}). Icarus Verilog reported:"
            body = "\n".join(diags) if diags else self.compile_log[:max_chars]
            return f"{head}\n{body}"[:max_chars]
        if fc is FailureClass.FUNCTIONAL_MISMATCH:
            n, s = self.detail.get("mismatches", "?"), self.detail.get("samples", "?")
            return (f"COMPILED AND RAN, BUT FUNCTIONALLY WRONG. The testbench found {n} "
                    f"mismatching samples out of {s} against the reference. The syntax is fine; "
                    f"the logic is not. Re-derive the behaviour from the specification -- check "
                    f"reset polarity and timing, edge sensitivity, bit widths, and output "
                    f"registration (combinational vs registered).")
        if fc is FailureClass.EMPTY_GENERATION:
            return "No module named TopModule could be extracted from the response."
        return f"Verification failed ({fc.value}). Run log:\n{self.run_log[:max_chars]}"
