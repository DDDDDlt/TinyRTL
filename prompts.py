"""The one prompt template used for training AND evaluation.

With top="TopModule" this reproduces rtl-system-one's generate_prompt() byte for byte, so the
zero-shot pilot numbers and every fine-tuned model are measured under the same prompt. Training
samples keep their own top-module name (VeriThoughts specs name their modules), which is the only
field that varies.
"""
from __future__ import annotations

SYSTEM_RTL = (
    "You are an expert digital design engineer. You write correct, synthesizable "
    "Verilog-2001/SystemVerilog RTL. You output code only, inside a single ```verilog "
    "code block, with no explanation before or after."
)

_CONTRACT = """Requirements:
- Name the module exactly `{top}`.
- Match the port names, directions and widths in the specification exactly.
- Output ONE ```verilog code block containing the complete module. No prose.
- Use synthesizable constructs only. No delays, no initial blocks in the design,
  no system tasks."""


def user_prompt(spec: str, top: str = "TopModule") -> str:
    return "\n".join(["Implement the following hardware module.", "", "=== SPECIFICATION ===",
                      spec, "", _CONTRACT.format(top=top)])


def messages(spec: str, top: str = "TopModule") -> list[dict]:
    return [{"role": "system", "content": SYSTEM_RTL}, {"role": "user", "content": user_prompt(spec, top)}]


def answer(code: str) -> str:
    """Target completion for SFT: exactly the output format the contract asks for."""
    return "```verilog\n" + code.strip() + "\n```"


def repair_messages(spec: str, code: str, errors: str, top: str = "TopModule") -> list[dict]:
    """Compile-error repair turn. The feedback is compiler output only (no testbench), so the loop is
    usable at deployment time."""
    user = "\n".join([
        "The Verilog module below was written for the specification, but it does not compile.",
        "Fix it and return the complete corrected module.", "", "=== SPECIFICATION ===", spec, "",
        "=== CURRENT CODE ===", "```verilog", code.strip() if code else "(no code produced)", "```", "",
        "=== COMPILER ERRORS ===", errors.strip()[-1500:], "", _CONTRACT.format(top=top)])
    return [{"role": "system", "content": SYSTEM_RTL}, {"role": "user", "content": user}]
