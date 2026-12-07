#!/usr/bin/env python
"""Vector (SVG) Yosys schematics of the Prob061 example for the slides.

Same relabeling as demo_video.py (mux inputs 0/1/sel, "flip-flop", unconnected inputs marked in red), but written as
SVG so the slides PDF stays sharp at any zoom.

  python tinyrtl/scripts/slide_schematics.py
"""
import json, os, re, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRACE = os.path.join(HERE, "../results/demo/prob061_run2.jsonl")
OUT = os.path.join(HERE, "../docs/slides/img")
YOSYS_BIN = os.path.expanduser("~/.conda/envs/yosys_eq/bin")
FAIL = "#c62828"

T = json.loads(open(TRACE).readline())
work = tempfile.mkdtemp(prefix="tinyrtl_slides_")


def schematic(idx, name):
    sv = os.path.join(work, name + ".sv")
    open(sv, "w").write(T["cands"][idx]["rtl"])
    env = {**os.environ, "PATH": YOSYS_BIN + os.pathsep + os.environ["PATH"]}
    subprocess.run([f"{YOSYS_BIN}/yosys", "-q", "-p", f"read_verilog -sv {sv}; prep -top TopModule; opt_clean -purge; "
                    f"show -format dot -prefix {work}/{name} -notitle -colors 0 -width -stretch"], check=True, env=env)
    dot = open(f"{work}/{name}.dot").read()
    dot = re.sub(r"\$\d+\\n\$mux", "mux", dot)
    dot = re.sub(r"\$\d+\\n\$dff", "flip-flop", dot)
    dot = re.sub(r"(<p\d+>) A\|(<p\d+>) B\|(<p\d+>) S\}", r"\1 0|\2 1|\3 sel}", dot)
    dot = re.sub(r"(<p\d+>) CLK\|", r"\1 clk|", dot)
    dot = dot.replace("shape=octagon", "shape=plaintext, fontsize=22")
    edges = dot[dot.index("->") - 40:] if "->" in dot else ""
    for nid in re.findall(r"^(n\d+) \[", dot, re.M):
        if not re.search(rf"\b{nid}[:\s]", edges):  # a port no wire touches
            dot = re.sub(rf'^{nid} \[ shape=plaintext, fontsize=22, label="(\w+)", color="black", fontcolor="black"\]',
                         rf'{nid} [ shape=plaintext, fontsize=22, label="\1  (not connected)", fontcolor="{FAIL}"]',
                         dot, flags=re.M)
    dot = dot.replace('rankdir="LR";', 'rankdir="LR"; node [fontname="DejaVu Sans", fontsize=18]; edge [penwidth=1.6];', 1)
    open(f"{work}/{name}.dot", "w").write(dot)
    svg = os.path.join(OUT, f"schematic_{name}.svg")
    subprocess.run([f"{YOSYS_BIN}/dot", "-Tsvg", f"{work}/{name}.dot", "-o", svg], check=True)
    return svg


os.makedirs(OUT, exist_ok=True)
print(schematic(T["pick"], "pick"))
print(schematic(T["majority_pick"], "majority"))
