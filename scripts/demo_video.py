#!/usr/bin/env python
"""Render the demo video from a demo_trace.py trace: one VerilogEval task through the loop, step by step.

Plain slides (one PNG per scene) + Yosys schematics + testbench waveforms, joined into an MP4 with ffmpeg.

  ~/.conda/envs/jevlite/bin/python tinyrtl/scripts/demo_video.py \
      --trace tinyrtl/results/demo/prob061_run2.jsonl --bench-trace tinyrtl/results/demo/trace.jsonl
"""
from __future__ import annotations

import argparse, json, os, re, subprocess, tempfile, textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--trace", default=os.path.join(HERE, "../results/demo/prob061_run2.jsonl"))
ap.add_argument("--bench-trace", default=os.path.join(HERE, "../results/demo/trace.jsonl"))
ap.add_argument("--frames", default=os.path.join(HERE, "../results/demo/frames"))
ap.add_argument("--out", default=os.path.join(HERE, "../docs/demo/tinyrtl_demo.mp4"))
ap.add_argument("--ffmpeg", default=os.path.expanduser("~/.conda/envs/gnn310/bin/ffmpeg"))
a = ap.parse_args()

YOSYS_BIN = os.path.expanduser("~/.conda/envs/yosys_eq/bin")
IVERILOG = os.path.expanduser("~/.conda/envs/rtlagent/bin/iverilog")
VVP = os.path.expanduser("~/.conda/envs/rtlagent/bin/vvp")
VE = os.path.join(os.environ.get("RTL_SYSTEM_ONE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../grader")),
                  "benchmarks/verilog-eval/dataset_spec-to-rtl")

T = json.loads(open(a.trace).readline())
TASK = T["task"]
K = sum(c["src"] == "small" for c in T["cands"])
GROUPS = {"A": T["small_clusters"][0], "B": T["small_clusters"][1]}
GROUPS["C"] = [g for g in T["pool_clusters"] if all(i >= K for i in g)][0]
PICK, MAJ = T["pick"], T["majority_pick"]
gname = {i: n for n, g in GROUPS.items() for i in g}
assert gname[PICK] == "C" and gname[MAJ] == "A", "the scenes below are written for this trace's story"

# ---------- style ----------
W, H = 19.2, 10.8
INK, MUTED, FAINT, CARD = "#1a1a1a", "#666666", "#d0d0d0", "#f6f6f6"
ACCENT = "#1f4e9c"
GCOL = {"A": "#3b7dd8", "B": "#8e5bbf", "C": "#d9822b"}
PASS, FAIL = "#2e7d32", "#c62828"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"
STEPS = ["Spec", "Generate", "Check", "Escalate", "Judge", "Simulate"]
os.makedirs(a.frames, exist_ok=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)


def frame(title, caption=None, step=None):
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.patch.set_facecolor("white")
    if step is not None:  # step bar
        x, rend = 0.05, fig.canvas.get_renderer()
        for i, s in enumerate(STEPS):
            on = i == step
            t = fig.text(x, 0.935, s, fontsize=17, family=SANS, color=ACCENT if on else "#a0a0a0",
                         weight="bold" if on else "normal", va="center")
            x += t.get_window_extent(rend).width / (W * 100)
            if i < len(STEPS) - 1:
                fig.text(x + 0.008, 0.935, "→", fontsize=17, color="#b8b8b8", va="center", family=SANS)
                x += 0.034
        fig.add_artist(plt.Line2D([0.05, 0.95], [0.905, 0.905], color=FAINT, lw=1))
    fig.text(0.05, 0.85, title, fontsize=34, family=SANS, color=INK, weight="bold", va="center")
    if caption:
        fig.text(0.05, 0.075, caption, fontsize=21, family=SANS, color=INK, va="center")
    fig.text(0.95, 0.03, f"TinyRTL · real run on one RTX 4090 · VerilogEval v2 {TASK.split('_')[0]}",
             fontsize=12, family=SANS, color="#9a9a9a", ha="right", va="center")
    return fig


def box(fig, x, y, w, h, edge=FAINT, face=CARD, lw=1.5):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                  transform=fig.transFigure, ec=edge, fc=face, lw=lw))


def body(rtl):
    """The always block(s) and assigns, without the port list."""
    lines = rtl.splitlines()
    s = next(i for i, l in enumerate(lines) if re.search(r"\b(reg|always)", l) and "output" not in l and "input" not in l)
    keep = [l for l in lines[s:] if l.strip() and not l.strip().startswith("endmodule")]
    return textwrap.dedent("\n".join(keep))


def card(fig, x, y, w, h, idx, size=13, label=None, color=None, status=None):
    c = T["cands"][idx]
    box(fig, x, y, w, h, edge=color or FAINT, lw=3 if color else 1.5)
    who = "1.5B" if c["src"] == "small" else "14B"
    fig.text(x + 0.008, y + h - 0.022, label or f"Sample {idx + 1}  ({who})", fontsize=15, family=SANS,
             color=color or INK, weight="bold", va="top")
    fig.text(x + 0.007, y + h - 0.062, body(c["rtl"]), fontsize=size, family=MONO, color=INK, va="top", linespacing=1.35)
    if status is not None:
        fig.text(x + w - 0.008, y + h - 0.022, "PASS" if status else "FAIL", fontsize=15, family=SANS, weight="bold",
                 color=PASS if status else FAIL, ha="right", va="top")


def save(fig, name):
    p = os.path.join(a.frames, name + ".png")
    fig.savefig(p, dpi=100, facecolor="white")
    plt.close(fig)
    return p


# ---------- hardware views (Yosys) and simulation (testbench VCD) ----------
work = tempfile.mkdtemp(prefix="tinyrtl_demo_")


def schematic(idx, name):
    sv = os.path.join(work, name + ".sv"); open(sv, "w").write(T["cands"][idx]["rtl"])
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
                         rf'{nid} [ shape=plaintext, fontsize=22, label="\1  (not connected)", fontcolor="{FAIL}"]', dot, flags=re.M)
    dot = dot.replace('rankdir="LR";', 'rankdir="LR"; node [fontname="DejaVu Sans", fontsize=18]; edge [penwidth=1.6];', 1)
    open(f"{work}/{name}.dot", "w").write(dot)
    png = os.path.join(a.frames, f"schematic_{name}.png")
    subprocess.run([f"{YOSYS_BIN}/dot", "-Tpng", "-Gdpi=170", f"{work}/{name}.dot", "-o", png], check=True)
    return png


def simulate(idx, name):
    d = os.path.join(work, "sim_" + name); os.makedirs(d)
    open(f"{d}/design.sv", "w").write(T["cands"][idx]["rtl"])
    subprocess.run([IVERILOG, "-g2012", "-s", "tb", "-o", "sim", "design.sv", f"{VE}/{TASK}_test.sv", f"{VE}/{TASK}_ref.sv"],
                   cwd=d, check=True, capture_output=True)
    out = subprocess.run([VVP, "sim"], cwd=d, capture_output=True, text=True).stdout
    m = re.search(r"Mismatches: (\d+) in (\d+) samples", out)
    ids, sig, t = {}, {}, 0
    for line in open(f"{d}/wave.vcd"):
        p = line.split()
        if line.startswith("$var"):
            ids.setdefault(p[3], p[4])
        elif line.startswith("#"):
            t = int(line[1:])
        elif p and len(p[0]) >= 2 and p[0][0] in "01xz" and p[0][1:] in ids:
            sig.setdefault(ids[p[0][1:]], []).append((t, p[0][0]))
    return sig, int(m.group(1)), int(m.group(2))


sch_pick, sch_maj = schematic(PICK, "pick"), schematic(MAJ, "majority")
sig_pick, mm_pick, nsamp = simulate(PICK, "pick")
sig_maj, mm_maj, _ = simulate(MAJ, "majority")

# ---------- scenes ----------
scenes = []  # (png, seconds)
tm = T["times"]
total_s = sum(tm.values())

# 0 title
fig = frame("TinyRTL demo: one spec through the loop")
fig.text(0.05, 0.70, "A 1.5B model writes the Verilog. A 14B model is called only when the small model is unsure.",
         fontsize=24, family=SANS, color=INK)
fig.text(0.05, 0.62, "Everything below is a real run of the loop on one RTX 4090; no answer or testbench is shown to the loop.",
         fontsize=20, family=SANS, color=MUTED)
for i, s in enumerate(STEPS):
    x = 0.05 + i * 0.152
    box(fig, x, 0.36, 0.128, 0.12)
    fig.text(x + 0.064, 0.42, s, fontsize=21, family=SANS, color=INK, ha="center", va="center", weight="bold")
    if i < len(STEPS) - 1:
        fig.text(x + 0.140, 0.42, "→", fontsize=24, color="#9a9a9a", ha="center", va="center")
desc = ["plain-English\nrequest", "1.5B writes\n5 designs", "compile + group\nby behaviour", "14B adds 2\nif unsure",
        "14B picks\nthe best group", "testbench\n(score only)"]
for i, s in enumerate(desc):
    fig.text(0.05 + i * 0.152 + 0.064, 0.30, s, fontsize=15, family=SANS, color=MUTED, ha="center", va="top")
scenes.append((save(fig, "00_title"), 6))

# 1 spec
fig = frame("The input: a plain-English spec", "The loop must turn this into a working circuit description (Verilog).", step=0)
spec = T["spec"].strip().split("\n")
spec = "\n".join(l for l in spec)
box(fig, 0.05, 0.27, 0.56, 0.52)
fig.text(0.065, 0.765, spec, fontsize=15.5, family=MONO, color=INK, va="top", linespacing=1.45)
fig.text(0.65, 0.76, "In short", fontsize=22, family=SANS, color=ACCENT, weight="bold", va="top")
fig.text(0.65, 0.70, "One bit of a shift register.\n\nOn every clock tick:\n  • L = 1  →  load the value R\n"
         "  • else E = 1  →  shift in w\n  • else  →  keep the old value", fontsize=20, family=SANS, color=INK, va="top",
         linespacing=1.5)
fig.text(0.65, 0.30, "(This summary is for you, not for the model.)", fontsize=15, family=SANS, color=MUTED, va="top")
scenes.append((save(fig, "01_spec"), 10))

# 2 generate
gap = 0.012
cw = (0.90 - 4 * gap) / 5
fig = frame("Step 1 · the 1.5B model writes 5 designs",
            f"Five samples in {tm['gen']:.2f} s.  Port list omitted on each card; only the logic is shown.", step=1)
for i in range(K):
    card(fig, 0.05 + i * (cw + gap), 0.42, cw, 0.30, i, size=12)
scenes.append((save(fig, "02_generate"), 9))

# 3 check
fig = frame("Step 2 · compile, then group designs that behave the same",
            "The small model disagrees with itself → not confident → ask the 14B.", step=2)
for i in range(K):
    g = gname[i]
    card(fig, 0.05 + i * (cw + gap), 0.42, cw, 0.30, i, size=12, label=f"Sample {i + 1}  ·  group {g}", color=GCOL[g])
fig.text(0.05, 0.33, f"All {K} compile.  A formal equivalence check (Yosys) proves which designs are identical: "
         f"group A = samples {', '.join(str(i + 1) for i in GROUPS['A'])},  group B = samples "
         f"{', '.join(str(i + 1) for i in GROUPS['B'])}.", fontsize=18, family=SANS, color=INK)
fig.text(0.05, 0.265, f"Largest group: {len(GROUPS['A'])} of {K} agree ({T['conf']:.0%}).  "
         "Majority vote would pick group A and stop here.", fontsize=18, family=SANS, color=INK)
scenes.append((save(fig, "03_check"), 11))

# 4 escalate
fig = frame("Step 3 · the 14B writes 2 more designs",
            f"Both 14B samples ({tm['big']:.2f} s) agree with each other and form a new group C.", step=3)
cols = [("A", GROUPS["A"][0]), ("B", GROUPS["B"][0]), ("C", GROUPS["C"][0])]
score = {"A": len(GROUPS["A"]), "B": len(GROUPS["B"]), "C": 2 * len(GROUPS["C"])}
for j, (g, idx) in enumerate(cols):
    who = "1.5B" if idx < K else "14B"
    mem = ", ".join(str(i + 1) for i in GROUPS[g])
    card(fig, 0.05 + j * 0.3075, 0.38, 0.285, 0.36, idx, size=16, color=GCOL[g],
         label=f"Group {g}  ·  samples {mem}  ({who})")
fig.text(0.05, 0.29, f"Vote (14B samples count double):  A = {score['A']},  B = {score['B']},  C = {score['C']}.   "
         "The top groups now go to a judge.", fontsize=18, family=SANS, color=INK)
scenes.append((save(fig, "04_escalate"), 10))

# 5 judge
fig = frame("Step 4 · the 14B judges the top groups",
            f"Asked for one letter only: 6 calls in {tm['judge']:.2f} s.  A pair counts only if both orders agree.", step=4)
fig.text(0.05, 0.765, "The 14B sees the spec and two designs, and answers which one is correct (one letter). Each pair is asked twice, "
         "once in each order.",
         fontsize=17, family=SANS, color=MUTED, va="top")
hdr = ["pair", "first order", "swapped order", "result"]
xs = [0.07, 0.30, 0.47, 0.64]
for x, h in zip(xs, hdr):
    fig.text(x, 0.67, h, fontsize=19, family=SANS, color=MUTED, weight="bold")
fig.add_artist(plt.Line2D([0.06, 0.80], [0.655, 0.655], color=FAINT, lw=1.2))
J = T["judge"]
for r in range(0, len(J), 2):
    y = 0.60 - (r // 2) * 0.09
    g1, g2 = gname[J[r]["A"]], gname[J[r]["B"]]
    w1, w2 = gname[J[r]["winner"]], gname[J[r + 1]["winner"]]
    fig.text(xs[0], y, f"{g1} vs {g2}", fontsize=21, family=SANS, color=INK)
    fig.text(xs[1], y, f"{w1} wins", fontsize=21, family=SANS, color=GCOL[w1])
    fig.text(xs[2], y, f"{w2} wins", fontsize=21, family=SANS, color=GCOL[w2])
    fig.text(xs[3], y, f"{w1} wins" if w1 == w2 else "no decision", fontsize=21, family=SANS, weight="bold",
             color=GCOL[w1] if w1 == w2 else MUTED)
wins = {gname[int(k)]: v for k, v in T["wins"].items()}
fig.text(0.05, 0.25, f"Wins:  C = {wins['C']},  A = {wins['A']},  B = {wins['B']}   →   the loop's final answer is group C.",
         fontsize=21, family=SANS, color=INK, weight="bold")
scenes.append((save(fig, "05_judge"), 10))

# 6 simulate
fig = frame("Step 5 · run the benchmark testbench",
            "The loop's pick passes. Majority vote over the small model would have failed.", step=5)
card(fig, 0.05, 0.33, 0.43, 0.44, PICK, size=17, color=GCOL["C"], status=T["cands"][PICK]["tb_pass"],
     label="Group C  ·  the loop's pick")
card(fig, 0.52, 0.33, 0.43, 0.44, MAJ, size=17, color=GCOL["A"], status=T["cands"][MAJ]["tb_pass"],
     label="Group A  ·  majority vote")
fig.text(0.065, 0.36, "load first (L), else shift (E), else hold", fontsize=17, family=SANS, color=PASS)
fig.text(0.535, 0.36, "uses E as 'load', never looks at L", fontsize=17, family=SANS, color=FAIL)
fig.text(0.05, 0.25, f"Group B also fails (it ignores L and w).  The testbench is used only to score; the loop never sees it.",
         fontsize=17, family=SANS, color=MUTED)
scenes.append((save(fig, "06_simulate"), 11))

# 7 hardware
fig = frame("What this Verilog is as hardware")
fig.text(0.05, 0.78, "Drawn by Yosys directly from the generated Verilog.", fontsize=17, family=SANS, color=MUTED, va="center")
fig.text(0.05, 0.115, "Flip-flop: stores Q, updates on the clock.   Mux: passes input 1 when sel = 1, else input 0.",
         fontsize=20, family=SANS, color=INK, va="center")
fig.text(0.05, 0.068, "In the loop's pick, the wire from Q back into the first mux means “keep the old value”.",
         fontsize=20, family=SANS, color=INK, va="center")
for k, (png, lab, col) in enumerate([(sch_pick, "Loop's pick (group C): two muxes, load has priority", PASS),
                                     (sch_maj, "Majority vote (group A): input L is not connected", FAIL)]):
    x0 = 0.05 + k * 0.46
    fig.text(x0, 0.69, lab, fontsize=19, family=SANS, color=col, weight="bold", va="center")
    img = plt.imread(png)
    ax = fig.add_axes([x0, 0.15, 0.44, 0.58]); ax.imshow(img); ax.axis("off")
    ax.set_anchor("C")
scenes.append((save(fig, "07_hardware"), 12))

# 8 waveform
def wave_rows():
    ref = sig_pick["Q_ref"]
    posedges = [t for t, v in sig_pick["clk"] if v == "1"]
    start = next(t for t, v in ref if v in "01")
    best, t0 = -1, start
    for p in [p for p in posedges if start - 10 <= p <= start + 200]:  # 13-cycle window with the most disagreement
        def val(s, t):
            v = "x"
            for tt, vv in s:
                if tt > t: break
                v = vv
            return v
        n = sum(val(sig_maj["Q_dut"], t) != val(ref, t) for t in range(p, p + 130, 5))
        if n > best:
            best, t0 = n, p - 5
    return t0, t0 + 130


t0, t1 = wave_rows()
rows = [("clk", sig_pick["clk"], INK), ("L  (load)", sig_pick["L"], INK), ("E  (shift)", sig_pick["E"], INK),
        ("R  (load value)", sig_pick["R"], INK), ("w  (shift in)", sig_pick["w"], INK),
        ("Q  expected", sig_pick["Q_ref"], MUTED), ("Q  loop's pick", sig_pick["Q_dut"], GCOL["C"]),
        ("Q  majority vote", sig_maj["Q_dut"], GCOL["A"])]
fig = frame("Simulation: what each circuit does over time",
            "Red: the majority-vote circuit gives the wrong value.  The loop's pick matches at every check.")
ax = fig.add_axes([0.20, 0.15, 0.62, 0.60])
n = len(rows)


def steps(s):
    pts, v = [], "x"
    for t, vv in s:
        if t <= t0: v = vv
    pts.append((t0, v))
    pts += [(t, vv) for t, vv in s if t0 < t < t1]
    pts.append((t1, pts[-1][1]))
    return pts


for r, (name, s, col) in enumerate(rows):
    y = (n - 1 - r) * 1.0
    pts = steps(s)
    fig.text(0.05, 0.15 + 0.60 * (y + 0.5) / (n + 0.1), name, fontsize=18, family=SANS, color=col if col != INK else INK,
             va="center", weight="bold" if r >= 5 else "normal")
    for (ta, va), (tb, _) in zip(pts, pts[1:]):
        if va in "01":
            lv = y + (0.6 if va == "1" else 0.0)
            ax.plot([ta, tb], [lv, lv], color=col, lw=2.5, solid_capstyle="butt")
        else:
            ax.add_patch(Rectangle((ta, y), tb - ta, 0.6, fc="#e8e8e8", ec="#bdbdbd", hatch="//", lw=0.8))
    for (ta, va), (tb, vb) in zip(pts, pts[1:-1]):
        if va in "01" and vb in "01" and va != vb:
            ax.plot([tb, tb], [y, y + 0.6], color=col, lw=2.5)
ref_pts = steps(sig_pick["Q_ref"])
maj_pts = steps(sig_maj["Q_dut"])
def at(pts, t):
    v = pts[0][1]
    for tt, vv in pts:
        if tt > t: break
        v = vv
    return v
ymaj = 0.0
t = t0
while t < t1:
    if at(maj_pts, t) in "01" and at(ref_pts, t) in "01" and at(maj_pts, t) != at(ref_pts, t):
        ax.add_patch(Rectangle((t, ymaj - 0.12), 1, 0.84, fc=FAIL, alpha=0.22, lw=0))
    t += 1
for t, v in sig_pick["clk"]:
    if v == "1" and t0 < t < t1:
        ax.axvline(t, color="#e3e3e3", lw=1, zorder=0)
ax.set_xlim(t0, t1); ax.set_ylim(-0.2, n - 0.1); ax.axis("off")
fig.text(0.84, 0.15 + 0.60 * 1.5 / (n + 0.1), f"{mm_pick} wrong\nof {nsamp} checks", fontsize=17, family=SANS, color=PASS, va="center",
         weight="bold")
fig.text(0.84, 0.15 + 0.60 * 0.5 / (n + 0.1), f"{mm_maj} wrong\nof {nsamp} checks", fontsize=17, family=SANS, color=FAIL, va="center",
         weight="bold")
fig.text(0.05, 0.78, f"{round((t1 - t0) / 10)} clock cycles from the benchmark testbench (grey lines = rising clock edge, "
         "when the flip-flop updates).",
         fontsize=15, family=SANS, color=MUTED, va="center")
scenes.append((save(fig, "08_waveform"), 12))

# 9 summary
B = [json.loads(l) for l in open(a.bench_trace)]
nb = len(B)
maj_rate = sum(t["cands"][t["majority_pick"]]["tb_pass"] for t in B) / nb
loop_rate = sum(t["passed"] for t in B) / nb
esc_rate = sum(t["escalated"] for t in B) / nb
fig = frame("Summary")
fig.text(0.05, 0.75, f"This task, end to end: {total_s:.1f} s", fontsize=24, family=SANS, color=INK, weight="bold", va="center")
parts = [("1.5B generate", tm["gen"], "#9bb7e0"), ("check", tm["compile"] + tm["cluster"], "#c9c9c9"),
         ("14B generate", tm["big"], "#e8b27a"), ("14B judge", tm["judge"], "#d9822b"), ("simulate", tm["sim"], "#bdbdbd")]
ax = fig.add_axes([0.05, 0.60, 0.90, 0.08]); x = 0
for name, v, col in parts:
    ax.barh(0, v, left=x, color=col, height=0.8, ec="white", lw=2)
    if v / total_s > 0.08:
        ax.text(x + v / 2, 0, f"{name}\n{v:.2f} s", ha="center", va="center", fontsize=15, family=SANS, color=INK)
    x += v
ax.set_xlim(0, total_s); ax.axis("off")
fig.text(0.05, 0.47, f"Same loop on all {nb} VerilogEval tasks (same run, 32 tasks at a time):", fontsize=22, family=SANS,
         color=INK, weight="bold")
rows_s = [("1.5B alone (majority of 5 samples)", f"{maj_rate:.1%} pass", ""),
          ("loop with 14B escalation + judge", f"{loop_rate:.1%} pass", f"14B called on {esc_rate:.0%} of tasks")]
for i, (l, v, note) in enumerate(rows_s):
    y = 0.39 - i * 0.065
    fig.text(0.07, y, "•  " + l, fontsize=21, family=SANS, color=INK)
    fig.text(0.50, y, v, fontsize=21, family=SANS, color=INK, weight="bold")
    fig.text(0.62, y, note, fontsize=19, family=SANS, color=MUTED)
fig.text(0.05, 0.19, "The small model does most of the work; the 14B is only called when the small model disagrees with itself.",
         fontsize=20, family=SANS, color=ACCENT, weight="bold")
scenes.append((save(fig, "09_summary"), 10))

# ---------- video ----------
lst = os.path.join(a.frames, "scenes.txt")
with open(lst, "w") as f:
    for p, d in scenes:
        f.write(f"file '{os.path.abspath(p)}'\nduration {d}\n")
    f.write(f"file '{os.path.abspath(scenes[-1][0])}'\n")
subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-movflags", "+faststart", a.out], check=True)
print(f"{len(scenes)} scenes, {sum(d for _, d in scenes)} s -> {a.out}")
