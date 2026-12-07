#!/usr/bin/env python
"""Accuracy vs throughput of every loop configuration measured with loop_profile.py (VerilogEval v2, c=32).

Each point is one configuration (model decomposition x selection policy x GPU memory budget). Pareto-optimal points per
budget are joined. Writes results/figures/fig6_pareto.{png,pdf} and results/tables/pareto.md.

  python tinyrtl/scripts/pareto.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "../results")
# (profile tag, short label, GPU budget GB, models served)
CONFIGS = [
    ("c32", "3 engines: gen + repair + 14B", 24, "grpo2, repair_c15, 14B"),
    ("lora_c32", "shared base + 2 LoRA + 14B", 24, "base+LoRA, 14B"),
    ("genbase_c32", "gen base + repair LoRA + 14B", 24, "grpo2+LoRA, 14B"),
    ("joint_c32", "joint (SFT) + 14B", 24, "joint_c15, 14B"),
    ("jrl_c32", "joint+RL + 14B", 24, "jrl_c15, 14B"),
    ("jrl2_c32", "joint+RL2 + 14B", 24, "jrl2_c15, 14B"),
    ("jrl_k5_t0.8_c32", "joint+RL, tau .8", 24, "jrl_c15, 14B"),
    ("g2_c32", "grpo2 + 14B (2 engines)", 24, "grpo2_c15, 14B"),
    ("g2v2f_t1.0_c32", "grpo2 + 14B, fast judge", 24, "grpo2_c15, 14B"),
    ("v2_t1.0_c32", "v2: pool + 14B judge (reasoning)", 24, "jrl2_c15, 14B"),
    ("v2f_t0.8_c32", "v2: fast judge, tau .8", 24, "jrl2_c15, 14B"),
    ("v2f_t1.0_c32", "v2: fast judge, tau 1", 24, "jrl2_c15, 14B"),
    ("m16_t0.6_none_c32", "16GB: joint+RL + 14B", 16, "jrl2_c15, 14B, eager"),
    ("m16_t1.0_codefast_c32", "16GB: v2 fast judge", 16, "jrl2_c15, 14B, eager"),
    ("m16_g2_c32", "16GB: grpo2 + 14B", 16, "grpo2_c15, 14B, eager"),
    ("m16_g2v2f_c32", "16GB: grpo2 + 14B, fast judge", 16, "grpo2_c15, 14B, eager"),
    ("m12_t0.6_none_c32", "12GB: joint+RL + 7B", 12, "jrl2_c15, 7B, eager"),
    ("m12_t1.0_codefast_c32", "12GB: v2 fast judge (7B)", 12, "jrl2_c15, 7B, eager"),
    ("m4_small_only_c32", "4.5GB: joint+RL alone", 4.5, "jrl2_c15"),
]
COLORS = {24: "#2a78d6", 16: "#eb6834", 12: "#1baf7a", 4.5: "#e87ba4"}

pts = []
for tag, label, gb, models in CONFIGS:
    f = f"{R}/profile/{tag}.json"
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    pts.append({"tag": tag, "label": label, "gb": gb, "models": models, "tpm": r["tasks_per_min"],
                "pass": 100 * r["pass"], "esc": 100 * r["escalated"], "p90": r["latency_s"]["p90"],
                "mem": r["gpu_mem_peak_mib"] / 1024})


def frontier(ps):
    ps = sorted(ps, key=lambda p: -p["tpm"])
    out, best = [], -1
    for p in ps:
        if p["pass"] > best:
            out.append(p); best = p["pass"]
    return out


fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(True, color="#e6e5e0", linewidth=0.6)
ax.set_axisbelow(True)
budgets = sorted({p["gb"] for p in pts}, reverse=True)
# A point is globally optimal if no point with <= its memory budget dominates it.
for gb in budgets:
    ps = [p for p in pts if p["gb"] == gb]
    fr = frontier(ps)
    ax.plot([p["tpm"] for p in fr], [p["pass"] for p in fr], color=COLORS[gb], linewidth=2, alpha=0.6, zorder=2)
    joint = [p for p in ps if "jrl" in p["models"] or "joint" in p["models"]]
    rest = [p for p in ps if p not in joint]
    ax.scatter([p["tpm"] for p in rest], [p["pass"] for p in rest], s=46, color=COLORS[gb], edgecolor="white",
               linewidth=2, zorder=3, label=f"{gb:g} GB budget")
    ax.scatter([p["tpm"] for p in joint], [p["pass"] for p in joint], s=40, facecolor="white", edgecolor=COLORS[gb],
               linewidth=1.6, zorder=3)
    for p in fr:
        ax.annotate(p["label"].split(": ", 1)[-1], (p["tpm"], p["pass"]), xytext=(5, 4), textcoords="offset points",
                    fontsize=7, color="#3d3d3a")
for p in pts:
    if p["tag"] == "c32":
        ax.annotate("baseline: 3 separate engines", (p["tpm"], p["pass"]), xytext=(5, -11), textcoords="offset points",
                    fontsize=7, color="#3d3d3a")
ax.set_xlabel("throughput (tasks / min, 32 tasks in flight)", fontsize=9, color="#3d3d3a")
ax.set_ylabel("loop pass rate on VerilogEval v2 (%)", fontsize=9, color="#3d3d3a")
ax.tick_params(labelsize=8, colors="#5f5e5a")
ax.scatter([], [], s=40, facecolor="white", edgecolor="#5f5e5a", linewidth=1.6,
           label="hollow: joint gen+repair model\n(drops on held-out RTLLM)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_title("Accuracy vs throughput of RTL-loop configurations on one RTX 4090", fontsize=10, loc="left")
fig.tight_layout()
os.makedirs(f"{R}/figures", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{R}/figures/fig6_pareto.{ext}")

os.makedirs(f"{R}/tables", exist_ok=True)
lines = ["| budget | configuration | models served | tasks/min | pass % | escalated % | p90 latency (s) | peak GPU mem (GiB) |",
         "|---|---|---|---|---|---|---|---|"]
for p in sorted(pts, key=lambda p: (-p["gb"], -p["tpm"])):
    lines.append(f"| {p['gb']:g} GB | {p['label']} | {p['models']} | {p['tpm']:.1f} | {p['pass']:.1f} | {p['esc']:.0f} | "
                 f"{p['p90']:.1f} | {p['mem']:.1f} |")
open(f"{R}/tables/pareto.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
