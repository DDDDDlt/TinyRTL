#!/usr/bin/env python
"""Plot a VCD file as a waveform PNG, in a GTKWave-like style (1-bit signals).

  wave out/wave.vcd [--t1 200] [-o out/wave.png]
"""
from __future__ import annotations

import argparse, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("vcd")
ap.add_argument("-o", "--out")
ap.add_argument("--t0", type=int, default=0)
ap.add_argument("--t1", type=int, default=200)
ap.add_argument("--signals", default="clk,L,E,R,w,Q_ref,Q_dut,tb_mismatch")
a = ap.parse_args()

ids, sig, t, scale = {}, {}, 0, "ps"
lines = open(a.vcd).read().split("\n")
for i, line in enumerate(lines):
    p = line.split()
    if line.startswith("$timescale"):
        scale = (p[1] if len(p) > 1 and p[1] != "$end" else lines[i + 1].strip()).lstrip("0123456789") or "ps"
    elif line.startswith("$var"):
        ids.setdefault(p[3], p[4])
    elif line.startswith("#"):
        t = int(line[1:])
    elif p and len(p[0]) >= 2 and p[0][0] in "01xz" and p[0][1:] in ids:
        sig.setdefault(ids[p[0][1:]], []).append((t, p[0][0]))

names = [s for s in a.signals.split(",") if s in sig]
BG, GRID, TRACE, XCOL, TXT = "#000000", "#2a2a2a", "#00e000", "#d00000", "#e0e0e0"
fig = plt.figure(figsize=(13, 0.55 * len(names) + 1.0), dpi=110, facecolor=BG)
ax = fig.add_axes([0.13, 0.12, 0.85, 0.84], facecolor=BG)
for r, n in enumerate(names):
    y = len(names) - 1 - r
    v, pts = "x", []
    for tt, vv in sig[n]:
        if tt <= a.t0:
            v = vv
    pts = [(a.t0, v)] + [(tt, vv) for tt, vv in sig[n] if a.t0 < tt < a.t1] + [(a.t1, None)]
    for (ta, va), (tb, _) in zip(pts, pts[1:]):
        if va in ("0", "1"):
            lv = y + (0.65 if va == "1" else 0.1)
            ax.plot([ta, tb], [lv, lv], color=TRACE, lw=1.4)
        else:
            ax.add_patch(Rectangle((ta, y + 0.1), tb - ta, 0.55, fc="none", ec=XCOL, lw=1.0, hatch="xx"))
    for (ta, va), (tb, vb) in zip(pts, pts[1:-1]):
        if va in ("0", "1") and vb in ("0", "1") and va != vb:
            ax.plot([tb, tb], [y + 0.1, y + 0.65], color=TRACE, lw=1.4)
    fig.text(0.015, 0.12 + 0.84 * (y + 0.38) / len(names), n, color=TXT, family="DejaVu Sans Mono", fontsize=12, va="center")
for tt in range(a.t0, a.t1 + 1, 10):
    ax.axvline(tt, color=GRID, lw=0.6, zorder=0)
ax.set_xlim(a.t0, a.t1); ax.set_ylim(0, len(names))
ax.tick_params(colors=TXT, labelsize=10); ax.set_yticks([])
for s in ax.spines.values():
    s.set_color(GRID)
ax.set_xlabel(f"time ({scale})", color=TXT, fontsize=10)
out = a.out or os.path.splitext(a.vcd)[0] + ".png"
fig.savefig(out, facecolor=BG)
print(f"wrote {out}  ({len(names)} signals, {a.t0}-{a.t1} {scale})")
