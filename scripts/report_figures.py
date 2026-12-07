#!/usr/bin/env python
"""Vector figures for the final report (docs/report_source/figures/), drawn at report size.

  overview.pdf           training (once) and inference (per task), same colors as the slides
  prob061_pick.pdf       Yosys schematic of the judge's pick for Prob061 (from docs/slides/img)
  prob061_majority.pdf   Yosys schematic of the small-model majority for Prob061

Each SVG is wrapped in an HTML page of exactly its size and printed to PDF with headless Chrome.

  python tinyrtl/scripts/report_figures.py [--chrome PATH]
"""
import argparse, glob, os, re, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../docs/report_source/figures")
IMG = os.path.join(HERE, "../docs/slides/img")
ap = argparse.ArgumentParser()
ap.add_argument("--chrome", default=(glob.glob(os.path.expanduser(
    "~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome")) or ["chromium"])[0])
a = ap.parse_args()

INK, GREY, ARROW, LANE = "#1f2328", "#57606a", "#6e7781", "#f6f8fa"
STYLE = {"plain": ("#ffffff", "#8c959f", INK), "small": ("#eef6f2", "#0b6e4f", "#0b6e4f"),
         "big": ("#fbf1e6", "#b35c00", "#b35c00"), "check": ("#edf3f9", "#2f5d8a", "#2f5d8a")}
FS, LH = 14, 17  # font size and line height in SVG units; 760 units span the text width (~7.3 pt text)


def box(x, y, w, h, title, lines, kind="plain", dashed=False, note=()):
    fill, stroke, tcol = STYLE[kind]
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    rows = [(title, "bold", tcol)] + [(l, "normal", INK) for l in lines] + [(l, "normal", GREY) for l in note]
    y0 = y + h / 2 - (len(rows) - 1) * LH / 2 + FS * 0.35
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>'
    for i, (t, wt, c) in enumerate(rows):
        s += (f'<text x="{x + w / 2}" y="{y0 + i * LH:.1f}" text-anchor="middle" font-size="{FS}" '
              f'font-weight="{wt}" fill="{c}">{t}</text>')
    return s


def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None):
    s = f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ARROW}" stroke-width="1.6" marker-end="url(#ah)"/>'
    if label:
        s += f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="{FS - 1}" fill="{GREY}">{label}</text>'
    return s


def overview():
    W, H = 760, 340
    s = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="DejaVu Sans"><defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" '
         f'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{ARROW}"/></marker></defs>')
    # training lane
    s += f'<text x="14" y="15" font-size="15" font-weight="bold" fill="{INK}">Training (done once)</text>'
    s += f'<rect x="0" y="24" width="{W}" height="96" rx="10" fill="{LANE}"/>'
    steps = [("Training data", ["28K specs with", "reference code"], "plain"),
             ("Teacher", ["gpt-oss-20b", "writes answers"], "plain"),
             ("Checker", ["keeps correct", "answers"], "check"),
             ("SFT", ["fine-tune all", "1.5B weights"], "small"),
             ("GRPO", ["RL; reward", "from checker"], "small")]
    bw, gap, x = 130, 22, 14
    for i, (t, l, k) in enumerate(steps):
        s += box(x, 38, bw, 68, t, l, k)
        if i < len(steps) - 1:
            s += arrow(x + bw + 2, 72, x + bw + gap - 2, 72)
        x += bw + gap
    grpo_cx = 14 + 4 * (bw + gap) + bw / 2
    # inference lane
    s += f'<text x="{W - 14}" y="153" text-anchor="end" font-size="15" font-weight="bold" fill="{INK}">Inference (each task, one GPU)</text>'
    s += f'<rect x="0" y="162" width="{W}" height="{H - 164}" rx="10" fill="{LANE}"/>'
    r1, h1 = 182, 62
    xs = {"spec": (14, 74), "small": (112, 142), "check": (278, 156), "agree": (458, 108), "ans": (606, 140)}
    s += box(*xs["spec"][:1], r1, xs["spec"][1], h1, "Spec", ["English"])
    s += box(xs["small"][0], r1, xs["small"][1], h1, "Small model", ["writes 5", "versions"], "small")
    s += box(xs["check"][0], r1, xs["check"][1], h1, "Checker", ["groups versions", "by behavior"], "check")
    s += box(xs["agree"][0], r1, xs["agree"][1], h1, "Enough", ["agreement?"], dashed=True)
    s += box(xs["ans"][0], r1, xs["ans"][1], 140, "Answer", ["one Verilog", "design"],
             note=("small model", "repairs it if it", "does not compile"))
    mid = r1 + h1 / 2
    for a_, b_ in (("spec", "small"), ("small", "check"), ("check", "agree")):
        s += arrow(xs[a_][0] + xs[a_][1] + 2, mid, xs[b_][0] - 2, mid)
    s += arrow(xs["agree"][0] + xs["agree"][1] + 2, mid, xs["ans"][0] - 2, mid, "yes", 587, mid - 8)
    acx = xs["agree"][0] + xs["agree"][1] / 2
    s += arrow(acx, r1 + h1 + 2, acx, 270, "no", acx + 16, 262)
    s += box(330, 272, 246, 58, "14B helper", ["writes more versions;", "may also judge"], "big")
    s += arrow(578, 301, xs["ans"][0] - 2, 301)
    # the trained model is the inference small model
    scx = xs["small"][0] + xs["small"][1] / 2
    s += (f'<path d="M{grpo_cx},108 L{grpo_cx},136 L{scx},136 L{scx},{r1 - 3}" fill="none" stroke="#0b6e4f" '
          f'stroke-width="1.6" stroke-dasharray="6 4" marker-end="url(#ah)"/>')
    s += f'<text x="{(grpo_cx + scx) / 2}" y="131" text-anchor="middle" font-size="{FS - 1}" fill="#0b6e4f">trained 1.5B model</text>'
    return s + "</svg>", f"{W}px {H}px"


def schematic(name):
    svg = open(os.path.join(IMG, f"schematic_{name}.svg")).read()
    svg = svg[svg.index("<svg"):]
    w, h = re.search(r'<svg width="([\d.]+)pt" height="([\d.]+)pt"', svg).groups()
    return svg, f"{w}pt {h}pt"


def to_pdf(svg, size, out):
    with tempfile.TemporaryDirectory() as d:
        html = os.path.join(d, "f.html")
        open(html, "w").write(f'<html><head><style>@page {{ size: {size}; margin: 0 }} html, body {{ margin: 0 }}'
                              f' svg {{ display: block }}</style></head><body>{svg}</body></html>')
        subprocess.run([a.chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        "--no-first-run", f"--user-data-dir={d}/prof", f"--print-to-pdf={out}", f"file://{html}"],
                       check=True, capture_output=True, timeout=120)
    print(out)


os.makedirs(OUT, exist_ok=True)
to_pdf(*overview(), os.path.join(OUT, "overview.pdf"))
for n in ("pick", "majority"):
    to_pdf(*schematic(n), os.path.join(OUT, f"prob061_{n}.pdf"))
