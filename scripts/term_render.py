#!/usr/bin/env python
"""Render an asciinema v2 cast from term_record.py into an MP4 (1920x1080): a terminal window, plus an image-viewer
window for the cast's `x_views`. Minimal terminal emulation: text, CR/LF, SGR colours, cursor up/down/column, erase
line, clear screen. That covers bash, cat, yosys, iverilog/vvp and rtl_agent.py output.

  ~/.conda/envs/jevlite/bin/python tinyrtl/scripts/term_render.py tinyrtl/results/demo/terminal.cast
"""
from __future__ import annotations

import argparse, json, os, re, shutil, subprocess

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("cast")
ap.add_argument("-o", "--out", default=os.path.join(HERE, "../docs/demo/tinyrtl_terminal_demo.mp4"))
ap.add_argument("--frames", default=os.path.join(HERE, "../results/demo/term_frames"))
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--ffmpeg", default=os.path.expanduser("~/.conda/envs/gnn310/bin/ffmpeg"))
a = ap.parse_args()

lines_in = open(a.cast).read().splitlines()
HDR = json.loads(lines_in[0])
EV = [json.loads(l) for l in lines_in[1:]]
COLS, ROWS = HDR["width"], HDR["height"]
VIEWS = HDR.get("x_views", [])

# ---------- look ----------
W, H = 1920, 1080
FS, LH = 21, 25
FD = "/usr/share/fonts/truetype/dejavu/"
FONT = ImageFont.truetype(FD + "DejaVuSansMono.ttf", FS)
FONTB = ImageFont.truetype(FD + "DejaVuSansMono-Bold.ttf", FS)
UI = ImageFont.truetype(FD + "DejaVuSans.ttf", 17)
CW = FONT.getlength("M")
DESK, BG, FG, BAR = (38, 40, 44), (24, 24, 24), (210, 210, 210), (54, 56, 60)
PAL = [(0, 0, 0), (215, 75, 75), (40, 200, 120), (225, 205, 60), (60, 130, 220), (195, 100, 200), (40, 175, 205), (220, 220, 220),
       (110, 110, 110), (240, 95, 95), (70, 225, 150), (245, 235, 100), (95, 160, 245), (220, 130, 225), (80, 200, 230), (255, 255, 255)]
WX0, WY0, WX1, WY1 = 24, 18, W - 24, H - 18
TX, TY = WX0 + 18, WY0 + 34 + 14


class Screen:
    def __init__(self):
        self.lines, self.r, self.c = [], 0, 0
        self.fg, self.bold, self.dim = None, False, False
        self.pending = ""

    def _line(self, r):
        while len(self.lines) <= r:
            self.lines.append([])
        return self.lines[r]

    def top(self):
        return max(0, max(len(self.lines), self.r + 1) - ROWS)

    def put(self, ch):
        if self.c >= COLS:
            self.r += 1; self.c = 0
        ln = self._line(self.r)
        while len(ln) < self.c:
            ln.append((" ", None, False, False))
        cell = (ch, self.fg, self.bold, self.dim)
        if self.c < len(ln):
            ln[self.c] = cell
        else:
            ln.append(cell)
        self.c += 1

    def sgr(self, params):
        ps = [int(x) if x else 0 for x in params.split(";")] if params else [0]
        i = 0
        while i < len(ps):
            p = ps[i]
            if p == 0:
                self.fg, self.bold, self.dim = None, False, False
            elif p == 1:
                self.bold = True
            elif p == 2:
                self.dim = True
            elif p == 22:
                self.bold = self.dim = False
            elif 30 <= p <= 37:
                self.fg = PAL[p - 30]
            elif 90 <= p <= 97:
                self.fg = PAL[p - 90 + 8]
            elif p == 39:
                self.fg = None
            elif p == 38 and i + 2 < len(ps) and ps[i + 1] == 5:
                n = ps[i + 2]; self.fg = PAL[n] if n < 16 else FG; i += 2
            i += 1

    def csi(self, params, cmd):
        priv = params.startswith("?")
        if priv:
            return
        n = int(params.split(";")[0]) if params and params.split(";")[0].isdigit() else 1
        if cmd == "m":
            self.sgr(params)
        elif cmd == "A":
            self.r = max(0, self.r - n)
        elif cmd == "B":
            self.r += n
        elif cmd == "C":
            self.c += n
        elif cmd == "D":
            self.c = max(0, self.c - n)
        elif cmd == "G":
            self.c = n - 1
        elif cmd == "K":
            ln = self._line(self.r)
            mode = int(params) if params.isdigit() else 0
            if mode == 0:
                del ln[self.c:]
            elif mode == 2:
                ln.clear()
        elif cmd == "J":
            if params in ("2", "3"):
                self.lines, self.r, self.c = [], 0, 0
        elif cmd in "Hf":
            parts = (params.split(";") + ["1", "1"])[:2]
            top = self.top()
            self.r = top + (int(parts[0] or 1) - 1); self.c = int(parts[1] or 1) - 1

    def write(self, s):
        s = self.pending + s
        self.pending = ""
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == "\x1b":
                m = re.match(r"\x1b\[([0-9;?]*)([A-Za-z])", s[i:])
                if m:
                    self.csi(m.group(1), m.group(2)); i += m.end(); continue
                m = re.match(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", s[i:])
                if m:
                    i += m.end(); continue
                if len(s) - i < 8:
                    self.pending = s[i:]; return
                i += 2; continue
            if ch == "\n":
                self.r += 1
            elif ch == "\r":
                self.c = 0
            elif ch == "\b":
                self.c = max(0, self.c - 1)
            elif ch == "\t":
                self.c = (self.c // 8 + 1) * 8
            elif ch >= " ":
                self.put(ch)
            i += 1


def chrome(draw, title, x0, y0, x1, y1, light=False):
    bar = (232, 232, 232) if light else BAR
    draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=BG if not light else (250, 250, 250))
    draw.rounded_rectangle((x0, y0, x1, y0 + 34), radius=10, fill=bar)
    draw.rectangle((x0, y0 + 20, x1, y0 + 34), fill=bar)
    for k, col in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        cx = x0 + 22 + k * 22
        draw.ellipse((cx - 7, y0 + 10, cx + 7, y0 + 24), fill=col)
    tw = draw.textlength(title, font=UI)
    draw.text(((x0 + x1 - tw) / 2, y0 + 7), title, font=UI, fill=(60, 60, 60) if light else (200, 200, 200))


_img_cache = {}


def viewer(img, path, cursor_row):
    if path not in _img_cache:
        im = Image.open(path).convert("RGB")
        s = min(1560 / im.width, 860 / im.height, 1.4)
        _img_cache[path] = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    im = _img_cache[path]
    wh = im.height + 34 + 24
    x0 = (W - im.width) // 2 - 16
    y0 = 70 if cursor_row > ROWS // 2 else H - 40 - wh  # keep the latest terminal lines visible
    x1 = x0 + im.width + 32; y1 = y0 + wh
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((x0 + 10, y0 + 14, x1 + 10, y1 + 14), radius=12, fill=(14, 14, 16))
    chrome(d, f"{os.path.basename(path)} — Image Viewer", x0, y0, x1, y1, light=True)
    bgcol = im.getpixel((2, 2))
    d.rounded_rectangle((x0, y1 - 24, x1, y1), radius=10, fill=bgcol)
    d.rectangle((x0, y0 + 34, x1, y1 - 12), fill=bgcol)
    img.paste(im, (x0 + 16, y0 + 34 + 12))


def render(scr, cursor_on, view):
    img = Image.new("RGB", (W, H), DESK)
    d = ImageDraw.Draw(img)
    chrome(d, "tinyrtl@rtx4090: ~/demo", WX0, WY0, WX1, WY1)
    top = scr.top()
    for vr in range(ROWS):
        r = top + vr
        if r >= len(scr.lines):
            break
        ln, y, c = scr.lines[r], TY + vr * LH, 0
        while c < len(ln):
            ch, fg, bold, dim = ln[c]
            j = c
            while j < len(ln) and ln[j][1:] == (fg, bold, dim):
                j += 1
            text = "".join(x[0] for x in ln[c:j])
            col = fg or FG
            if dim:
                col = tuple(int(v * 0.6 + b * 0.4) for v, b in zip(col, BG))
            if text.strip():
                d.text((TX + c * CW, y), text, font=FONTB if bold else FONT, fill=col)
            c = j
    if cursor_on:
        x, y = TX + scr.c * CW, TY + (scr.r - top) * LH
        d.rectangle((x, y + 2, x + CW - 1, y + LH - 2), fill=(200, 200, 200))
    if view:
        viewer(img, view, scr.r - top)
    return img


if os.path.isdir(a.frames):
    shutil.rmtree(a.frames)
os.makedirs(a.frames)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
scr = Screen()
end_t = max(EV[-1][0], max((v[0] + v[2] for v in VIEWS), default=0)) + 0.5
dt = 1.0 / a.fps
frames, ei, last_ev_t, prev_key, k = [], 0, -10.0, None, 0
while k * dt <= end_t:
    now = k * dt
    changed = False
    while ei < len(EV) and EV[ei][0] <= now:
        if EV[ei][2]:
            scr.write(EV[ei][2]); changed = True
        last_ev_t = EV[ei][0]; ei += 1
    view = next((v[1] for v in VIEWS if v[0] <= now < v[0] + v[2]), None)
    cursor_on = (now - last_ev_t) < 0.5 or int(now * 2) % 2 == 0
    key = (ei, cursor_on, view)
    if key != prev_key:
        p = os.path.join(a.frames, f"{len(frames):05d}.png")
        render(scr, cursor_on, view).save(p, compress_level=1)
        frames.append([p, now])
        prev_key = key
    k += 1
lst = os.path.join(a.frames, "list.txt")
with open(lst, "w") as f:
    for i, (p, t0) in enumerate(frames):
        t1 = frames[i + 1][1] if i + 1 < len(frames) else end_t
        f.write(f"file '{p}'\nduration {max(t1 - t0, dt):.4f}\n")
    f.write(f"file '{frames[-1][0]}'\n")
subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf",
                f"fps={a.fps},format=yuv420p", "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", a.out], check=True)
print(f"{len(frames)} distinct frames, {end_t:.1f} s -> {a.out}")
