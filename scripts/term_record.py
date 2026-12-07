#!/usr/bin/env python
"""Record the terminal demo: every command really runs in a pseudo-terminal, and its output is saved with real
timestamps as an asciinema v2 cast. Typing is simulated (keystrokes at a human pace); command run time is real.

Image-viewer steps (`xdg-open file.png`) are not executed (the server has no display); they are stored in the
cast header as `x_views` so term_render.py can show the file in a viewer window.

  python tinyrtl/scripts/term_record.py -o tinyrtl/results/demo/terminal.cast
"""
from __future__ import annotations

import argparse, codecs, fcntl, json, os, pty, random, select, struct, subprocess, termios, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.normpath(os.path.join(HERE, "../demo"))
ap = argparse.ArgumentParser()
ap.add_argument("-o", "--out", default=os.path.join(HERE, "../results/demo/terminal.cast"))
ap.add_argument("--cols", type=int, default=140)
ap.add_argument("--rows", type=int, default=38)
a = ap.parse_args()

PROMPT = "\x1b[1;32mtinyrtl@rtx4090\x1b[0m:\x1b[1;34m~/demo\x1b[0m$ "
ENV = {"PATH": ":".join([f"{DEMO}/bin", os.path.expanduser("~/.conda/envs/yosys_eq/bin"),
                         os.path.expanduser("~/.conda/envs/rtlagent/bin"), "/usr/local/bin", "/usr/bin", "/bin"]),
       "HOME": os.environ["HOME"], "TERM": "xterm-256color", "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1"}

# (kind, text, seconds to leave the result on screen)
SCRIPT = [
    ("cmd", "clear", 0.6),
    ("cmd", "# both models are served from one RTX 4090", 0.2),
    ("cmd", "nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv", 3.0),
    ("cmd", "# 1) the input: a plain-English hardware spec", 0.2),
    ("cmd", "cat spec.txt", 6.0),
    ("cmd", "clear", 0.3),
    ("cmd", "# 2) TinyRTL writes the Verilog (1.5B model, 14B only when unsure)", 0.2),
    ("cmd", "tinyrtl spec.txt -o out", 10.0),
    ("cmd", "cat out/TopModule.sv", 5.0),
    ("cmd", "clear", 0.3),
    ("cmd", "# 3) synthesize the generated Verilog into hardware with Yosys", 0.2),
    ("cmd", 'yosys -Q -T -p "read_verilog -sv out/TopModule.sv; synth -top TopModule; stat"', 8.0),
    ("cmd", "# draw the synthesized circuit", 0.2),
    ("cmd", 'yosys -q -p "read_verilog -sv out/TopModule.sv; prep -top TopModule; show -format dot -prefix out/schematic"', 0.3),
    ("cmd", "dot -Tpng -Gdpi=200 out/schematic.dot -o out/schematic.png", 0.3),
    ("view", "out/schematic.png", 8.0),
    ("cmd", "clear", 0.3),
    ("cmd", "# 4) simulate it against the benchmark testbench (the agent never saw this)", 0.2),
    ("cmd", "iverilog -g2012 -s tb -o out/sim out/TopModule.sv tb/testbench.sv tb/reference.sv", 0.3),
    ("cmd", "(cd out && vvp sim)", 4.0),
    ("cmd", "# waveform: Q_dut = our design, Q_ref = the reference answer", 0.2),
    ("cmd", "wave out/wave.vcd", 0.5),
    ("view", "out/wave.png", 8.0),
]

rng = random.Random(7)
events, views = [], []
t = 0.0


def emit(data):
    events.append([round(t, 4), "o", data])


def type_line(text, cps):
    global t
    for ch in text:
        emit(ch)
        t += rng.uniform(0.6, 1.4) / cps
    t += 0.35


def run(cmd):
    """Run cmd in a pty sized like the rendered terminal; record its output at real time offsets."""
    global t
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", a.rows, a.cols, 0, 0))
    start, base = time.time(), t
    p = subprocess.Popen(["bash", "--noprofile", "--norc", "-c", cmd], stdin=slave, stdout=slave, stderr=slave,
                         cwd=DEMO, env=ENV, close_fds=True)
    os.close(slave)
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    while True:
        r, _, _ = select.select([master], [], [], 0.05)
        if r:
            try:
                data = os.read(master, 65536)
            except OSError:
                data = b""
            if not data:
                break
            t = base + (time.time() - start)
            emit(dec.decode(data))
        elif p.poll() is not None:
            # drain whatever is left
            try:
                while select.select([master], [], [], 0.05)[0]:
                    data = os.read(master, 65536)
                    if not data:
                        break
                    t = base + (time.time() - start)
                    emit(dec.decode(data))
            except OSError:
                pass
            break
    p.wait()
    os.close(master)
    t = base + (time.time() - start)
    return p.returncode


emit(PROMPT)
t += 1.0
for kind, text, hold in SCRIPT:
    if kind == "cmd":
        type_line(text, 45 if text.startswith("#") else 28)
        emit("\r\n")
        rc = run(text) if not text.startswith("#") else 0
        if rc not in (0, None):
            print(f"warning: `{text}` exited with {rc}")
        emit(PROMPT)
        t += hold
    else:  # image viewer window
        type_line(f"xdg-open {text}", 28)
        emit("\r\n")
        t += 0.6
        views.append([round(t, 4), os.path.join(DEMO, text), hold])
        t += hold
        emit(PROMPT)
        t += 0.8
t += 1.5
emit("")

os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    f.write(json.dumps({"version": 2, "width": a.cols, "height": a.rows, "timestamp": int(time.time()),
                        "title": "TinyRTL terminal demo", "x_views": views}) + "\n")
    for e in events:
        f.write(json.dumps(e) + "\n")
print(f"{len(events)} events, {t:.1f} s -> {a.out}")
