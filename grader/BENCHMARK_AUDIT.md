# Benchmark audit — measured, not quoted

Everything here was produced by running the benchmarks on **this machine**
(Icarus Verilog 11.0, Yosys 0.65, no commercial simulator). Numbers quoted from
papers are labelled as such; everything else is ours.

The reason this document exists: a benchmark's *advertised* task count is not
its *usable* task count. Before trusting any pass-rate we measured the ceiling —
what score the benchmark's own golden reference achieves under our harness. Any
task whose shipped golden answer fails is a task no model can ever pass, and
leaving it in silently depresses every number and pollutes the failure taxonomy.

## Method

For each task, substitute the shipped reference design for the model's output
and run the shipped testbench:

```bash
# VerilogEval v2 — the upstream invocation, from Makefile.in:54
iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb -o sim \
         <candidate>.sv <task>_test.sv <task>_ref.sv
timeout 30 ./sim          # exit 124 == TIMEOUT
# PASS iff the log matches:  ^Mismatches: 0 in \d+ samples$
```

The reference declares `module RefModule`; the candidate must declare
`module TopModule`, so the golden check renames `RefModule` → `TopModule`.

## Results

### The ceiling depends on the simulator, and the default choice is wrong

Measured over all 156 goldens, per Icarus Verilog version:

| Simulator | spec-to-rtl | code-complete | Verdict |
|---|---|---|---|
| iverilog 11.0 (was installed) | 153/156 = 98.1% | 154/156 = 98.7% | usable, loses 2 tasks |
| **iverilog 12.0 (conda-forge)** | **155/156 = 99.4%** | **156/156 = 100%** | **use this** |
| iverilog 13.0 (conda-forge) | **0/156** | **0/156** | **do not upgrade** |

iverilog 13.0 fails *every* task at elaboration with

```
error: Unable to bind wire/reg/memory `tb_mismatch' in `tb'
```

because VerilogEval's testbenches forward-reference `tb_mismatch`, which iv13
no longer accepts. The newest simulator is the worst possible choice here, and
`conda install iverilog` gives you 13 if you do not pin.

| Benchmark | Split | Tasks | Golden passes (iv12) | Ceiling | Harness needs |
|---|---|---|---|---|---|
| VerilogEval v2 | spec-to-rtl | 156 | **155** | **99.4%** | iverilog only |
| VerilogEval v2 | code-complete-iccad2023 | 156 | **156** | **100%** | iverilog only |
| RTLLM v1.1 | — | 50 | **41** | **82.0%** | *official harness needs Synopsys VCS* |

Full 156-task golden sweep runs in **2.5 s** wall clock at 24-way parallelism
(~5-6 s serial, ~35 ms/task).

### Exactly one VerilogEval task is genuinely broken

| Task | Split | Cause |
|---|---|---|
| `Prob099_m2014_q6c` | spec-to-rtl only | Prompt and `_ref.sv` declare outputs `Y1`/`Y3`; `_test.sv` instantiates `.Y2()`/`.Y4()`. **Unpassable by construction, on every simulator.** |

`Prob151_review2015_fsm` and `Prob156_review2015_fancytimer` were **iverilog 11
limitations, not benchmark defects** — both pass cleanly under iverilog 12. An
earlier revision of this document called all three upstream bugs; that was wrong,
and it is the reason the simulator sweep above exists.

`Prob099` passes in code-complete because that split supplies `_ifc.txt`, which
carries the testbench's port names rather than the prompt's.

**Consequence:** on iverilog 12 the achievable maximum on spec-to-rtl is
155/156 = 99.4%. `benchmarks/loader.py` detects the iverilog major version at
load time and excludes the right set, so the usable task count is 155 on iv12
and 153 on iv11 without editing anything.

### RTLLM v1.1 is not usable out of the box

Two independent problems, both found by running it:

1. **The official harness requires Synopsys VCS.** Each task's `makefile` calls
   `vcs -sverilog +v2k -timescale=1ns/1ns`, and `auto_run.py` decides syntax
   success by testing for the existence of `simv`. There is no open-source path
   in the shipped harness.
2. **The goldens need renaming — but inconsistently.** They ship as
   `verified_<name>.v`, and **22 of 60 golden files declare `module
   verified_<name>` while 38 declare the bare `module <name>`**. The testbench
   always instantiates `<name>`. Compiling as-is fails on 33/50 tasks with
   `Unknown module type`; a blanket `verified_` strip fixes them because it is a
   no-op on the files that are already bare.

After porting to iverilog and renaming the modules, 41/50 goldens pass. The
remaining 9 (`asyn_fifo`, `clkgenerator`, `signal_generator`, `calendar`,
`freq_divbyeven`, `adder_pipe_64bit`, `multi_pipe_4bit`, `radix2_div`,
`ring_counter`) either use VCS-specific constructs or print no verdict string.

## Why this decides the benchmark choice

| | VerilogEval v2 spec-to-rtl | RTLLM v1.1 |
|---|---|---|
| Usable tasks | 155 | 41 |
| Ceiling on our stack (iverilog 12) | 99.4% | 82.0% |
| Official harness runs here | yes | **no** (VCS) |
| Verdict mechanism | exact regex on mismatch count | substring `"Pass"` |
| Module name | fixed `TopModule` | varies per task |
| NL spec per task | yes | yes (`design_description.txt`) |
| Structured feedback for a repair loop | mismatch **count** out of **N samples** | pass/fail only |
| License | MIT (NVIDIA) | MIT |

The mismatch *count* matters more than it looks. `Mismatches: 3 in 200 samples`
and `Mismatches: 200 in 200 samples` are very different repair problems — the
first is an edge case, the second is wrong logic — and VerilogEval gives us that
gradient for free while RTLLM gives a bit.

RTLLM's designs are genuinely larger and more realistic (FIFOs, a RISC-V ALU, a
PE), so it stays on the list as a **harder extension benchmark** once the loop
works. It is not a starting point: porting its harness is a day of work that
buys 41 tasks with a coarser signal.

## Verification cost (why this is not the bottleneck)

Measured over all 153 usable spec-to-rtl tasks through our own runner:

| | |
|---|---|
| Golden self-check | **155/155 pass**, 2.5 s total (24 threads) |
| Mean compile time | **4 ms** |
| Mean simulation time | **34 ms** |
| Slowest single simulation | 2.39 s |

A full verification round trip costs ~38 ms. One LLM generation costs seconds.
**Verification is ~0.5% of the loop's wall clock**, so the repair loop can be
run aggressively without worrying about tool cost, and the experiment's runtime
is entirely a function of model throughput.
