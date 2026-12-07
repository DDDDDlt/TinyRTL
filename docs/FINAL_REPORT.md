# Fast and Accurate RTL Generation and Repair with Small Models on One GPU

Liangtao Dai — CS 6501 AI Systems, Fall 2026, Theme 4 (Tiny Models, Specialized Intelligence)

## 1. Question

An RTL agent runs a loop: read a spec, write Verilog, compile, check, decide what to do next, repair, simulate. Most
steps in that loop are narrow and repetitive. The proposal asked which of them a 0.5–1.7B model can take over, on a
single RTX 4090 (24 GB), and what that buys over using a larger model throughout.

During the project the question grew a systems half: once several models share one GPU, *how the loop is split into
models* (how many, which roles, how much memory each gets) changes both accuracy and throughput, and training choices
change system load. The final question is therefore a co-design one:

> For a fixed GPU budget, which decomposition of the RTL loop into models, and which policies for sampling, escalation
> and selection, give the best accuracy per unit time?

All numbers are measured on one RTX 4090. Benchmarks: VerilogEval v2 spec-to-rtl (155 tasks whose golden reference
passes under Icarus 12; development set) and RTLLM (43 tasks; held-out). Metric: pass rate from the benchmark
testbench. No commercial API; all models are open weights.

## 2. Building blocks

**Grader.** Icarus Verilog 12 is pinned (v13 fails every VerilogEval golden). Pass means the testbench reports zero
mismatches.

**A formal equivalence checker, used everywhere a testbench is not available.** Yosys builds a miter of two designs and
a SAT solver searches for an input sequence (up to 20 cycles from all-zero state) on which their outputs differ. On
1,550 VerilogEval samples it agrees with the testbench on 98.9% of decided cases (4.5% undecided). It is used to
(a) keep only correct teacher answers, (b) compute the RL reward, and (c) measure agreement among samples at test time.
`cex.py` also extracts the distinguishing input sequence itself.

**Small model.** Qwen2.5-Coder-1.5B-Instruct, trained in three steps:

| model | method | VerilogEval pass@1 | RTLLM pass@1 |
|---|---|---|---|
| base | zero-shot | 11.9 | 14.0 |
| distill_c15 | SFT on 11,589 gpt-oss-20b answers kept only if formally equivalent to the reference | 37.7 | 34.9 |
| grpo2_c15 | + GRPO (LoRA r=64, vLLM rollouts, reward 1.0 equivalent / 0.1 compiles, 19.2K rollouts) | **38.3** | **43.7** |
| Qwen2.5-Coder-14B-AWQ | zero-shot, used as the big model | 39.2 | 54.0 |

The 1.5B model matches the 14B on VerilogEval and trails it by 10 points on RTLLM.

Two findings from this stage carry over to the rest of the project. First, *spec style* mattered more than verification
of the training data: identical answers with the original instruction text beat the rewritten specs by 8.5 points, and
verified vs unverified data at matched size made no difference. Second, test-time training on self-consistent pseudo
labels (39.4) did not beat simple majority voting (40.0): it sharpens toward whatever the model already agrees on.

## 3. The loop and where its time goes

Baseline loop (three vLLM engines on one card): the generator writes 5 samples, they are compiled and clustered by formal
equivalence, the 14B is called if fewer than 60% agree, a repair model fixes compile errors (up to 3 rounds, compiler
messages only), and the result is simulated. `loop_profile.py` times every stage and samples GPU utilization.

| concurrency | tasks/min | pass | GPU utilization |
|---|---|---|---|
| 1 | 19.1 | 41.3 | 68% |
| 32 | 105.2 | 40.0 | 96% |

Sequentially, generation takes 37% of the time, formal clustering 24%, the 14B 22%, repair 14%. Ten tasks (6%) take
half the time, almost all in formal checks of wide designs. Once tasks are batched, the GPU is the bottleneck.

## 4. Sharing one GPU among the loop's models

**LoRA sharing.** I extracted gen and repair LoRA adapters from the fully fine-tuned models by truncated SVD of the
weight deltas; at rank 256 accuracy is unchanged (38.5 vs 38.3; repair 32.3 vs 32.3). Serving both as adapters on one
base frees memory (the 14B's KV cache grows 4x), but it is *slower*: 74.6 tasks/min vs 105.2, because the small generator
carries most of the traffic and every one of its tokens now pays the LoRA cost. Making the hot model the base and only
repair an adapter recovers part of it (83.4). Lesson: with a skewed workload, the free memory is worth less than keeping
the hot path plain.

**One multi-task model.** Fine-tuning the generator on its own repair data plus generation data gives one model for both
roles with no adapter at all. Generation barely drops on VerilogEval (37.5), but answers get 33% longer and the
samples agree less, so the loop escalates more (18% -> 26%) and gets slower (92 tasks/min). The serving layout was fine;
the training change moved the system load.

**System-aware RL.** A short GRPO run on the multi-task model with a length penalty in the reward (−0.2·tokens/1024,
0 for answers that hit the cap) and 25% repair prompts brings length and escalation back (176 tokens, 18%):

| loop (24 GB, 32 tasks in flight) | engines | tasks/min | VerilogEval pass |
|---|---|---|---|
| baseline: generator + repair model + 14B | 3 | 105.2 | 40.0 |
| multi-task model + 14B | 2 | 92.1 | 41.9 |
| multi-task model after length-penalized RL + 14B | 2 | **131.6–137.8** | 38.7–39.4 |

Same two-engine layout, −12% before the RL step, +25–30% after it. The difference comes entirely from the training
objective. Section 7 shows the cost of this model on held-out data.

## 5. Selection is the bottleneck, and a fast judge fixes part of it

Spending the saved time on more samples or more escalation did not raise accuracy (39–42% at every setting). An offline
study on cached samples shows why:

| how the loop picks its final design | VerilogEval pass |
|---|---|
| the first small-model sample | 37.4 |
| the largest equivalence cluster (majority vote) | 36.1 |
| some candidate among 5 small + 1 14B samples is correct (oracle) | **52.3** |

Majority voting is worse than taking the first sample, because the small model is often wrong in a consistent way. The
right answer is frequently already in the pool; the loop just does not pick it.

**Judging.** The representatives of the top-3 clusters are compared pairwise by a judge model, in both A/B orders (a pair
counts only if both orders agree).

| judge input (14B judge) | pairs judged consistently | of those, correct |
|---|---|---|
| spec + counterexample table from the model checker | 29 / 48 | 59% |
| spec + both designs' code | 28 / 54 | **86%** |
| spec + code + counterexample | 15 / 48 | 73% |

The counterexample idea from the proposal did not work as a judging signal: the model checker finds a distinguishing
input for 86% of differing pairs, but the 14B reasons poorly over bit-level cycle tables, and adding the table to the
code makes it worse. The 1.5B models cannot judge at all (they answer by position: 1 consistent pair out of 54), so
the roles split cleanly: small models generate, the 14B judges.

**Making the judge cheap.** With reasoning (up to 768 tokens per call, 6 calls per escalated task) the judge took half
the loop's time (44.5% pass at 50.6 tasks/min). Asking for the answer letter only cuts judge tokens 100x, loses little
offline (45.8 -> 43.9), and is more order-consistent. Online:

| loop v2: 14B adds 2 samples, votes x2, judges top clusters | tasks/min | VerilogEval pass |
|---|---|---|
| reasoning judge | 50.6 | 44.5 |
| answer-only judge, multi-task small model | 101.2 | 43.9 |
| answer-only judge, grpo2 small model | 104.5 | 43.2 |
| (baseline, no judge) | 105.2 | 40.0 |

At the baseline's throughput, v2 is 3–4 points more accurate on VerilogEval.

## 6. Smaller memory budgets

Same loop, with memory fractions set to emulate smaller cards (measured peaks in `results/tables/pareto.md`):

| budget | models | best accuracy config | best throughput config |
|---|---|---|---|
| 24 GB | small + 14B | 43.9 at 101 tasks/min | 41.3 at 126 (grpo2, no judge) |
| 16 GB | small + 14B | 43.2 at 86 | 40.0 at 94 (grpo2), 38.7 at 124 (multi-task) |
| 12 GB | small + 7B | 39.4 at 121 | 38.1 at 131 |
| 4.5 GB | small only | 37.4 at 164 | |

The three-engine baseline cannot start at 16 GB; with a single small engine the full v2 loop fits and keeps its accuracy.
At 12 GB the 14B no longer fits; a 7B can generate and judge but the judge gain disappears, so judging needs the larger
model. An fp8 KV cache, tried first to save memory, broke the 1.5B model (escalation 91%): Qwen2.5's large key outliers
do not survive unscaled fp8.

![accuracy vs throughput](../results/figures/fig6_pareto.png)

## 7. Held-out check on RTLLM

| loop (24 GB) | VerilogEval pass / tasks/min | RTLLM pass |
|---|---|---|
| baseline: grpo2 + repair model + 14B | 40.0 / 105.2 | **51.2** |
| grpo2 + 14B | 41.3 / **125.6** | 48.8 |
| grpo2 + 14B, fast judge | 43.2 / 104.5 | 48.8 |
| multi-task RL model + 14B | 38.7 / 137.8 | 39.5 |
| multi-task RL model + 14B, fast judge | **43.9** / 101.2 | 39.5 |

Two of the development-set conclusions do not survive:

- **The multi-task model loses 5 RTLLM tasks.** It is confidently wrong where grpo2 was right (on multi_booth_8bit and
  signal_generator grpo2 passes 5/5; the multi-task model passes 0/5 with all five samples equivalent), so agreement
  stops working as a confidence signal and the loop never escalates. VerilogEval did not show this.
- **The judge's gain does not transfer** (48.8 with and without it).

What holds: **one small engine (grpo2) plus the 14B** beats the baseline on VerilogEval on both axes, stays within one
RTLLM task of it, frees the repair model's memory, and is the configuration that still runs at 16 GB. The repair model
is rarely triggered once the generator compiles 94% of the time.

## 8. Conclusions

1. A 1.5B model distilled from verified teacher answers and tuned with a formal-equivalence reward matches a 14B model
   on VerilogEval and reaches 81% of it on RTLLM.
2. In a multi-model loop on one GPU, the hot path decides throughput. Sharing memory through LoRA adapters made the loop
   slower; dropping a model altogether made it faster.
3. Training objectives are system parameters: output length and sample agreement set how often the expensive model runs.
   A length penalty in the RL reward turned a 12% slowdown into a 25–30% speedup with no serving change.
4. The loop's accuracy is limited by selection, not generation (36% chosen vs 52% available). A 14B code judge recovers
   part of the gap on VerilogEval, and asking it for a one-token answer makes it affordable. Counterexample tables
   were not a useful judging signal for these models, and small models cannot judge.
5. Gains measured on one benchmark need a held-out check: the multi-task model and the judge looked best on VerilogEval
   and did not hold on RTLLM. Agreement-based confidence is only as good as the model's calibration.

**Recommended configuration:** grpo2 + 14B on 24 GB or 16 GB, escalation at 60% agreement; add the answer-only judge
when VerilogEval-style tasks dominate and throughput can drop to ~100 tasks/min.

## 9. Limitations and next steps

- Small test sets: one VerilogEval task is 0.65 points, one RTLLM task 2.3 points; loop numbers are single runs.
- The formal checker is bounded (20 cycles from zero state); "equivalent" can be wrong for deep sequential bugs.
- Memory budgets are emulated on a 24 GB card with vLLM memory fractions, not run on real 16/12 GB GPUs.
- Next: make the multi-task model keep its calibration (mix generation-only RL prompts from harder specs, or calibrate
  escalation on a held-out split); use counterexamples for *repair* rather than judging; give the 14B judge a short
  simulation trace instead of a full table; replace the unanimous-agreement test with a calibrated confidence.

Reproduction steps, scripts and every intermediate result: [README.md](../README.md), [RESULTS.md](RESULTS.md).
