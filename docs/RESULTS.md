# TinyRTL — first results (2026-09-23)

VerilogEval v2 spec-to-rtl, 155 tasks with a passing golden reference, Icarus 12, n=5 samples at T=0.2.
SFT: 3 epochs, full fine-tuning (8-bit AdamW at 1.5B), answer-only loss, one RTX 4090.

## Generation (SFT)

| model | data | pass@1 | pass@5 | compiles | train min |
|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | zero-shot | 3.5 | 5.8 | 22.6 | - |
| Qwen2.5-Coder-0.5B | VeriThoughts verified (9.3K) | 16.4 | 23.9 | 69.7 | 12.8 |
| Qwen2.5-Coder-0.5B | RTLCoder, syntax-only (9.3K) | 21.5 | 25.2 | 82.2 | 15.5 |
| Qwen3-0.6B | zero-shot | 0.0 | 0.0 | 9.0 | - |
| Qwen3-0.6B | VeriThoughts verified | 19.6 | 25.2 | 78.2 | 25.2 |
| Qwen2.5-Coder-1.5B | zero-shot | 11.9 | 20.0 | 59.6 | - |
| Qwen2.5-Coder-1.5B | VeriThoughts verified | 27.0 | 36.1 | 84.5 | 36.4 |
| Qwen2.5-Coder-1.5B | RTLCoder, syntax-only | **32.3** | 37.4 | 90.5 | 43.3 |
| Qwen2.5-Coder-14B-AWQ | zero-shot (reference) | 39.2 | 43.2 | 81.7 | - |

Q1 (data quality vs quantity) came out opposite to the hypothesis: at equal size, syntax-only RTLCoder beats
formally verified VeriThoughts at both 0.5B and 1.5B. The two sets share ~9K solutions verbatim; they differ mainly
in the spec text (VeriThoughts rewrote the specs). Not yet explained — open question.

Bug found on the way: transformers 5.x writes `rope_parameters` instead of `rope_theta`; vLLM 0.8.5 then silently
uses rope_theta=10000 and output degrades. vt_c05/rc_c05 were first scored with the broken config (9.9 / 12.4) and
re-scored after the fix (above). train_sft.py now writes the base model's config.json.

## Routing (tiny first, escalate to 14B), results/cascade_rc_c15_qwen14b.json

Tiny = rc_c15. Confidence = largest cluster of mutually equivalent (formal check) compiling samples / 5. No testbench.

| policy | escalated to 14B | pass (single answer) |
|---|---|---|
| tiny, first sample | 0% | 30.3 |
| tiny, majority cluster | 0% | 33.5 |
| escalate if conf < 0.6 | 28% | 40.0 (random routing at same rate: 32.9) |
| escalate if conf < 0.8 | 45% | 41.9 (random: 34.4) |
| 14B only | 100% | 39.4 |

## Repair (compile errors only as feedback, up to 3 rounds), results/repair_*.json

| generator + repairer | pass before | pass after | compile-fail after | repair calls |
|---|---|---|---|---|
| 1.5B + 1.5B (self) | 30.3 | 30.3 | 7.7% | 43 |
| 1.5B + 14B | 30.3 | 32.9 | 2.6% | 27 |
| 14B + 14B (self) | 39.4 | 43.2 | 7.1% | 53 |

# Round 2 (2026-09-24)

## Teacher
gpt-oss-20b (MXFP4, vLLM 0.11, reasoning effort low) in our harness: pass@1 64.8, pass@5 75.5, compiles 94.2.
775 samples in 2.6 min on the 4090. On 28,171 training specs it produced 12,531 answers formally equivalent
to the reference; 11,589 of them (CodeV-R1 RL pool excluded) form the distillation set.

## Distillation (Qwen2.5-Coder-1.5B, 3 epochs)
| data | pass@1 | pass@5 | compiles |
|---|---|---|---|
| RTLCoder syntax-only (rc_c15) | 32.3 | 37.4 | 90.5 |
| gpt-oss-20b answers verified equivalent to reference (distill_c15) | **37.7** | **44.5** | 90.7 |
| 14B reference | 39.2 | 43.2 | 81.7 |

## Q1 diagnosis (0.5B, 3 epochs): spec style matters, verification does not
| arm | n | pass@1 | pass@5 | compiles |
|---|---|---|---|---|
| shared code, VeriThoughts-rewritten spec | 4,858 | 11.2 | 16.8 | 67.2 |
| shared code, original RTLCoder instruction | 4,858 | **19.7** | 23.2 | 78.6 |
| VeriThoughts verified, length-matched | 5,146 | 11.6 | 20.6 | 68.1 |
| VeriThoughts unverified, length-matched | 5,146 | 12.0 | 19.4 | 82.3 |
Identical answers, different spec text: +8.5 pts. Verified vs unverified at matched length: no difference.
VeriThoughts' check (does the spec reproduce the reference?) does not predict usefulness for VerilogEval.
Also: vt_val loss ranks these arms backwards (it is VeriThoughts-style text) — do not select models on it.

## Repair model (rc_c15 fine-tuned on 2,920 of its own compile failures + 2,920 generation examples)
| generator + repairer | pass before | pass after | calls |
|---|---|---|---|
| rc_c15 + rc_c15 (untrained for repair) | 30.3 | 30.3 | 43 |
| rc_c15 + repair_c15 (1.5B, repair-trained) | 30.3 | **32.3** | 29 |
| rc_c15 + 14B | 30.3 | 32.9 | 27 |
| repair_c15 + itself | 31.6 | 32.3 | 17 |
repair_c15 as a generator: pass@1 31.0 (rc_c15: 32.3), i.e. little forgetting.

## Routing with the distilled tiny model (cascade_distill_c15_qwen14b.json)
| policy | escalated | pass |
|---|---|---|
| tiny majority cluster | 0% | 38.7 |
| escalate if conf < 0.4 | 5% | **40.0** (random: 38.2) |
| escalate if conf < 0.8 | 41% | 42.6 (random: 38.7) |
| escalate if conf < 1.0 | 49% | 43.9 (random: 38.9) |
| 14B only | 100% | 39.4 |

## GRPO (from distill_c15, 75 steps x 8 prompts x 8 samples, formal-equivalence reward, 2.8 h)
| | VerilogEval pass@1 | pass@5 | compiles | CodeV-R1 val (greedy, equivalent) |
|---|---|---|---|---|
| distill_c15 (start) | 37.7 | 44.5 | 90.7 | 13% |
| grpo_c15 | 36.8 | 41.9 | 91.5 | 15% (step 50) |
No reliable gain at this scale (~4.8K rollouts; HF generation is the bottleneck, ~2.3 min/step).

## RTLLM held-out test (run once; 43 tasks whose golden passes under Icarus 12; n=5, T=0.2)
| model | params | RTLLM pass@1 | pass@5 | compiles | VerilogEval pass@1 |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B zero-shot | 1.5B | 14.0 | 20.9 | 57.2 | 11.9 |
| rc_c15 (SFT, RTLCoder) | 1.5B | **38.6** | **51.2** | 86.5 | 32.3 |
| distill_c15 (SFT, gpt-oss verified) | 1.5B | 34.9 | 39.5 | 83.3 | **37.7** |
| grpo_c15 | 1.5B | 36.3 | 44.2 | 84.2 | 36.8 |
| Qwen2.5-Coder-14B-AWQ | 14B | 54.0 | 60.5 | 88.4 | 39.2 |
| gpt-oss-20b (teacher, effort low) | 21B | 67.4 | 83.7 | 94.9 | 64.8 |
SFT gains transfer (14 -> 35-39). The ranking among the tuned 1.5B models flips between benchmarks (43 tasks:
3.7 pts is ~1.6 tasks, within noise). The gap to 14B is much larger on RTLLM (~15 pts) than on VerilogEval (~1.5).

## Routing on RTLLM (held-out; per-sample rerun reproduces pass@1 within 0.4 pts)
| tiny | policy | escalated | pass | random routing, same rate |
|---|---|---|---|---|
| distill_c15 | majority cluster, no escalation | 0% | 37.2 | - |
| distill_c15 | escalate if conf < 0.2 | 12% | 44.2 | 36.9 |
| distill_c15 | escalate if conf < 0.4 | 26% | 46.5 | 39.5 |
| distill_c15 | escalate if conf < 0.8 | 53% | 48.8 | 45.3 |
| rc_c15 | majority cluster, no escalation | 0% | 41.9 | - |
| rc_c15 | escalate if conf < 0.6 | 37% | 48.8 | 44.6 |
| rc_c15 | escalate if conf < 1.0 | 58% | 48.8 | 47.2 |
| - | 14B only | 100% | 53.5 | - |
The confidence signal still beats random routing by 3-7 pts, but on RTLLM the cascade does not reach the 14B:
unanimous tiny samples are right only 10/16 (distill) and 11/18 (rc) times — the tiny model is confidently wrong
on harder designs. On VerilogEval the same cascade beats the 14B at 5% escalation.

## GRPO v2 (vLLM rollouts in-process, LoRA r=64 on frozen bf16 base, lr 1e-5; 150 steps x 16 prompts x 8 = 19.2K rollouts, 2.6 h)
Why LoRA: full fp32 fine-tuning (~14 GB) + the vLLM engine (~6 GB) + padded-attention backward peaks do not fit 24 GB.
micro-batch 1 (no padding); reward checks capped at 15 s. So v2 differs from v1 in method, lr and scale, not scale alone.
| model | VerilogEval pass@1 | pass@5 | compiles | RTLLM pass@1 | RTLLM pass@5 | CodeV-R1 val |
|---|---|---|---|---|---|---|
| distill_c15 (start) | 37.7 | 44.5 | 90.7 | 34.9 / 35.3 (rerun) | 39.5 / 44.2 | 14% |
| grpo_c15 (v1, full FT, 4.8K rollouts) | 36.8 | 41.9 | 91.5 | 36.3 | 44.2 | 15% |
| grpo2_c15 (v2, LoRA, 19.2K rollouts) | **38.3** | 40.6 | **94.1** | **43.7** | 48.8 | 16% |
v2 is the best 1.5B on RTLLM (+8.4 pts over its start, ~3.6 of 43 tasks; rc_c15 38.6) and compiles most often,
while pass@5 drops on VerilogEval (less sample diversity, typical of RL). Validation on the RL pool stayed flat
(12-16%), so the RTLLM gain is not yet confirmed by an independent signal. RTLLM was used for this model once.

## Test-time training (TTT), VerilogEval v2, base = grpo2_c15

`scripts/ttt.py`: per task, 16 samples at T=0.8, cluster compiled samples by formal equivalence, fine-tune a
LoRA (r=16, lr 1e-4, 4 steps) on the largest cluster (if >= 2 agree), then n=5 at T=0.2. No testbench or
reference is used before grading. Hyperparameters were set once and not tuned.

| | pass@1 |
|---|---|
| base (same engine/seed) | 38.6 |
| majority vote over 16 samples (no training) | 40.0 |
| TTT per task | 39.4 |
| TTT global (one LoRA on all pseudo-labels) | 39.5 |

144/155 tasks got a pseudo-label; it was correct on 62 and wrong on 82. TTT sharpens toward the label
(correct-label tasks 92.6 -> 98.4, wrong-label tasks 2.9 -> 0.0), so it is a softer form of majority voting
and does not beat it. It cannot help tasks the model never solves. Wall time: ~13 min per run on the 4090.

## Systems profiling of the full loop (VerilogEval v2, 155 tasks, one RTX 4090)

`scripts/serve_loop.sh` serves gen (grpo2_c15), repair (repair_c15) and the 14B AWQ as three vLLM 0.8.5
servers on one card (23.2 GB used; the 14B gets only 6.7K tokens of KV cache). `scripts/loop_profile.py`
runs gen x5 -> compile -> formal clustering -> 14B if conf < 0.6 -> compile-error repair (<= 3) -> sim,
timing every stage and sampling GPU utilization every 100 ms.

| concurrency | pass | tasks/min | latency p50 / p90 / max (s) | GPU util mean | GPU busy |
|---|---|---|---|---|---|
| 1 (sequential agent) | 41.3 | 19.1 | 0.8 / 8.6 / 70.6 | 68% | 75% |
| 8 | 40.0 | 71.1 | 1.5 / 15.0 / 72.3 | 92% | 96% |
| 32 | 40.0 | 105.2 | 4.4 / 26.1 / 69.9 | 96% | 99.7% |

Sequential time by stage: gen 37%, formal clustering 24%, 14B 22%, repair 14%, sim 2%, compile 0.2%.
- Tail dominates: 10 tasks (6%) take 51% of the time. Six clustering calls (conwaylife, rule90, rule110,
  mux256to1v: wide state/inputs) take 108 of the 119 s spent clustering; median clustering is 0.02 s.
- One 14B call (1 sample) averages 3.8 s, vs 1.2 s for 5 small-model samples.
- Escalation 18% at tau=0.6; the loop scores 40-41% vs 38.6% for the small model alone.
- Batching tasks gives 5.5x throughput at the cost of per-task latency; GPU is the bottleneck once batched.

## Sharing one GPU among the loop's models (VerilogEval v2, 155 tasks, RTX 4090 24 GB)

LoRA adapters are extracted from the fully fine-tuned models by truncated SVD of the weight delta
(`scripts/extract_lora.py`; norms/bias/embedding deltas dropped). Accuracy is unchanged at rank 256:

| adapter | full model | r128 | r256 |
|---|---|---|---|
| gen on base (VerilogEval pass@1) | 38.3 | 37.7 | 38.5 |
| repair on base (pass after repair) | 32.3 | 31.6 | 32.3 |
| repair on gen model (pass after repair) | 32.3 | - | 32.3 |

Serving setups (all on one card; `scripts/serve_loop.sh start | start-lora | start-genbase`):

| setup | 14B KV cache | tasks/min c=1 | c=8 | c=32 | pass (c=1/8/32) |
|---|---|---|---|---|---|
| separate: gen, repair, 14B servers | 6.7K tok | 19.1 | 71.1 | 105.2 | 41.3 / 40.0 / 40.0 |
| shared base + gen LoRA + repair LoRA | 26.2K tok | 14.7 | 62.1 | 74.6 | 40.6 / 40.0 / 40.0 |
| gen as base + repair LoRA (traffic-aware) | ~27K tok | 17.9 | 61.3 | 83.4 | 41.9 / 41.3 / 40.6 |

- Sharing frees memory (14B KV x4) but the 14B was not the bottleneck at these loads: the small generator
  carries most of the work, so putting a rank-256 LoRA on its path costs 23-29% throughput.
- Making the hot model the base removes most of that cost (c=32: 75 -> 83 tasks/min) but separate engines
  are still faster on a 24 GB card. Remaining overhead: LoRA-enabled engine and mixed batches with repair.
- 16 GB budget (fractions summing to 0.667): separate servers cannot fit (>= 19 GB needed); the shared setup
  also failed at default settings (14B 9.4 GB weights + gen side >= 5 GB). Next: fp8 KV cache, lower rank.

## One multi-task model instead of specialists (joint_c15)

grpo2_c15 fine-tuned on 2,920 compile-repair examples + 2,920 of its own distillation examples
(`data/joint_mix.jsonl`, `scripts/queue_joint.sh`; SFT lr 5e-6, 2 epochs, 8-bit AdamW, 24 min). One 1.5B model then
serves both the gen and repair roles (`serve_loop.sh start-joint`, no LoRA).

Accuracy:

| | grpo2_c15 (gen specialist) | repair_c15 (repair specialist) | joint_c15 |
|---|---|---|---|
| VerilogEval pass@1 / pass@5 | 38.3 / - | 31.0 / 36.1 | 37.5 / 40.0 |
| RTLLM pass@1 / pass@5 | 43.7 / 48.8 | - | 38.1 / 48.8 |
| repair rc_c15's sample 0 (30.3 before) | - | 32.3 (3.2% still not compiling) | 31.6 (3.2%) |
| mean output tokens / hit 1400 cap | 172 / 0.6% | - | 228 / 2.3% |

Full loop (gen + formal clustering + 14B on escalation + repair), tasks/min:

| setup | c=1 | c=8 | c=32 | pass (c=1/8/32) | escalated (c=32) |
|---|---|---|---|---|---|
| separate gen + repair + 14B | 19.1 | 71.1 | 105.2 | 41.3 / 40.0 / 40.0 | 18% |
| shared base + 2 LoRA | 14.7 | 62.1 | 74.6 | 40.6 / 40.0 / 40.0 | 17% |
| gen base + repair LoRA | 17.9 | 61.3 | 83.4 | 41.9 / 41.3 / 40.6 | 19% |
| joint model + 14B (2 engines) | 15.6 | 61.7 | 92.1 | 40.0 / 42.6 / 41.9 | 26% |

- Multi-task training nearly keeps generation on VerilogEval (-0.8) and repair (-0.7), but costs 5.6 points of
  RTLLM pass@1 (pass@5 unchanged), so it is less reliable per sample on the harder set.
- Systems side: the joint model is the fastest single-small-engine setup (92 vs 75/83 tasks/min at c=32) and frees
  the same memory as LoRA sharing (14B KV 27K tokens), but is still behind separate servers (105).
- The gap is caused by the training change, not by serving: outputs are 33% longer (more cap hits) and its 5 samples
  agree less, so escalation to the 14B rises 18% -> 26%. Training choices move system load; an objective that
  also penalizes length/disagreement (or a short re-RL step on the joint model) is the next thing to try.

## System-aware RL on the joint model (jrl_c15)

100 GRPO steps on joint_c15 (`scripts/queue_joint_rl.sh`, 75 min): reward 1.0 equivalent / 0.1 compiles, minus
0.2 * tokens/1024, and 0 for answers that hit the cap; 25% of prompts are compile-repair prompts (1,283 that fit
1,024 prompt tokens) scored by equivalence to the reference. Groups whose samples agree on correctness get zero
advantage, so length alone is never amplified by the group normalization (`train_grpo_vllm.py --len-penalty
--repair-data`). Training samples: length 305 -> 248 tokens, cap hits 2.1% -> 0.6%, RL val 17% -> 18%.

| | grpo2_c15 | joint_c15 | jrl_c15 |
|---|---|---|---|
| VerilogEval pass@1 / pass@5 | 38.3 / - | 37.5 / 40.0 | 36.0 / 39.4 |
| RTLLM pass@1 / pass@5 | 43.7 / 48.8 | 38.1 / 48.8 | 40.9 / 48.8 |
| repair rc_c15 sample 0 (30.3 before) | - | 31.6 | 31.6 (2.6% not compiling) |
| mean output tokens / cap hits | 172 / 0.6% | 228 / 2.3% | 176 / 0.8% |

Full loop, tasks/min (pass %, escalation at c=32):

| setup | c=1 | c=8 | c=32 | pass (c=1/8/32) | escalated |
|---|---|---|---|---|---|
| separate gen + repair + 14B (3 engines) | 19.1 | 71.1 | 105.2 | 41.3 / 40.0 / 40.0 | 18% |
| joint_c15 + 14B (2 engines) | 15.6 | 61.7 | 92.1 | 40.0 / 42.6 / 41.9 | 26% |
| **jrl_c15 + 14B (2 engines)** | **23.9** | 71.0 | **131.6** | 40.6 / 40.6 / 39.4 | 18% |

- vs three separate engines: +25% throughput at c=1 and c=32, same at c=8, one fewer model in memory
  (14B KV 27K vs 6.7K tokens), loop accuracy within ~1 point. Worst-case task latency at c=1: 70.6 s -> 20.2 s.
- Sequential time (c=1, 155 tasks): 487 s -> 390 s. Repair 68 -> 23 s (shorter repair answers), formal clustering
  119 -> 71 s (fewer pathological wide designs among the samples), 14B 106 -> 104 s.
- The gain comes from the training objective, not the server: the same 2-engine layout with joint_c15 was 12%
  slower than separate engines. Adding the system cost (length, cap hits) to the reward turned it into +25%.
- Cost: standalone VerilogEval -2.3 vs grpo2 (36.0 vs 38.3) and RTLLM -2.8 (40.9 vs 43.7); pass@5 is unchanged.

### Spending the saved time on more samples / more escalation (jrl_c15 + 14B, c=32)

| k samples | tau | escalated | pass | tasks/min |
|---|---|---|---|---|
| 5 | 0.6 | 18% | 39.4 | 131.6 |
| 5 | 0.8 | 27% | 40.6 | 139.5 |
| 8 | 0.6 | 23% | 39.4 | 100.0 |
| 8 | 0.8 | 36% | 41.9 | 94.1 |
| 10 | 0.7 | 27% | 40.6 | 73.8 |
| (separate engines, grpo2, k=5, tau=0.6) | | 18% | 40.0 | 105.2 |

- Accuracy stays at 39-42% whatever the budget (one task = 0.65 points, so these are within noise). More samples cost
  throughput roughly linearly and do not buy accuracy: the loop is capped by what the two models can solve
  (14B alone ~40%), not by compute. Better accuracy needs a stronger signal (e.g. simulation/counterexample feedback),
  not more of the same samples.
- Escalating more (tau 0.8) is nearly free here because the 14B engine is otherwise idle: 139.5 tasks/min.

### Second RL setting (jrl2_c15: length penalty 0.1, 150 steps)

| | grpo2_c15 | jrl_c15 (0.2, 100 steps) | jrl2_c15 (0.1, 150 steps) |
|---|---|---|---|
| VerilogEval pass@1 / pass@5 | 38.3 / - | 36.0 / 39.4 | 36.5 / 40.0 |
| RTLLM pass@1 / pass@5 | 43.7 / 48.8 | 40.9 / 48.8 | 40.0 / 44.2 |
| repair rc_c15 (30.3 before): after / not compiling | - | 31.6 / 2.6% | 31.6 / 0.6% |
| tokens / cap hits | 172 / 0.6% | 176 / 0.8% | 171 / 0.8% |
| loop tasks/min c=1 / c=32 | 19.1 / 105.2 (3 engines) | 23.9 / 131.6 | 25.0 / 137.8 |
| loop pass c=1 / c=32 | 41.3 / 40.0 | 40.6 / 39.4 | 40.0 / 38.7 |

RL val peaked at 21% (step 100) and fell back to 16% by step 150. A weaker penalty and longer run do not recover
standalone accuracy; throughput is the same within noise. The joint model's standalone gap vs grpo2 (~2 points on
VerilogEval, 3-4 on RTLLM) comes from the multi-task SFT step, and short RL does not undo it.

## Selection is the bottleneck: voting vs a judge (offline, VerilogEval v2)

Candidates: jrl2_c15's 5 samples + the 14B's first 1-2 samples (existing eval runs). All compiled pairs checked for
formal equivalence once (`scripts/selection_offline.py`, 5,762 pairs, 2 min on 30 cores); strategies are then scored
against the testbench labels.

| selection | pass |
|---|---|
| oracle: any of the 5 small samples is right | 40.0 |
| oracle: any small sample or 14B sample 0 is right | **52.3** |
| small sample 0 | 37.4 |
| small: largest equivalence cluster (majority vote) | 36.1 |
| loop today (small cluster, low agreement -> 14B replaces) | 38.7 |
| pool small 5 + 14B 2, 14B votes x2 | 42.6 |

- Majority voting is *worse* than taking the first sample: the small model is often consistently wrong. The gap to the
  oracle (52%) is a selection problem, not a generation problem.

Judging (`scripts/arbiter_offline.py`): the top-3 clusters' representatives play a round robin; a judge model says
which design follows the spec, asked in both A/B orders, and a pair counts only if both orders agree.

| pool | vote only | 14B judge: counterexample table | 14B judge: code | 14B: code + table | small (jrl2) judge: code |
|---|---|---|---|---|---|
| small 5 | 36.1 | 38.1 | 37.4 | 37.4 | 36.8 |
| small 5 + 14B 1 | 39.4 | 40.0 | 43.2 | 41.9 | 40.0 |
| small 5 + 14B 2 | 42.6 | 41.9 | **45.8** | 42.6 | 42.6 |

Judge accuracy on pairs where exactly one design passes the testbench:

| judge | pairs | consistent in both orders | consistent and right |
|---|---|---|---|
| 14B, counterexample table (`cex.py`) | 48 | 29 | 17 (59%) |
| 14B, code | 54 | 28 | 24 (86%) |
| 14B, code + table | 48 | 15 | 11 |
| jrl2_c15 (1.5B), code | 54 | 1 | 1 |
| base Qwen2.5-Coder-1.5B, code | 54 | 1 | 0 |

- The bounded model checker gives a concrete distinguishing input sequence for 86% of differing pairs (`cex.py`), but
  the 14B judges bit-level cycle tables badly (59%) and adding the table to the code makes it worse. Only 2 of the
  wrongly judged sequential cases started before reset, so this is a model limitation, not a counterexample artifact.
- 1.5B models cannot judge: they answer by position (A or B regardless of order). Role split: small models generate,
  the 14B judges.

## Loop v2: pool + 14B judge, online (VerilogEval v2, jrl2_c15 + 14B, 24 GB)

`loop_profile.py --judge code|codefast --big-n 2 --tau T`: if fewer than tau*5 small samples agree, the 14B writes 2
samples, all candidates are clustered (14B votes x2), and if more than one cluster remains the 14B judges the top-3
representatives pairwise from their code (both A/B orders; a pair counts only if both agree).

| judge | tau | escalated | pass | tasks/min c=32 | stage share (c=32) |
|---|---|---|---|---|---|
| reasoning (<=768 tokens) | 0.6 | 17% | 39.4 | 98.3 | judge 25% |
| reasoning | 0.8 | 27% | 40.0 | 56.0 | judge 41% |
| reasoning | 1.0 | 38% | **44.5** | 50.6 | judge 48% |
| answer only (<=8 tokens) | 0.8 | 27% | 40.0 | 124.5 | judge 2% |
| answer only | 1.0 | 41% | **43.9** | **101.2** | judge 8%, 14B gen 48% |
| (baseline: 3 engines, no judge) | 0.6 | 18% | 40.0 | 105.2 | |

- Offline the answer-only judge loses little (pool small 5 + 14B 2: 45.8 -> 43.9; small 5 + 14B 1: 43.2 both) and is
  *more* order-consistent (38 vs 27 consistent pairs of 54), at 1/100 of the judge tokens.
- v2 with the fast judge matches the baseline's throughput (101 vs 105 tasks/min) at +3.9 points (6 tasks).
  At c=8: 43.9 at 59.9 tasks/min; at c=1: 41.9 at 17.1 tasks/min.

## Smaller GPU budgets (same loop, `serve_loop.sh start-joint` with SMALL_MEM/TOTAL_MEM/BIG_MODEL, eager mode)

| budget (measured peak) | models | config | pass | tasks/min c=32 |
|---|---|---|---|---|
| 24 GB | jrl2_c15 + 14B AWQ | no judge, tau .6 | 38.7 | 137.8 |
| 24 GB | jrl2_c15 + 14B AWQ | fast judge, tau 1 | 43.9 | 101.2 |
| 16 GB (15.9 / 16.3 GiB) | jrl2_c15 + 14B AWQ (KV: 10.5K / 5.5K tokens) | no judge, tau .6 | 38.7 | 124.1 |
| 16 GB | same | fast judge, tau 1 | **43.2** | 86.3 |
| 12 GB (11.9 / 13.3 GiB) | jrl2_c15 + 7B AWQ | no judge, tau .6 | 38.1 | 131.3 |
| 12 GB | same | fast judge (7B judges), tau 1 | 39.4 | 121.4 |
| 4.5 GB (4.4 GiB) | jrl2_c15 alone | largest cluster, no escalation | 37.4 | 164.3 |

- The 3-engine baseline does not start at 16 GB; with one multi-task small model the full v2 loop fits and keeps its
  accuracy (43.2), losing ~15% throughput to the smaller 14B KV cache.
- At 12 GB the 14B does not fit next to the small model; a 7B can generate and judge, but the judge gain disappears
  (39.4 vs 38.1): judging needs the 14B.
- fp8 KV cache (tried first for 16 GB) broke the 1.5B model (escalation 91%, pass 36%): Qwen2.5's large key outliers
  do not survive unscaled e4m3. Results kept in results/profile/bad_fp8kv/.
- Figure: results/figures/fig6_pareto.png, table: results/tables/pareto.md (`scripts/pareto.py`).

## Held-out check of the loop on RTLLM (43 tasks, 24 GB, max 2,048 output tokens)

| loop configuration | VerilogEval pass / tasks/min (c=32) | RTLLM pass |
|---|---|---|
| 3 engines: grpo2 + repair_c15 + 14B (baseline) | 40.0 / 105.2 | **51.2** |
| grpo2 + 14B (2 engines; grpo2 also repairs) | 41.3 / **125.6** | 48.8 |
| grpo2 + 14B, fast judge, tau 1 | 43.2 / 104.5 | 48.8 |
| jrl2_c15 + 14B | 38.7 / 137.8 | 39.5 |
| jrl2_c15 + 14B, fast judge, tau 1 | **43.9** / 101.2 | 39.5 |

- The joint (multi-task SFT + system-aware RL) model does not hold up on held-out RTLLM: it loses 5 tasks against the
  baseline. Per task, it is *confidently* wrong where grpo2 was right (multi_booth_8bit and signal_generator: grpo2 5/5,
  jrl2 0/5 with all 5 samples equivalent), so agreement stops being a usable confidence signal and the loop does not
  escalate. VerilogEval alone did not show this.
- grpo2 + 14B (drop the repair specialist) is the robust choice: better than the baseline on VerilogEval on both axes and
  within one task on RTLLM. Repair rarely triggers in the loop, so a dedicated repair model costs memory for little.
- The judge's gain (+2 to +5 points on VerilogEval) does not transfer to RTLLM (48.8 -> 48.8). One RTLLM task = 2.3 points.
- RTLLM throughput is not compared: with 43 tasks and 32 in flight, wall time is set by the slowest few tasks.
- grpo2 + 14B at 16 GB: 40.0 at 93.7 tasks/min (no judge), 43.2 at 79.9 (fast judge). The robust generator also fits
  the 16 GB budget, where the 3-engine baseline cannot start.
