# TinyRTL: small models for RTL generation on one GPU

TinyRTL generates Verilog from English specifications. A trained 1.5B model does most of the work, and a 14B helper
joins only when the small model is unsure. Both models run on **one RTX 4090 (24 GB)**.

A bounded formal checker (Yosys + SAT) compares designs by behavior. It filters training data, provides the RL reward,
and groups candidates at inference time.

CS 6501 AI Systems, Fall 2026, Team 11 (Liangtao Dai).

**Final report: [TinyRTL_Final_Report.pdf](TinyRTL_Final_Report.pdf)**

| | |
|---|---|
| **Final report** | [**`TinyRTL_Final_Report.pdf`**](TinyRTL_Final_Report.pdf) |
| Presentation slides | [`docs/slides/Team11_LiangtaoDai_TinyRTL.pdf`](docs/slides/Team11_LiangtaoDai_TinyRTL.pdf) |
| Model checkpoint (final 1.5B, BF16) | [huggingface.co/liangtaodai03/TinyRTL-1.5B](https://huggingface.co/liangtaodai03/TinyRTL-1.5B) |
| Lab notebook (every experiment, in order) | [`docs/RESULTS.md`](docs/RESULTS.md) |
| Technical summary (markdown) | [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) |

---

## Results

**Standalone models.** Average single-sample pass rate, estimated from 5 samples per task at temperature 0.2.

| Model | VerilogEval v2 (155 tasks) | RTLLM (43 tasks) |
|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct, original | 11.9 | 14.0 |
| + supervised fine-tuning on checked teacher answers | 37.7 | 34.9 |
| + GRPO with the checker as reward (**final small model**) | **38.3** | **43.7** |
| Qwen2.5-Coder-14B-Instruct-AWQ (helper, not fine-tuned) | 39.2 | 54.0 |

**Full system.** One RTX 4090, 32 tasks in flight. The loop selects one final answer per task.

| System | VerilogEval | Tasks/min | Fits 16 GB budget | RTLLM |
|---|---|---|---|---|
| Baseline: 3 engines (generator, separate repair model, 14B) | 40.0 | 105.2 | no | 51.2 |
| **Fast setting**: 2 engines, no judge | 41.3 | **125.6** (+19%) | yes (93.7 tasks/min) | 48.8 |
| **Accurate setting**: 2 engines + short-answer judge | **43.2** (+3.2) | 104.5 | yes (79.9 tasks/min) | 48.8 |

How to read these numbers:
- The +19% throughput and the +3.2-point accuracy come from **different settings**.
- The 16 GB budget is emulated on the 24 GB card by limiting vLLM's memory fractions.
- All system results are single runs. On RTLLM, 48.8 vs. 51.2 is 21 vs. 22 tasks.

---

## How it works

**Training** (one GPU, about 5 hours in total):
1. **Data.** We collect 28,171 specification/reference pairs from RTLCoder, VeriThoughts and CodeV-R1. Anything that
   overlaps with VerilogEval or RTLLM is removed by a 10-gram filter.
2. **Teacher.** gpt-oss-20b answers each specification once. The checker keeps an answer only if it behaves like the
   reference. This leaves 11,589 answers (the CodeV-R1 pool is excluded here and saved for RL).
3. **SFT.** Full-parameter fine-tuning of the 1.5B model for 3 epochs. The loss is next-token cross-entropy on the
   answer tokens only (2.6 h).
4. **GRPO.** 150 steps; each step takes 16 prompts and samples 8 answers per prompt. The reward is 1.0 if the answer
   is equivalent to the reference, 0.1 if it compiles but differs, and 0 otherwise. Rewards are normalized within
   each prompt's group, with no KL term. Training uses LoRA rank 64, merged into the weights afterwards. A vLLM
   rollout engine shares the GPU and receives the updated weights after every step (2.2 h).

**Inference, for each task:**
1. The small model samples 5 candidates in one request.
2. The candidates are compiled with Icarus Verilog.
3. The checker groups the compiling candidates by behavior.
4. When to ask the 14B depends on the setting:
   - **Fast setting.** If fewer than 3 of the 5 candidates agree, the 14B writes one replacement answer.
   - **Accurate setting.** If not all 5 candidates agree, the 14B writes 2 more candidates, each counted as 2 votes.
     The 14B then judges the top 3 groups in pairs. It answers only "A" or "B" (at most 8 tokens), and each pair is
     asked in both orders. A win counts only when both orders agree.
5. If the selected design does not compile, the small model repairs it from the compiler errors, up to 3 rounds.
6. The benchmark testbench scores the final answer only. It never guides selection or repair.

**Serving.** Each model has its own vLLM 0.8.5 server on the same GPU:
- the 1.5B model in BF16 (about 3 GB of weights) handles generation and repair;
- the 14B model in AWQ 4-bit (about 9.4 GB) handles extra candidates and judging.

The baseline used a third engine just for repair. Removing it is where the +19% throughput comes from.

---

## Repository layout

```
tinyrtl/
├── TinyRTL_Final_Report.pdf   # the final report
├── equiv.py            # bounded formal equivalence checker (Yosys miter + SAT, 20 cycles from all-zero state)
├── cex.py              # extracts the distinguishing input sequence (counterexample) from the checker
├── prompts.py          # the single prompt template used for training and evaluation
├── harness.py          # access to the VerilogEval grader and benchmark paths
├── grader/             # VerilogEval v2 grading (loader, runner, failure classes) + benchmark audit notes
├── scripts/            # data building, training, evaluation, serving, the loop, profiling, figures (see table below)
├── results/            # all measured results: per-sample evals, loop profiles, selection study, figures, tables
├── runs/*/train_log.json   # training curves (checkpoints themselves are not in git)
├── data/stats.json     # dataset filter statistics and decontamination hits (the datasets are rebuilt by script)
├── demo/               # small terminal demo (spec, testbench, wrapper scripts)
└── docs/               # slides, report LaTeX source (report_source/), lab notebook, technical summary, demo videos
```

---

## Setup

### 1. Clone

The code imports `tinyrtl.*`, so clone into a folder named `tinyrtl`. Run every command from its **parent** directory.

```bash
git clone https://github.com/DDDDDlt/TinyRTL.git tinyrtl
```

### 2. Environments

We used four conda environments. Commands below write `rtlagent python ...` to mean "the python of that environment".

| Environment | Used for | Key versions |
|---|---|---|
| `rtlagent` | evaluation, GRPO, serving, the loop | Python 3.11, torch 2.6.0, vLLM 0.8.5.post1, transformers 4.51.3, peft 0.15.2, openai client, **Icarus Verilog 12.0** |
| `jevlite` | SFT, data building | torch 2.6.0, transformers 5.17, bitsandbytes 0.50, pandas / pyarrow |
| `vllmtest` | teacher sampling (gpt-oss-20b) | vLLM 0.11.0, torch 2.8.0 |
| `yosys_eq` | the checker and schematics | Yosys 0.65, Graphviz |

Use **Icarus Verilog 12**. Version 13 fails every VerilogEval testbench, and version 11 loses two tasks; see
[`grader/BENCHMARK_AUDIT.md`](grader/BENCHMARK_AUDIT.md).

Tool paths are found in this order:
1. the environment variables `IVERILOG` and `YOSYS`;
2. the conda paths above;
3. whatever is on `PATH`.

### 3. Benchmarks (MIT-licensed, cloned separately)

```bash
git clone https://github.com/NVlabs/verilog-eval     tinyrtl/grader/benchmarks/verilog-eval
git clone https://github.com/hkust-zhiyao/RTLLM      tinyrtl/grader/benchmarks/RTLLM
git clone https://github.com/hkust-zhiyao/RTL-Coder  tinyrtl/grader/benchmarks/RTL-Coder   # training data only
```

To keep the benchmarks somewhere else, set `RTL_SYSTEM_ONE` to a directory that contains `benchmarks/`.

### 4. Training data (only needed to retrain)

Place the raw files in `tinyrtl/data/raw/`, then run `jevlite python tinyrtl/scripts/build_data.py`:

| File | Source |
|---|---|
| `hf_complete_trainset.jsonl` | the [VeriThoughts](https://github.com/wilyub/VeriThoughts) training set |
| `codev_r1_rl_train.parquet`, `codev_r1_rl_val.parquet` | the [CodeV-R1](https://github.com/IPRC-DIP/CodeV-R1) RL set |
| RTLCoder `dataset/Resyn27k.json` | read from the RTL-Coder checkout above |

---

## Reproduce

**Train the small model:**

```bash
# teacher answers, labeled by the checker, then the distillation set (see scripts/queue_phase2.sh, queue_phase3.sh)
vllmtest python tinyrtl/scripts/sample_specs.py --model openai/gpt-oss-20b --n 1 --max-tokens 6144 --max-model-len 8192 \
    --specs tinyrtl/data/rtlcoder.jsonl tinyrtl/data/vt_train.jsonl tinyrtl/data/codev_rl.jsonl \
    --out tinyrtl/data/samples/gptoss_teacher.jsonl
jevlite python tinyrtl/scripts/label_samples.py tinyrtl/data/samples/gptoss_teacher.jsonl tinyrtl/data/samples/gptoss_teacher.labeled.jsonl

# SFT (full parameters) and GRPO
jevlite python tinyrtl/scripts/train_sft.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --train tinyrtl/data/distill_gptoss.jsonl \
    --val tinyrtl/data/vt_val.jsonl --out tinyrtl/runs/distill_c15 --epochs 3 --lr 1e-5 --optim adamw_8bit
VLLM_USE_V1=0 rtlagent python tinyrtl/scripts/train_grpo_vllm.py --model tinyrtl/runs/distill_c15/final \
    --out tinyrtl/runs/grpo2_c15 --steps 150

# standalone evaluation (Table 1)
rtlagent python tinyrtl/scripts/eval_verilogeval.py --model tinyrtl/runs/grpo2_c15/final --tag grpo2_c15
rtlagent python tinyrtl/scripts/eval_rtllm.py       --model tinyrtl/runs/grpo2_c15/final --tag grpo2_c15
```

**Full system (Table 3).** Results are written to `results/profile/<tag>.json`.

```bash
# final system: one 1.5B server for generation + repair, one 14B server
JOINT=grpo2_c15 tinyrtl/scripts/serve_loop.sh start-joint
rtlagent python tinyrtl/scripts/loop_profile.py --shared --concurrency 32 --tag g2_c32                       # fast
rtlagent python tinyrtl/scripts/loop_profile.py --shared --concurrency 32 --tau 1.0 --big-n 2 \
    --judge codefast --tag g2v2f_t1.0_c32                                                                     # accurate
tinyrtl/scripts/serve_loop.sh stop

# baseline: three engines (generator, repair model, 14B)
tinyrtl/scripts/serve_loop.sh start
rtlagent python tinyrtl/scripts/loop_profile.py --concurrency 32 --tag c32
tinyrtl/scripts/serve_loop.sh stop

# 16 GB budget: same commands, with the servers started as
JOINT=grpo2_c15 SMALL_MEM=0.18 TOTAL_MEM=0.665 SMALL_EXTRA=--enforce-eager BIG_EXTRA=--enforce-eager \
  tinyrtl/scripts/serve_loop.sh start-joint

# RTLLM: MAXLEN=6144 when starting the servers, and add  --bench rtllm --max-tokens 2048  to loop_profile.py
```

Notes on serving:
- `loop_profile.py` talks to whatever servers are running, so the same command measures every configuration.
- In vLLM 0.8.5 the memory fractions of servers started one after another are cumulative.

### All pipeline steps

| Step | Script | Output |
|---|---|---|
| build and decontaminate training data | `build_data.py` | `data/*.jsonl`, `data/stats.json` |
| teacher answers (gpt-oss-20b), keep checker-equivalent ones | `sample_specs.py`, `label_samples.py` | `data/distill_gptoss.jsonl` |
| SFT of Qwen2.5-Coder-1.5B-Instruct | `train_sft.py` | `runs/distill_c15` |
| GRPO with the checker as reward | `train_grpo_vllm.py` (`queue_grpo2.sh`) | `runs/grpo2_c15` (final small model) |
| repair data from a model's own compile failures; repair model for the baseline | `build_repair_data.py`, `train_sft.py` | `runs/repair_c15` |
| multi-task model and length-penalized RL (Section 6.2 of the report) | `queue_joint.sh`, `queue_joint_rl.sh` | `runs/joint_c15`, `runs/jrl2_c15` |
| standalone evaluation and repair study | `eval_verilogeval.py`, `eval_rtllm.py`, `repair_loop.py` | `results/verilogeval`, `results/rtllm`, `results/repair_*.json` |
| checker vs. testbench agreement | `validate_equiv.py` | `results/equiv_validation.json` |
| selection study (vote, counterexample judge, code judge) | `selection_offline.py`, `arbiter_offline.py`, `cex.py` | `results/selection` |
| test-time training on pseudo-labels (Section 6.4) | `ttt.py` | `results/ttt` |
| LoRA extraction for the serving experiments | `extract_lora.py` | `runs/lora` |
| serve the models | `serve_loop.sh start / start-joint / start-lora / start-genbase` | vLLM servers on :8001–8003 |
| run and profile the full loop | `loop_profile.py` | `results/profile/<tag>.json` |
| accuracy vs. throughput figure and table | `pareto.py` | `results/figures/fig6_pareto.*`, `results/tables/pareto.md` |
| one task traced step by step (Prob061 example) | `demo_trace.py` | `results/demo/` |
| slide schematics (Yosys → SVG) | `slide_schematics.py` | `docs/slides/img/*.svg` |

Model checkpoints and full run logs are not in this repository because of their size; the final small model is on
[Hugging Face](https://huggingface.co/liangtaodai03/TinyRTL-1.5B). The `queue_*.sh` scripts
record the exact command sequences we ran and assume the conda environment names above.

---

## Limitations

- The checker is bounded: 20 cycles from an all-zero register state. On 1,550 VerilogEval samples, it agrees with the
  testbench on 98.9% of the cases where it reaches a decision; 4.5% of cases are undecided.
- System results are single runs on 155 and 43 tasks.
- The judge gain does not transfer to RTLLM.

## Acknowledgments

- Benchmarks: [VerilogEval v2](https://github.com/NVlabs/verilog-eval) (NVIDIA, MIT) and
  [RTLLM](https://github.com/hkust-zhiyao/RTLLM) (MIT).
- Training data: [RTLCoder](https://github.com/hkust-zhiyao/RTL-Coder), [VeriThoughts](https://github.com/wilyub/VeriThoughts)
  and [CodeV-R1](https://github.com/IPRC-DIP/CodeV-R1).
- Models: [Qwen2.5-Coder](https://huggingface.co/Qwen) and [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b).
- The `grader/` package reimplements VerilogEval v2's grading flow.
