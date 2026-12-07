#!/usr/bin/env bash
# Per-sample baseline evals (needed by cascade.py / repair); waits for the SFT queue to free the GPU.
cd "$(dirname "$0")/../.."
L=tinyrtl/runs/queue.log; V=~/.conda/envs/rtlagent/bin/python
until grep -q QUEUE_DONE $L 2>/dev/null; do sleep 30; done
ev() { tag=$1; shift; $V tinyrtl/scripts/eval_verilogeval.py --tag $tag "$@" > tinyrtl/runs/$tag.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$tag.json')); print('$tag', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L \
  || echo "$tag EVAL_FAILED" >> $L; }
ev qwen14b --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
ev zs_c05 --model Qwen/Qwen2.5-Coder-0.5B-Instruct
ev zs_c15 --model Qwen/Qwen2.5-Coder-1.5B-Instruct
echo BASELINES_DONE >> $L
