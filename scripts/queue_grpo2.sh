#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export VLLM_USE_V1=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=~/.conda/envs/rtlagent/bin/python; R=tinyrtl/runs; L=$R/queue.log

$V tinyrtl/scripts/train_grpo_vllm.py --model $PWD/$R/distill_c15/final --out $R/grpo2_c15 --steps 150 > $R/grpo2_c15.train.log 2>&1 || { echo "grpo2_c15 TRAIN_FAILED" >> $L; exit; }
$V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/grpo2_c15/final --tag grpo2_c15 > $R/grpo2_c15.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/grpo2_c15.json')); print('grpo2_c15', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L
$V tinyrtl/scripts/eval_rtllm.py --model $PWD/$R/grpo2_c15/final --tag grpo2_c15 > $R/rtllm_grpo2_c15.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/rtllm/grpo2_c15.json')); print('RTLLM grpo2_c15', 'pass@1=%.3f pass@5=%.3f'%(r['pass_at_1'],r['pass_at_5']))" >> $L
echo GRPO2_DONE >> $L
