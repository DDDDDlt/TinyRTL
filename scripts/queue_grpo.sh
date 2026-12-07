#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=~/.conda/envs/jevlite/bin/python; V=~/.conda/envs/rtlagent/bin/python; R=tinyrtl/runs; L=$R/queue.log
rm -rf $R/grpo_c15
$J tinyrtl/scripts/train_grpo.py --model $PWD/$R/distill_c15/final --out $R/grpo_c15 --steps 75 > $R/grpo_c15.train.log 2>&1 || { echo "grpo_c15 TRAIN_FAILED" >> $L; exit; }
$V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/grpo_c15/final --tag grpo_c15 > $R/grpo_c15.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/grpo_c15.json')); print('grpo_c15', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L || echo "grpo_c15 EVAL_FAILED" >> $L
echo GRPO_DONE >> $L
