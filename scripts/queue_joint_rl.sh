#!/usr/bin/env bash
# Short GRPO on the joint gen+repair model with a length penalty and 25% repair prompts.
cd "$(dirname "$0")/../.."
export VLLM_USE_V1=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
V=~/.conda/envs/rtlagent/bin/python; R=tinyrtl/runs; L=$R/queue.log; T=${TAG:-jrl_c15}
$V tinyrtl/scripts/train_grpo_vllm.py --model $PWD/$R/joint_c15/final --out $R/$T --steps ${STEPS:-100} --len-penalty ${LP:-0.2} \
  --repair-data tinyrtl/data/joint_mix.jsonl --repair-frac 0.25 > $R/$T.train.log 2>&1 || { echo "$T TRAIN_FAILED" >> $L; exit 1; }
$V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/$T/final --tag $T > $R/$T.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$T.json')); print('$T', 'pass@1=%.3f pass@5=%.3f compile=%.3f len=%.0f cap=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate'],r['mean_completion_tokens'],r['hit_token_cap_rate']))" >> $L
$V tinyrtl/scripts/eval_rtllm.py --model $PWD/$R/$T/final --tag $T > $R/rtllm_$T.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/rtllm/$T.json')); print('RTLLM $T', 'pass@1=%.3f pass@5=%.3f'%(r['pass_at_1'],r['pass_at_5']))" >> $L
$V tinyrtl/scripts/repair_loop.py --tag rc_c15+$T --gen rc_c15 --repairer $PWD/$R/$T/final > $R/repair_rc_c15+$T.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/repair_rc_c15+$T.json')); print('repair rc_c15+$T', 'before=%.3f after=%.3f compile_fail_after=%.3f'%(r['pass_before'],r['pass_after'],r['compile_fail_after']))" >> $L
echo JRL_DONE >> $L
