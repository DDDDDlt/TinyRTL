#!/usr/bin/env bash
# Joint gen+repair model: grpo2_c15 fine-tuned on compile-repair examples mixed 1:1 with its own distillation data,
# so one 1.5B model serves both roles of the loop (no second model, no LoRA).
cd "$(dirname "$0")/../.."
L=tinyrtl/runs/queue.log; R=tinyrtl/runs; D=tinyrtl/data
J=~/.conda/envs/jevlite/bin/python; V=~/.conda/envs/rtlagent/bin/python
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $J tinyrtl/scripts/train_sft.py --model $PWD/$R/grpo2_c15/final --train $D/joint_mix.jsonl --val $D/vt_val.jsonl \
  --out $R/joint_c15 --lr 5e-6 --epochs 2 --optim adamw_8bit --micro-tokens 4096 > $R/joint_c15.train.log 2>&1 || { echo "joint_c15 TRAIN_FAILED" >> $L; exit 1; }
$V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/joint_c15/final --tag joint_c15 > $R/joint_c15.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/joint_c15.json')); print('joint_c15', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L
rp() { tag=$1; shift; $V tinyrtl/scripts/repair_loop.py --tag $tag "$@" > $R/repair_$tag.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/repair_$tag.json')); print('repair $tag', 'before=%.3f after=%.3f compile_fail_after=%.3f calls=%d'%(r['pass_before'],r['pass_after'],r['compile_fail_after'],r['repair_calls']))" >> $L \
  || echo "repair $tag FAILED" >> $L; }
rp rc_c15+joint_c15 --gen rc_c15 --repairer $PWD/$R/joint_c15/final
rp joint_c15+self --gen joint_c15 --repairer $PWD/$R/joint_c15/final
$V tinyrtl/scripts/eval_rtllm.py --model $PWD/$R/joint_c15/final --tag joint_c15 > $R/rtllm_joint_c15.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/rtllm/joint_c15.json')); print('RTLLM joint_c15', 'pass@1=%.3f pass@5=%.3f'%(r['pass_at_1'],r['pass_at_5']))" >> $L
echo JOINT_DONE >> $L
