#!/usr/bin/env bash
# Phase 2: Q1 controls (0.5B), then sampling for repair data (rc_c15) and distillation (gpt-oss-20b), then labeling.
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=~/.conda/envs/jevlite/bin/python; V=~/.conda/envs/rtlagent/bin/python; V11=~/.conda/envs/vllmtest/bin/python
D=tinyrtl/data; R=tinyrtl/runs; L=$R/queue.log
run() {
  name=$1; model=$2; train=$3; lr=$4; shift 4
  if [ ! -f $R/$name/final/config.json ]; then
    $J tinyrtl/scripts/train_sft.py --model $model --train $train --val $D/vt_val.jsonl --out $R/$name \
      --epochs 3 --lr $lr "$@" > $R/$name.train.log 2>&1 || { echo "$name TRAIN_FAILED" >> $L; return; }
  fi
  $V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/$name/final --tag $name > $R/$name.eval.log 2>&1 \
    || { echo "$name EVAL_FAILED" >> $L; return; }
  python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$name.json')); t=json.load(open('$R/$name/train_log.json')); print('$name', 'pass@1=%.3f pass@5=%.3f compile=%.3f val_loss=%.4f train_min=%.1f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate'],t['final_val_loss'],t['wall_s']/60))" >> $L
}
C05=Qwen/Qwen2.5-Coder-0.5B-Instruct
run q1s_vt $C05 $D/q1_shared_vtspec.jsonl 2e-5
run q1s_rc $C05 $D/q1_shared_rcspec.jsonl 2e-5
run q1v_ver $C05 $D/q1_vt_verified_m.jsonl 2e-5
run q1v_unv $C05 $D/q1_vt_unverified_m.jsonl 2e-5
mkdir -p $D/samples
$V tinyrtl/scripts/sample_specs.py --model $PWD/$R/rc_c15/final --specs $D/rtlcoder.jsonl --exclude $D/rtlcoder_matched.jsonl \
  --n 4 --out $D/samples/rc_c15_heldout.jsonl > $R/sample_rc_c15.log 2>&1 && echo "sampled rc_c15_heldout" >> $L || echo "sample rc_c15 FAILED" >> $L
$V11 tinyrtl/scripts/sample_specs.py --model openai/gpt-oss-20b --specs $D/rtlcoder.jsonl $D/vt_train.jsonl $D/codev_rl.jsonl \
  --n 1 --max-tokens 6144 --max-model-len 8192 --max-num-seqs 64 --out $D/samples/gptoss_teacher.jsonl > $R/sample_gptoss.log 2>&1 \
  && echo "sampled gptoss_teacher" >> $L || echo "sample gptoss FAILED" >> $L
$J tinyrtl/scripts/label_samples.py $D/samples/rc_c15_heldout.jsonl $D/samples/rc_c15_heldout.labeled.jsonl >> $L 2>&1
$J tinyrtl/scripts/label_samples.py $D/samples/gptoss_teacher.jsonl $D/samples/gptoss_teacher.labeled.jsonl >> $L 2>&1
echo PHASE2_DONE >> $L
