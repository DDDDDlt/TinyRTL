#!/usr/bin/env bash
# Sequential GPU queue: train, then evaluate on VerilogEval v2 (n=5, T=0.2). One line per run in queue.log.
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=~/.conda/envs/jevlite/bin/python; V=~/.conda/envs/rtlagent/bin/python
D=tinyrtl/data; R=tinyrtl/runs; L=tinyrtl/runs/queue.log
run() {  # name model train lr extra...
  name=$1; model=$2; train=$3; lr=$4; shift 4
  if [ ! -f $R/$name/final/config.json ]; then
    $J tinyrtl/scripts/train_sft.py --model $model --train $train --val $D/vt_val.jsonl --out $R/$name \
      --epochs 3 --lr $lr "$@" > $R/$name.train.log 2>&1 || { echo "$name TRAIN_FAILED" >> $L; return; }
  fi
  $V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/$name/final --tag $name > $R/$name.eval.log 2>&1 \
    || { echo "$name EVAL_FAILED" >> $L; return; }
  python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$name.json')); t=json.load(open('$R/$name/train_log.json')); print('$name', 'pass@1=%.3f pass@5=%.3f compile=%.3f val_loss=%.4f train_min=%.1f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate'],t['final_val_loss'],t['wall_s']/60))" >> $L
}
mkdir -p $R
run vt_c05  Qwen/Qwen2.5-Coder-0.5B-Instruct $D/vt_train.jsonl         2e-5
run rc_c05  Qwen/Qwen2.5-Coder-0.5B-Instruct $D/rtlcoder_matched.jsonl 2e-5
run vt_q06  Qwen/Qwen3-0.6B                  $D/vt_train.jsonl         2e-5
run vt_c15  Qwen/Qwen2.5-Coder-1.5B-Instruct $D/vt_train.jsonl         1e-5 --optim adamw_8bit --micro-tokens 8192
run rc_c15  Qwen/Qwen2.5-Coder-1.5B-Instruct $D/rtlcoder_matched.jsonl 1e-5 --optim adamw_8bit --micro-tokens 8192
echo QUEUE_DONE >> $L
