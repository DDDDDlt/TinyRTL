#!/usr/bin/env bash
# Phase 3: distillation SFT, repair SFT, GRPO, then the one-time RTLLM test. Waits for phase 2.
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J=~/.conda/envs/jevlite/bin/python; V=~/.conda/envs/rtlagent/bin/python; V11=~/.conda/envs/vllmtest/bin/python
D=tinyrtl/data; R=tinyrtl/runs; L=$R/queue.log
until [ "$(grep -c PHASE2_DONE $L)" -ge 2 ] 2>/dev/null; do sleep 30; done
ev() { name=$1; $V tinyrtl/scripts/eval_verilogeval.py --model $PWD/$R/$name/final --tag $name > $R/$name.eval.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$name.json')); print('$name', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L \
  || echo "$name EVAL_FAILED" >> $L; }

# --- distillation set: teacher answers that are formally equivalent to the reference (VerilogEval/RTLLM-decontaminated specs)
python3 - <<'PY' >> $L
import json
n = 0
with open("tinyrtl/data/distill_gptoss.jsonl", "w") as f:
    for l in open("tinyrtl/data/samples/gptoss_teacher.labeled.jsonl"):
        r = json.loads(l)
        if r["verdicts"][0] == "equivalent" and r["source"] != "codev_rl":   # keep the RL pool unseen
            f.write(json.dumps({"id": r["id"], "source": "distill_" + r["source"], "spec": r["spec"], "top": r["top"],
                                "ref": r["samples"][0]}) + "\n"); n += 1
print("distill examples", n)
PY
$J tinyrtl/scripts/build_repair_data.py $D/samples/rc_c15_heldout.labeled.jsonl $D/rtlcoder_matched.jsonl $D/repair_mix.jsonl >> $L 2>&1

C15=Qwen/Qwen2.5-Coder-1.5B-Instruct
[ -f $R/distill_c15/final/config.json ] || $J tinyrtl/scripts/train_sft.py --model $C15 --train $D/distill_gptoss.jsonl --val $D/vt_val.jsonl \
  --out $R/distill_c15 --epochs 3 --lr 1e-5 --optim adamw_8bit > $R/distill_c15.train.log 2>&1 || echo "distill_c15 TRAIN_FAILED" >> $L
ev distill_c15
[ -f $R/repair_c15/final/config.json ] || $J tinyrtl/scripts/train_sft.py --model $PWD/$R/rc_c15/final --train $D/repair_mix.jsonl --val $D/vt_val.jsonl \
  --out $R/repair_c15 --epochs 2 --lr 5e-6 --optim adamw_8bit > $R/repair_c15.train.log 2>&1 || echo "repair_c15 TRAIN_FAILED" >> $L
ev repair_c15
$V tinyrtl/scripts/repair_loop.py --gen repair_c15 --repairer $PWD/$R/repair_c15/final --tag repair_c15+self > $R/repair_repair_c15.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/repair_repair_c15+self.json')); print('repair repair_c15+self', 'before=%.3f after=%.3f compile_fail_after=%.3f calls=%d'%(r['pass_before'],r['pass_after'],r['compile_fail_after'],r['repair_calls']))" >> $L
$V tinyrtl/scripts/repair_loop.py --gen rc_c15 --repairer $PWD/$R/repair_c15/final --tag rc_c15+repair_c15 > $R/repair_rc_rep.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/repair_rc_c15+repair_c15.json')); print('repair rc_c15+repair_c15', 'before=%.3f after=%.3f compile_fail_after=%.3f calls=%d'%(r['pass_before'],r['pass_after'],r['compile_fail_after'],r['repair_calls']))" >> $L

# --- GRPO from the better of rc_c15 / distill_c15 (VerilogEval pass@1 is only used here to pick the start point)
BEST=$(python3 -c "
import json
s={n: json.load(open(f'tinyrtl/results/verilogeval/{n}.json'))['pass_at_1'] for n in ('rc_c15','distill_c15')}
print(max(s, key=s.get))")
echo "grpo start = $BEST" >> $L
[ -f $R/grpo_c15/final/config.json ] || $J tinyrtl/scripts/train_grpo.py --model $PWD/$R/$BEST/final --out $R/grpo_c15 --steps 150 > $R/grpo_c15.train.log 2>&1 || echo "grpo_c15 TRAIN_FAILED" >> $L
ev grpo_c15
echo PHASE3_DONE >> $L
