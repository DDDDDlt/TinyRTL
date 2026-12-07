#!/usr/bin/env bash
# Re-evaluate checkpoints saved before the rope_theta config fix, after the other queues finish.
cd "$(dirname "$0")/../.."
L=tinyrtl/runs/queue.log; V=~/.conda/envs/rtlagent/bin/python; J=~/.conda/envs/jevlite/bin/python
until grep -q BASELINES_DONE $L 2>/dev/null; do sleep 30; done
for name in vt_c05 rc_c05; do
  $J tinyrtl/scripts/fix_config.py $PWD/tinyrtl/runs/$name/final
  $V tinyrtl/scripts/eval_verilogeval.py --model $PWD/tinyrtl/runs/$name/final --tag $name > tinyrtl/runs/$name.eval.log 2>&1 \
    && python3 -c "import json; r=json.load(open('tinyrtl/results/verilogeval/$name.json')); print('$name(fixed-config)', 'pass@1=%.3f pass@5=%.3f compile=%.3f'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate']))" >> $L \
    || echo "$name REEVAL_FAILED" >> $L
done
echo REEVAL_DONE >> $L
