#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
L=tinyrtl/runs/queue.log; V=~/.conda/envs/rtlagent/bin/python
until grep -q REEVAL_DONE $L 2>/dev/null; do sleep 20; done
rp() { tag=$1; shift; $V tinyrtl/scripts/repair_loop.py --tag $tag "$@" > tinyrtl/runs/repair_$tag.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/repair_$tag.json')); print('repair $tag', 'before=%.3f after=%.3f compile_fail_after=%.3f calls=%d'%(r['pass_before'],r['pass_after'],r['compile_fail_after'],r['repair_calls']))" >> $L \
  || echo "repair $tag FAILED" >> $L; }
rp rc_c15+self --gen rc_c15 --repairer $PWD/tinyrtl/runs/rc_c15/final
rp rc_c15+14b  --gen rc_c15 --repairer Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
rp qwen14b+self --gen qwen14b --repairer Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
echo REPAIR_DONE >> $L
