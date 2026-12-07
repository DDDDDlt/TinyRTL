#!/usr/bin/env bash
# Re-run RTLLM for the routing candidates with per-sample outputs saved (same seeds and settings as the final test).
cd "$(dirname "$0")/../.."
R=tinyrtl/runs; L=$R/queue.log; V=~/.conda/envs/rtlagent/bin/python; J=~/.conda/envs/jevlite/bin/python
rt() { tag=$1; shift; $V tinyrtl/scripts/eval_rtllm.py --tag $tag "$@" > $R/rtllm_$tag.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/rtllm/$tag.json')); print('RTLLM2 $tag', 'pass@1=%.3f pass@5=%.3f'%(r['pass_at_1'],r['pass_at_5']))" >> $L \
  || echo "RTLLM2 $tag FAILED" >> $L; }
rt distill_c15 --model $PWD/$R/distill_c15/final
rt rc_c15 --model $PWD/$R/rc_c15/final
rt qwen14b --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
for t in distill_c15 rc_c15; do
  $J tinyrtl/scripts/cascade.py --tiny $t --big qwen14b --dir tinyrtl/results/rtllm --bench rtllm > $R/cascade_rtllm_$t.log 2>&1 \
    && echo "CASCADE_RTLLM $t done" >> $L || echo "CASCADE_RTLLM $t FAILED" >> $L
done
echo RTLLM_SAMPLES_DONE >> $L
