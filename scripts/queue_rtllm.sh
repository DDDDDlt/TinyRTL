#!/usr/bin/env bash
# One-time RTLLM held-out test of the final candidates. Waits for GRPO to finish.
cd "$(dirname "$0")/../.."
R=tinyrtl/runs; L=$R/queue.log; V=~/.conda/envs/rtlagent/bin/python; V11=~/.conda/envs/vllmtest/bin/python
until grep -q GRPO_DONE $L 2>/dev/null; do sleep 30; done
rt() { tag=$1; py=$2; shift 2; $py tinyrtl/scripts/eval_rtllm.py --tag $tag "$@" > $R/rtllm_$tag.log 2>&1 \
  && python3 -c "import json; r=json.load(open('tinyrtl/results/rtllm/$tag.json')); print('RTLLM $tag', 'pass@1=%.3f pass@5=%.3f compile=%.3f tasks=%d'%(r['pass_at_1'],r['pass_at_5'],r['compile_rate'],r['n_tasks']))" >> $L \
  || echo "RTLLM $tag FAILED" >> $L; }
rt zs_c15 $V --model Qwen/Qwen2.5-Coder-1.5B-Instruct
rt rc_c15 $V --model $PWD/$R/rc_c15/final
rt distill_c15 $V --model $PWD/$R/distill_c15/final
[ -f $R/grpo_c15/final/config.json ] && rt grpo_c15 $V --model $PWD/$R/grpo_c15/final
rt qwen14b $V --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --quantization awq_marlin
rt gptoss20b $V11 --model openai/gpt-oss-20b --max-tokens 6144 --max-model-len 8192
echo RTLLM_DONE >> $L
