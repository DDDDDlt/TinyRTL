#!/usr/bin/env bash
# Held-out check of the loop configurations on RTLLM (43 tasks), 24 GB, 32 tasks in flight.
cd "$(dirname "$0")/../.."
V=~/.conda/envs/rtlagent/bin/python; S=tinyrtl/scripts
export MAXLEN=6144
P() { tag=$1; shift; $V $S/loop_profile.py --bench rtllm --max-tokens 2048 --concurrency 32 --tag $tag "$@" > tinyrtl/runs/profile_$tag.log 2>&1;
      python3 -c "import json;r=json.load(open('tinyrtl/results/profile/$tag.json'));print('$tag pass',round(r['pass'],3),'esc',round(r['escalated'],3),'tpm',r['tasks_per_min'])"; }
$S/serve_loop.sh start > /dev/null && P rtllm_sep_c32; $S/serve_loop.sh stop; sleep 8
JOINT=jrl2_c15 $S/serve_loop.sh start-joint > /dev/null && { P rtllm_jrl2_c32 --shared; P rtllm_v2f_c32 --shared --tau 1.0 --big-n 2 --judge codefast; }; $S/serve_loop.sh stop
