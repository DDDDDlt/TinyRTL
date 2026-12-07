#!/usr/bin/env bash
# Start the three models of the RTL loop as vLLM servers sharing one RTX 4090:
# Note: in vLLM 0.8.5 the memory fraction counts memory already held by the servers started before, so the
# fractions below are cumulative (gen 0.21, repair +0.21, big +0.52 of the 24 GB card).
#   gen    (port 8001) fine-tuned small generator (grpo2_c15)
#   repair (port 8002) small repair model (repair_c15)
#   big    (port 8003) Qwen2.5-Coder-14B-Instruct-AWQ, used on escalation
# Usage: serve_loop.sh start|start-lora|start-genbase|stop. start-lora serves gen and repair as two LoRA adapters (rank 256,
# extracted by extract_lora.py) on one shared 1.5B base at port 8001, so the 14B gets the freed memory.
#  Logs: tinyrtl/runs/serve_<name>.log
cd "$(dirname "$0")/../.."
V=~/.conda/envs/rtlagent/bin
R=tinyrtl/runs
if [ "$1" = stop ]; then
  for n in gen repair big shared; do [ -f $R/serve_$n.pid ] && kill "$(cat $R/serve_$n.pid)" 2>/dev/null; rm -f $R/serve_$n.pid; done
  exit 0
fi
start() {  # name port model mem [extra]
  $V/vllm serve "$3" --port "$2" --served-model-name "$1" --gpu-memory-utilization "$4" --max-model-len ${MAXLEN:-4096} \
    --enable-prefix-caching --disable-log-requests --seed 0 --max-num-seqs 64 --max-num-batched-tokens 4096 --generation-config vllm "${@:5}" > $R/serve_$1.log 2>&1 &
  echo $! > $R/serve_$1.pid
  for _ in $(seq 300); do curl -sf localhost:$2/v1/models > /dev/null && { echo "$1 up on :$2"; return; }; kill -0 "$(cat $R/serve_$1.pid)" 2>/dev/null || break; sleep 2; done
  echo "$1 failed to start"; tail -20 $R/serve_$1.log; exit 1
}
if [ "$1" = start-genbase ]; then  # traffic-aware: the hot model (gen) is the base, only repair is a LoRA
  # optional: SMALL_MEM / TOTAL_MEM fractions to emulate a smaller card (default 0.27 / 0.94 of 24 GB)
  start gen 8001 $PWD/$R/grpo2_c15/final ${SMALL_MEM:-0.27} --enable-lora --max-lora-rank 256 --max-loras 1 \
    --lora-modules repair=$PWD/$R/lora/repair_on_gen_r256
  start big 8003 Qwen/Qwen2.5-Coder-14B-Instruct-AWQ ${TOTAL_MEM:-0.94} --quantization awq_marlin --max-num-seqs 32 ${BIG_EXTRA:-}
  exit 0
fi
if [ "$1" = start-joint ]; then  # one multi-task model (joint_c15) answers both gen and repair; no LoRA
  start gen 8001 $PWD/$R/${JOINT:-joint_c15}/final ${SMALL_MEM:-0.27} --served-model-name gen repair ${SMALL_EXTRA:-}
  start big 8003 ${BIG_MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct-AWQ} ${TOTAL_MEM:-0.94} --quantization awq_marlin --max-num-seqs 32 ${BIG_EXTRA:-}
  exit 0
fi
if [ "$1" = start-lora ]; then
  start shared 8001 Qwen/Qwen2.5-Coder-1.5B-Instruct 0.27 --enable-lora --max-lora-rank 256 --max-loras 2 \
    --lora-modules gen=$PWD/$R/lora/gen_r256 repair=$PWD/$R/lora/repair_r256
  start big 8003 Qwen/Qwen2.5-Coder-14B-Instruct-AWQ 0.94 --quantization awq_marlin --max-num-seqs 32
  exit 0
fi
start gen 8001 $PWD/$R/grpo2_c15/final 0.21
start repair 8002 $PWD/$R/repair_c15/final 0.42
start big 8003 Qwen/Qwen2.5-Coder-14B-Instruct-AWQ 0.94 --quantization awq_marlin --max-num-seqs 32
