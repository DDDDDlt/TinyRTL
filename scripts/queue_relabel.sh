#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
J=~/.conda/envs/jevlite/bin/python; D=tinyrtl/data; L=tinyrtl/runs/queue.log
$J tinyrtl/scripts/label_samples.py $D/samples/rc_c15_heldout.jsonl $D/samples/rc_c15_heldout.labeled.jsonl >> $L 2>&1
$J tinyrtl/scripts/label_samples.py $D/samples/gptoss_teacher.jsonl $D/samples/gptoss_teacher.labeled.jsonl >> $L 2>&1
echo PHASE2_DONE >> $L
