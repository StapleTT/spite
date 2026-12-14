#!/usr/bin/env bash
# Train the 9B from scratch: the three SFT stages (relevant chat, toxic chat, comebacks), then a distill stage on
# the best replies from the 4B's rounds (make_distill.py), then eval. About 4.5 hours on a 16 GB card in fp8.
#   setsid nohup bash run_9b.sh > logs_9b.txt 2>&1 &
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=.venv/bin/python; M=unsloth/Qwen3.5-9B-Base; R=runs/9b
C="--model $M --seq-len 4096 --lora-r 32 --samples 0 --resume"
$P train.py $C --data tokens_f --out $R/b1-relevant --grad-accum 4 --lr 2e-4 --warmup 30 --eval-every 200 --save-every 100
$P train.py $C --data tokens_toxall --out $R/b2-toxall --init-adapter $R/b1-relevant/final --freeze-mlp --grad-accum 2 --lr 1e-4 --warmup 10 --eval-every 200 --save-every 100
$P train.py $C --data tokens_comeback --out $R/b3-comeback --init-adapter $R/b2-toxall/final --freeze-mlp --grad-accum 1 --lr 1e-4 --warmup 5 --eval-every 50 --save-every 50
[ -d tokens_distill ] || $P make_distill.py --pairs $(ls pairs_r3[6-9].jsonl pairs_r4[0-7].jsonl) --out tokens_distill
$P train.py $C --data tokens_distill --out $R/d1-distill --init-adapter $R/b3-comeback/final --freeze-mlp --grad-accum 1 --lr 1e-4 --warmup 10 --eval-every 1000 --save-every 100
$P eval.py --model $M --adapter $R/d1-distill/final --name 9b-d1
$P selfchat_eval.py --model $M --adapter $R/d1-distill/final --name 9b-d1
$P bench.py --model $M --adapter $R/d1-distill/final --name spite-9b-d1
