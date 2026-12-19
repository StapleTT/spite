#!/usr/bin/env bash
# Supervised round: 35B teacher answer-then-insult lines (teach_sft.py) + the model's own replies -> SFT -> evals.
#   bash sft_round.sh <round number> <init adapter dir>
# Steps whose output already exists are skipped, so rerunning resumes.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$1; INIT=$2
P=.venv/bin/python; M=${MODEL:-unsloth/Qwen3.5-9B-Base}
TEACH=${TEACH:-teach_r$N.jsonl}
if [ ! -f $TEACH ]; then
  bash judge_server.sh start
  trap 'bash judge_server.sh stop' EXIT
  $P teach_sft.py --questions ext/questions.jsonl:${NQ:-3700} ext/arith_questions.jsonl:${NA:-600} --prompts prompts_r51.jsonl:${NO:-3700} --seed $N --out $TEACH
  bash judge_server.sh stop; trap - EXIT
fi
if [ ! -d runs/r$N/final ]; then
  rm -rf tokens_r$N
  $P build_sft.py $TEACH --own pairs_r49.jsonl pairs_r50.jsonl pairs_r51.jsonl --own-share ${OWN_SHARE:-0.4} \
    --fu-repeat ${FU_REPEAT:-1} --out tokens_r$N
  # r52: a whole human comeback shard was ~2/3 of the tokens and pulled the model back to generic insults; opt-in only
  if [ "${COMEBACK:-0}" = 1 ]; then
    SH=$(printf %05d $((N % 9))); cp tokens_comeback/train-$SH.bin tokens_r$N/train-00001.bin; cp tokens_comeback/train-$SH.idx tokens_r$N/train-00001.idx
  fi
  rm -rf runs/r$N
  $P train.py --model $M --seq-len 4096 --lora-r 32 --samples 0 --data tokens_r$N --out runs/r$N --init-adapter $INIT \
    ${FREEZE---freeze-mlp} --lr ${LR:-1e-4} --grad-accum 1 --warmup 10 --eval-every 1000 --save-every 1000
fi
$P eval.py --model $M --adapter runs/r$N/final --name r$N
$P eval.py --model $M --adapter runs/r$N/final --name r$N-qa --prompts eval_questions.jsonl --n 4
$P eval.py --model $M --adapter runs/r$N/final --name r$N-math --prompts eval_arith.jsonl --n 2
$P make_arith.py evals/r$N-math.rows.jsonl
$P eval.py --model $M --adapter runs/r$N/final --name r$N-fu --prompts eval_followups.jsonl --n 2
$P selfchat_eval.py --model $M --adapter runs/r$N/final --name r$N
$P bench.py --model $M --adapter runs/r$N/final --name spite-r$N
echo SFT_ROUND_DONE
