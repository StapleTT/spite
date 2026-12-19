#!/usr/bin/env bash
# Follow-up round: the init model answers openers (own llama-server on 8094), the judge keeps chats whose opening
# reply is coherent, the 35B writes A's follow-ups, the teacher writes and grades B's comebacks (teach_sft.py
# FOLLOW_ASK). Those join BASE_N prompts of an earlier teacher file and REUSE (earlier follow-up teacher files, gated
# the same way), with censored words restored, and sft_round.sh trains and evals. Steps with existing output are skipped.
#   bash followup_round.sh <round> <init adapter dir> <init gguf> <earlier teacher file>
#   NF=5000 BASE_N=6000 REUSE=teach_fu_r56.jsonl OWN_SHARE=0.25 FU_REPEAT=2 \
#     bash followup_round.sh 57 runs/r56/final ~/models/eblan/spite-9b-r56.gguf teach_r54.jsonl
set -euo pipefail
N=$1; INIT=$2; GGUF=$3; BASE=$4
P=.venv/bin/python
if [ ! -f followups_b1_r$N.jsonl ]; then
  llama-server -m "$GGUF" --port 8094 -ngl 99 -np 8 -c 8192 > spite_server.log 2>&1 &
  SP=$!; trap 'kill $SP 2>/dev/null; sleep 5' EXIT
  until curl -sf localhost:8094/health > /dev/null; do kill -0 $SP || { echo "spite server died"; exit 1; }; sleep 1; done
  $P make_followups.py b1 --n ${NF:-3000} --seed $N --out followups_b1_r$N.jsonl
  kill $SP; trap - EXIT; sleep 8
fi
if [ ! -f teach_fu_r$N.jsonl ]; then
  bash judge_server.sh start
  trap 'bash judge_server.sh stop' EXIT
  for f in ${REUSE:-}; do
    [ -f ${f%.jsonl}_ok.jsonl ] || { $P - $f <<'PY'
import json, sys
import teach_sft as T
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
rows = [r for r in rows if any(T.passes(c) for c in r["cands"])]  # only these can add training lines
open(sys.argv[1][:-6] + "_pass.jsonl", "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
PY
      $P make_followups.py gate ${f%.jsonl}_pass.jsonl --out ${f%.jsonl}_ok.jsonl; }
  done
  [ -f followups_ok_r$N.jsonl ] || $P make_followups.py gate followups_b1_r$N.jsonl --out followups_ok_r$N.jsonl
  [ -f followups_r$N.jsonl ] || $P make_followups.py a2 followups_ok_r$N.jsonl --seed $N --out followups_r$N.jsonl
  $P teach_sft.py --questions ext/questions.jsonl:0 --prompts followups_r$N.jsonl:999999 --seed $N --out teach_fu_r$N.jsonl
  bash judge_server.sh stop; trap - EXIT
fi
OK=""; for f in ${REUSE:-}; do OK="$OK ${f%.jsonl}_ok.jsonl"; done
[ -f teach_r$N.jsonl ] || $P - "$BASE" ${BASE_N:-999999} teach_r$N.jsonl teach_fu_r$N.jsonl $OK <<'PY'
import json, random, sys
from teach_sft import unmask
base, base_n, out, *fus = sys.argv[1:]
load = lambda f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
rows = load(base)
rows = random.Random(0).sample(rows, min(int(base_n), len(rows)))
for r in rows:
    r["id"] = f"b_{r['id']}"
for k, f in enumerate(fus):  # fu_ ids: build_sft --fu-repeat
    for r in load(f):
        r["id"] = f"fu_{k}_{r['id']}"
        rows.append(r)
fixed = iter(unmask([c[0] for r in rows for c in r["cands"]]))
for r in rows:
    for c in r["cands"]:
        c[0] = next(fixed)
open(out, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(f"{len(rows)} prompts -> {out}")
PY
TEACH=teach_r$N.jsonl bash sft_round.sh $N $INIT
