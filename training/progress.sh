#!/usr/bin/env bash
# Live progress of the running round: bash progress.sh   (Ctrl-C to quit; read-only, safe to run any time)
cd "$(dirname "$0")"
STAGES=(mine_prompts make_selfchat build_prompts sample judge35 make_coh_pairs dpo eval selfchat_eval bench)
bar() { local w=40 f=$(( $1 * 40 / ($2 > 0 ? $2 : 1) )); printf '[%s%s] %3d%%' "$(printf '%*s' $f '' | tr ' ' '#')" "$(printf '%*s' $((w - f)) '' | tr ' ' '-')" $(( $1 * 100 / ($2 > 0 ? $2 : 1) )); }
while true; do
  LOG=$(ls -t logs_r*.txt 2>/dev/null | head -1)
  RUN=$(pgrep -af 'bash round.sh' | grep -v pgrep | awk '{print $4}' | head -1)
  CUR=""; for s in "${STAGES[@]}"; do pgrep -f "python ${s}\.py" >/dev/null && CUR=$s; done
  K=0; for i in "${!STAGES[@]}"; do [ "${STAGES[$i]}" = "$CUR" ] && K=$((i + 1)); done
  # last "N/M" counter in the log, ignoring model-loading bars
  LINE=$(tail -c 20000 "$LOG" | tr '\r' '\n' | grep -E '[0-9]+/[0-9]+' | grep -v 'Loading weights' | tail -1)
  read -r A B < <(echo "$LINE" | grep -oE '[0-9]+/[0-9]+' | head -1 | tr / ' ')
  clear
  if [ -z "$RUN" ]; then echo "no round running (last log: $LOG)"; tail -n 3 "$LOG" | cut -c1-120
  else
    echo "round $RUN   $(date +%T)   log: $LOG"
    echo
    printf 'round  %-15s ' "stage $K/${#STAGES[@]}"; bar "$K" "${#STAGES[@]}"; echo
    printf 'stage  %-15s ' "${CUR:-starting}"; [ -n "$A" ] && { bar "$A" "$B"; echo "  $A/$B"; } || echo "(no counter yet)"
    echo; echo "$LINE" | cut -c1-120
  fi
  sleep 2
done
