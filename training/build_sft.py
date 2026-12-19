"""Token data for a supervised round: the teacher's answer-then-insult lines (teach_sft.py output, filtered and run
through select_winners' stock-phrase caps and n-gram budget) mixed with the model's own judge-picked replies to
non-questions (chosen side of DPO pairs), so it learns to answer without losing its own voice.
    python build_sft.py teach_full.jsonl --own pairs_r49.jsonl pairs_r50.jsonl pairs_r51.jsonl --out tokens_r52"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import select_winners as W
import teach_sft as T


def grams_of(rows: list[dict]) -> Counter:
    return Counter(g for r in rows for g in W.grams(r["best"], 3))


def cap_grams(rows: list[dict], share: float, total: int = 0, gc: Counter | None = None) -> list[dict]:
    """Greedy: keep a line only while none of its 3-word phrases is already in share * total kept lines (r53's data
    had "suck my dick" in 123 of 5491). A line made only of answer words can't trip it."""
    cap, gc, out = max(3, int(share * (total or len(rows)))), gc or Counter(), []
    for r in rows:
        gs = W.grams(r["best"], 3)
        if all(gc[g] < cap for g in gs):
            gc.update(gs)
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("teach", type=Path)
    ap.add_argument("--own", type=Path, nargs="+", required=True)
    ap.add_argument("--own-share", type=float, default=0.4)
    ap.add_argument("--min-score", type=float, default=8.0, help="judge score out of 10")
    ap.add_argument("--budget", type=float, nargs=3, default=None, help="n-gram budget; r52's (0.02 0.01 0.006) kept 287 of 7153 lines")
    # r52: the model-tuned 0.12/0.10 f/r slur caps kept 287 of 7153 teacher lines; r54: one slur is in 64% of the
    # teacher's lines, so even 0.35 kept 540. The 3-gram cap does the anti-word-bank work instead
    ap.add_argument("--cap", nargs="*", default=["f_slur=1", "r_slur=1", "google=0.06", "adj_fuck=0.06"],
                    help="override select_winners.CAPS shares, name=share")
    ap.add_argument("--min-teach", type=int, default=2000, help="fail (no training) with fewer teacher lines than this")
    ap.add_argument("--max-3gram", type=float, default=0.005, help="no 3-word phrase in more than this share of lines")
    ap.add_argument("--fu-repeat", type=int, default=1, help="train follow-up teacher lines (id fu_*) this many times")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default="unsloth/Qwen3.5-9B-Base")
    a = ap.parse_args()

    for kv in a.cap:
        k, v = kv.split("=")
        W.CAPS[k] = (W.CAPS[k][0], float(v))
    rows = [json.loads(l) for l in a.teach.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:  # select_winners' format: judge score on the 1-5 scale, failing lines dropped
        r["cands"] = [c[:4] + [c[4] / 2] for c in r["cands"] if T.passes(c, a.min_score)]
    teach = W.select([r for r in rows if r["cands"]], budget=tuple(a.budget) if a.budget else None)

    seen, own = {r["insult"] for r in rows}, {}
    for f in a.own:
        for p in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if not W.QUESTION.search(p["insult"].lower()) and p["insult"] not in seen:
                own.setdefault(p["chosen"].lower(), {"insult": p["insult"], "ctx": p["ctx"], "best": p["chosen"]})
    own = list(own.values())
    rng = random.Random(0)
    rng.shuffle(own)
    teach = cap_grams(teach, a.max_3gram)
    if len(teach) < a.min_teach:
        raise SystemExit(f"only {len(teach)} teacher lines after the caps (--min-teach {a.min_teach}): not training on that")
    k = min(len(own), int(len(teach) * a.own_share / (1 - a.own_share)))
    own = cap_grams(own, a.max_3gram, len(teach) + k, grams_of(teach))[:k]
    win = teach + own + [r for r in teach if str(r["id"]).startswith("fu_")] * (a.fu_repeat - 1)
    rng.shuffle(win)
    print(f"{len(teach)} teacher lines ({sum(str(r['id']).startswith('fu_') for r in teach)} follow-ups, x{a.fu_repeat}) "
          f"from {len(rows)} prompts + {len(own)} own replies")
    W.S.build_tokens(win, a.out, Path("tokens_comeback"), a.tokenizer)
    a.out.with_suffix(".jsonl").write_text("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in win), encoding="utf-8")


if __name__ == "__main__":
    main()
