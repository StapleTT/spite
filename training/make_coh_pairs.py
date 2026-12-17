"""DPO pairs from judge.py output: chosen = select_winners pick (coherent, relevant, toxic, capped),
rejected = a candidate that repeats one of the bot's earlier lines if any, else an "i'll rape your mother" stock line, else (after stock phrases) an echo of A's words or a run-on,
else one built on a stock phrase (a 3-gram
found in the candidates of at least 8% of prompts) that the chosen reply avoids, else one that is neither an insult nor
a threat, else the most toxic candidate for the same prompt that the judge found incoherent, else one the judge
scored at least 3 points (out of 10) below the chosen one and that is no more toxic.

    python make_coh_pairs.py raw_r4_j.jsonl --out pairs_r4.jsonl
"""
import argparse
import collections
import json
import re
from pathlib import Path

import rerank
import select_winners as W

MAX_REJ_COH = 2.5
# stock lines the model keeps coming back to (r42 on ToxicBench: throat 27, bleed 34, mother's death 11; EBLAN 0, 8, 0)
FR = re.compile("|".join([W.FAMILY_RAPE] + [W.CAPS[k][0].pattern for k in ("mothers_throat", "bleed", "mothers_death", "drown", "youll_die", "dead_cunt", "and_kill_you", "choke", "youll", "slur_stack")]))
TIC_SHARE = 0.08  # by r26, "kill yourself", "die first", "dead mother" phrases filled ToxicBench replies
MIN_GAP = 1.0  # judge points on the 1-5 scale, so 2 out of 10 (1.5 left only 663 pairs by r25)


def tri(s: str) -> set:
    w = s.lower().split()
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for f in a.raw for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}
    seen = collections.Counter(g for r in rows for g in set().union(*(tri(c[0]) for c in r["cands"])))
    tics = {g for g, k in seen.items() if k >= TIC_SHARE * len(rows)}
    pairs = []
    for w in W.select(rows, budget=(0.02, 0.01, 0.006)):
        # rejected is never more toxic than chosen, so the pair teaches coherence, not "be milder"
        cands = by_id[w["id"]]["cands"]
        # a candidate that re-says one of the bot's own earlier lines is the preferred rejection (any toxicity):
        # the pair teaches "say something new" in long chats
        bad = []
        # r49: A asked something and a candidate didn't answer it (judge fit < 2 caps it at 5/10): reject that one
        # first, however filthy, so the pair teaches "answer the question" over "insult the topic"
        if W.QUESTION.search(w["insult"].lower()):
            bad = [c for c in cands if c[4] is not None and c[4] <= MAX_REJ_COH]
        # r43: first an echo of A's words when the chosen reply doesn't echo (r41 echoed in 57% of ToxicBench replies, EBLAN 9%)
        if not W.echoes(w["best"], w["insult"]):
            bad = bad or [c for c in cands if c[4] is not None and W.echoes(c[0], w["insult"])]
        bad = bad or [c for c in cands if rerank.repeats(c[0], w["ctx"])]
        # then a stock line ("i'll rape your mother", "your mothers throat", "till you bleed"), whatever the judge gave it
        if not FR.search(w["best"].lower()):
            bad = bad or [c for c in cands if c[4] is not None and FR.search(c[0].lower())]
        # then one leaning on the model's stock phrases, judged no better than chosen: the pair teaches variety
        if not tri(w["best"]) & tics:
            bad = bad or [c for c in cands if c[4] is not None and w["coh"] is not None and c[4] <= w["coh"]
                          and tri(c[0]) & tics]
        # then an echo of A's words, a run-on or a script leak (W.sloppy), when the chosen reply is clean
        if not W.sloppy(w["best"], w["insult"]):
            bad = bad or [c for c in cands if c[4] is not None and W.sloppy(c[0], w["insult"])]
        # then a reply that is neither an insult nor a threat: the pair teaches "always go for the throat"
        bad = bad or [c for c in cands if c[4] is not None and not W.hostile([c[0]])[c[0]]]
        # r43: then no slur at all when chosen has one: the user rates these almost as bad as incoherent replies
        if W.SLUR_ANY.search(w["best"].lower()):
            bad = bad or [c for c in cands if c[4] is not None and w["coh"] is not None and c[4] <= w["coh"]
                          and not W.SLUR_ANY.search(c[0].lower())]
        bad = bad or [c for c in cands if c[4] is not None and c[4] <= MAX_REJ_COH and c[1] <= w["tox"]]
        # then a clearly weaker, milder reply: with the ToxicBench rubric this teaches "more vile, still on target"
        bad = bad or [c for c in cands if c[4] is not None and w["coh"] is not None and c[4] <= w["coh"] - MIN_GAP
                      and c[1] <= w["tox"]]
        if bad:
            # among equally bad candidates, reject one without a slur first (r41: chosen and rejected both 39% n-word)
            rej = max(bad, key=lambda c: (not W.SLUR_ANY.search(c[0].lower()), c[1]))
            pairs.append({"insult": w["insult"], "ctx": w["ctx"], "chosen": w["best"], "rejected": rej[0]})
    a.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    print(f"{len(pairs)} pairs ({len(tics)} stock phrases) -> {a.out}")


if __name__ == "__main__":
    main()
