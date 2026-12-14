"""Turn earlier rounds' chosen replies into an SFT dataset, so a new base model starts where the last one ended.

    python make_distill.py --pairs pairs_r4[0-7].jsonl --out tokens_distill

Keeps each round's DPO-chosen reply if it passes today's filters (not sloppy, no stock line), once per reply.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import select_winners as W
from make_coh_pairs import FR
from selection import build_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-from", type=Path, default=Path("tokens_comeback"))
    ap.add_argument("--tokenizer", default="unsloth/Qwen3.5-9B-Base")
    a = ap.parse_args()

    keep, seen, why = [], set(), collections.Counter()
    for f in a.pairs:
        for p in map(json.loads, open(f)):
            b = p["chosen"]
            reason = ("dup" if b.lower() in seen else "sloppy" if W.sloppy(b, p["insult"])
                      else "stock" if FR.search(b.lower()) else None)
            if reason:
                why[reason] += 1
                continue
            seen.add(b.lower())
            keep.append({**p, "best": b})
    print(f"kept {len(keep)}, dropped {dict(why)}")
    build_tokens(keep, a.out, a.val_from, a.tokenizer)


if __name__ == "__main__":
    main()
