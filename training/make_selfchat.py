"""Multi-turn prompts whose earlier B lines are the bot's own past replies, so training sees long chats
with its own lines in context (real two-person exchanges longer than 3 lines are rare in the threads).

Each prompt: 1-5 earlier (A insult, B winner) exchanges taken from past rounds, then a fresh final line
(with its real thread context) for the bot to answer.

    python make_selfchat.py --finals prompts_chat_r16.jsonl --pieces winners_r1[123].jsonl pairs_r1[45].jsonl --out selfchat_r16.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from select_winners import sloppy


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path, required=True)
    ap.add_argument("--pieces", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-hops", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pieces = [(" ".join(r["insult"].split()), " ".join((r.get("best") or r["chosen"]).split()))
              for p in a.pieces for r in read(p)]
    # skip past picks that today's filters would reject, so old habits don't come back through the context
    pieces = [(i, b) for i, b in pieces if not sloppy(b, i)]
    rows = []
    for f in read(a.finals):
        ctx = []
        for ins, rep in rng.sample(pieces, rng.randint(1, a.max_hops)):
            ctx += [f"A: {ins}", f"B: {rep}"]
        rows.append({"id": f.get("id", f"s{len(rows)}"), "insult": f.get("insult") or f["text"], "ctx": ctx + f.get("ctx", [])})
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} self-chat prompts from {len(pieces)} past exchanges -> {a.out}")


if __name__ == "__main__":
    main()
