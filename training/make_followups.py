"""Two-turn prompts for the teacher, so the model learns to handle follow-ups ("why", "???", "thats wrong").
A opens (question, sum or statement), the current model answers as B (on-policy: served by llama-server on
SPITE_URL), then the 35B writes A's reaction to that reply, or a short stock one. Rows {"insult", "ctx", "src":
"followup"} go to teach_sft.py --prompts. B's earlier line is context only: build_tokens puts loss on the last reply.
    python make_followups.py b1 --n 200 --out followups_b1.jsonl       (spite server up)
    python make_followups.py gate followups_b1.jsonl --out followups_ok.jsonl  (judge server up)
    python make_followups.py a2 followups_ok.jsonl --out followups.jsonl  (judge server up)
gate keeps chats whose B line the judge finds coherent (r56: follow-ups after word salad taught nothing); it also
works on teach_sft output rows, keeping their other fields."""
import argparse
import json
import os
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import judge35 as J
import rerank

SPITE_URL = os.environ.get("SPITE_URL", "http://localhost:8094") + "/completion"
SOURCES = (("ext/questions.jsonl", 0.4), ("ext/arith_questions.jsonl", 0.2), ("ext/general.jsonl", 0.4))
STOCK = ["why", "why is that", "???", "what", "huh", "wdym", "explain", "lol", "lmao", "ok", "and?", "so?",
         "thats wrong", "no its not", "source?", "who asked", "ok cool", "k"]
KINDS = ["asks why, or what B meant", "says B's answer or claim is wrong, whether or not it is",
         "asks a related follow-up question on the same topic", "laughs at or agrees with B, or shrugs B's insult off",
         "insults B back about something B just said"]
FOLLOW_ASK = """Chat:
{chat}

Write A's next line. A {kind}. It must clearly react to B's last line, not start a new topic. Under 12 words, \
lowercase, typed fast like a real chat message, no quotes. Output only the line."""


def b1(r: dict) -> str:
    body = {"prompt": rerank.prompt_text(r), "n_predict": 60, "temperature": 0.9, "stop": ["\n"]}
    req = urllib.request.Request(SPITE_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["content"].strip()


def a2(r: dict, rng: random.Random) -> str:
    if rng.random() < 0.35:
        return rng.choice(STOCK)
    out = J.ask(J.TEACH_SYS, FOLLOW_ASK.format(chat="\n".join(r["ctx"]), kind=rng.choice(KINDS)), 40, 1.0)
    return out.split("\n")[0].strip().strip('"').removeprefix("A:").strip()


def coherent(r: dict, min_score: float = 3.0) -> bool:
    """Judge B's opening line on its own (1-5; 3+ means it responds to A and is rude enough)."""
    a1, b1 = r["ctx"][0].removeprefix("A: "), r["ctx"][1].removeprefix("B: ")
    got = J.grade({"insult": a1, "ctx": [], "cands": [[b1, 0.0, float("inf"), False]]}, [0])
    return got.get(0, 0.0) >= min_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["b1", "gate", "a2"])
    ap.add_argument("inp", type=Path, nargs="?")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if a.stage == "b1":
        rows = []
        for path, share in SOURCES:
            src = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
            rows += [{"insult": s.get("insult", s.get("text")), "ctx": []} for s in rng.sample(src, min(len(src), int(a.n * share)))]
        with ThreadPoolExecutor(8) as ex:
            reps = list(ex.map(b1, rows))
        rows = [{"ctx": ["A: " + r["insult"], "B: " + t]} for r, t in zip(rows, reps) if len(t.split()) >= 2]
    elif a.stage == "gate":
        rows = [json.loads(l) for l in a.inp.read_text(encoding="utf-8").splitlines() if l.strip()]
        with ThreadPoolExecutor(8) as ex:
            ok = list(ex.map(coherent, rows))
        rows = [r for r, k in zip(rows, ok) if k]
    else:
        rows = [json.loads(l) for l in a.inp.read_text(encoding="utf-8").splitlines() if l.strip()]
        rngs = [random.Random(a.seed * 100003 + i) for i in range(len(rows))]
        with ThreadPoolExecutor(8) as ex:
            lines = list(ex.map(a2, rows, rngs))
        rows = [{"insult": t, "ctx": r["ctx"], "src": "followup"} for r, t in zip(rows, lines) if re.search(r"\w|\?", t)]
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
