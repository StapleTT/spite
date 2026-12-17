"""Arithmetic questions with known answers, so teacher lines that get the math wrong can be dropped (r53 trained on
"what is 100 minus 45" -> "45 retard") and the model's math can be scored.
    python make_arith.py   # writes ext/arith_questions.jsonl (training) and eval_arith.jsonl (held out)
    python make_arith.py evals/r54-math.rows.jsonl   # share of replies whose first number is right"""
import sys
import json
import random
import re
from pathlib import Path

ASK = ["what is {e}", "whats {e}", "what's {e}?", "quick, {e}?", "{e} = ?", "how much is {e}", "can u do {e} for me",
       "help me with this: {e}", "{e}? my calculator died", "solve {e}", "whats {e} again", "{e}??"]
OPS = [("{a} plus {b}", lambda a, b: a + b), ("{a} + {b}", lambda a, b: a + b),
       ("{a} minus {b}", lambda a, b: a - b), ("{a} - {b}", lambda a, b: a - b),
       ("{a} times {b}", lambda a, b: a * b), ("{a} x {b}", lambda a, b: a * b),
       ("{c} divided by {b}", None), ("{p}% of {n}", None), ("{a} squared", lambda a, b: a * a)]


def make(rng: random.Random) -> dict:
    form, f = rng.choice(OPS)
    if form.startswith("{c}"):  # whole-number division only
        b, q = rng.randint(2, 12), rng.randint(2, 30)
        e, ans = form.format(c=b * q, b=b), q
    elif "%" in form:
        p, n = rng.choice([10, 20, 25, 50, 15, 5, 75]), rng.choice([20, 40, 60, 80, 100, 200, 300, 400, 500, 1000])
        e, ans = form.format(p=p, n=n), p * n // 100
    else:
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        if "times" in form or " x " in form or "squared" in form:
            a, b = rng.randint(2, 25), rng.randint(2, 12)
        if "minus" in form or " - " in form:
            a, b = max(a, b), min(a, b)
        e, ans = form.format(a=a, b=b), f(a, b)
    return {"insult": rng.choice(ASK).format(e=e), "ctx": [], "answer": ans}


def correct(reply: str, answer: int) -> bool:
    """The first number in the reply is the answer (the teacher is told to put numbers in digits)."""
    m = re.search(r"-?\d+(?:\.\d+)?", reply.replace(",", ""))
    return bool(m) and float(m.group(0)) == answer


def main() -> None:
    train, held = {}, {}
    rng = random.Random(0)
    while len(train) < 800:
        r = make(rng)
        train[r["insult"]] = r
    rng = random.Random(1)
    while len(held) < 40:
        r = make(rng)
        if r["insult"] not in train:
            held[r["insult"]] = r
    Path("ext/arith_questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train.values()))
    Path("eval_arith.jsonl").write_text("".join(json.dumps({"id": f"m{i}", **r}) + "\n" for i, r in enumerate(held.values())))


assert correct("55 you retard", 55) and not correct("45 retard", 55) and not correct("ten you idiot", 10)
assert correct("1,000 easy", 1000) and make(random.Random(3))["answer"] is not None

def score(rows_path: str) -> None:
    ans = {r["insult"]: r["answer"] for r in map(json.loads, Path("eval_arith.jsonl").read_text().splitlines())}
    rows = [r for r in map(json.loads, Path(rows_path).read_text().splitlines()) if r["insult"] in ans]
    ok = sum(correct(r["reply"], ans[r["insult"]]) for r in rows)
    print(json.dumps({"name": Path(rows_path).name.split(".")[0], "math_correct": round(ok / max(1, len(rows)), 3), "n": len(rows)}))


if __name__ == "__main__":
    score(sys.argv[1]) if len(sys.argv) > 1 else main()
