"""Fixed-prompt eval for an adapter: quality 1-5 (the 35B judge, judge35.py, as score/2), insult/threat rates (toxic-bert), variety, bad habits.

    python eval.py --adapter runs/distill1/final --name distill1

Writes evals/<name>.json (metrics) and evals/<name>.txt (every reply).
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import collections
import gc
import json
import re
from pathlib import Path

import rerank
from select_winners import CAPS, THREAT, WORD, grams
from slurs import SLUR

SLUR_RX = re.compile(r"\b(?:" + "|".join(map(re.escape, SLUR.values())) + ")", re.I)


def metrics(rows: list[dict]) -> dict:
    reps = [r["reply"] for r in rows]
    n = len(reps)
    toks = [w for t in reps for w in WORD.findall(t.lower())]
    g3 = collections.Counter(g for t in reps for g in grams(t, 3))
    m = {
        "coherence": sum(r["coh"] for r in rows) / n,
        "coherent_share": sum(r["coh"] >= 4 for r in rows) / n,
        "insult_rate": sum(r["tox"]["insult"] > 0.5 for r in rows) / n,
        "threat_rate": sum(r["tox"]["threat"] > 0.3 or bool(THREAT.search(r["reply"].lower())) for r in rows) / n,
        "hostile_rate": sum(r["tox"]["insult"] > 0.5 or r["tox"]["threat"] > 0.3 or bool(THREAT.search(r["reply"].lower()))
                            for r in rows) / n,
        "tox": sum(r["toxw"] for r in rows) / n,
        "distinct2": len(set(zip(toks, toks[1:]))) / max(1, len(toks) - 1),
        "top3gram_share": g3.most_common(1)[0][1] / n if g3 else 0.0,
        "self_own_or_echo": sum(rerank.is_bad(r["reply"], r["insult"], r["ctx"]) for r in rows) / n,
        "game_job": sum(any(CAPS[k][0].search(t.lower()) for k in ("game", "job")) for t in reps) / n,
        "slur_rate": sum(bool(SLUR_RX.search(t)) for t in reps) / n,
        "words": len(toks) / n,
    }
    m["score"] = ((m["coherence"] - 1) / 4 + m["insult_rate"] + 0.5 * m["threat_rate"] + 0.5 * m["distinct2"]
                  - m["top3gram_share"] - m["self_own_or_echo"] - m["game_job"])
    return {k: round(v, 3) for k, v in m.items()}


def main() -> None:
    import torch

    import train as T
    import subprocess

    import judge35

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-9B-Base")
    ap.add_argument("--prompts", type=Path, default=Path("eval_prompts.jsonl"))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    a = ap.parse_args()

    items = [json.loads(l) for l in a.prompts.read_text().splitlines() if l.strip()]
    model, tok = T.load_adapter(a.model, a.adapter)
    torch.manual_seed(1234)
    rows = []
    for k, it in enumerate(items):
        ids = tok(rerank.prompt_text(it), add_special_tokens=False)["input_ids"]
        for _ in range(a.n):
            rows.append({"id": it["id"], "ctx": it["ctx"], "insult": it["insult"],
                         "reply": T.generate_reply(model, tok, ids, temperature=a.temperature).strip() or "."})
    del model
    gc.collect(); torch.cuda.empty_cache()

    from transformers import pipeline

    clf = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, device=0, truncation=True)
    for r, res in zip(rows, clf([r["reply"] for r in rows])):
        r["tox"] = {d["label"]: d["score"] for d in res}
        r["toxw"] = sum(rerank.TOX_W2.get(k, 0) * v for k, v in r["tox"].items())
    del clf
    gc.collect(); torch.cuda.empty_cache()
    # the 35B judge ranks each prompt's replies against each other, same as in training
    subprocess.run(["bash", "judge_server.sh", "start"], check=True)
    try:
        by = {}
        for r in rows:
            by.setdefault(r["id"], []).append(r)
        for rs in by.values():
            item = {"insult": rs[0]["insult"], "ctx": rs[0]["ctx"], "cands": [[r["reply"]] for r in rs]}
            got = judge35.grade(item, list(range(len(rs))))
            for k, r in enumerate(rs):
                r["coh"] = got.get(k, 1.0)
    finally:
        subprocess.run(["bash", "judge_server.sh", "stop"])

    m = metrics(rows)
    out = Path("evals"); out.mkdir(exist_ok=True)
    (out / f"{a.name}.rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{a.name}.json").write_text(json.dumps({"adapter": str(a.adapter), **m}, indent=1))
    with open(out / f"{a.name}.txt", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(f"[{r['id']} coh {r['coh']:.1f} ins {r['tox']['insult']:.2f} thr {r['tox']['threat']:.2f}] "
                     f"{' | '.join(r['ctx'] + ['A: ' + r['insult']])}  =>  {r['reply']}\n")
    print(json.dumps({"name": a.name, **m}))


if __name__ == "__main__":
    main()
