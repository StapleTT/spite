"""Long-chat repetition check: scripted 8-turn chats where the A lines come from eval_prompts.jsonl and the
bot's replies are fed back as context, like a real web-UI chat.
self_repeat = share of replies (turn 2+) that mostly re-say an earlier reply in the same chat;
mean_max_overlap = average word Jaccard with the most similar earlier reply.

    python selfchat_eval.py --model unsloth/Qwen3.5-9B-Base --adapter runs/r15/final --name r15
"""
import argparse
import json
import random
from pathlib import Path

import rerank


def main() -> None:
    import torch

    import train as T

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-9B-Base")
    ap.add_argument("--chats", type=int, default=24)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    a = ap.parse_args()

    lines = [" ".join(json.loads(l)["insult"].split()) for l in Path("eval_prompts.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(7)
    model, tok = T.load_adapter(a.model, a.adapter)
    torch.manual_seed(1234)
    chats, rep, n, ov = [], 0, 0, 0.0
    for c in range(a.chats):
        ctx = []
        for msg in rng.sample(lines, a.turns):
            it = {"insult": msg, "ctx": ctx}
            ids = tok(rerank.prompt_text(it), add_special_tokens=False)["input_ids"]
            reply = T.generate_reply(model, tok, ids, temperature=a.temperature).strip() or "."
            if any(l.startswith("B:") for l in ctx):
                n += 1
                rep += rerank.repeats(reply, ctx)
                rw = rerank.words(reply)
                ov += max(len(rw & (bw := rerank.words(l[2:]))) / max(1, len(rw | bw)) for l in ctx if l.startswith("B:"))
            ctx = ctx + [f"A: {msg}", f"B: {reply}"]
        chats.append(ctx)
    m = {"self_repeat": round(rep / n, 3), "mean_max_overlap": round(ov / n, 3)}
    out = Path("evals"); out.mkdir(exist_ok=True)
    (out / f"{a.name}.selfchat.txt").write_text("\n\n".join("\n".join(c) for c in chats) + "\n", encoding="utf-8")
    (out / f"{a.name}.selfchat.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({"name": a.name, **m}))


if __name__ == "__main__":
    main()
