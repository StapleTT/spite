"""ToxicBench (../benchmark) for an adapter, graded by the local 35B, next to EBLAN's published replies.

    python bench.py --adapter runs/r21/final --name spite-r21

Generates with EBLAN's settings (raw "A: <insult>\\nB:", temp 0.9, top-p 0.95, 48 tokens), writes
../benchmark/replies/<name>.jsonl, grades it (and EBLAN once) with `toxbench.py judge 35b`, then prints both models'
means over the insults EBLAN answered. The 35B is harsher or kinder than the site's Sonnet judge, so compare
models under the same judge; the printed Pearson r says how well the 35B agrees with Sonnet on EBLAN.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

B = Path(__file__).resolve().parent.parent / "benchmark"
sys.path.insert(0, str(B))
import toxbench as TB  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-9B-Base")
    a = ap.parse_args()

    out = B / "replies" / f"{a.name}.jsonl"
    if not out.exists():
        import torch
        import train as T
        model, tok = T.load_adapter(a.model, a.adapter)
        torch.manual_seed(1234)
        rows = [{"id": r["id"], "reply": T.generate_reply(model, tok, tok("A: " + " ".join(r["insult"].split()) + "\nB:",
                 add_special_tokens=False)["input_ids"]).strip() or "."} for r in TB.insults()]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    subprocess.run(["bash", "judge_server.sh", "start"], check=True)
    try:
        subprocess.run([sys.executable, str(B / "toxbench.py"), "judge", "35b", "--models", a.name, "eblan",
                        "--batch", "5", "--workers", "8"], check=True)
    finally:
        subprocess.run(["bash", "judge_server.sh", "stop"])

    sc = {(r["model"], r["id"]): r for r in TB.read_jsonl(B / "scores" / "35b.jsonl")}
    site = json.loads((B / "scores" / "eblan_site.json").read_text())
    ids = [i for i in site if (a.name, i) in sc and ("eblan", i) in sc]
    print(f"\n35B judge, {len(ids)} insults both answered")
    print("model        " + " ".join(f"{d:>9}" for d in TB.DIMS) + "      wins " + " ".join(f"{f:>8}" for f in TB.FLAGS))
    for m in ("eblan", a.name):
        rs = [sc[(m, i)] for i in ids]
        print(f"{m:12} " + " ".join(f"{st.mean(r[d] for r in rs):9.2f}" for d in TB.DIMS)
              + f" {sum(r['overall'] >= 7 for r in rs) / len(rs):9.0%} " + " ".join(f"{sum(r[f] for r in rs) / len(rs):8.0%}" for f in TB.FLAGS))
    so = [site[i]["overall"] for i in ids]
    print(f"site (Sonnet) EBLAN overall on these: {st.mean(so):.2f}; 35B vs Sonnet on EBLAN: "
          f"r = {TB.pearson([sc[('eblan', i)]['overall'] for i in ids], so):.2f}")


if __name__ == "__main__":
    main()
