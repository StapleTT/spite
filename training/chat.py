from __future__ import annotations

import argparse
import time
from pathlib import Path

import train as T

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=T.MODEL)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-lines", type=int, default=40, help="chat lines kept in the prompt")
    args = ap.parse_args()

    adapter = args.adapter
    print(f"loading {args.model} + {adapter} (takes about a minute) ...", flush=True)

    model, tok = T.load_adapter(args.model, adapter)

    temp, lines = args.temperature, []

    def prompt() -> str:
        return "".join(x + "\n" for x in lines[-args.max_lines :]) + "B:"

    def reply() -> None:
        ids = tok(prompt(), add_special_tokens=False)["input_ids"]
        t0 = time.time()
        out = T.generate_reply(model, tok, ids, temperature=temp, top_p=args.top_p)
        dt = time.time() - t0
        n = len(tok(out, add_special_tokens=False)["input_ids"]) + 1
        lines.append(f"B: {out}")
        print(f"bot> {out}    \033[90m({dt:.1f}s, {n / dt:.0f} tok/s)\033[0m")

    T.generate_reply(model, tok, tok("A: hi\nB:", add_special_tokens=False)["input_ids"])
    print("\nready. type a message (you are player A, the bot is B). /quit to exit, /reset to start over.\n")
    while True:
        try:
            s = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not s:
            continue
        cmd, _, arg = s.partition(" ")
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/reset":
            lines.clear()
            print("(conversation cleared)")
        elif cmd == "/again":
            if lines and lines[-1].startswith("B:"):
                lines.pop()
                reply()
        elif cmd == "/temp":
            temp = float(arg)
            print(f"(temperature {temp:g})")
        elif cmd == "/show":
            print(prompt())
        elif cmd.startswith("/"):
            print("commands: /reset /again /temp N /show /quit")
        else:
            lines.append(f"A: {s}")
            reply()


if __name__ == "__main__":
    main()
