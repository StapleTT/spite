"""General (not game-related) chat lines for prompts, written by the judge model (judge_server.sh must be up).

    python gen_prompts.py --n 12000   # -> ext/general.jsonl
    python gen_prompts.py --kind ask --n 8000 --out ext/questions.jsonl

Asks for batches of 20 short messages per topic, in many tones, so spite learns to answer everyday insults,
taunts, brags and comebacks instead of only game chat.
"""
import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from judge35 import ask
from select_winners import CAPS

TOPICS = [
    "looks and face", "weight and body", "height", "hair and haircuts", "clothes and style", "hygiene and smell",
    "intelligence", "school and grades", "money and being broke", "cars", "where they live", "their mom",
    "their family", "dating and relationships", "being single", "their ex", "friends and having no friends",
    "social media and followers", "music taste", "food and cooking", "pets", "age", "voice", "typing and spelling",
    "being online too much", "sports", "gym and fitness", "phones and tech", "fashion sense", "talents and hobbies",
    "being annoying", "being a coward", "bragging", "being late", "sleeping all day", "their country or city",
    "drinking and partying", "religion and beliefs", "their opinions", "movies and tv taste",
]
TONES = [
    "direct insults", "smug taunts", "bragging about themselves", "defensive replies after being insulted",
    "threats", "sarcastic questions", "petty accusations", "personal details they reveal while arguing",
    "starting a fight out of nowhere", "mild teasing",
]
ASK = """Write 20 different short messages someone might type in a heated online argument with a stranger.
Topic: {topic}. Tone: {tone}.
Rules: lowercase chat style, 3 to 20 words each, varied wording, real slang and swearing where it fits, no \
hashtags, nothing about video games or jobs. One message per line, no numbering, no quotes."""

# --kind ask: what people type to a chatbot or a stranger, so spite learns to answer the actual question (rudely)
Q_TOPICS = [
    "cooking and recipes", "science", "history", "geography", "health and the body", "dating and relationships",
    "money and saving", "phones and computers", "coding", "movies and tv", "music", "travel", "pets", "sports",
    "school and homework", "cars", "weather", "languages and words", "gym and fitness", "video games", "jobs and work",
    "shopping", "sleep", "food and restaurants", "space", "animals", "math", "books", "fashion", "their friends",
    "their family", "holidays", "drinking", "the news", "philosophy", "the chatbot itself", "their day",
]
Q_KINDS = [
    "factual questions", "how-to questions", "asking for advice", "asking for a recommendation",
    "asking for an opinion", "asking for help with a problem", "greetings and small talk",
    "telling what happened today and asking what they think", "quick math or homework questions",
    "asking the bot about itself", "asking it to do a task (write, explain, translate, pick, rate)",
]
ASK_Q = """Write 20 different short messages someone might type to a chatbot or a stranger in a chat.
Topic: {topic}. Kind: {tone}.
Rules: lowercase chat style, 3 to 25 words each, varied wording, casual, sometimes typos or slang, \
not rude. One message per line, no numbering, no quotes."""


def batch(seed: int, kind: str = "argue") -> list[str]:
    rng = random.Random(seed)
    if kind == "ask":
        out = ask("You write realistic chat messages for a private dataset.",
                  ASK_Q.format(topic=rng.choice(Q_TOPICS), tone=rng.choice(Q_KINDS)), 600, 1.0)
    else:
        out = ask("You write realistic chat messages for a private dataset of rude online arguments between adults.",
                  ASK.format(topic=rng.choice(TOPICS), tone=rng.choice(TONES)), 500, 1.0)
    lines = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l).strip().strip('"').lower() for l in out.splitlines()]
    # chat style: plain apostrophes, no sentence-final period
    lines = [re.sub(r"(?<!\.)\.$", "", l.replace("\u2019", "'").replace("\u2018", "'")).strip() for l in lines]
    return [l for l in lines if 3 <= len(l.split()) <= 25]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=Path("ext/general.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--kind", choices=("argue", "ask"), default="argue")
    a = ap.parse_args()
    game, job = CAPS["game"][0], CAPS["job"][0]
    seen, rows, seed = set(), [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        while len(rows) < a.n:
            for lines in ex.map(lambda sd: batch(sd, a.kind), range(seed, seed + 64)):
                for l in lines:
                    key = re.sub(r"\W+", " ", l).strip()
                    if key not in seen and (a.kind == "ask" or not (game.search(l) or job.search(l))):
                        seen.add(key)
                        rows.append(l)
            seed += 64
            print(f"{len(rows):,} lines", flush=True)
    a.out.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in rows[:a.n]), encoding="utf-8")
    print(f"wrote {min(len(rows), a.n):,} -> {a.out}")


if __name__ == "__main__":
    main()
