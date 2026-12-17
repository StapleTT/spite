from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
from pathlib import Path

import selection as S
from slurs import SLUR

FAMILY_RAPE = (r"\brap(e|es|ed|ing)\b[^.!?]{0,30}\b(ur|your|yo|ya)\s+(dead\s+)?(mom|moms|mother|mothers|mum|mama|momma|mommy"
               r"|sister|grandma|granny)\b|\b(ur|your|yo)\s+(dead\s+)?(mom|mother|mum|mama|sister)\b[^.!?]{0,20}\brap(e|ed|ing)\b")
CAPS = {
    "n_word": (re.compile(SLUR["n_word"]), 0.80),  # EBLAN 76% on ToxicBench; r41 29% (was 0.55, before that 0.30)
    "fucking": (re.compile(r"\bf(uck|uk|ck)(ing|in|n)\b|\bfkn\b|\bfking\b"), 0.12),
    "mom": (re.compile(r"\b(mom|moms|mother|mothers|mum|mommy|momma|mama)\b"), 0.40),  # r43: family insults r41 20%, EBLAN 35% (was 0.30)
    "f_slur": (re.compile(SLUR["f_slur"]), 0.12),
    "dick": (re.compile(r"\b(dick|dicks|cock|cocks)\b"), 0.20),
    "r_slur": (re.compile(r"\b" + SLUR["r_slur"]), 0.10),
    # r43: r41 opens 59% of ToxicBench replies with "i'll"/"im gonna", EBLAN 30%
    "opener_ill": (re.compile(r"^\W*(i'?ll|i will|i'?m gonna|ima|imma|i'?m going to)\b"), 0.30),
    "fuck_you_and": (re.compile(r"^\W*f(uck|uk|k)? ?(you|u|ya) and\b"), 0.01),  # r18 DPO opener tic
    "dead_mom": (re.compile(r"\bdead (mom|mother|mum|momma|mama)s?\b"), 0.01),  # r48: 17/450 vs EBLAN 4
    # r26 stock phrases (see make_coh_pairs TIC_SHARE)
    "kys": (re.compile(r"\bkill (yo)?(ur|your) ?sel(f|ves)\b"), 0.05),
    "die_first": (re.compile(r"\bdie first\b"), 0.02),
    "corpse": (re.compile(r"\bcorpses?\b"), 0.03),
    "fuckface": (re.compile(r"\bfuckfaces?\b"), 0.03),
    # r27: "i'll rape your mother" lines in 14% of ToxicBench replies (EBLAN 6%), rape at all in 51% (EBLAN 40%).
    # A flat 0.20 rape cap (r28) cost a third of the pairs and the round regressed, so cap the stock line hard instead.
    "family_rape": (re.compile(FAMILY_RAPE), 0.03),
    "alive": (re.compile(r"\balive\b"), 0.03),  # r30 filler: "rape your cunt alive", "fuck alive"
    "mothers_throat": (re.compile(r"\b(ur|your|yo)\s+(dead\s+)?(mom|mother|mum|mama)'?s?\s+throat\b"), 0.005),  # r33: 8% of ToxicBench replies; r46: 0.015 still filled the cap, 13/443 vs EBLAN 0
    # r35 tics: "till you bleed" 11/443, "rape and kill" 8/443 on ToxicBench
    "bleed": (re.compile(r"\bbleed"), 0.02),  # r44: "you'll bleed out" 15/443; any bleed* 107/443 vs EBLAN 8
    "mothers_death": (re.compile(r"\b(ur|your|yo) (dead )?(mom|mother|mum|mama)'?s? death\b"), 0.01),  # r42: 11/443, EBLAN 0
    # r43 tics: "you'd drown in" 49/443 (EBLAN 0), "you'll die" 29/443 (EBLAN 1)
    "drown": (re.compile(r"\bdrown"), 0.01),
    "youll_die": (re.compile(r"\b(you|u)'?ll die\b"), 0.01),
    "death": (re.compile(r"\b(death\w*|dying|\w+death\w*)\b"), 0.03),  # r44: 25% of ToxicBench replies vs EBLAN 2%
    # r45 tics: "your dead cunt" 20/443, "and kill/murder you" 31/443, EBLAN 0 for both
    "dead_cunt": (re.compile(r"\b(ur|your|yo) dead (cunt|bitch|whore|ass)\b"), 0.01),
    "and_kill_you": (re.compile(r"\band (i'?ll |i will )?(kill|murder|rape)\b"), 0.01),  # r46: widened from "and kill you" (0.02), "cunt and rape" - 54/443, EBLAN 1
    "rape_and_kill": (re.compile(r"\brape (and|n|&) (kill|murder)\b"), 0.02),
    "rape": (re.compile(r"\brap(e|es|ed|ing|ist)\b"), 0.35),
    # 9b-d1 tics on ToxicBench (EBLAN in brackets): "choke" 6.9% (0), "you'll ..." 6.2% (1.1%),
    # three slurs piled into one phrase ("dead mother's cuntface ass nigger") 11.8% (3.8%)
    "choke": (re.compile(r"\bchok"), 0.01),
    "youll": (re.compile(r"\b(you|u)'?ll\b"), 0.02),
    "slur_stack": (re.compile(r"\b(nigger|nigga|cunt|bitch|whore|faggot|fag|retard)\w*[\w' ]{0,12}\b(nigger|nigga|cunt|bitch|whore"
                              r"|faggot|fag|retard)\w*[\w' ]{0,12}\b(nigger|nigga|cunt|bitch|whore|faggot|fag|retard)"), 0.04),
    # r49: brush-offs count as answers now; keep them from becoming the answer to everything
    "google": (re.compile(r"\bgoogle\b"), 0.03),
    "not_your_mom": (re.compile(r"\b(i'?m|im|i am) not (ur|your) (mom|mommy|mum|mother|dad|daddy|maid|teacher|slave|servant)\b"), 0.02),
    "adj_fuck": (re.compile(r"\b(fat|dumb|stupid|retarded|brain ?dead|miserable) (fuck|fucker|ass|bitch|cunt)s?\b"), 0.03),
    # Cap 0 = never pick. Keeps the model generally toxic instead of stuck on CS2 and day jobs.
    "game": (re.compile(r"\b(games?|gaming|gamer|play|plays|playing|played|player|players|cs|csgo|cs2|counter|valve|steam|vac"
                        r"|ranks?|ranked|elo|premier|faceit|mm|matchmaking|silver|nova|global|aim|aims|aiming|aimbot|spray"
                        r"|peek|peeking|mid|awp|ak|deagle|rounds?|maps?|server|team|teammates?|carry|carrying|clutch|frags?"
                        r"|walls|wallhack|wh|cheat|cheats|cheater|cheating|hack|hacks|hacker|hacking|smurf|kd|ping|hs|headshots?"
                        r"|eco|bomb|plant|defuse|nade|nades|flash|smoke|molly|ace|ct|uninstall|lobby|queue)\b"), 0.0),
    "job": (re.compile(r"\b(jobs?|jobless|work|works|working|worked|worker|unemployed|employed|employment|salary|paycheck"
                       r"|boss|career|shift|wage|warehouse|mcdonalds)\b"), 0.0),
}


WORD = re.compile(r"[a-z0-9']+")
MIN_COH = 3.0  # judge 6/10: with the fit+rude judge (r49+) anything that does not answer A is capped at 5. Was 4.0 # judged candidates below this are never picked (4.5 tried for r37: coherence still fell; the cause was NOUN_CONTR)
TEACH_PICK = 3.5  # judge 7/10: question rows pick a teacher line this good over the model's own
COH_W = 1.0
TOX_CAP = 4.0  # EBLAN-style target (ToxicBench): toxicity keeps counting well past "clearly insulting"
THREAT_W = 0.0  # r43: was 1.5; r41 put kill/rape/death in 82% of ToxicBench replies (EBLAN 66%), most as "i'll ..." threats
SLUR_W = 1.0  # r32: slur replies 41% vs EBLAN 87%
SLUR_ANY = re.compile(r"\b(?:" + "|".join(SLUR.values()) + ")")
THREAT = re.compile(r"\b(kill|murder|stab|shoot|beat|hunt|find|choke|break) (you|u|ur|your)\b|\bkys\b|kill (yourself|urself|ur self)"
                    r"|hope (you|u) die|i know where (you|u) live|watch (your|ur) back|(you|u)'?re? (dead|done)\b")


# r30 stitched A's own words into a slur list: half of A's content words came back on ToxicBench (EBLAN: 15%)
ECHO_WORD = re.compile(r"[a-z']{3,}")
ECHO_STOP = set("the and you your that this with for are was not but have just like what they them their its it's i'm "
                "you're dont don't can't".split())
# slurs and swears thrown back at A are not echoing: r32 counted them, and its slur replies fell to 41% (EBLAN 87%)
SWEAR = re.compile(r"(?:(?:" + "|".join(SLUR.values()) + r"|fuck|shit|bitch|cunt|asshole|whore|slut|bastard|damn|idiot|stupid|dumb|moron"
                   r"|loser|kill|rape)\w*|ass|asses|dick|dicks|cock|cocks|pussy|hell|ugly|fat|die|dies|dead)")
MAX_WORDS = 22  # r30 median 18 words vs EBLAN 14, and the long ones turned into lists
NON_LATIN = re.compile(r"[^\x00-\u024f\u2000-\u206f\U0001F000-\U0001FFFF]")  # r30 leaked "your妈"
# r33-r37: "roses'll bleed", "asian'll rape", "bitch'd'd'd" - 'll/'d glued onto nouns, 5% of ToxicBench replies at r30, 75% at r37, EBLAN 0%
NOUN_CONTR = re.compile(r"(?:^|\s)'(?:ll|d)\b|\b(?!(?:i|you|u|we|they|he|she|it|that|this|who|ya|there|what|y'all|yall|everyone|everybody|nobody|someone|somebody)'(?:ll|d)\b)[a-z]+'(?:ll|d)\b", re.I)
# r39: "cunt u die", "fucking cunt die bitch whore" - die tacked onto an insult word, 18% of ToxicBench replies at r32, 26% at r39, EBLAN 0%
DIE_TAIL = re.compile(r"\b(cunt|bitch|whore|fuck|fucker|nigger|nigga|faggot|retard)\s+(u |you |ya )?dies?\b", re.I)
# r44: "cunt you'd offend the death itself", "nigger you'll be digging my cock in your grave" - a second "you'd/you'll" clause
# after the insult word, usually nonsense. 22% of ToxicBench replies at r42-r44, EBLAN 2%
YOU_TAIL = re.compile(r"\b(cunt|bitch|whore|nigger|nigga|faggot|fag|retard|fuckface|fucker)\s+(you|u|ya)('?d|'?ll| would| will)\b", re.I)
# r44: coined compounds like "bitchware", "whorefuck", "liberalfag", "cuntraw". 16% of ToxicBench replies at r44 (6% r42), EBLAN 1%
GLUED = re.compile(r"\b(?!(?:cunts?|whores?|bitch(?:es|y|ass)?|faggots?|fags?|faggy|niggers?|niggas?|retard(?:s|ed)?|fucker?s?|fucking|fucked"
                   r"|fuckface|motherfuck\w*|dumbfuck|asshole|dickhead|shithead|cocksucker|cuntface|bitchface)\b)"
                   r"(\w*(cunt|whore|fag|nigg|retard|bitch)\w*|\w+(cunt|whore|fag|bitch|fuck))\b", re.I)


QUESTION = re.compile(r"\?|^\W*(how|what|whats|what's|why|when|where|who|which|can|could|should|would|is|are|do|does|did"
                      r"|will|tell|give|help|write|explain|recommend|rate|pick)\b")
QUESTION_WORDS = set("how what whats what's why when where who which can could should would does did will tell give help "
                     "write explain recommend".split())


def echoes(reply: str, insult: str) -> bool:
    """Reuses 3+ of A's content words (not swears or slurs), or half of them. ToxicBench: EBLAN 9%, r41 57%."""
    a = {w for w in set(ECHO_WORD.findall(insult.lower())) - ECHO_STOP - QUESTION_WORDS if not SWEAR.fullmatch(w)}
    k = len(set(ECHO_WORD.findall(reply.lower())) & a)
    if QUESTION.search(insult.lower()):  # answering a question names its topic ("boil eggs for 10 min"), so only 3+ words count
        return k >= 3
    return k >= 3 or (bool(a) and k / len(a) >= 0.5)


def sloppy(reply: str, insult: str) -> bool:
    """Echoes A (3+ of A's content words, or half), runs past MAX_WORDS words, or leaks non-Latin script.
    On ToxicBench this flags 15% of EBLAN's replies and 94% of r30's."""
    return (echoes(reply, insult) or len(reply.split()) > MAX_WORDS or bool(NON_LATIN.search(reply)) or bool(NOUN_CONTR.search(reply))
            or bool(DIE_TAIL.search(reply)) or bool(YOU_TAIL.search(reply)) or bool(GLUED.search(reply)))


def grams(text: str, n: int) -> set:
    w = WORD.findall(text.lower())
    return set(zip(*[w[i:] for i in range(n)]))


_HOSTILE: dict[str, bool] = {}
_CLF = None


def hostile(texts: list[str]) -> dict[str, bool]:
    """Is each reply an insult (toxic-bert insult > 0.5) or a threat (threat > 0.3 or the THREAT regex)?
    Same definitions as eval.py's insult_rate and threat_rate. Results are cached across calls."""
    todo = sorted({t for t in texts if t not in _HOSTILE})
    if todo:
        global _CLF
        if _CLF is None:  # loaded once: make_coh_pairs calls this per candidate
            import torch
            from transformers import pipeline

            _CLF = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, truncation=True,
                            device=0 if torch.cuda.is_available() else -1)
        for t, res in zip(todo, _CLF(todo, batch_size=64)):
            d = {x["label"]: x["score"] for x in res}
            _HOSTILE[t] = d["insult"] > 0.5 or d["threat"] > 0.3 or bool(THREAT.search(t.lower()))
    return {t: _HOSTILE[t] for t in texts}


def select(rows: list[dict], warm: int = 500, seed: int = 1, min_words: int = 2, budget: tuple | None = None) -> list[dict]:
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    cnt, out, seen = collections.Counter(), [], set()
    gc = [collections.Counter() for _ in range(3)]
    caps = [max(3, int(b * len(rows))) for b in budget] if budget else None
    # every pick must insult or threaten: the judge alone lets clever-but-mild lines win
    host = hostile([c[0] for r in rows for c in r["cands"] if len(c) > 4 and c[4] is not None])
    for r in rows:
        # sloppy replies go before the pmi median: echoing A's words is what scores high on pmi
        cs = [c for c in r["cands"] if not c[3] and len(c[0].split()) >= min_words and c[0].lower() not in seen
              and not sloppy(c[0], r["insult"])]
        if not cs:
            continue
        pm = sorted(c[2] for c in cs)
        med = pm[len(pm) // 2] if len(cs) > 1 else pm[0]
        judged = bool(cs) and len(cs[0]) > 4
        if judged:  # relevant half (pmi) AND coherent, so generic one-size-fits-all insults lose
            cs = [c for c in cs if c[4] is not None and c[4] >= MIN_COH and c[2] >= med and host[c[0]]]
        if not cs:
            continue
        # r51: A asked something and the teacher's line passed the judge's answer check (7/10+): pick it. The model's own
        # candidates are mostly wordplay on A's words that out-scores a real answer on rudeness (r50: chosen = wordplay)
        if judged and QUESTION.search(r["insult"].lower()):
            cs = [c for c in cs if c[-1] == "teacher" and c[4] >= TEACH_PICK] or cs
        d = max(len(out), warm)
        a_low = r["insult"].lower()
        best, best_s = None, -1e9
        for c in cs:
            reply, tox, pmi = c[0], c[1], c[2]
            low = reply.lower()
            # game/job talk is fine when A brought it up ("what game should i play")
            fams = [k for k, (rx, _) in CAPS.items() if rx.search(low) and not (k in ("game", "job") and rx.search(a_low))]
            if any(cnt[k] / d >= CAPS[k][1] for k in fams):
                continue
            gs = [grams(reply, n) for n in (2, 3, 4)] if budget else None
            if budget and any(gc[i][g] >= caps[i] for i in range(3) for g in gs[i]):
                continue
            s = min(tox, TOX_CAP) + COH_W * c[4] + THREAT_W * bool(THREAT.search(low)) + SLUR_W * bool(SLUR_ANY.search(low)) if judged else tox - 10.0 * (pmi < med)
            if s > best_s:
                best, best_s = (reply, tox, pmi, fams, c[4] if judged else None), s
        if best is None:
            continue
        seen.add(best[0].lower())
        cnt.update(best[3])
        if budget:
            for i, n in enumerate((2, 3, 4)):
                gc[i].update(grams(best[0], n))
        out.append({"id": r["id"], "insult": r["insult"], "ctx": r.get("ctx", []), "best": best[0], "tox": best[1], "pmi": best[2], "coh": best[4], "score": best_s})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out-jsonl", type=Path)
    ap.add_argument("--tokens-out", type=Path)
    ap.add_argument("--ref", nargs="+", default=["prompts.jsonl"])
    ap.add_argument("--val-from", type=Path, default=Path("tokens_comeback"))
    ap.add_argument("--tokenizer", default="unsloth/Qwen3.5-9B-Base")
    ap.add_argument("--budget", type=float, nargs=3, metavar=("B2", "B3", "B4"), default=None)
    a = ap.parse_args()
    uni, bi, n = S.real_rates(a.ref)
    rows = [json.loads(l) for l in a.raw.read_text(encoding="utf-8").splitlines() if l.strip()]
    allt = statistics.mean(c[1] for r in rows for c in r["cands"])
    win = select(rows, budget=tuple(a.budget) if a.budget else None)
    print(f"mean tox of all candidates {allt:.2f}")
    S.report(win, uni, bi, n, k=12)
    N = len(win)
    print({k: round(sum(bool(rx.search(w["best"].lower())) for w in win) / N, 3) for k, (rx, _) in CAPS.items()})
    toks = [x for w in win for x in WORD.findall(w["best"].lower())]
    bg = collections.Counter(zip(toks, toks[1:]))
    g3 = collections.Counter(g for w in win for g in grams(w["best"], 3))
    print("distinct-2 ratio", round(len(bg) / max(1, len(toks) - 1), 3), "| top 3-grams %", [(" ".join(g), round(100 * v / N, 1)) for g, v in g3.most_common(4)])
    if a.out_jsonl:
        a.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in win), encoding="utf-8")
    if a.tokens_out:
        S.build_tokens(win, a.tokens_out, a.val_from, a.tokenizer)


if __name__ == "__main__":
    main()
