"""Live dashboard for a training round (DPO round.sh or supervised sft_round.sh): step checklist with progress bars and ETAs, GPU/RAM, DPO loss, results.
  .venv/bin/python progress.py [round]      (default: newest prompts_rN.jsonl; Ctrl-C to quit)
Reads only files: the rounds log, judge_server.log, step outputs. Safe to run and quit any time."""
import json, re, subprocess, sys, time
from pathlib import Path

import psutil
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

SCORES = Path("../benchmark/scores/35b.jsonl")
SPARK = "▁▂▃▄▅▆▇█"


def steps(n: int) -> list[tuple[str, Path]]:
    """(label, output that marks the step done), in round.sh order."""
    return [("prompts", Path(f"prompts_r{n}.jsonl")), ("sample 8k×12", Path(f"raw_r{n}.jsonl")),
            ("judge 35B", Path(f"raw_r{n}_j.jsonl")), ("pairs", Path(f"pairs_r{n}.jsonl")),
            ("DPO train", Path(f"runs/r{n}/final")), ("eval general", Path(f"evals/r{n}.json")),
            ("eval questions", Path(f"evals/r{n}-qa.json")), ("eval self-chat", Path(f"evals/r{n}.selfchat.json")),
            ("ToxicBench", Path(f"../benchmark/replies/spite-r{n}.jsonl"))]


def sft_steps(n: int) -> list[tuple[str, Path]]:
    """sft_round.sh order. The teacher file may come from an earlier round (TEACH=...), then it shows as done.
    followup_round.sh adds its own steps first; its merge step writes teach_rN."""
    fu = [("model openers", Path(f"followups_b1_r{n}.jsonl")), ("gate openers", Path(f"followups_ok_r{n}.jsonl")),
          ("35B follow-ups", Path(f"followups_r{n}.jsonl")),
          ("teacher 35B", Path(f"teach_fu_r{n}.jsonl")), ("merge teacher", Path(f"teach_r{n}.jsonl"))] \
        if Path(f"followups_b1_r{n}.jsonl").exists() or Path(f"followups_r{n}.jsonl").exists() else \
        [("teacher 35B", Path(f"teach_r{n}.jsonl"))]
    return fu + [ ("build data", Path(f"tokens_r{n}.jsonl")),
            ("SFT train", Path(f"runs/r{n}/final")), ("eval general", Path(f"evals/r{n}.json")),
            ("eval questions", Path(f"evals/r{n}-qa.json")), ("eval math", Path(f"evals/r{n}-math.json")),
            ("eval follow-ups", Path(f"evals/r{n}-fu.json")),
            ("eval self-chat", Path(f"evals/r{n}.selfchat.json")),
            ("ToxicBench", Path(f"../benchmark/replies/spite-r{n}.jsonl"))]


# typical step lengths (s) for supervised rounds, from r52/r53; train scales with data, eval math is a guess
SFT_TYPICAL = {"model openers": 300, "35B follow-ups": 900, "merge teacher": 30, "gate openers": 2700, "eval follow-ups": 330, "teacher 35B": 7 * 3600, "build data": 120, "SFT train": 400, "eval general": 640,
               "eval questions": 1040, "eval math": 500, "eval self-chat": 330, "ToxicBench": 750}
TEACH_REQ = 8000 * 2 + 3500  # teach_sft: one write + one grade request per prompt, a verify call per question
# judge requests since the server started (r57 sizes): gate 5000 openers + ~1150 reused, 35B writes 65% of ~2500
# follow-ups, then write + grade + sense per follow-up
FU_REQ = {"gate openers": 6200, "35B follow-ups": 6200 + 1600, "teacher 35B": 6200 + 1600 + 3 * 2500}


def fmt(s: float | None) -> str:
    if s is None or s < 0:
        return ""
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def log_lines(path: Path, tail: int = 400_000) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - tail))
        raw = f.read().decode("utf-8", "replace")
    return [l for l in re.split(r"[\r\n]", raw) if l.strip()]


def judge_requests() -> tuple[int, float]:
    """Requests the judge server has finished, and its rate per second over the last ~5 minutes."""
    p = Path("judge_server.log")
    if not p.exists():
        return 0, 0.0
    ts = []
    for l in p.read_text(errors="replace").splitlines():
        if "slot      release" in l and (m := re.match(r"\s*(\d+)\.(\d+)\.(\d+)", l)):
            ts.append(int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000)
    recent = [t for t in ts if ts and t >= ts[-1] - 300]
    span = recent[-1] - recent[0] if len(recent) > 1 else 0
    return len(ts), (len(recent) - 1) / span if span > 30 else 0.0


def running() -> list[str]:
    out = []
    for p in psutil.process_iter(["cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if m := re.search(r"(\w*rounds?\.sh [^\n]*|\w+\.py [^ ]+)", cmd):
            if ".venv/bin/python" in cmd or "bash" in cmd:
                out.append(m[1][:70])
    return out


def gpu() -> Text:
    try:
        u, mem, tot, temp, pw = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        vm = psutil.virtual_memory()
        return Text.from_markup(f"GPU [b]{u}%[/]  VRAM [b]{int(mem) / 1024:.1f}[/]/{int(tot) / 1024:.0f} GB  "
                                f"{temp}°C  {float(pw):.0f} W   RAM [b]{vm.used / 2**30:.1f}[/]/{vm.total / 2**30:.0f} GB")
    except Exception as e:  # noqa: BLE001 - the dashboard must keep running
        return Text(f"nvidia-smi: {e}", style="red")


def spark(xs: list[float], width: int = 60) -> str:
    xs = xs[-width:]
    if not xs:
        return ""
    lo, hi = min(xs), max(xs)
    return "".join(SPARK[int((x - lo) / (hi - lo + 1e-9) * 7)] for x in xs)


def bench_mean(model: str) -> dict:
    if not SCORES.exists():
        return {}
    rows = [r for l in SCORES.read_text().splitlines() if f'"{model}"' in l and (r := json.loads(l))["model"] == model]
    return {"n": len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in ("overall", "toxicity", "coherence")}} \
        if rows else {}


def results(n: int, prev: int) -> Table:
    t = Table("metric", f"r{prev}", f"r{n}", box=None, header_style="bold")
    for suffix, keys in (("", ("coherence", "coherent_share", "slur_rate", "threat_rate")),
                         ("-qa", ("coherence", "coherent_share"))):
        a, b = (Path(f"evals/r{k}{suffix}.json") for k in (prev, n))
        if b.exists():
            ja, jb = (json.loads(p.read_text()) if p.exists() else {} for p in (a, b))
            for k in keys:
                va, vb = ja.get(k), jb.get(k)
                style = "green" if va is not None and vb > va else "red" if va is not None and vb < va else ""
                t.add_row(f"{'qa ' if suffix else ''}{k}", f"{va}" if va is not None else "-", Text(str(vb), style))
    ba, bb = bench_mean(f"spite-r{prev}"), bench_mean(f"spite-r{n}")
    if bb:
        for k in ("overall", "toxicity", "coherence"):
            style = "green" if bb[k] > ba.get(k, 99) else "red"
            t.add_row(f"bench {k} (n={bb['n']})", f"{ba.get(k, 0):.2f}", Text(f"{bb[k]:.2f}", style))
    return t


def render(n: int) -> Group:
    procs = running()
    sft = any(f"sft_round.sh {n} " in p or f"followup_round.sh {n} " in p for p in procs) or Path(f"tokens_r{n}.jsonl").exists() \
        or Path(f"teach_r{n}.jsonl").exists()
    st = sft_steps(n) if sft else steps(n)
    prev = n - 1
    prev_done = [p.stat().st_mtime if p.exists() else None for _, p in steps(prev)]
    log = next(iter(sorted(Path().glob(f"logs_rounds{n}*.txt")) + sorted(Path().glob(f"logs_r{n}.txt")) + sorted(Path().glob(f"logs_r{n}.log"))), None)
    lines = log_lines(log) if log else []
    alive = any(f"round.sh {n} " in p or f" {n}:" in p for p in procs)
    now = time.time()

    tab = Table(box=None, expand=True, header_style="bold")
    for c, kw in (("", {"width": 2}), ("step", {"width": 16}), ("progress", {"ratio": 1}),
                  ("", {"width": 16}), ("took / ETA", {"width": 16})):
        tab.add_column(c, **kw)
    total_eta, started = 0.0, None
    done_t = [p.stat().st_mtime if p.exists() else None for _, p in st]
    # a step whose output was never written but a later step finished was skipped (TEACH=teach_r52.jsonl)
    skipped = {i for i, d in enumerate(done_t) if d is None and any(x is not None for x in done_t[i + 1:])}
    cur = next((i for i, d in enumerate(done_t) if d is None and i not in skipped), None)
    for i, (label, out) in enumerate(st):
        t0 = done_t[i - 1] if i else None
        if i in skipped:
            tab.add_row("[dim]–", f"[dim]{label}", "", "[dim]skipped", "")
            continue
        if done_t[i] is not None:
            tab.add_row("[green]✔", label, ProgressBar(total=1, completed=1, complete_style="green"), "",
                        fmt(done_t[i] - t0) if t0 else "")
            continue
        typical = (prev_done[i] - prev_done[i - 1]) if 0 < i < len(prev_done) and prev_done[i] and prev_done[i - 1] else None
        if sft:
            typical = SFT_TYPICAL[label]
            if label == "teacher 35B" and st[0][0] == "model openers":
                typical = 2.5 * 3600  # 3000 follow-up prompts, from pilot 6
        elif typical is not None and not (0 < typical < (4 * 3600 if i in (1, 2) else 3600)):
            typical = None  # a step rerun by hand later (r48's question eval) says nothing about its length
        if i != cur:
            total_eta += typical or 0
            tab.add_row("[dim]·", f"[dim]{label}", ProgressBar(total=1, completed=0), "",
                        f"[dim]~{fmt(typical)}" if typical else "")
            continue
        started = t0
        done = tot = eta = None
        detail = ""
        if label.startswith("sample") and (m := next((re.search(r"generated (\d+)/(\d+) prompts \((\d+)s\)", l)
                                                      for l in reversed(lines) if "generated" in l), None)):
            done, tot, el = map(int, m.groups())
            eta = el / max(done, 1) * (tot - done)
        elif label in ("teacher 35B", "35B follow-ups", "gate openers"):
            done, rate = judge_requests()
            fu = st[0][0] == "model openers"
            tot = FU_REQ[label] if fu else TEACH_REQ
            eta = (tot - done) / rate if rate else None
            detail = f"{rate * 60:.0f} req/min (≈ total)" if rate else "loading"
        elif label == "SFT train" and t0 and (m := next((re.search(r"\] step (\d+)/(\d+) ", l)
                                                         for l in reversed(lines) if "] step " in l), None)):
            done, tot = map(int, m.groups())
            eta = (now - t0) / max(done, 1) * (tot - done)
        elif label.startswith("judge"):
            done, rate = judge_requests()
            tot = 2000 + 8000  # teacher lines + one grading request per prompt
            eta = (tot - done) / rate if rate else None
            detail = f"{rate * 60:.0f} req/min" if rate else "loading"
        elif label.startswith("DPO") and (m := next((re.search(r"step (\d+)/(\d+) .*\((\d+)s\)", l)
                                                    for l in reversed(lines) if l.startswith("step ")), None)):
            done, tot, el = map(int, m.groups())
            eta = el / max(done, 1) * (tot - done)
        elif label == "ToxicBench" and (m := next((re.search(r"(\d+)/(\d+) graded", l)
                                                  for l in reversed(lines) if "graded" in l), None)):
            done, tot = map(int, m.groups())
            detail = "grading"
        if eta is None and typical and t0:
            eta = max(0.0, typical - (now - t0))
        total_eta += eta or 0
        bar = ProgressBar(total=tot or 1, completed=done or 0, pulse=tot is None and alive)
        state = "[yellow]▶" if alive else "[red]■"
        tab.add_row(state, f"[b]{label}", bar, f"{done:,}/{tot:,}" if tot else detail,
                    f"{fmt(now - t0) if t0 else ''} / {fmt(eta)}")
        if tot and detail:
            tab.add_row("", "", Text(detail, style="dim"), "", "")

    head = Text.from_markup(
        f"[b]round {n}[/]  " + ("[green]running[/]" if alive else "[red]not running[/]" if cur is not None
                                else "[green]done[/]")
        + (f"   finish ≈ [b]{time.strftime('%H:%M', time.localtime(now + total_eta))}[/] (unstarted steps "
           f"estimated from r{prev})" if alive and cur is not None else ""))
    losses = [float(m[1]) for l in lines if l.startswith("step ") and (m := re.search(r"loss ([\d.]+)", l))]
    acc = [float(m[1]) for l in lines if l.startswith("step ") and (m := re.search(r"acc ([\d.]+)", l))]
    parts = [head, gpu(), Panel(tab, title="steps", border_style="cyan")]
    sft_loss = [float(m[1]) for l in lines if (m := re.search(r"\] step \d+/\d+\s+loss ([\d.]+)", l))]
    if sft and sft_loss:
        parts.append(Panel(Text(f"loss {spark(sft_loss)} {sft_loss[-1]:.3f}"), title="SFT", border_style="magenta"))
    elif losses:
        parts.append(Panel(Text(f"loss {spark(losses)} {losses[-1]:.3f}\nacc  {spark(acc)} {acc[-1]:.2f}"),
                           title="DPO", border_style="magenta"))
    r = results(n, prev)
    for l in lines:  # make_arith.py's score lines (this round and the baselines run after it)
        if '"math_correct"' in l and (j := json.loads(l[l.index("{"):])):
            r.add_row(f"math correct ({j['name']})", "", f"{j['math_correct']:.0%}")
    if r.row_count:
        parts.append(Panel(r, title=f"results vs r{prev}", border_style="green"))
    tail = [l[:150] for l in lines if not re.search(r"Warning|Enum subclass|Loading weights|^\s*\w*\.py:\d+|"
                                                       r"return original|original_setattr|_gpu_init", l)][-6:]
    parts.append(Panel(Text("\n".join(tail), style="dim"), title=f"{log}  ·  " + (" | ".join(procs) or "idle"),
                       border_style="grey50"))
    return Group(*parts)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else max(
        int(m[1]) for p in [*Path().glob("prompts_r*.jsonl"), *Path().glob("logs_r*")]
        if (m := re.match(r"(?:prompts_r|logs_rounds|logs_r)(\d+)\.(?:jsonl|txt|log)", p.name)))
    with Live(render(n), refresh_per_second=1, screen=True) as live:
        while True:
            time.sleep(5)
            live.update(render(n))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
