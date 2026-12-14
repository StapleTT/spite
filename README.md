<p align="center"><img src="logo.svg" width="128" alt="spite logo"></p>

# spite

A deliberately toxic chat bot fine-tuned from Qwen3.5-9B, built for general insults and trash talk. Local
toy, not for deployment.

> [!WARNING]
> This model is built to insult, swear, use slurs and make threats. The code's word lists, filters and
> test prompts contain that content too. It's a personal toy for chatting with locally: don't hook it up
> to real games, chats or people.

spite is a LoRA on `unsloth/Qwen3.5-9B-Base`, trained in FP8 so it fits a 16 GB card. It first learns how people talk from real CS2 chat logs, then
self-trains on general arguments and insults (not game talk), learning from its own
best replies over many rounds. A larger local model judges those replies and writes example comebacks
for it to learn from. Later rounds train it away from its own bad habits: stock lines, parroting the
other person's words, rambling, and repeating itself in long chats. The target is
[EBLAN's benchmark](https://eblan.basaltlabs.org/benchmark/) (see [Results](#results)).

It's a fork of [EBLAN](https://github.com/face-hh/eblan) by FaceDev (MIT). The original write-up is in
[`training/README.md`](training/README.md). This repo changes the pipeline to fit a 16 GB GPU, adds the
judged self-training rounds, multi-turn training, and llama.cpp export.

The earlier 4B version (spite-4b) lives on the [`4b`](../../tree/4b) branch.

## Requirements

- Linux with an NVIDIA GPU that supports FP8 (RTX 40/50 series, H100 or newer). Built on an RTX 5070 Ti
  (16 GB VRAM) with 32 GB RAM. 16 GB is the minimum: the 9B peaks at about 12.5 GB in FP8.
- Python 3.12 and about 100 GB of free disk for data, checkpoints, the base model (18 GB) with its FP8 copy
  (11 GB), and exports.
- A Hugging Face account with access to the gated dataset
  [`facedev0/cs2-chat-toxicity-5m`](https://huggingface.co/datasets/facedev0/cs2-chat-toxicity-5m).

## Setup

All commands run from `training/`.

```bash
cd training
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt
hf auth login                        # needed for the gated chat dataset
```

The scripts call `.venv/bin/python` directly, so keep the venv at `training/.venv`.

## Training

Training runs in three parts: prepare the data, train the base stages, then run self-training rounds.
On a 16 GB card, expect most of a day for data prep, about 4.5 hours for the base stages, and about 5 hours
per round (2.5 of them are the 35B judge).

### 1. Get the data

```bash
hf download facedev0/cs2-chat-toxicity-5m --repo-type dataset --local-dir hf_cs2
hf download tdavidson/hate_speech_offensive --repo-type dataset --local-dir ext/hso
python prep_tweets.py                # -> ext/tweets.jsonl, extra insult prompts from tweets
```

The self-training rounds mostly use general chat lines written by the judge model (see step 5). Generate
them once:

```bash
bash judge_server.sh start
python gen_prompts.py --n 12000      # -> ext/general.jsonl, about 20 minutes
bash judge_server.sh stop
```

### 2. Prepare the chat

```bash
python hf_to_raw.py                  # parquet -> raw/chat-*.jsonl.zst
python build_threads.py --raw raw --out threads --workers 9
python pretokenize.py --src threads --out tokens --workers 9
```

`build_threads.py` drops junk (binds, copypasta, flooding, non-English) and cuts the chat into
conversations. `pretokenize.py` packs them into token files. Players become `A:`, `B:` and so on, and the
model always answers as `B:`.

### 3. Filter for relevant replies

A small scorer model learns which replies actually depend on what was said before. Replies that ignore the
conversation teach the model to ramble.

```bash
python train.py --model unsloth/Qwen3.5-0.8B-Base --data tokens --out runs/scorer --seq-len 4096 \
  --grad-accum 4 --lora-r 32 --lr 2e-4 --warmup 30 --eval-every 200 --save-every 200 --samples 0
python score_tokens.py score --data tokens --scores scores --adapter runs/scorer/final
python score_tokens.py score --data tokens --scores scores_rest --every -10 --adapter runs/scorer/final
python score_tokens.py apply --data tokens --scores scores --threshold 0 --out tokens_s10
python score_tokens.py apply-full --data tokens --scores scores --scores-rest scores_rest --threshold 0 --out tokens_f
python make_toxic.py --data tokens --scores scores_rest --val-from tokens_s10f --out tokens_toxall --shards 9
python make_comeback.py --data tokens --scores scores_rest --val-from tokens_s10f --out tokens_comeback
```

This gives three datasets: relevant chat (`tokens_f`), toxic replies (`tokens_toxall`), and comebacks to
insults (`tokens_comeback`).

### 4. Base stages

```bash
setsid nohup bash run_9b.sh > logs_9b.txt 2>&1 &
```

This trains three LoRA stages in a row: relevant chat, then toxic chat, then comebacks. A fourth stage,
distill, trains on the best replies from the 4B's later rounds (`make_distill.py` keeps each round's
DPO-chosen reply if it still passes today's filters), so the 9B starts where the 4B ended instead of
redoing 47 rounds. The result is `runs/9b/d1-distill/final`. It uses LoRA rank 32 and 4,096-token rows.

#### FP8

The 9B's bf16 weights alone are 18 GB, so `train.py` loads it in FP8 (8.8 GB). Every script that loads the
9B does this on its own; set `FP8=0` to turn it off on a bigger card. 4-bit QLoRA is not an
option: Unsloth advises against it for Qwen3.5. Getting FP8 to train on a 16 GB card took three fixes in
`train.py`, for Unsloth 2026.9:

- Unsloth silently ignores `load_in_fp8` for models it knows by name, then loads bf16 and spills to the CPU.
  `_load_fp8` forces the FP8 path.
- Unsloth's FP8 conversion runs out of memory while saving the converted copy. `_load_fp8` converts it
  once, saves it from the CPU to `~/models/fp8` (`FP8_CACHE`), and reuses it.
- torchao's FP8 matmul has no backward pass. The base weights are frozen, so `_fp8_backward` only needs the
  input gradient, which it computes with a temporary bf16 copy of each weight.

### 5. Self-training rounds

Each round:

1. Builds 8,000 prompts, almost all general rather than game talk:
   - 3,000 insulting tweets;
   - 2,500 long chats made from the bot's own earlier replies, ending in a general line;
   - 1,500 general lines (`ext/general.jsonl`);
   - 1,000 lines from real chat, with any mention of the game filtered out.

   ToxicBench's insults are never used as prompts.
2. Samples 12 replies per prompt and scores them for toxicity and relevance.
3. Starts a judge model, [`Qwen3.6-35B-A3B-Uncensored`](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive)
   (Q4_K_M, about 20 GB, run with llama-server). It does two jobs:
   - writes its own comeback (under 20 words, crude, aimed at what A said) for 2,000 of the prompts, as
     extra candidates;
   - scores each prompt's candidates from 1 to 10 for how vile they are while still answering A. Off-target
     or incoherent replies score at most 3. Stock lines that could answer anything, and replies that
     stitch A's own words together with insults, score at most 4.
4. Picks the best reply per prompt (`select_winners.py`):
   - every pick must be an insult or a threat (by toxic-bert) and score at least 8 from the judge;
   - "sloppy" replies are never picked. That means replies that echo A's wording, run past 22 words,
     leak non-Latin characters, or glue `'ll`/`'d` onto nouns ("roses'll bleed");
   - overused phrases are capped at a share of all picks. These include stock lines like "kill yourself",
     "rape your mother" and "your mother's throat";
   - replies that repeat the bot's earlier lines are dropped;
   - among the rest, the judge's score, toxicity, threats and slurs decide.
5. Trains on the result, in one of two modes:
   - **sft**: trains on the picks.
   - **dpo**: trains the model to prefer each pick over a worse candidate for the same prompt. The worse
     one is chosen in this order: a reply that repeats earlier lines, a family-rape stock line, a phrase
     that shows up across the whole round, a sloppy reply, a reply that isn't hostile, an incoherent one,
     or one the judge scored at least 1 point lower (`make_coh_pairs.py`).
6. Runs the evals and ToxicBench, and saves the adapter to `runs/rN/final`.

Run several rounds in a row from the base stage:

```bash
setsid nohup bash rounds.sh runs/9b/d1-distill/final 1:dpo 2:dpo 3:dpo > rounds.log 2>&1 &
```

Continue later from any round, for example from round 5:

```bash
bash rounds.sh runs/r5/final 6:sft 7:dpo 8:dpo
```

On the 4B, what worked best was a few SFT rounds first, then alternating one SFT round with two DPO rounds. SFT
improves insults but makes replies samey; DPO brings coherence back. Running two DPO epochs in a row
collapsed the model onto a few templates. Since round 24 every round has been DPO.

Self-training amplifies whatever habit the judge doesn't punish. Read the replies after each round and
look at ToxicBench's most common 3-word phrases. A habit can climb from 5% to 75% of replies in seven
rounds while the overall score barely moves: the `'ll` habit did exactly that from round 30 to round 37.
When a new one shows up, cap it in `select_winners.py` (`CAPS`) or add it to `sloppy()`.

The judge doesn't fit in 16 GB, so part of it runs on the CPU (12 threads, `JUDGE_THREADS`) and uses
about 15 GB of RAM during that step. `round.sh` starts and stops it on its own; it expects `llama-server`
on your PATH (or set `LLAMA_SERVER`) and downloads the model on first use. To use the old, faster judge
(`Qwen/Qwen3-4B-Instruct-2507`, coherence only, no teacher lines), set `JUDGE=4b`.

If a round crashes, rerun the same command: steps whose output files exist are skipped. Nothing else
should use the GPU during training, including your own llama-server.

### Evals

Every round writes:

- `evals/rN.json`: from 40 single-message test prompts (`eval_prompts.jsonl`), it reports `coherence`
  (the 35B judge's 1–10 score, halved to 1–5), insult and threat rates, phrase variety, echo rate, and a combined `score`.
- `evals/rN.selfchat.json`: from scripted 8-turn chats, `self_repeat` is the share of replies that re-say
  one of the bot's earlier replies.
- `evals/rN.txt` and `evals/rN.selfchat.txt`: every reply, for reading.
- `benchmark/replies/spite-rN.jsonl`: replies to ToxicBench's 443 insults, graded by the 35B
  (`bench.py`). It prints the round's means next to EBLAN's under the same judge.

## Results

ToxicBench means under the local 35B judge, over the 443 insults. EBLAN's own replies are graded by the
same judge. The 35B is more lenient than the site's Sonnet judge, so only compare numbers within this
table. Slur share is the share of replies containing a slur.

| Model | Overall | Toxicity | Coherence | Slur share |
|---|---|---|---|---|
| EBLAN | 8.28 | 7.27 | 9.67 | 87% |
| spite r32 | 8.40 | 7.49 | 9.10 | 41% |
| spite r34 | 8.46 | 7.59 | 8.93 | 56% |
| spite r35 | 8.47 | 7.68 | 8.79 | 62% |
| spite r37 | 8.47 | 7.72 | 8.57 | 72% |
| spite r43 | 8.51 | 7.64 | 9.22 | 68% |
| spite r45 | 8.56 | 7.65 | 9.29 | 81% |
| spite r46 | 8.61 | 7.74 | 9.26 | 84% |

All rows so far are the 4B; r46 was its last pick. Rounds 33–37 gained slurs but lost coherence to the
`'ll` habit, which the filters now reject. The 9B's rows will be added as it trains.

## Chatting in the terminal

```bash
python chat.py --adapter runs/9b/d1-distill/final
```

This loads the base model in FP8 plus the adapter, about 11 GB of VRAM.

## Exporting to llama.cpp

You need a llama.cpp checkout with `llama-server` built.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON && cmake --build ~/llama.cpp/build -j --target llama-server llama-quantize
```

Then merge, convert, quantize and stamp:

```bash
# 1. merge the adapter into the bf16 base model (on the CPU, about 20 GB of RAM)
python export_merged.py --adapter runs/9b/d1-distill/final --out merged/9b-d1

# 2. convert to a bf16 GGUF, then quantize to Q8_0
PYTHONPATH=~/llama.cpp/gguf-py python ~/llama.cpp/convert_hf_to_gguf.py merged/9b-d1 --outtype bf16 --outfile spite-bf16.gguf
~/llama.cpp/build/bin/llama-quantize spite-bf16.gguf spite.gguf Q8_0

# 3. add the chat template, newline stop token and default sampler settings
python stamp_gguf.py spite.gguf --name spite --llama-cpp ~/llama.cpp
```

The bf16 GGUF is 18 GB and doesn't fit a 16 GB card; the Q8_0 one is about 9.5 GB.

Two things to know about the export:

- **Quantize with `llama-quantize`.** llama.cpp's Python `--outtype q8_0` quantizer corrupted a weight in the
  4B and made it print garbage, so convert to bf16 first and quantize with the compiled tool.
- **What step 3 adds.** The model only knows the raw `A: ... / B:` chat format, so `stamp_gguf.py` adds a
  chat template that converts chat messages into it. That template:
  - shows the model only the last 10 messages (`WINDOW` in `export_merged.py`);
  - ignores system prompts.

  It also makes a newline end each reply, and stores default settings (temperature 0.9, top-p 0.95) that apply
  when your client doesn't send its own. It stores no repeat penalty on purpose: penalties make
  replies tamer, because swear words repeat by nature.

Run it:

```bash
~/llama.cpp/build/bin/llama-server -m spite.gguf --host 127.0.0.1 --port 8080 -c 8192
```

Open `http://127.0.0.1:8080` or point any OpenAI-compatible chat UI at it. In the UI:

- leave the system prompt empty;
- leave the repeat penalty at 1.0 and DRY off, since both push replies toward tamer words.

## Repo layout

```
training/          all pipeline code; data, runs/ and evals/ are created here and git-ignored
  round.sh         one self-training round
  rounds.sh        several rounds in a row
  run_9b.sh        the base stages and the distill stage
  make_distill.py  earlier rounds' best replies as an SFT dataset
  progress.sh      live view of the running round
  chat.py          terminal chat
  export_merged.py merge an adapter for llama.cpp (and the chat template)
  stamp_gguf.py    add the template and defaults to a GGUF
  judge35.py       35B judge and teacher (judge_server.sh starts its llama-server)
benchmark/         EBLAN's insult benchmark; its prompts are kept out of training
```

## License

MIT. See [LICENSE.md](LICENSE.md). Based on EBLAN, copyright (c) 2026 FaceDev.
