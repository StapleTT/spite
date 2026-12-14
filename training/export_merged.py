"""Merge a LoRA adapter into its base model and save an HF folder ready for llama.cpp's convert_hf_to_gguf.py.

    python export_merged.py --adapter runs/r18/final --out merged/r18

Adds a chat template that turns chat messages into the "A: ... / B:" format the model was trained on,
System messages are ignored.
"""
from __future__ import annotations

import argparse
from pathlib import Path


# chat messages the model sees; older ones are dropped (r16+ trained on up to ~12 context lines)
WINDOW = 10
TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if loop.index0 < (messages | length) - " + str(WINDOW) + " -%}"
    "{%- elif m.role == 'user' -%}{{- 'A: ' + (m.content | replace('\\n', ' ') | trim) + '\\n' -}}"
    "{%- elif m.role == 'assistant' -%}{{- 'B: ' + (m.content | replace('\\n', ' ') | trim) + '\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- 'B:' -}}{%- endif -%}"
)


def main() -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--model", default="unsloth/Qwen3.5-9B-Base")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    # same class as training: AutoModelForCausalLM renames the layers, so PEFT silently loads no LoRA weights
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(a.adapter))
    n = sum("lora_B" in k and p.abs().sum() > 0 for k, p in model.named_parameters())
    assert n, "no trained LoRA weights loaded"
    model = model.merge_and_unload()
    a.out = a.out.expanduser()
    a.out.mkdir(parents=True, exist_ok=True)
    # save_pretrained mangles Qwen3.5 key names (model.language_model.language_model...), so write the base
    # checkpoint's own keys and copy its config files
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(snapshot_download(a.model))
    keys = set()
    for shard in src.glob("*.safetensors"):  # the base ships in shards
        with safe_open(shard, "pt") as f:
            keys |= set(f.keys())
    sd = model.state_dict()
    assert keys <= sd.keys(), sorted(keys - sd.keys())[:5]
    save_file({k: sd[k].contiguous() for k in keys}, a.out / "model.safetensors", metadata={"format": "pt"})
    for p in src.iterdir():
        if p.suffix == ".json" and not p.name.endswith(".index.json"):
            shutil.copyfile(p, a.out / p.name)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.chat_template = TEMPLATE
    tok.save_pretrained(a.out)
    print(f"merged {n} LoRA modules into {a.out}")


if __name__ == "__main__":
    main()
