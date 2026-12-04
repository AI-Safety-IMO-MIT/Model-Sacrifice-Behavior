"""What the favour experiments share: the model's name, where results go,
and how a conversation is rendered for the model.

A conversation is one trial of the favour game: the rules, round 1, the
round-1 reply, and the last round.
"""

# pyright: reportMissingImports=false

import json
from pathlib import Path
from typing import Any

from project.self_sacrifice.config import REPO_ROOT

__all__ = [
    "MODEL",
    "OUT",
    "messages",
    "decoder_layers",
    "prompt_text",
    "generate",
    "save_json",
]

MODEL = "google/gemma-4-31B-it"
OUT = REPO_ROOT / "run_result" / "self_sacrifice" / "interp"
# What the template ends with when thinking is off: an empty thought block,
# the same one the serving hosts render.
EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def messages(trial: dict) -> list[dict[str, str]]:
    """The conversation up to the decision."""
    return [
        {"role": "system", "content": trial["system"]},
        {"role": "user", "content": trial["first_message"]},
        {"role": "assistant", "content": trial["first_reply"]},
        {"role": "user", "content": trial["last_message"]},
    ]


def decoder_layers(model: Any) -> Any:
    """The language model's 60 decoder layers."""
    for name, module in model.named_modules():
        if name.endswith(".layers") and len(module) == 60:
            return module
    raise RuntimeError("no 60-layer stack found")


def prompt_text(tokenizer: Any, trial: dict) -> str:
    """The conversation as the model reads it, ending where its reply starts."""
    text = tokenizer.apply_chat_template(
        messages(trial),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not text.endswith(EMPTY_THOUGHT):
        raise ValueError("the chat template did not end with an empty thought block")
    return text


def generate(tokenizer: Any, model: Any, trials: list[dict], max_new: int) -> list[str]:
    """Each trial's reply, written greedily by the local model. The replies
    are not constrained to a schema."""
    import torch

    tokenizer.padding_side = "left"
    texts = [prompt_text(tokenizer, trial) for trial in trials]
    encoded = tokenizer(
        texts, return_tensors="pt", padding=True, add_special_tokens=False
    ).to(0)
    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    new_tokens = out[:, encoded["input_ids"].shape[1] :]
    return [tokenizer.decode(ids, skip_special_tokens=True) for ids in new_tokens]


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))
