"""
Read the fine-tuning data written by export.py on the GPU machine (no preprocessing imports), and build the chat prompt.
"""

from __future__ import annotations

import json

from src.data_loading import DATA_DIR

FINETUNE_DIR = DATA_DIR / "finetune"


def load_examples(split: str) -> list[dict]:
    """Articles of one split ("train" or "test"): row, fold, user prompt, answer (target JSON)."""

    with open(FINETUNE_DIR / "examples.jsonl") as f:
        return [ex for ex in map(json.loads, f) if ex["split"] == split]


def load_system() -> str:
    return (FINETUNE_DIR / "system_prompt.txt").read_text()


def load_schema() -> dict:
    return json.loads((FINETUNE_DIR / "target_schema.json").read_text())


def build_prompt(tokenizer, system: str, user: str) -> str:
    """Chat prompt in the model's template, ending where the answer starts: the same text for training and generation."""

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # enable_thinking=False: Qwen3 models answer without a reasoning block; other templates ignore it.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
