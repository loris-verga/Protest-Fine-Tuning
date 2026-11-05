"""
Write the fine-tuning data to data/finetune/, so the GPU machine needs only these files and the scripts
train.py, predict.py, evaluate.py (not the preprocessing):
- system_prompt.txt: instructions and closed lists (prompt.system_prompt);
- target_schema.json: JSON schema that forces the output (target.target_model);
- examples.jsonl: one article per line: row, split (train / test), fold (train only), user prompt, answer (target JSON).

Run from the repo root after the preprocessing notebook:  uv run python -m src.doca.export
"""

from __future__ import annotations

import json

import pandas as pd

from src.data_loading import DATA_DIR
from src.doca.prompt import chat_messages, system_prompt
from src.doca.split import load_doca_split
from src.doca.target import closed_lists, target_model

OUT_DIR = DATA_DIR / "finetune"


def main() -> None:
    train, test = load_doca_split()
    df = pd.concat([train.assign(split="train"), test.assign(split="test", fold=None)])
    system = system_prompt(closed_lists(df))

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "system_prompt.txt").write_text(system)
    (OUT_DIR / "target_schema.json").write_text(json.dumps(target_model(df).model_json_schema(), indent=1))
    with open(OUT_DIR / "examples.jsonl", "w") as f:
        for _, r in df.reset_index(names="row").iterrows():
            _, user, answer = chat_messages(r, system)
            fold = None if pd.isna(r["fold"]) else int(r["fold"])
            f.write(json.dumps({"row": int(r["row"]), "split": r["split"], "fold": fold,
                                "user": user["content"], "answer": answer["content"]}, ensure_ascii=False) + "\n")
    print(f"{len(train)} train + {len(test)} test articles written to {OUT_DIR}")


if __name__ == "__main__":
    main()
