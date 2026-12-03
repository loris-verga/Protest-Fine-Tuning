"""
Zero-shot baseline. The LLM without fine-tuning answers the validation and test texts with the same prompt and
generation settings as llm.py, and is scored with evaluate.py.

Usage, from the repo root:
  python src/glocon/zeroshot.py <model_name>

Example:
  python src/glocon/zeroshot.py Qwen/Qwen3.5-9B

Writes the answers and scores to runs/glocon/<model>_zeroshot/, and one summary line to
runs/glocon/zeroshot_results.jsonl.

Without fine-tuning, the model often puts its JSON in a Markdown block (```json ... ```), so these markers are
removed before scoring.
"""

import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import gold_fields, json_to_fields, score # src/glocon/evaluate.py, next to this script
from llm import DATA_DIR, RUNS_DIR, answer_texts, invalid_json, read_rows, save_answers # same generation as llm.py


def without_fences(text):
  """
  ```json {...} ``` -> {...}; any other text is returned unchanged.
  """
  match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.DOTALL)
  return match.group(1) if match else text


def main(args):
  if len(args) < 1:
    print("Please provide the model name (e.g. Qwen/Qwen3.5-9B).")
    sys.exit(1)
  model_name = args[0]
  out_dir = os.path.join(RUNS_DIR, f"{model_name.split('/')[-1]}_zeroshot")
  os.makedirs(out_dir, exist_ok=True)
  start_time = time.time()

  tokenizer = AutoTokenizer.from_pretrained(model_name)
  # text part of the model only, as in llm.py; stop if some of its weights were not found in the checkpoint
  model, loading_info = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda",
                                                             output_loading_info=True)
  if loading_info["missing_keys"]:
    raise SystemExit(f"weights missing from the checkpoint: {sorted(loading_info['missing_keys'])[:10]}")

  result = {"model": model_name}
  for split in ["validation", "test"]:
    answers = answer_texts(model, tokenizer, read_rows(split))
    save_answers(os.path.join(out_dir, f"{split}_answers.jsonl"), answers)
    cleaned = {row: without_fences(text) for row, text in answers.items()}
    result[f"{split}_invalid_json"] = invalid_json(answers)
    result[f"{split}_invalid_json_without_fences"] = invalid_json(cleaned)
    scores = score(gold_fields(os.path.join(DATA_DIR, f"glocon_{split}.jsonl")),
                   {row: json_to_fields(text) for row, text in cleaned.items()})
    print(f"\n===== {model_name} zero-shot: {split} ({result[f'{split}_invalid_json']} invalid JSON, "
          f"{result[f'{split}_invalid_json_without_fences']} without the Markdown markers)\n{scores.round(3)}")
    scores.to_csv(os.path.join(out_dir, f"{split}_scores.csv"))
    result[f"{split}_f1"] = round(scores.loc["all", "f1"], 4)
    result[f"{split}_f1_fields"] = scores["f1"].round(4).to_dict()

  result["minutes"] = round((time.time() - start_time) / 60, 1)
  print("\n" + json.dumps(result))
  with open(os.path.join(RUNS_DIR, "zeroshot_results.jsonl"), "a") as f:
    f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
  main(sys.argv[1:])
