"""
Computes the test numbers of Part 1 in the report from the saved answers in runs/glocon/. It prints the scores of
the results table, the validation and test F1 of the three LLMs, the bootstrap intervals, and the number of
predicted values that are not in their text (ethics section).

Usage, from the repo root (no GPU needed):
  python src/glocon/report_numbers.py
"""

import json

import numpy as np
import pandas as pd

from evaluate import FIELDS, bert_to_fields, bootstrap, gold_fields, json_to_fields, norm, score
from zeroshot import without_fences

DATA_DIR = "data/preprocessed"
RUNS_DIR = "runs/glocon"
SEEDS = [1, 2, 3]
# the configuration chosen on validation for each LLM, as named in runs/glocon
LLMS = {"Qwen2.5-7B": "Qwen2.5-7B-Instruct_lr0.0002", "Qwen3.5-9B": "Qwen3.5-9B_lr0.0002",
        "Qwen3.6-27B": "Qwen3.6-27B_lr0.0008"}


def read_jsonl(path):
  with open(path, encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


def llm_runs(run, split="test"):
  """
  Predictions of an LLM on a split, one {row: {field: [strings]}} per seed.
  """
  return [{a["row"]: json_to_fields(a["output"]) for a in read_jsonl(f"{RUNS_DIR}/{run}_seed{s}/{split}_answers.jsonl")}
          for s in SEEDS]


def zeroshot_run(model):
  return {a["row"]: json_to_fields(without_fences(a["output"]))
          for a in read_jsonl(f"{RUNS_DIR}/{model}_zeroshot/test_answers.jsonl")}


def xlmr_runs():
  words = {(c["row"], c["chunk"]): c["words"] for c in read_jsonl(f"{DATA_DIR}/glocon_bio_test.jsonl")}
  runs = []
  for s in SEEDS:
    chunks = read_jsonl(f"{RUNS_DIR}/xlm-roberta-large_lr2e-05_seed{s}/test_predictions.jsonl")
    runs.append(bert_to_fields([c["row"] for c in chunks], [words[(c["row"], c["chunk"])] for c in chunks],
                               [c["labels"] for c in chunks]))
  return runs


def mean_std(gold, runs):
  f1 = [score(gold, p).loc["all", "f1"] for p in runs]
  return f"{np.mean(f1):.3f} ± {np.std(f1, ddof=1):.3f}" if len(f1) > 1 else f"{f1[0]:.3f}"


def main():
  gold = {split: gold_fields(f"{DATA_DIR}/glocon_{split}.jsonl") for split in ["validation", "test"]}
  models = {"Zero-shot LLM": [zeroshot_run("Qwen3.6-27B")], "XLM-R large": xlmr_runs()}
  models.update({name: llm_runs(run) for name, run in LLMS.items()})
  models["Qwen3.6-27B at 2e-4"] = llm_runs("Qwen3.6-27B_lr0.0002")

  print("Results table: test scores, mean over the seeds")
  table = {}
  for name in ["Zero-shot LLM", "XLM-R large", "Qwen3.6-27B"]:
    mean = sum(score(gold["test"], p) for p in models[name]) / len(models[name])
    table[name] = {**mean["f1"][FIELDS], "P": mean.loc["all", "precision"], "R": mean.loc["all", "recall"],
                   "F1": mean.loc["all", "f1"]}
  print(pd.DataFrame(table).T.round(3).to_string(), "\n")

  print("The three LLMs: validation and test F1 (mean ± std over the seeds), test F1 without fine-tuning")
  for name, run in LLMS.items():
    print(f"  {name:12} {mean_std(gold['validation'], llm_runs(run, 'validation'))}   "
          f"{mean_std(gold['test'], models[name])}   {mean_std(gold['test'], [zeroshot_run(run.split('_lr')[0])])}")
  print(f"  Qwen3.6-27B at 2e-4, test: {mean_std(gold['test'], models['Qwen3.6-27B at 2e-4'])}\n")

  print("Bootstrap, F1(b) - F1(a) and 95% interval")
  for a, b in [("XLM-R large", "Qwen3.6-27B"), ("Zero-shot LLM", "Qwen3.6-27B"), ("Qwen3.6-27B", "Qwen3.5-9B"),
               ("XLM-R large", "Qwen3.5-9B"), ("Qwen3.6-27B", "Qwen2.5-7B"), ("Qwen3.6-27B at 2e-4", "Qwen3.6-27B")]:
    r = bootstrap(gold["test"], models[a], models[b])
    print(f"  {b} - {a}: {r['difference']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]")

  # a value is in its text when its words appear in the text in the same order (after norm)
  texts = {r["row"]: f" {norm(r['text'])} " for r in read_jsonl(f"{DATA_DIR}/glocon_test.jsonl")}
  values = [(row, v) for p in models["Qwen3.6-27B"] for row, fields in p.items() for field in FIELDS
            for v in {norm(x) for x in fields[field]} - {""}]
  missing = [v for row, v in values if f" {v} " not in texts[row]]
  print(f"\nValues predicted by the fine-tuned 27B (3 runs) that are not in their text: "
        f"{len(missing)} of {len(values)}", missing)


if __name__ == "__main__":
  main()
