"""
Learning curves on GLOCON: test F1 against the number of training texts, mean and standard deviation over the
seeds, for Qwen3.5-9B and XLM-R large. Reads runs/glocon/llm_results.jsonl and bert_results.jsonl (the runs with
--test, and --fraction below 100%) and saves runs/glocon/learning_curve.png.

Usage, from the repo root:
  python src/glocon/learning_curve.py
"""

import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

N_TRAIN = 695 # training texts in all (runs without n_train used them all)
MODELS = [("Qwen3.5-9B", "runs/glocon/llm_results.jsonl", "Qwen/Qwen3.5-9B", 2e-4),
          ("XLM-R large", "runs/glocon/bert_results.jsonl", "xlm-roberta-large", 2e-5)]

for label, path, model, lr in MODELS:
  f1 = defaultdict(list) # number of training texts -> test F1 of each seed
  for line in open(path):
    r = json.loads(line)
    if r["model"] == model and r["lr"] == lr and r.get("test_f1") is not None:
      f1[r.get("n_train", N_TRAIN)].append(r["test_f1"])
  sizes = sorted(f1)
  mean = [np.mean(f1[n]) for n in sizes]
  std = [np.std(f1[n], ddof=1) if len(f1[n]) > 1 else 0 for n in sizes]
  for n, m, s in zip(sizes, mean, std):
    print(f"{label}, {n} texts: test F1 {m:.3f} ± {s:.3f} ({len(f1[n])} seeds)")
  plt.errorbar(sizes, mean, yerr=std, marker="o", capsize=3, label=label)

plt.xlabel("Number of training texts")
plt.ylabel("Test F1 (mean ± std over the seeds)")
plt.title("Fine-tuning on GLOCON with fewer training texts")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("runs/glocon/learning_curve.png", dpi=200, bbox_inches="tight")
