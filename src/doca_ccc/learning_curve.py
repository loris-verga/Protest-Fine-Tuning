"""
Learning curve of Qwen3.5-9B on DoCA: test score (mean of the field scores) against the number of training
articles, mean and standard deviation over the seeds. Reads the scores that predict.py saved in runs/predictions/
for the adapters trained with --fraction (and the final adapters, 100%), and saves runs/doca_learning_curve.png.

Usage, from the repo root:
  python -m src.doca_ccc.learning_curve
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_TRAIN, SEEDS = 555, [1, 2, 3] # DoCA training articles in all
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

sizes, mean, std = [], [], []
for f in FRACTIONS:
    suffix = "" if f == 1 else f"-frac{f:g}"
    files = [Path(f"runs/predictions/Qwen3.5-9B-doca-foldall-seed{s}{suffix}-on-doca-test.scores.csv") for s in SEEDS]
    scores = [pd.read_csv(p, index_col=0).loc["overall", "score"] for p in files if p.exists()]
    if scores:
        sizes.append(round(f * N_TRAIN)); mean.append(np.mean(scores))
        std.append(np.std(scores, ddof=1) if len(scores) > 1 else 0)
        print(f"{sizes[-1]} articles: test score {mean[-1]:.3f} ± {std[-1]:.3f} ({len(scores)} seeds)")

plt.errorbar(sizes, mean, yerr=std, marker="o", capsize=3, label="Qwen3.5-9B")
plt.axhline(0.495, color="gray", linestyle="--", label="Without fine-tuning")
plt.xlabel("Number of training articles")
plt.ylabel("Test score (mean ± std over the seeds)")
plt.title("Fine-tuning on DoCA with fewer training articles")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("runs/doca_learning_curve.png", dpi=200, bbox_inches="tight")
