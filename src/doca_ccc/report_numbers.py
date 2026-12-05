"""
Computes the numbers of Part 2 in the report from the saved runs. It prints:
- the validation loss of each epoch of the fold 0 runs, used to choose the number of epochs;
- the test table: the overall score of each training set (zero-shot, DOCA, CCC, both) on each test set, mean and
  standard deviation over the seeds, then the scores of each field;
- the paired bootstrap of "both" against the model trained on the test dataset alone, on each test set.

Usage, from the repo root, after train.py and predict.py (see the README):
  python -m src.doca_ccc.report_numbers
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.doca_ccc import ccc_evaluate, ccc_target, doca_evaluate, doca_target
from src.doca_ccc.split import load_split

RUNS = Path("runs")
# TODO: the model and seeds of the final runs.
MODEL = "Qwen3.5-9B"
SEEDS = [1, 2, 3]
TRAININGS = ["doca", "ccc", "both"]
DATASETS = {"doca": (doca_target, doca_evaluate), "ccc": (ccc_target, ccc_evaluate)}


def test_runs(data: str) -> tuple[list[dict], dict[str, list[list]]]:
    """Targets of the test set of ``data``, and the outputs of each model on it: one list per seed (one for zero-shot),
    in the order of the targets."""

    target, _ = DATASETS[data]
    test = load_split(data).query("split == 'test'")
    names = {"zero-shot": [f"{MODEL}-zeroshot"]}
    names |= {training: [f"{MODEL}-{training}-foldall-seed{seed}" for seed in SEEDS] for training in TRAININGS}
    runs = {}
    for model, files in names.items():
        runs[model] = []
        for name in files:
            answers = [json.loads(line) for line in open(RUNS / "predictions" / f"{name}-on-{data}-test.jsonl")]
            if [a["row"] for a in answers] != list(test.index):
                raise ValueError(f"{name} on {data}: the rows are not those of the test set")
            runs[model].append([a["output"] for a in answers])
    return [target.row_to_target(row) for _, row in test.iterrows()], runs


def bootstrap(evaluate, targets: list, runs_a: list[list], runs_b: list[list], draws: int = 10_000, seed: int = 0) -> dict:
    """Paired bootstrap of overall(b) - overall(a). Each draw picks len(targets) rows with replacement,
    the same for both models, and scores both on them. A model gets the mean overall score of its runs (one per seed).
    Returns the difference and its 95% interval: b is significantly better than a when the interval is above 0."""

    def mean_overall(runs: list[list], rows) -> float:
        return np.mean([evaluate([targets[i] for i in rows], [outputs[i] for i in rows]).loc["overall", "score"]
                        for outputs in runs])

    every_row = range(len(targets))
    samples = np.random.default_rng(seed).integers(0, len(targets), size=(draws, len(targets)))
    differences = [mean_overall(runs_b, rows) - mean_overall(runs_a, rows) for rows in samples]
    return {"difference": mean_overall(runs_b, every_row) - mean_overall(runs_a, every_row),
            "low": np.percentile(differences, 2.5), "high": np.percentile(differences, 97.5)}


def main() -> None:
    # Number of epochs: validation loss after each epoch of the fold 0 runs.
    for training in TRAININGS:
        log = json.loads((RUNS / f"{MODEL}-{training}-fold0-seed0" / "run.json").read_text())["log"]
        losses = {round(entry["epoch"]): round(entry["eval_loss"], 4) for entry in log if "eval_loss" in entry}
        print(f"{training}: validation loss per epoch {losses}, lowest at epoch {min(losses, key=losses.get)}")

    overall, fields = {}, {}
    for data, (_, module) in DATASETS.items():
        targets, runs = test_runs(data)
        for model, outputs in runs.items():
            scores = pd.concat([module.evaluate(targets, o)["score"] for o in outputs], axis=1)
            mean, std = scores.loc["overall"].mean(), scores.loc["overall"].std()
            overall.setdefault(model, {})[f"{data} test"] = f"{mean:.3f}" + (f" ± {std:.3f}" if len(outputs) > 1 else "")
            fields[(data, model)] = scores.mean(axis=1)
        # Does adding the other dataset help? "both" against the model trained on this dataset alone.
        result = bootstrap(module.evaluate, targets, runs[data], runs["both"])
        print(f"{data} test, both - {data}: {result['difference']:+.3f} [{result['low']:+.3f}, {result['high']:+.3f}]")

    print("\nOverall score on each test set (rows: training set)")
    print(pd.DataFrame(overall).T.to_string())
    for data in DATASETS:
        print(f"\nScore of each field on the {data} test (mean over the seeds)")
        print(pd.DataFrame({model: fields[(data, model)] for model in ["zero-shot", *TRAININGS]}).round(3).to_string())


if __name__ == "__main__":
    main()
