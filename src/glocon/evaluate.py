"""
Scores the GLOCON predictions of BERT or of the LLM against the gold lists of the cleaned split, field by field.

For each text and each field, the set of predicted values is compared with the set of gold values, and a
predicted value is right when it equals a gold value after norm. 
"""

import json
import re

import numpy as np
import pandas as pd

FIELDS = ["etime", "place", "organizer", "participant"] # same as in prompt.py


def norm(text):
  """
  Lowercase, punctuation as spaces, single spaces: "December 29 , 2011" and "december 29, 2011" match.
  """
  return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def gold_fields(path):
  """
  Reads the gold values of a cleaned split. Returns {row: {field: [strings]}}, the list of values of each field for each text.
  """
  rows = pd.read_json(path, lines=True)
  return {r["row"]: {field: r[f"cleaned_{field}"] for field in FIELDS} for _, r in rows.iterrows()}


def bio_to_fields(words, labels):
  """
  One text in BIO labels (one label per word) -> {field: [strings]}.
  A B- starts a value and the next I- of the same field extend it; an I- that does not continue a value
  starts a new one. 
  """
  fields = {field: [] for field in FIELDS}
  current, current_field = None, None # words of the value being read, and its field
  for word, label in zip(words, labels):
    tag, _, field = label.partition("-")
    if tag == "I" and field == current_field:
      current.append(word)
    elif tag in ("B", "I"):
      current, current_field = [word], field
      fields[field].append(current)
    else:
      current, current_field = None, None
  return {field: [" ".join(value) for value in values] for field, values in fields.items()}


def bert_to_fields(rows, words, labels):
  """
  Turns the BIO labels predicted by BERT into lists of values, in the same format as gold_fields.
  """
  predictions = {}
  for row, chunk_words, chunk_labels in zip(rows, words, labels):
    fields = predictions.setdefault(row, {field: [] for field in FIELDS})
    for field, values in bio_to_fields(chunk_words, chunk_labels).items():
      fields[field] += values
  return predictions


def json_to_fields(output):
  """
  LLM answer (JSON text) -> {field: [strings]}. 
  """
  try:
    answer = json.loads(output)
  except json.JSONDecodeError:
    answer = {}
  if not isinstance(answer, dict):
    answer = {}
  fields = {}
  for field in FIELDS:
    values = answer.get(field)
    fields[field] = [v for v in values if isinstance(v, str)] if isinstance(values, list) else []
  return fields


def score(gold, predictions):
  """
  gold, predictions: {row: {field: [strings]}} -> precision, recall, F1 and number of gold values,
  per field and over all fields. A predicted value is right when it equals a gold value after norm.
  A text missing from the predictions counts as predicting nothing.
  """
  counts = {field: [0, 0, 0] for field in FIELDS} # right predictions, predicted values, gold values
  for row, gold_row in gold.items():
    predicted_row = predictions.get(row, {})
    for field in FIELDS:
      g = {norm(v) for v in gold_row[field]} - {""}
      p = {norm(v) for v in predicted_row.get(field, [])} - {""}
      counts[field][0] += len(g & p)
      counts[field][1] += len(p)
      counts[field][2] += len(g)
  counts["all"] = [sum(c[i] for c in counts.values()) for i in range(3)]

  scores = []
  for field, (right, n_pred, n_gold) in counts.items():
    precision = right / n_pred if n_pred else 0.0
    recall = right / n_gold if n_gold else 0.0
    scores.append({"field": field, "precision": precision, "recall": recall,
                   "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                   "n_gold": n_gold})
  return pd.DataFrame(scores).set_index("field")


def bootstrap(gold, predictions_a, predictions_b, draws=10000, seed=0):
  """
  Paired bootstrap of F1(b) - F1(a). Each draw picks len(gold) texts with replacement, the same for both
  models, and scores both on them. Returns the difference and its 95% interval. b is significantly better
  than a when the interval is above 0. A model given as a list of runs (one per seed) gets the mean F1 of its runs.
  """
  rows = list(gold)

  def counts(predictions): # per text: right predictions, predicted values, gold values (4 fields together)
    c = np.zeros((len(rows), 3))
    for i, row in enumerate(rows):
      for field in FIELDS:
        g = {norm(v) for v in gold[row][field]} - {""}
        p = {norm(v) for v in predictions.get(row, {}).get(field, [])} - {""}
        c[i] += [len(g & p), len(p), len(g)]
    return c

  def f1(c):
    return 2 * c[..., 0] / (c[..., 1] + c[..., 2])

  # one array of counts per run: [runs, texts, 3]
  a = np.stack([counts(p) for p in (predictions_a if isinstance(predictions_a, list) else [predictions_a])])
  b = np.stack([counts(p) for p in (predictions_b if isinstance(predictions_b, list) else [predictions_b])])
  draw = np.random.default_rng(seed).integers(0, len(rows), size=(draws, len(rows)))
  # F1 of each run on each draw, then the mean over the runs of a model: [draws]
  differences = f1(b[:, draw].sum(axis=2)).mean(axis=0) - f1(a[:, draw].sum(axis=2)).mean(axis=0)
  return {"difference": f1(b.sum(axis=1)).mean() - f1(a.sum(axis=1)).mean(),
          "low": np.percentile(differences, 2.5), "high": np.percentile(differences, 97.5)}
