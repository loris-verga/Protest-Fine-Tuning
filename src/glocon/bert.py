"""
Fine-tunes an encoder (BERT-like model) to label the words of the GLOCON BIO chunks. The chunks of each text are
put back together, and the predictions are scored with evaluate.py, the same metric as for the LLM.

Usage, from the repo root:
  python src/glocon/bert.py <model_name> <learning_rate> <seed> [--test] [--fraction F]

Example:
  python src/glocon/bert.py xlm-roberta-large 2e-5 42

Trains on glocon_bio_train and keeps the epoch with the best validation F1. Writes the validation predictions and
scores to runs/glocon/<model>_lr<lr>_seed<seed>/, and one summary line to runs/glocon/bert_results.jsonl.
With --test, it also predicts and scores the test chunks. Use it only for the configuration chosen on validation.
With --fraction F (learning curve), it trains on the chunks of a random share F of the training texts, drawn with
the seed as in llm.py, so that both models see the same texts.
"""

import json
import os
import random
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments, set_seed)

from evaluate import bert_to_fields, gold_fields, score # src/glocon/evaluate.py, next to this script

DATA_DIR = "data/preprocessed"
RUNS_DIR = "runs/glocon"
LABELS = ["O", "B-etime", "I-etime", "B-place", "I-place",
          "B-organizer", "I-organizer", "B-participant", "I-participant"]
label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for i, label in enumerate(LABELS)}


def word_labels(predicted_ids, label_ids):
  """
  Predicted label of each word, per chunk: the label of its first sub-word (the others have label -100).
  """
  return [[id2label[p] for p, l in zip(predicted_row, label_row) if l != -100]
          for predicted_row, label_row in zip(predicted_ids, label_ids)]


def main(args):
  if len(args) < 3:
    print("Please provide the model name, the learning rate and the seed (e.g. xlm-roberta-large 2e-5 42), "
          "optionally followed by --test.")
    sys.exit(1)
  model_name, learning_rate, seed = args[0], float(args[1]), int(args[2])
  splits = ["validation", "test"] if "--test" in args else ["validation"]
  fraction = float(args[args.index("--fraction") + 1]) if "--fraction" in args else 1.0
  out_dir = os.path.join(RUNS_DIR, f"{model_name.split('/')[-1]}_lr{args[1]}_seed{seed}"
                         + (f"_frac{fraction:g}" if fraction < 1 else ""))
  os.makedirs(out_dir, exist_ok=True)
  set_seed(seed)

  tokenizer = AutoTokenizer.from_pretrained(model_name)
  sets = {name: pd.read_json(f"{DATA_DIR}/glocon_bio_{name}.jsonl", lines=True)
          for name in ["train", "validation", "test"]}
  gold = {name: gold_fields(f"{DATA_DIR}/glocon_{name}.jsonl") for name in ["validation", "test"]}
  # same texts as llm.py: same seed, same list of training texts
  texts = pd.read_json(f"{DATA_DIR}/glocon_train.jsonl", lines=True)["row"].tolist()
  if fraction < 1:
    texts = random.Random(seed).sample(texts, round(fraction * len(texts)))
    sets["train"] = sets["train"][sets["train"]["row"].isin(texts)]

  # one chunk -> its tokens, and the label of each word on its first sub-word (-100 elsewhere: not scored)
  def tokenize_and_align(words, labels):
    encoding = tokenizer(words, is_split_into_words=True, truncation=True, max_length=512)
    aligned, previous_word = [], None
    for word_id in encoding.word_ids():
      aligned.append(-100 if word_id is None or word_id == previous_word else label2id[labels[word_id]])
      previous_word = word_id
    return {"input_ids": encoding["input_ids"], "attention_mask": encoding["attention_mask"], "labels": aligned}

  datasets = {name: Dataset.from_list([tokenize_and_align(w, l) for w, l in zip(df["words"], df["labels"])])
              for name, df in sets.items()}

  # predictions of a split, in the format of evaluate.py: {row: {field: [strings]}}
  def fields_of(name, prediction):
    labels = word_labels(np.argmax(prediction.predictions, axis=-1), prediction.label_ids)
    return bert_to_fields(sets[name]["row"], sets[name]["words"], labels), labels

  def compute_metrics(prediction): # on the validation chunks, after each epoch
    fields, _ = fields_of("validation", prediction)
    return {"f1": score(gold["validation"], fields).loc["all", "f1"]}

  # new classification layer with our 9 labels (replaced if the checkpoint already has one for other labels)
  model = AutoModelForTokenClassification.from_pretrained(
    model_name, num_labels=len(LABELS), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True)

  training_args = TrainingArguments(
    output_dir=os.path.join(out_dir, "checkpoints"),
    learning_rate=learning_rate,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=10,
    warmup_steps=0.1, # the learning rate grows from 0 during the first 10% of the steps
    weight_decay=0.01,
    eval_strategy="epoch", # validation F1 after each epoch
    save_strategy="epoch",
    logging_strategy="epoch",
    save_total_limit=1,
    save_only_model=True, # no optimizer state: smaller checkpoints
    load_best_model_at_end=True, # keep the epoch with the best validation F1
    metric_for_best_model="f1",
    bf16=torch.cuda.is_bf16_supported(),
    seed=seed,
    report_to="none",
  )
  trainer = Trainer(model=model, args=training_args, train_dataset=datasets["train"],
                    eval_dataset=datasets["validation"],
                    data_collator=DataCollatorForTokenClassification(tokenizer), compute_metrics=compute_metrics)
  trainer.train()
  shutil.rmtree(training_args.output_dir) # the best model is in memory

  history = [h for h in trainer.state.log_history if "eval_f1" in h]
  with open(os.path.join(out_dir, "log_history.json"), "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)
  best_epoch = max(history, key=lambda h: h["eval_f1"])["epoch"]
  result = {"model": model_name, "lr": learning_rate, "seed": seed, "fraction": fraction, "n_train": len(texts),
            "best_epoch": best_epoch}

  for name in splits:
    prediction = trainer.predict(datasets[name])
    fields, labels = fields_of(name, prediction)
    scores = score(gold[name], fields)
    print(f"\n===== {model_name} lr {learning_rate} seed {seed}: {name}\n{scores.round(3)}")
    scores.to_csv(os.path.join(out_dir, f"{name}_scores.csv"))
    result[f"{name}_f1"] = round(scores.loc["all", "f1"], 4)
    with open(os.path.join(out_dir, f"{name}_predictions.jsonl"), "w", encoding="utf-8") as f:
      for row, chunk, chunk_labels in zip(sets[name]["row"], sets[name]["chunk"], labels):
        f.write(json.dumps({"row": int(row), "chunk": int(chunk), "labels": chunk_labels}) + "\n")

  print("\n" + json.dumps(result))
  with open(os.path.join(RUNS_DIR, "bert_results.jsonl"), "a") as f:
    f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
  main(sys.argv[1:])
