"""
Functions used to transform the JSONL
data to the ChatML format for Qwen-2.5-7B-Instruct.

Usage (from the repo root):
  python src/build_chatML.py            # writes data/chatml/glocon_chat_{train,validation,test}.jsonl
  python src/build_chatML.py --preview  # also prints the first train example rendered with Qwen's template
"""

import json
import sys
from pathlib import Path

INPUT_DIR = Path("data/preprocessed")
OUTPUT_DIR = Path("data/chatml")
FIELDS = ["etime", "place", "organizer", "participant"]

# The model learns to answer THIS exact prompt: training and inference (Member C) must use the same text.
# TODO: améliorer le prompt, être plus précis (probablement en fonction des résultats lors des premiers tests)
SYSTEM_PROMPT = (
  "You are an information extraction system for protest events. "
  "From the news text, extract the following fields: "
  "etime (date and time of the event), place (location of the event), "
  "organizer (people or groups who organized the event), "
  "participant (people or groups who took part in the event). "
  "Copy the exact words as they appear in the text. "
  "Return only a JSON object with the keys etime, place, organizer, participant, "
  "each mapped to a list of strings. Use an empty list [] when a field is absent."
)


def load_jsonl_data(jsonl_file_path):
  """
  Load the JSONL data from the given file path.
  Each line in the JSONL file should be a valid JSON object.
  Returns a list of JSON objects.
  """
  data = []
  with open(jsonl_file_path, 'r', encoding='utf-8') as f:
    print("Loading JSONL data from:", jsonl_file_path)
    for line in f:
      if line.strip():  # skip blank lines (e.g. trailing newline at end of file)
        data.append(json.loads(line))
  print("Data loaded successfully. Number of records:", len(data))
  return data


def row_to_answer(row):
  """
  Build the expected answer (gold labels) of a row, keys always in the same order.
  """
  return {field: row[f"cleaned_{field}"] for field in FIELDS}


def row_to_messages(row, with_answer=True):
  """
  Transform ONE row into ONE conversation (a list of messages).
  """
  messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": row["text"]},
  ]
  if with_answer:  # train/validation: yes; test: no (the model must produce it)
    messages.append({"role": "assistant",
                     "content": json.dumps(row_to_answer(row), ensure_ascii=False)})
  return messages


def transform_to_messages(jsonl_data, with_answer=True):
  """
  Transform the JSONL data to the messages format.
  Returns one record per row: {"row": ..., "messages": [...]}.
  For the test set (with_answer=False), the gold labels are kept in a separate
  "labels" field so Member C can score the model's output.
  """
  records = []
  for row in jsonl_data:
    record = {"row": row["row"], "messages": row_to_messages(row, with_answer)}
    if not with_answer:
      record["labels"] = row_to_answer(row)
    records.append(record)
  return records


def write_jsonl(records, jsonl_file_path):
  """
  Write one JSON object per line.
  """
  jsonl_file_path.parent.mkdir(parents=True, exist_ok=True)
  with open(jsonl_file_path, 'w', encoding='utf-8') as f:
    for record in records:
      f.write(json.dumps(record, ensure_ascii=False) + "\n")
  print("Wrote", len(records), "records to:", jsonl_file_path)


def transform_to_qwen_chatml(messages, tokenizer=None):
  """
  Transform ONE conversation to the Qwen ChatML string.
  Not needed for training (TRL applies the template itself on the "messages" column);
  useful to inspect what the model actually sees.
  Example:

  INPUT:
  messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi! How can I help you today?"},
  ]

  OUTPUT:
  <|im_start|>system
  You are a helpful assistant.<|im_end|>
  <|im_start|>user
  Hello!<|im_end|>
  <|im_start|>assistant
  Hi! How can I help you today?<|im_end|>
  """
  if tokenizer is None:
    from transformers import AutoTokenizer  # imported here: heavy, and only needed for the preview
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
  return tokenizer.apply_chat_template(messages, tokenize=False)


def build_chatml(split, with_answer=True):
  """
  Build the ChatML file of one split (train / validation / test) from the JSONL data.
  """
  jsonl_data = load_jsonl_data(INPUT_DIR / f"glocon_{split}.jsonl")
  records = transform_to_messages(jsonl_data, with_answer)
  write_jsonl(records, OUTPUT_DIR / f"glocon_chat_{split}.jsonl")
  return records


if __name__ == "__main__":
  train = build_chatml("train")
  build_chatml("validation")
  build_chatml("test", with_answer=False)

  if "--preview" in sys.argv:
    print(transform_to_qwen_chatml(train[0]["messages"]))
