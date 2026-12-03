"""
Answers of the fine-tuned LLM on the cleaned test split, and their scores (evaluate.py).

Usage (needs a GPU), from the repo root:
  python src/glocon/predict.py <adapter_dir> <data_dir> [output_file]

Example:
  python src/glocon/predict.py qwen_glocon_lora data/preprocessed runs/glocon/qwen_test_answers.jsonl

Writes one line per test text, {"row": ..., "output": generated text}, to output_file
(default: glocon_test_answers.jsonl), then prints the scores per field.
"""

from unsloth import FastLanguageModel # imported first: Unsloth patches transformers when it is imported
import json
import os
import sys

from evaluate import gold_fields, json_to_fields, score # src/glocon/evaluate.py, next to this script
from prompt import to_example # src/glocon/prompt.py, next to this script

TEST_FILE = "glocon_test.jsonl" # cleaned test split, inside the data directory (data/preprocessed)
# The longest gold answer of the splits is about 820 characters (about 250 tokens): 512 leaves room.
MAX_NEW_TOKENS = 512


def main(args):
  if len(args) < 2:
    print("Please provide the adapter directory and the data directory as arguments "
          "(e.g. qwen_glocon_lora data/preprocessed), optionally followed by the output file.")
    sys.exit(1)
  ADAPTER_DIR = args[0]
  DATA_DIR = args[1]
  OUTPUT_FILE = args[2] if len(args) > 2 else "glocon_test_answers.jsonl"

  # loads the 4-bit base model + the adapter (adapter_config.json names the base model)
  model, tokenizer = FastLanguageModel.from_pretrained(ADAPTER_DIR, max_seq_length=2048, load_in_4bit=True)
  FastLanguageModel.for_inference(model) # faster generation mode

  test_path = os.path.join(DATA_DIR, TEST_FILE)
  with open(test_path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

  answers = []
  for i, r in enumerate(rows):
    prompt = to_example(r)["prompt"] # system + user only: the model must write the answer
    inputs = tokenizer.apply_chat_template(prompt, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False) # greedy = deterministic
    # keep only the generated tokens (the output also contains the prompt)
    output = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    answers.append({"row": r["row"], "output": output})
    print(f"{i + 1}/{len(rows)} row {r['row']}: {output}")

  os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)
  with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for a in answers:
      f.write(json.dumps(a, ensure_ascii=False) + "\n")

  # an answer that is not valid JSON scores as an empty answer; count them to see if it happens
  invalid = 0
  for a in answers:
    try:
      json.loads(a["output"])
    except json.JSONDecodeError:
      invalid += 1
  print(f"\n{invalid}/{len(answers)} answers are not valid JSON")
  predictions = {a["row"]: json_to_fields(a["output"]) for a in answers}
  print(score(gold_fields(test_path), predictions).round(3))


if __name__ == "__main__":
  main(sys.argv[1:])
