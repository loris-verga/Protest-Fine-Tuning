"""
Quick sanity check of the fine-tuned model: generate the answer for a few validation
examples and check that each output is a valid JSON object with exactly the 4 expected keys.

Usage (needs a GPU, e.g. on Kaggle):
  python model-test.py <adapter_dir> <data_dir> [number_of_examples]

Kaggle example:
  python model-test.py /kaggle/input/notebooks/mnlrcaa/fine-tuning-qwen/qwen_glocon_lora /kaggle/input/datasets/mnlrcaa/glocon-chatml 5
"""

import json
import os
import sys

from unsloth import FastLanguageModel

# ADAPTER = "/kaggle/input/notebooks/mnlrcaa/fine-tuning-qwen/qwen_glocon_lora"
# VAL = "/kaggle/input/datasets/mnlrcaa/glocon-chatml/glocon_chat_validation.jsonl"

VALIDATION_FILE = "glocon_chat_validation.jsonl" # file name inside the data directory (output of src/build_chatML.py)
DEFAULT_NUMBER_OF_EXAMPLES = 5
KEYS = {"etime", "place", "organizer", "participant"}

def main(args):
  if len(args) < 2:
    print("Please provide the adapter directory and the data directory as arguments "
          "(e.g. qwen_glocon_lora data/chatml), optionally followed by the number of examples.")
    sys.exit(1)
  ADAPTER_DIR = args[0]
  DATA_DIR = args[1]
  number_of_examples = int(args[2]) if len(args) > 2 else DEFAULT_NUMBER_OF_EXAMPLES

  # loads the 4-bit base model + the adapter (adapter_config.json names the base model)
  model, tokenizer = FastLanguageModel.from_pretrained(ADAPTER_DIR, max_seq_length=2048, load_in_4bit=True)
  FastLanguageModel.for_inference(model) # faster generation mode

  with open(os.path.join(DATA_DIR, VALIDATION_FILE), encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()][:number_of_examples]

  valid = 0
  for r in rows:
    prompt = r["messages"][:2] # system + user only: the model must write the answer
    inputs = tokenizer.apply_chat_template(prompt, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False) # greedy = deterministic
    # keep only the generated tokens (the output also contains the prompt)
    pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    try:
      parsed = json.loads(pred)
      ok = isinstance(parsed, dict) and set(parsed) == KEYS # a JSON object with exactly the 4 keys
    except json.JSONDecodeError:
      ok = False
    valid += ok
    print(f"row {r['row']} | valid: {ok}\n  PRED: {pred}\n  GOLD: {r['messages'][2]['content']}\n")

  print(f"{valid}/{len(rows)} valid JSON outputs")


if __name__ == "__main__":
  main(sys.argv[1:])
