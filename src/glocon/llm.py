"""
LoRA fine-tuning of a chat LLM on GLOCON, with transformers, PEFT and TRL. The model reads the
instruction and the text, and learns to write the JSON answer. 
The epoch and the learning rate are chosen on the validation F1 of evaluate.py, with one run per
learning rate.

Usage, from the repo root:
  python src/glocon/llm.py <model_name> <learning_rate> <seed> [--test] [--fraction F]

Example:
  python src/glocon/llm.py Qwen/Qwen3.5-9B 1e-4 42

After each epoch, the model answers the validation texts and its F1 is computed. The adapter of the best epoch is
kept. With --test, the best adapter then answers the test texts. With --fraction F (learning curve), the model is
trained on a random share F of the training texts, drawn with the seed.
"""

import json
import os
import random
import shutil
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from evaluate import gold_fields, json_to_fields, score # src/glocon/evaluate.py, next to this script
from prompt import to_example # src/glocon/prompt.py, next to this script

DATA_DIR = "data/preprocessed"
RUNS_DIR = "runs/glocon"
EPOCHS = 3
MAX_LENGTH = 2048 # tokens of prompt + answer; the longest training example is checked below
MAX_NEW_TOKENS = 512 # the longest gold answer has about 250 tokens
GENERATION_BATCH = 16
TEMPLATE_KWARGS = {"enable_thinking": False} # no thinking


def read_rows(split):
  """
  Rows of a cleaned split (train, validation or test), one dict per text.
  """
  with open(os.path.join(DATA_DIR, f"glocon_{split}.jsonl"), encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


def answer_texts(model, tokenizer, rows):
  """
  Answers of the model to the given rows, as {row: generated text}. The model always picks the most likely next
  token. The prompts go in batches, padded on the left so that every answer starts right after
  its prompt.
  """
  prompts = [tokenizer.apply_chat_template(to_example(r)["prompt"], tokenize=False, add_generation_prompt=True,
                                           **TEMPLATE_KWARGS) for r in rows]
  order = sorted(range(len(rows)), key=lambda i: len(prompts[i])) # similar lengths together: less padding
  answers = {}
  tokenizer.padding_side = "left"
  model.eval()
  with torch.no_grad():
    for start in range(0, len(order), GENERATION_BATCH):
      batch = order[start:start + GENERATION_BATCH]
      inputs = tokenizer([prompts[i] for i in batch], return_tensors="pt", padding=True,
                         add_special_tokens=False).to(model.device)
      out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                           pad_token_id=tokenizer.pad_token_id)
      for i, ids in zip(batch, out[:, inputs["input_ids"].shape[1]:]):
        text = tokenizer.decode(ids, skip_special_tokens=True)
        answers[rows[i]["row"]] = text.split("</think>")[-1].strip() # in case a thinking block was generated
  tokenizer.padding_side = "right"
  model.train()
  return answers


def save_answers(path, answers):
  """
  Writes the answers to a JSON lines file, one line {"row": ..., "output": generated text} per text.
  """
  with open(path, "w", encoding="utf-8") as f:
    for row, text in answers.items():
      f.write(json.dumps({"row": row, "output": text}, ensure_ascii=False) + "\n")


def invalid_json(answers):
  """
  Number of answers that are not valid JSON.
  """
  n = 0
  for text in answers.values():
    try:
      json.loads(text)
    except json.JSONDecodeError:
      n += 1
  return n


def main(args):
  if len(args) < 3:
    print("Please provide the model name, the learning rate and the seed (e.g. Qwen/Qwen3.5-9B 1e-4 42), "
          "optionally followed by --test.")
    sys.exit(1)
  model_name, learning_rate, seed = args[0], float(args[1]), int(args[2])
  run_test = "--test" in args
  fraction = float(args[args.index("--fraction") + 1]) if "--fraction" in args else 1.0
  out_dir = os.path.join(RUNS_DIR, f"{model_name.split('/')[-1]}_lr{args[1]}_seed{seed}"
                         + (f"_frac{fraction:g}" if fraction < 1 else ""))
  best_dir = os.path.join(out_dir, "best_adapter")
  os.makedirs(out_dir, exist_ok=True)
  start_time = time.time()

  tokenizer = AutoTokenizer.from_pretrained(model_name)
  tokenizer.padding_side = "right"
  validation_rows, test_rows = read_rows("validation"), read_rows("test")
  gold = {split: gold_fields(os.path.join(DATA_DIR, f"glocon_{split}.jsonl")) for split in ["validation", "test"]}

  # prompt-completion examples; TRL applies the chat template (with TEMPLATE_KWARGS) and computes the loss on the
  # completion (the JSON answer) only
  train_rows = read_rows("train")
  if fraction < 1:
    train_rows = random.Random(seed).sample(train_rows, round(fraction * len(train_rows)))
  train_examples = [{**to_example(r), "chat_template_kwargs": TEMPLATE_KWARGS} for r in train_rows]
  longest = max(len(tokenizer.apply_chat_template(e["prompt"] + e["completion"], tokenize=True,
                                                  **TEMPLATE_KWARGS)["input_ids"]) for e in train_examples)
  if longest > MAX_LENGTH:
    raise SystemExit(f"longest example has {longest} tokens, more than MAX_LENGTH {MAX_LENGTH}")
  print(f"{len(train_examples)} training examples, longest {longest} tokens")

  # text part of the model only; stop if some of its weights were not found in the checkpoint
  model, loading_info = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda",
                                                             output_loading_info=True)
  if loading_info["missing_keys"]:
    raise SystemExit(f"weights missing from the checkpoint: {sorted(loading_info['missing_keys'])[:10]}")

  # after each epoch: answers on validation, F1, and the adapter is kept if it is the best so far
  epochs = []
  class ValidationF1(TrainerCallback):
    def on_epoch_end(self, args, state, control, model=None, **kwargs):
      answers = answer_texts(model, tokenizer, validation_rows)
      predictions = {row: json_to_fields(text) for row, text in answers.items()}
      # rounded once, so that f1 and the list compared below hold the same value
      f1 = round(score(gold["validation"], predictions).loc["all", "f1"], 4)
      epochs.append({"epoch": round(state.epoch), "validation_f1": f1})
      print(f"epoch {round(state.epoch)}: validation F1 {f1:.4f}", flush=True)
      if f1 >= max(e["validation_f1"] for e in epochs):
        model.save_pretrained(best_dir)
        save_answers(os.path.join(out_dir, "validation_answers.jsonl"), answers)

  # 8 examples per update; models above 15B parameters take them 2 at a time (memory)
  per_step = 8 if model.num_parameters() < 15e9 else 2
  config = SFTConfig(
    output_dir=os.path.join(out_dir, "checkpoints"),
    num_train_epochs=EPOCHS,
    learning_rate=learning_rate,
    warmup_steps=0.1, # 10% warmup, then linear decay (as for the encoders)
    per_device_train_batch_size=per_step,
    gradient_accumulation_steps=8 // per_step,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_length=MAX_LENGTH,
    completion_only_loss=True,
    bf16=True,
    eval_strategy="no", # validation by generation, in the callback
    save_strategy="no", # the best adapter is saved by the callback
    logging_steps=10,
    report_to="none",
    seed=seed,
  )
  trainer = SFTTrainer(
    model=model, args=config, train_dataset=Dataset.from_list(train_examples), processing_class=tokenizer,
    # LoRA on every linear layer of the language model
    peft_config=LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"),
    callbacks=[ValidationF1()],
  )
  trainer.train()
  shutil.rmtree(config.output_dir, ignore_errors=True)

  best = max(epochs, key=lambda e: e["validation_f1"])
  result = {"model": model_name, "lr": learning_rate, "seed": seed, "fraction": fraction, "n_train": len(train_examples),
            "best_epoch": best["epoch"], "epochs": epochs}
  validation_answers = {}
  with open(os.path.join(out_dir, "validation_answers.jsonl"), encoding="utf-8") as f:
    for line in f:
      a = json.loads(line)
      validation_answers[a["row"]] = a["output"]
  splits = {"validation": validation_answers}

  if run_test:
    # back to the adapter of the best epoch, then answers on the test texts
    set_peft_model_state_dict(trainer.model, load_file(os.path.join(best_dir, "adapter_model.safetensors")))
    splits["test"] = answer_texts(trainer.model, tokenizer, test_rows)
    save_answers(os.path.join(out_dir, "test_answers.jsonl"), splits["test"])

  for split, answers in splits.items():
    predictions = {row: json_to_fields(text) for row, text in answers.items()}
    result[f"{split}_invalid_json"] = invalid_json(answers)
    scores = score(gold[split], predictions)
    print(f"\n===== {model_name} lr {learning_rate} seed {seed}: {split}\n{scores.round(3)}")
    scores.to_csv(os.path.join(out_dir, f"{split}_scores.csv"))
    result[f"{split}_f1"] = round(scores.loc["all", "f1"], 4)

  if result["validation_f1"] != best["validation_f1"]: # the saved adapter must be the one of the best epoch
    print(f"WARNING: the saved answers score {result['validation_f1']}, the best epoch {best['validation_f1']}")
  result["minutes"] = round((time.time() - start_time) / 60, 1)
  with open(os.path.join(out_dir, "log_history.json"), "w") as f:
    json.dump(trainer.state.log_history, f, indent=2)
  print("\n" + json.dumps(result))
  with open(os.path.join(RUNS_DIR, "llm_results.jsonl"), "a") as f:
    f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
  main(sys.argv[1:])
