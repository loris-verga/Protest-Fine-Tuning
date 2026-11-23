from transformers import EarlyStoppingCallback
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
import torch
import json
# Transformers Reinforcement Learning
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.sft_config import SFTConfig
from datasets import load_dataset
import os
import sys

SEED = 3407

# file names inside the data directory (output of src/build_chatML.py)
TRAIN_FILE = "glocon_chat_train.jsonl"
VALIDATION_FILE = "glocon_chat_validation.jsonl"
# output file with the training/validation losses (for the report's learning curves)
LOSS_HISTORY_FILE = "loss_history.json"

def main(args):

  if len(args) < 1:
    print("Please provide the path to the data directory as an argument (e.g. data/chatml).")
    sys.exit(1)
  DATA_DIR = args[0]

  max_seq_length = 2048 # max length of text
  model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True, # LoRA works in 4bit mode
  )

  model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # adapator size/rank; the bigger it is, the more parameters are trained => faster training but more memory usage
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
  )

  # split="train" is just the default name load_dataset gives to a single file, not "training data"
  train_set = load_dataset("json", data_files=os.path.join(DATA_DIR, TRAIN_FILE), split="train")
  validation_set = load_dataset("json", data_files=os.path.join(DATA_DIR, VALIDATION_FILE), split="train")

  # no dataset_text_field: the trainer finds the "messages" column and applies Qwen's chat template itself
  trainer = SFTTrainer(
    model = model, # Qwen + LoRA adapters (only the adapters are trained)
    processing_class = tokenizer, # tokenizer used to apply the chat template and tokenize
    train_dataset = train_set, # conversations the model learns from
    eval_dataset = validation_set, # conversations used only to measure the validation loss
    callbacks = [EarlyStoppingCallback(early_stopping_patience = 3)],
    args = SFTConfig( # TrainingArguments + SFT-specific options
      max_length = max_seq_length, # longer examples are truncated
      dataset_num_proc = 2, # number of CPU processes used to tokenize the dataset
      per_device_train_batch_size = 2, # examples per GPU per forward pass; reduce if VRAM error
      per_device_eval_batch_size = 2, # same, for the validation pass
      gradient_accumulation_steps = 4, # sum gradients over 4 batches before updating => effective batch size = 2 * 4 = 8
      eval_strategy = "steps", # evaluate on the validation set every `eval_steps` steps
      eval_steps = 20, # 20 steps between two validation losses
      warmup_steps = 5, # learning rate grows from 0 to `learning_rate` during the first 5 steps (avoids unstable start)
      # max_steps = 60, # 60 for an initial test; replace by num_train_epochs = 2 or 3 for the full run
      num_train_epochs=4, # 4 is probably too much for 695 examples, but we want to see if the model can overfit the training set
      learning_rate = 2e-4, # size of each weight update; 2e-4 is the usual value for LoRA
      fp16 = not torch.cuda.is_bf16_supported(), # 16-bit computations on GPUs without bf16 (e.g. Kaggle T4)
      bf16 = torch.cuda.is_bf16_supported(), # bf16 (more stable 16-bit format) when the GPU supports it
      logging_steps = 1, # showing training loss at every step
      optim = "adamw_8bit", # AdamW optimizer with 8-bit states, saves VRAM
      seed = SEED, # random seed for reproducibility
      output_dir = "outputs", # where checkpoints and logs are written
      save_strategy="steps", # save a checkpoint every `save_steps` steps
      save_steps=20,
      save_total_limit=2, # keep only the 2 most recent checkpoints
      load_best_model_at_end=True, # load the best checkpoint at the end of training (best = lowest validation loss)
      metric_for_best_model="eval_loss", # the metric used to determine the best checkpoint
      greater_is_better=False, # lower validation loss is better
    ),
  )


  # answer-only training: the loss is computed only on the assistant's JSON answer,
  # the system prompt and the news text are masked (label -100) => applied to train AND validation sets
  trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n", # Qwen ChatML marker where the (masked) user turn starts
    response_part = "<|im_start|>assistant\n", # Qwen ChatML marker where the (trained) answer starts
  )

  trainer_stats = trainer.train()

  # save fine-tuned model
  model.save_pretrained("qwen_glocon_lora")
  tokenizer.save_pretrained("qwen_glocon_lora")

  # save every logged training loss (each step) and validation loss (every eval_steps) to plot the learning curves
  with open(LOSS_HISTORY_FILE, "w", encoding="utf-8") as f:
    json.dump(trainer.state.log_history, f, indent=2)



if __name__ == "__main__":
  main(sys.argv[1:])
