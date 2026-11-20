from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset


SEED = 3407

def main():

  max_seq_length = 2048 # max length of text
  model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True, # LoRA is works in 4bit mode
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

  # TODO: add proper path
  data_set = load_dataset("json", data_files="data/unsloth_data.json", split="train")

  trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = data_set,
    dataset_text_field = "text", # which column of the dataset has the final text
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    args = TrainingArguments(
      per_device_train_batch_size = 2, # reduce if VRAM error
      gradient_accumulation_steps = 4,
      warmup_steps = 5,
      max_steps = 60, # 60 for an initial test
      learning_rate = 2e-4,
      fp16 = not torch.cuda.is_bf16_supported(),
      bf16 = torch.cuda.is_bf16_supported(),
      logging_steps = 1, # showing loss at every step
      optim = "adamw_8bit", # optimizer for 4bit training
      seed = SEED, # random seed for reproducibility
      output_dir = "outputs",
    ),
  )


  trainer_stats = trainer.train()

  # save fine-tuned model
  model.save_pretrained("qwen_glocon_lora")
  tokenizer.save_pretrained("qwen_glocon_lora")



if __name__ == "__main__":
  main()
