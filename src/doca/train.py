"""
LoRA fine-tuning (QLoRA by default) of a chat model on the DOCA articles written by export.py, with TRL.

GPU only, chat (instruct) models. Install: pip install trl peft bitsandbytes
Kaggle: pick a T4 (bitsandbytes does not run on P100) and use one GPU: CUDA_VISIBLE_DEVICES=0.
Run from the repo root:
  python -m src.doca.train --model Qwen/Qwen3-4B --fold 0     # train on folds 1-4, validation loss on fold 0
  python -m src.doca.train --model Qwen/Qwen3-4B --fold all   # final model, on all train articles
The adapter is saved in runs/<model>-fold<fold>/ (use it with predict.py --adapter).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.doca.finetune_io import build_prompt, load_examples, load_system


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face id of a chat model, e.g. Qwen/Qwen3-4B")
    parser.add_argument("--fold", default="all", help="validation fold (0-4), or 'all' to train on every train article")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--batch", type=int, default=8, help="articles per update (1 per step, gradient accumulation)")
    parser.add_argument("--no-4bit", action="store_true", help="LoRA on full-precision weights: faster, needs more memory")
    parser.add_argument("--max-length", type=int, default=6144, help="tokens; the longest example has about 5200")
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after this many updates (quick tests)")
    parser.add_argument("--out", help="default: runs/<model>-fold<fold>")
    args = parser.parse_args()
    out = Path(args.out or f"runs/{args.model.split('/')[-1]}-fold{args.fold}")

    # Prompt and completion: TRL computes the loss on the completion only, and appends the end-of-turn token.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    system = load_system()
    examples = load_examples("train")
    holdout = [ex for ex in examples if str(ex["fold"]) == args.fold]
    train = [ex for ex in examples if str(ex["fold"]) != args.fold]

    def dataset(examples: list[dict]) -> Dataset:
        return Dataset.from_list([{"prompt": build_prompt(tokenizer, system, ex["user"]), "completion": ex["answer"]}
                                  for ex in examples])

    train_ds, eval_ds = dataset(train), dataset(holdout) if holdout else None
    # Truncation would cut the answer at the end: stop instead.
    longest = max(len(tokenizer(ex["prompt"] + ex["completion"]).input_ids) + 1 for ex in train_ds)
    if longest > args.max_length:
        raise SystemExit(f"longest example has {longest} tokens, more than --max-length {args.max_length}")
    print(f"{len(train_ds)} train, {len(holdout)} validation articles; longest {longest} tokens; eos {tokenizer.eos_token!r}")

    # bfloat16 from Ampere (compute capability 8.0) on; float16 on T4. is_bf16_supported() says True on T4 (emulation).
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    quantization = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    # With a validation fold: evaluate each epoch and keep the epoch with the lowest validation loss.
    validate = eval_ds is not None
    config = SFTConfig(
        output_dir=str(out), num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.batch, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length, bf16=bf16, fp16=not bf16, model_init_kwargs={"dtype": dtype},
        eval_strategy="epoch" if validate else "no", save_strategy="epoch" if validate else "no",
        load_best_model_at_end=validate, metric_for_best_model="eval_loss", save_total_limit=1,
        logging_steps=5, report_to="none", seed=0,
    )
    trainer = SFTTrainer(
        model=args.model, args=config, train_dataset=train_ds, eval_dataset=eval_ds, processing_class=tokenizer,
        quantization_config=quantization,
        peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    if not bf16:
        # TRL puts QLoRA adapters in bfloat16; float16 training (T4) needs them in float32 for its gradient scaler.
        for param in trainer.model.parameters():
            if param.requires_grad:
                param.data = param.data.float()
    trainer.train()
    trainer.save_model(str(out))
    (out / "run.json").write_text(json.dumps({**vars(args), "n_train": len(train_ds), "n_validation": len(holdout),
                                              "log": trainer.state.log_history}, indent=1))
    print(f"adapter saved in {out}")


if __name__ == "__main__":
    main()
