"""
LoRA fine-tuning of a chat model in bfloat16 on DOCA, CCC or both, with TRL. Each example keeps the prompt of its
dataset (src/doca_ccc/<dataset>_prompt.py).

GPU only, chat (instruct) models. Run from the repo root:
  python -m src.doca_ccc.train --model Qwen/Qwen3.5-9B --data both --fold 0 --dry-run            # build the examples and stop (no GPU)
  python -m src.doca_ccc.train --model Qwen/Qwen3.5-9B --data both --fold 0                      # train on folds 1-4, validation loss on fold 0
  python -m src.doca_ccc.train --model Qwen/Qwen3.5-9B --data both --fold all --epochs 2 --seed 1   # final model, all train rows
  python -m src.doca_ccc.train --model Qwen/Qwen3.5-9B --data doca --fold all --epochs 0.05     # smoke test, a few updates
  python -m src.doca_ccc.train --model Qwen/Qwen3.5-9B --data doca --fold all --epochs 2 --seed 1 --fraction 0.3   # learning curve
  
With --data both and --fold 0, the validation examples are fold 0 of DOCA and fold 0 of CCC together.
With --fraction F (learning curve), the model trains on a random share F of the training examples, drawn with the seed.
The adapter is saved in runs/<model>-<data>-fold<fold>-seed<seed>/ (with -frac<F> for --fraction)
"""

import argparse
import json
import random
from pathlib import Path

from src.doca_ccc import ccc_prompt, ccc_target, doca_prompt, doca_target
from src.doca_ccc.doca_prompt import build_prompt
from src.doca_ccc.split import load_split

# Prompt and target modules of each dataset
DATASETS = {"doca": (doca_prompt, doca_target), "ccc": (ccc_prompt, ccc_target)}

# Fixed settings, not tuned: learning rate, LoRA rank, examples per update (1 per step, gradient accumulation),
# and the maximum tokens of prompt + answer (the longest example has about 7,500).
LR, RANK, BATCH, MAX_LENGTH = 2e-4, 16, 8, 8192


def examples(data: str, fold: str, tokenizer) -> tuple[list[dict], list[dict], dict]:
    """Prompt and completion (the target JSON) of each train row, for TRL.

    The rows of ``fold`` are validation examples, the others training examples. With fold "all", there is no validation.
    Also returns the number of each per dataset."""

    train, holdout, counts = [], [], {}
    for name in (["doca", "ccc"] if data == "both" else [data]):
        prompt, target = DATASETS[name]
        df = load_split(name)
        system = prompt.system_prompt(target.closed_lists(df))  # closed lists: the labels of train and test
        rows = df[df["split"] == "train"]
        in_fold = rows["fold"].astype(str) == fold
        for part, part_rows in ((train, rows[~in_fold]), (holdout, rows[in_fold])):
            for _, row in part_rows.iterrows():
                part.append({"prompt": build_prompt(tokenizer, system, prompt.user_prompt(row)),
                             "completion": json.dumps(target.row_to_target(row), ensure_ascii=False)})
        counts[name] = {"train": int((~in_fold).sum()), "validation": int(in_fold.sum())}
    return train, holdout, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face id of a chat model, e.g. Qwen/Qwen3.5-9B")
    parser.add_argument("--data", choices=list(DATASETS) + ["both"], required=True)
    parser.add_argument("--fold", default="all", help="validation fold (0-4), or 'all' to train on every train row")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of the training examples (learning curve)")
    parser.add_argument("--dry-run", action="store_true", help="build the examples, print their lengths and stop (no GPU)")
    args = parser.parse_args()
    out = Path(f"runs/{args.model.split('/')[-1]}-{args.data}-fold{args.fold}-seed{args.seed}"
               + (f"-frac{args.fraction:g}" if args.fraction < 1 else ""))

    # Prompt and completion: TRL computes the loss on the completion only, and appends the end-of-turn token.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train, holdout, counts = examples(args.data, args.fold, tokenizer)
    if args.fraction < 1:
        train = random.Random(args.seed).sample(train, round(args.fraction * len(train)))
        counts["train_used"] = len(train)
    
    # Truncation would cut the answer at the end: stop instead.
    longest = max(len(tokenizer(ex["prompt"] + ex["completion"]).input_ids) + 1 for ex in train + holdout)
    print(f"{counts}; longest {longest} tokens; eos {tokenizer.eos_token!r}", flush=True)
    if longest > MAX_LENGTH:
        raise SystemExit(f"longest example has {longest} tokens, more than MAX_LENGTH {MAX_LENGTH}")
    if args.dry_run:
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    # Text part of the model only (Qwen3.5 and 3.6 checkpoints also hold a vision part, which LoRA would otherwise
    # cover too); stop if some of its weights were not found in the checkpoint.
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
    if loading_info["missing_keys"]:
        raise SystemExit(f"weights missing from the checkpoint: {sorted(loading_info['missing_keys'])[:10]}")

    # With a validation fold: evaluate each epoch and keep the epoch with the lowest validation loss.
    validate = len(holdout) > 0
    config = SFTConfig(
        output_dir=str(out), num_train_epochs=args.epochs, learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=5, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=BATCH, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=MAX_LENGTH, bf16=True,
        eval_strategy="epoch" if validate else "no", save_strategy="epoch" if validate else "no",
        load_best_model_at_end=validate, metric_for_best_model="eval_loss", save_total_limit=1,
        logging_steps=5, report_to="none", seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model, args=config, train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(holdout) if validate else None, processing_class=tokenizer,
        peft_config=LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(out))
    settings = {"lr": LR, "rank": RANK, "batch": BATCH, "max_length": MAX_LENGTH}
    (out / "run.json").write_text(json.dumps({**vars(args), **settings, "examples": counts, "longest": longest,
                                              "log": trainer.state.log_history}, indent=1))
    print(f"adapter saved in {out}")


if __name__ == "__main__":
    main()
