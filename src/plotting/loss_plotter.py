import json
import os
import sys

import matplotlib.pyplot as plt


LOSS_HISTORY_FILE = "loss_history.json"
PLOT_FILE = "loss_curves.png"
DRY_RUN_BEST_EVAL_LOSS = 0.2409 # best validation loss of the 60-step dry run (reference point)

def main(args):
  if len(args) < 1:
    print("Please provide the path to the loss data directory as an argument (e.g. data/output).")
    sys.exit(1)
  LOSS_DIR = args[0]

  with open(os.path.join(LOSS_DIR, LOSS_HISTORY_FILE), encoding="utf-8") as f:
    history = json.load(f)

  # log_history mixes training entries ("loss", every step) and validation entries ("eval_loss", every eval_steps)
  train = [(h["step"], h["loss"]) for h in history if "loss" in h]
  evals = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]

  # steps per epoch, read from the log instead of hardcoded (695 examples / batch of 8 ≈ 87)
  steps_per_epoch = history[0]["step"] / history[0]["epoch"]

  best_step, best_loss = min(evals, key=lambda e: e[1])
  last_epoch = history[-1]["epoch"]
  print(f"best eval_loss = {best_loss:.4f} at step {best_step} (epoch {best_step / steps_per_epoch:.2f})")
  print(f"dry run reference: {DRY_RUN_BEST_EVAL_LOSS} at step 60")
  print(f"training stopped at epoch {last_epoch:.2f}" + (" (early stopping)" if last_epoch < 3.99 else ""))

  plt.plot(*zip(*train), label="training loss", alpha=0.5)
  plt.plot(*zip(*evals), "o-", label="validation loss")
  plt.axvline(best_step, linestyle="--", color="gray", label=f"best checkpoint (step {best_step})")
  plt.xlabel("step")
  plt.ylabel("loss (answer tokens only)")
  plt.legend()
  plt.title("Qwen2.5-7B QLoRA on GLOCON")

  plot_path = os.path.join(LOSS_DIR, PLOT_FILE)
  plt.savefig(plot_path, dpi=150)
  print(f"plot saved to {plot_path}")


if __name__ == "__main__":
  main(sys.argv[1:])
