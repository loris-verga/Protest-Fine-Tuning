import json
import os
import sys

import matplotlib.pyplot as plt


LOSS_HISTORY_FILE = "loss_history.json"
PLOT_FILE = "loss_curves.png"

def main(args):
  if len(args) < 1:
    print("Please provide the path to the loss data directory as an argument (e.g. data/output).")
    sys.exit(1)
  LOSS_DIR = args[0]

  with open(os.path.join(LOSS_DIR, LOSS_HISTORY_FILE), encoding="utf-8") as f:
    history = json.load(f)

  # log_history mixes training entries ("loss", every step) and validation entries ("eval_loss", every eval_steps)
  train = [(h["step"], h["loss"]) for h in history if "loss" in h]
  evals = [h for h in history if "eval_loss" in h]

  best = min(evals, key=lambda h: h["eval_loss"])
  print(f"best eval_loss = {best['eval_loss']:.4f} at step {best['step']} (epoch {best['epoch']:.2f})")
  print(f"training stopped at step {history[-1]['step']} (epoch {history[-1]['epoch']:.2f})")

  plt.plot(*zip(*train), label="training loss", alpha=0.5)
  plt.plot([h["step"] for h in evals], [h["eval_loss"] for h in evals], "o-", label="validation loss")
  plt.axvline(best["step"], linestyle="--", color="gray", label=f"best checkpoint (step {best['step']})")
  plt.xlabel("step")
  plt.ylabel("loss (answer tokens only)")
  plt.legend()
  plt.title("Qwen2.5-7B QLoRA on GLOCON")

  plot_path = os.path.join(LOSS_DIR, PLOT_FILE)
  plt.savefig(plot_path, dpi=150)
  print(f"plot saved to {plot_path}")


if __name__ == "__main__":
  main(sys.argv[1:])
