"""
Generate the JSON of each article with vLLM, forced to target_schema.json, then score it with evaluate.py.

GPU only. Install: pip install vllm  (in its own environment, vLLM pins its torch version)
Run from the repo root:
  python -m src.doca.predict --model Qwen/Qwen3-4B --fold 0                                 # zero-shot, validation fold 0
  python -m src.doca.predict --model Qwen/Qwen3-4B --adapter runs/Qwen3-4B-fold0 --fold 0   # fine-tuned on folds 1-4
  python -m src.doca.predict --model Qwen/Qwen3-4B --adapter runs/Qwen3-4B-foldall --test   # final score, once
Writes runs/predictions/<name>.jsonl (row, output) and <name>.scores.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams

from src.doca.evaluate import evaluate
from src.doca.finetune_io import build_prompt, load_examples, load_schema, load_system


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face id of the base chat model")
    parser.add_argument("--adapter", help="LoRA adapter saved by train.py; none for zero-shot")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int, help="validation fold (0-4) of the train articles")
    group.add_argument("--test", action="store_true", help="the test articles: only for the final models")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-lora-rank", type=int, default=64)
    args = parser.parse_args()

    examples = load_examples("test") if args.test else [ex for ex in load_examples("train") if ex["fold"] == args.fold]
    name = "-".join([Path(args.adapter).name if args.adapter else args.model.split("/")[-1] + "-zeroshot",
                     "test" if args.test else f"fold{args.fold}"])
    out = Path("runs/predictions") / f"{name}.jsonl"

    lora = {"enable_lora": True, "max_lora_rank": args.max_lora_rank} if args.adapter else {}
    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=0, **lora)
    system = load_system()
    prompts = [build_prompt(llm.get_tokenizer(), system, ex["user"]) for ex in examples]
    # Greedy decoding, forced to the target schema; answers have at most about 250 tokens.
    params = SamplingParams(temperature=0, max_tokens=1024, structured_outputs=StructuredOutputsParams(json=load_schema()))
    results = llm.generate(prompts, params, lora_request=LoRARequest("doca", 1, args.adapter) if args.adapter else None)

    outputs = [result.outputs[0] for result in results]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for ex, output in zip(examples, outputs):
            f.write(json.dumps({"row": ex["row"], "output": output.text, "finish_reason": output.finish_reason}) + "\n")
    scores = evaluate([json.loads(ex["answer"]) for ex in examples], [output.text for output in outputs])
    scores.to_csv(out.with_suffix(".scores.csv"))
    print(scores.round(3).to_string())
    print(f"predictions in {out}")


if __name__ == "__main__":
    main()
