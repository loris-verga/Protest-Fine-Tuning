"""
Get answers of a chat model on DOCA and/or CCC

GPU only. Run from the repo root:
  python -m src.doca_ccc.predict --model Qwen/Qwen3.5-9B --data doca ccc --fold 0    # zero-shot, validation fold 0
  python -m src.doca_ccc.predict --model Qwen/Qwen3.5-9B --data doca ccc --fold 0 --adapter runs/Qwen3.5-9B-both-fold0-seed0
  python -m src.doca_ccc.predict --model Qwen/Qwen3.5-9B --data doca ccc --test --adapter runs/Qwen3.5-9B-*-foldall-seed*   # final scores
Writes runs/predictions/<adapter, or model-zeroshot>-on-<data>-<fold0 or test>.jsonl and .scores.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.doca_ccc import ccc_evaluate, ccc_prompt, ccc_target, doca_evaluate, doca_prompt, doca_target
from src.doca_ccc.doca_prompt import build_prompt
from src.doca_ccc.split import load_split
from src.doca_ccc.train import RANK

# Prompt, target and evaluate modules of each dataset
DATASETS = {"doca": (doca_prompt, doca_target, doca_evaluate), "ccc": (ccc_prompt, ccc_target, ccc_evaluate)}

# Tokens of prompt + answer: the longest example has about 7,500 with the Qwen3.5 tokenizer, an answer a few hundred.
MAX_MODEL_LEN = 9216


def rows_to_answer(data: str, fold: int | None, tokenizer) -> tuple[pd.DataFrame, list[str], dict, list[dict]]:
    """Rows of the validation fold (or of the test when fold is None), their prompts, the JSON schema and the targets."""

    prompt, target, _ = DATASETS[data]
    df = load_split(data)
    rows = df[df["split"] == "test"] if fold is None else df[df["fold"] == fold]
    system = prompt.system_prompt(target.closed_lists(df))  # closed lists: the labels of train and test, as in training
    prompts = [build_prompt(tokenizer, system, prompt.user_prompt(row)) for _, row in rows.iterrows()]
    targets = [target.row_to_target(row) for _, row in rows.iterrows()]
    return rows, prompts, target.target_model(df).model_json_schema(), targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face id of the base chat model")
    parser.add_argument("--data", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--adapter", nargs="*", default=[], help="LoRA adapters saved by train.py; none for zero-shot")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int, help="validation fold (0-4) of the train rows")
    group.add_argument("--test", action="store_true", help="the test rows: only for the final models")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams

    lora = {"enable_lora": True, "max_lora_rank": RANK} if args.adapter else {}  # the rank of the adapters of train.py
    llm = LLM(model=args.model, max_model_len=MAX_MODEL_LEN, seed=0, **lora)
    split = "test" if args.test else f"fold{args.fold}"
    out_dir = Path("runs/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)

    # None: the model without adapter (zero-shot), when no adapter is given.
    adapters = [Path(a) for a in args.adapter] or [None]
    for lora_id, adapter in enumerate(adapters, start=1):
        request = LoRARequest(adapter.name, lora_id, str(adapter)) if adapter else None
        name = adapter.name if adapter else f"{args.model.split('/')[-1]}-zeroshot"
        for data in args.data:
            rows, prompts, schema, targets = rows_to_answer(data, args.fold, llm.get_tokenizer())
            # Greedy decoding, forced to the schema of the dataset; answers have at most a few hundred tokens.
            params = SamplingParams(temperature=0, max_tokens=1024,
                                    structured_outputs=StructuredOutputsParams(json=schema))
            outputs = [result.outputs[0] for result in llm.generate(prompts, params, lora_request=request)]

            out = out_dir / f"{name}-on-{data}-{split}.jsonl"
            with open(out, "w") as f:
                for row, output in zip(rows.index, outputs):
                    f.write(json.dumps({"row": int(row), "output": output.text,
                                        "finish_reason": output.finish_reason}) + "\n")
            scores = DATASETS[data][2].evaluate(targets, [output.text for output in outputs])
            scores.to_csv(out.with_suffix(".scores.csv"))
            print(f"===== {name} on {data} {split}\n{scores.round(3).to_string()}\npredictions in {out}", flush=True)


if __name__ == "__main__":
    main()
