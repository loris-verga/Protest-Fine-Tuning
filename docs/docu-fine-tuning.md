# Fine-tuning using the QLoRA method with Unsloth python library

This document aims to document the whole process of fine-tuning
an LLM model (Qwen-2.5-7B-Instruct in the current case).

Before diving into the technical implementation, let us explain
the tools we use to achieve our objective.

## What is QLoRA ?

Following the explanation found on [GeeksForGeeks](https://www.geeksforgeeks.org/deep-learning/fine-tuning-using-lora-and-qlora/), we this definition:

> QLoRA (Quantized LoRA) works by loading the base language model in a highly compressed 4-bit quantized format,
drastically reducing memory usage, while training small LoRA adapters in higher precision. During fine-tuning,
only these adapters are updated, compensating for any quantization errors and preserving model performance.
This approach allows you to efficiently fine-tune massive models on standard GPUs, combining aggressive
memory savings with the parameter efficiency of LoRA and maintaining competitive results.

### But what is LoRA (Low-Rank Adaptation) ?

TODO: proper definition; but basically, instead of fine-tuning by updating *every* parameter of the LLM,
we consider only a selected set of them to greatly reduce the computing cost.


## What is Unsloth ?

TBD

### Install Unsloth
```bash
pip install unsloth
```


## Tokenizer

> A tokenizer is a tool that takes raw text and breaks it into smaller pieces called tokens
(which often correspond roughly to words, subwords, or characters). Since machine learning
models can only work with numbers, tokenizers then convert those tokens into the numerical
IDs the model can process.


## [Supervised Fine-Tuning (SFT) Trainer](https://huggingface.co/docs/trl/sft_trainer)

The loss used in SFT is the token-level cross-entropy loss, defined as:
LSFT(θ)=−∑t=1Tlog⁡pθ(yt∣y<t),
LSFT​(θ)=−t=1∑T​logpθ​(yt​∣y<t​),

where ytyt​ is the target token at timestep tt, and the model is trained to predict the next token given the previous ones. In practice, padding tokens are masked out during loss computation.


## Chat Templates

Chat templates are essential for structuring interactions between language models and users. Whether you’re
building a simple chatbot or a complex AI agent, understanding how to properly format your conversations is
crucial for getting the best results from your model. In this guide, we’ll explore what chat templates are,
why they matter, and how to use them effectively. (from https://huggingface.co/learn/llm-course/en/chapter11/2)

Why does it matter applying the template in our case ?
> It matches how Qwen was trained. Qwen-Instruct already learned to follow instructions in this exact
format. Using it means fine-tuning only has to teach the extraction task, not a new prompt layout.

The format in question being:
```
<|im_start|>system
Extract etime, place, ...<|im_end|>
<|im_start|>user
HYDERABAD : BJP leaders ...<|im_end|>
<|im_start|>assistant
{"etime": ["on Monday"], ...}<|im_end|>
```

### Why don't we convert the data to this format ourselves?

The template **is** applied, just not by us: the trainer does it automatically.

Our ChatML files (`data/chatml/glocon_chat_*.jsonl`, built by `src/build_chatML.py`) only store the
conversation as a list of messages:
```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

When TRL's `SFTTrainer` sees a column called `messages`, it calls the tokenizer's
`apply_chat_template` on each example before training. The tokenizer comes from the model
we load (Qwen), so it knows Qwen's exact template and adds the `<|im_start|>` / `<|im_end|>` tokens itself.

Why this is better than storing the already-formatted text:
- **No copy errors:** we never write the special tokens by hand, so a missing `<|im_end|>` or newline can't break the training data.
- **Model-independent data:** the same file works if we switch to another model (Llama, Mistral...); only the tokenizer changes, and it applies its own template.
- **Training on the answer only becomes easy:** since the trainer knows where each role starts, it can compute the loss on the assistant's JSON answer and ignore the prompt.

`transform_to_qwen_chatml` in `build_chatML.py` is therefore only used to **look at** what the model
will see (`python src/build_chatML.py --preview`), not to build the training data.

## Try out the fine-tuned model:

```python
from transformers import pipeline

question = "If you had a time machine, but could only go to the past or the future once and never return, which would you choose and why?"
generator = pipeline("text-generation", model="acloudfan/fine-tuned-chat-model") #, device="cuda")
output = generator([{"role": "user", "content": question}], max_new_tokens=128, return_full_text=False)[0]
print(output["generated_text"])
```
