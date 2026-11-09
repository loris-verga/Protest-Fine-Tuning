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



## Try out the fine-tuned model:

```python
from transformers import pipeline

question = "If you had a time machine, but could only go to the past or the future once and never return, which would you choose and why?"
generator = pipeline("text-generation", model="acloudfan/fine-tuned-chat-model") #, device="cuda")
output = generator([{"role": "user", "content": question}], max_new_tokens=128, return_full_text=False)[0]
print(output["generated_text"])
```
