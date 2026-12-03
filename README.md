# Protest-Fine-Tuning

This repository contains the code for the Protest-Fine-Tuning project, which was developed as part of the EPFL Machine Learning course.
The goal of our project is to create models capable of extracting accurate information from newspaper articles about protests for the purpose of research on social movements.

In the first part, we fine-tune two models on GLOCON, a BERT-based model (XLM-R) and an LLM (Qwen), and compare their performance. GLOCON (Global Contentious Politics) is a set of news texts about protests, mostly in English, where the time, place, organizers and participants of each event are annotated.

In the second part, we fine-tune an LLM on DoCA, on CCC and on both, and test whether training on both datasets generalizes better than training on only one. DoCA (Dynamics of Collective Action) covers protests reported in the New York Times from 1960 to 1995, and CCC (Crowd Counting Consortium) covers protests in the United States since 2017.

The report is available here: _. 

## Part 1 (GLOCON)

1. **Data.** The splits are in `data/preprocessed/`. To rebuild them, run `GLOCON_data_preprocessing.ipynb`, then `GLOCON_BIO.ipynb`.
2. **XLM-R**: 
   ```
   uv run python src/glocon/bert.py xlm-roberta-large 2e-5 1 --test
   ```
3. **Fine-tuned LLM**: 
   ```
   uv run python src/glocon/llm.py Qwen/Qwen3.6-27B 8e-4 1 --test
   ```
4. **LLM without fine-tuning** : 
   ```
   uv run python src/glocon/zeroshot.py Qwen/Qwen3.6-27B
   ```

Each run writes its answers and scores to `runs/glocon/`. The learning rates were chosen with runs without `--test`. The confidence intervals of the report come from `bootstrap` in `src/glocon/evaluate.py`.

## Project structure

```
├── data
│   ├── original                     <- Datasets(DoCA, CCC, GLOCON)
│   ├── preprocessed                 <- Cleaned datasets and GLOCON splits
│   └── finetune                     <- DoCA train/test split
│
├── docs                             <- Report
│
├── src
│   ├── data_loading.py              <- Loads the datasets
│   ├── doca
│   │   ├── preprocessing            <- DoCA cleaning, places and organizations normalized with an LLM
│   │   ├── split.py                 <- Train/test split
│   │   ├── target.py                <- Target JSON of an article
│   │   ├── prompt.py                <- Prompt of the model
│   │   ├── train.py                 <- LoRA fine-tuning
│   │   ├── predict.py               <- Answers of the model, then scores
│   │   └── evaluate.py              <- Scores, field by field
│   └── glocon
│       ├── prompt.py                <- Prompt and JSON answer of a text
│       ├── bert.py                  <- Fine-tuning of an encoder (XLM-R) on BIO labels
│       ├── llm.py                   <- LoRA fine-tuning of an LLM
│       ├── zeroshot.py              <- LLM without fine-tuning
│       └── evaluate.py              <- Scores and bootstrap, the same for BERT and the LLM
│
├── archive                          <- Old scripts and notebooks
├── runs                             <- Answers, scores and adapters of the runs
│
├── GLOCON_data_preprocessing.ipynb  <- GLOCON cleaning and split
├── GLOCON_BIO.ipynb                 <- BIO labels of GLOCON for the encoder
├── doca_data_preprocessing.ipynb    <- DoCA preprocessing
├── doca_training.ipynb              <- DoCA split, target and prompt
├── pyproject.toml, uv.lock          <- Python dependencies (uv)
└── setup.sh, setup.ps1              <- Create the Python environment
```
