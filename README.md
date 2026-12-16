# Protest-Fine-Tuning

This repository contains the code for the Protest-Fine-Tuning project, which was developed as part of the EPFL Machine Learning course.
The goal of our project is to create models capable of extracting accurate information from newspaper articles about protests for the purpose of research on social movements.

In the first part, we fine-tune two models on GLOCON, a BERT-based model (XLM-R) and an LLM (Qwen), and compare their performance. GLOCON (Global Contentious Politics) is a set of news texts about protests where the time, place, organizers and participants of each event are annotated.

In the second part, we fine-tune an LLM on DoCA, on CCC and on both. We test how well a model trained on one dataset does on the other, and whether a model trained on both does better on each dataset than a model trained on that dataset alone. DoCA (Dynamics of Collective Action) covers protests reported in the New York Times from 1960 to 1995, and CCC (Crowd Counting Consortium) covers protests in the United States since 2017.

The report is available here: [docs/report.pdf](docs/report.pdf). 

## Installation

1. **Environment.** `setup.sh` (Linux/macOS) or `setup.ps1` (Windows) installs the exact versions of `uv.lock` in `.venv` with `uv sync`:
   ```
   bash setup.sh
   ```
   Without uv, the same versions can be installed with pip: `pip install -r requirements.txt`.
2. **GPU.** Training needs one GPU: an A100 40 GB for Qwen3.5-9B (Part 2) and an A100 80 GB for Qwen3.6-27B (Part 1).
3. **vLLM.** The predictions of Part 2 use vLLM, which is installed in a separate environment:
   ```
   uv venv ~/.venvs/vllm --python 3.13
   VIRTUAL_ENV=~/.venvs/vllm uv pip install vllm==0.33.0 pandas
   ```

## Data

The data is not in this repository, because the terms of use of the three datasets do not allow us to publish it. 

1. **DoCA.** `provided_DOCA.csv` is a subset of DoCA with the text of the New York Times articles. `downloaded_DOCA.csv` is the full DoCA dataset (Dynamics of Collective Action, United States, 1960-1995). It is available from ICPSR (10.3886/ICPSR39728.v1).
2. **CCC.** `CCC.csv` holds 600 events from 2021 to 2024 with the text of their source articles. The coded events are public on Harvard Dataverse (DOI 10.7910/DVN/9MMYDI)
3. **GLOCON.** `GLOCON.csv` comes from the GLOCON gold standard corpus. (https://github.com/emerging-welfare/case-2021-shared-task).

The four files need to be placed in `data/original/`. 

## Part 1 (GLOCON)

1. **Data.** To build the splits in `data/preprocessed/`, run `glocon_data_preprocessing.ipynb`, then `glocon_bio.ipynb`.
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

Each run writes its answers and scores to `runs/glocon/`. The learning rates were chosen with runs without `--test`. The confidence intervals of the report come from `bootstrap` in `src/glocon/evaluate.py`, and `src/glocon/report_numbers.py` prints all the numbers of the report.

## Part 2 (DoCA and CCC)

1. **Data.** To build the preprocessed files in `data/preprocessed/` and the splits in `data/finetune/`, run `doca_data_preprocessing.ipynb` and `ccc_data_preprocessing.ipynb`.
2. **Number of epochs**, chosen on the validation loss of fold 0, for each training set:
   ```
   uv run python -m src.doca_ccc.train --model MODEL --data DATA --fold 0
   ```
3. **Final models**, trained on all the train rows, once per seed:
   ```
   uv run python -m src.doca_ccc.train --model MODEL --data DATA --fold all --epochs <best epoch> --seed <seed>
   ```
4. **Answers and scores** on the test sets of both datasets, without fine-tuning and with the final models:
   ```
   python -m src.doca_ccc.predict --model MODEL --data doca ccc --test
   python -m src.doca_ccc.predict --model MODEL --data doca ccc --test --adapter runs/<model>-*-foldall-seed*
   ```
5. **Numbers of the report** (results table, scores of each field, bootstrap intervals), without GPU:
   ```
   uv run python -m src.doca_ccc.report_numbers
   ```

Each training run saves its adapter and `run.json` (settings and losses) to `runs/<model>-<data>-fold<fold>-seed<seed>/`. The answers and scores are saved to `runs/predictions/`.

## Project structure

```
├── data
│   ├── original                     <- Datasets (DoCA, CCC, GLOCON)
│   ├── preprocessed                 <- Cleaned datasets and GLOCON splits
│   └── finetune                     <- DoCA and CCC train/test splits
│
├── docs                             <- Report
│
├── src
│   ├── data_loading.py              <- Loads the datasets
│   ├── doca_ccc
│   │   ├── preprocessing            <- DoCA and CCC cleaning, DoCA places and organizations normalized with an LLM
│   │   ├── split.py                 <- Train/test split of both datasets
│   │   ├── doca_target.py           <- Target JSON of an article
│   │   ├── ccc_target.py
│   │   ├── doca_prompt.py           <- Prompt of the model
│   │   ├── ccc_prompt.py
│   │   ├── doca_evaluate.py         <- Scores, field by field
│   │   ├── ccc_evaluate.py
│   │   ├── train.py                 <- LoRA fine-tuning 
│   │   ├── predict.py               <- Answers of the model, then scores
│   │   └── report_numbers.py        <- Numbers of the report 
│   └── glocon
│       ├── prompt.py                <- Prompt and JSON answer of a text
│       ├── bert.py                  <- Fine-tuning of an encoder (XLM-R) on BIO labels
│       ├── llm.py                   <- LoRA fine-tuning of an LLM
│       ├── zeroshot.py              <- LLM without fine-tuning
│       ├── evaluate.py              <- Scores and bootstrap
│       └── report_numbers.py        <- Numbers of the report
│
├── archive                          <- Old scripts and notebooks
├── runs                             <- Answers, scores and adapters of the runs
│
├── glocon_data_preprocessing.ipynb  <- GLOCON cleaning and split
├── glocon_bio.ipynb                 <- BIO labels of GLOCON for the encoder
├── doca_data_preprocessing.ipynb    <- DoCA preprocessing and split
├── ccc_data_preprocessing.ipynb     <- CCC preprocessing and split
├── pyproject.toml, uv.lock          <- Python dependencies (uv)
└── setup.sh, setup.ps1              <- Create the Python environment
```
