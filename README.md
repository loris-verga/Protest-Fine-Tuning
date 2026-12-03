# Protest-Fine-Tuning

## Project structure

```
├── data
│   ├── original                          <- Datasets as given: DOCA (provided and original Stanford), CCC, GLOCON
│   ├── preprocessed                      <- DOCA after preprocessing: LLM-normalized locations and organizations, final CSV
│   └── finetune                          <- Train/test split saved by doca_training.ipynb, read on the GPU machine
│
├── articles                              <- Reference papers (protest event extraction with ChatGPT, GLOCON manual)
│
├── docs
│   └── report                            <- Material for the report (DOCA coding errors, preprocessing section)
│
├── src
│   ├── data_loading.py                   <- Data paths and loaders of the datasets (DOCA, CCC, GLOCON)
│   ├── doca
│   │   ├── preprocessing
│   │   │   ├── doca_preprocessing.py     <- Functions of the DOCA preprocessing (used by doca_data_preprocessing.ipynb)
│   │   │   ├── match_original.py         <- Matches the provided DOCA to the original one, to get back dropped columns
│   │   │   ├── normalize_where_LLM.py    <- Normalizes event locations into state / city / venue with Claude
│   │   │   └── normalize_smonames_LLM.py <- Normalizes organization names with Claude
│   │   │
│   │   ├── split.py                      <- Train/test split and cross-validation folds, saved split loaded on the GPU machine
│   │   ├── target.py                     <- Target JSON of an article and its schema (closed lists of labels)
│   │   ├── prompt.py                     <- Prompt sent to the model (system and user messages) and its chat template
│   │   ├── train.py                      <- LoRA / QLoRA fine-tuning with TRL
│   │   ├── predict.py                    <- Generation with vLLM, forced to the target schema, then scoring
│   │   └── evaluate.py                   <- Scores of the predictions, field by field
│   └── glocon
│       ├── prompt.py                     <- Prompt of the extraction task: one cleaned row to a prompt and its JSON answer
│       ├── bert.py                       <- Fine-tuning of an encoder (mBERT, XLM-R, mmBERT) on the BIO chunks, and its scores
│       ├── llm.py                        <- LoRA fine-tuning of a chat LLM (Qwen2.5, Qwen3.5, Qwen3.6) without Unsloth, same protocol
│       └── evaluate.py                   <- Scores of BERT (BIO labels) and LLM (JSON) predictions, field by field, same metric
│
├── runs                                  <- Adapters and predictions written by train.py and predict.py (not in git)
│
├── demo_dataset_loading.ipynb            <- Loads and shows the three datasets
├── doca_data_preprocessing.ipynb         <- DOCA preprocessing, produces doca_preprocessed_single_event.csv
├── doca_training.ipynb                   <- Steps to fine-tuning: split, target, prompt, saved split
├── pyproject.toml, uv.lock               <- Python dependencies (managed with uv)
├── setup.sh, setup.ps1                   <- Create the Python environment with uv (Linux/macOS, Windows)
└── README.md
```
