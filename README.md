# Local LLM Translation & Metric Evaluation (NLP Project II)

English → Turkish machine translation with a local LLM (Ollama), evaluated with BLEU, METEOR and chrF across different temperature values.

## Reproducibility

| Item | Value |
|---|---|
| Main model | `llama3.2:3b` (3.2B, **Q4_K_M**) |
| Comparison model | `llama3.2:1b` (1.2B, **Q8_0**) |
| Ollama | 0.40.17 |
| Python | 3.12.10 |
| ollama (Python) | 0.6.4 |
| sacrebleu | 2.6.0 |
| nltk | 3.10.4 |
| Seed | 42 |
| Context length (`num_ctx`) | 2048 |
| Max output tokens (`num_predict`) | 256 |
| Temperatures | 0.1, 0.7, 1.2 |
| Hardware | MacBook Air M2, 8 GB RAM |

## Data

- **WMT18 newstest EN–TR** (downloaded via `sacrebleu -t wmt18 -l en-tr`)
- Filtered to sentences with 5–40 source words (2744 / 3000)
- Random sample with `seed=42`: **100 test** pairs + **20 dev** pairs (disjoint)
- Dev set is used only for prompt design; test set is used only for final evaluation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['wordnet','omw-1.4','punkt','punkt_tab']]"
ollama pull llama3.2:3b
ollama pull llama3.2:1b
```

## Usage

```bash
sacrebleu -t wmt18 -l en-tr --echo src > data/wmt18.en-tr.en
sacrebleu -t wmt18 -l en-tr --echo ref > data/wmt18.en-tr.tr
python prepare_data.py     # creates data/test100.csv and data/dev20.csv
python translate.py        # smoke test on 5 dev sentences
```

## Project structure

```
data/        source/reference files and sampled sets
outputs/     model translations
results/     metric tables and plots
```
