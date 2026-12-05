# PraSaiSTT (ปราศรัย Speech-To-Text)

Self-contained replication workspace for training, exporting, and evaluating **PraSaiSTT** (**ปราศรัย Speech-To-Text**, `prasaistt.cact`), a full Thai Phoneme ASR model built on Whistle and trained on ~11,300 hours (~10.5M clips) of Thai speech.

Model: [https://github.com/wannaphong/PraSaiSTT/releases/tag/model](https://github.com/wannaphong/PraSaiSTT/releases/tag/model)

## Directory Layout

```
train_full_thai_phoneme_asr/
├── README.md
├── training.md
├── requirements.txt
├── .gitignore
├── run_full_pipeline.sh              # End-to-end 6-step replication pipeline
├── resources/
│   ├── custom_dict.tsv               # High-priority Thai W2P overrides (10 entries)
│   └── data.csv                      # wannaphong/thai_w2p dictionary (144,834 entries)
├── scripts/
│   ├── download_common_voice.sh      # Download & extract Mozilla Common Voice 27.0 Thai (+ text fixes)
│   ├── download_gigaspeech2.sh       # Download speechcolab/gigaspeech2 (data/th/*)
│   ├── extract_gigaspeech2.sh        # Resumable parallel extraction of 193 train shards + dev + test
│   ├── convert_to_phoneme.py         # Hybrid W2P phoneme conversion + tokens.txt builder
│   ├── train_2gpu.py                 # Multi-GPU (jax.pmap) Whistle LoRA QAT (W4A8) trainer
│   ├── evaluate_phoneme.py           # Test set CER & Syllable/Phoneme ER evaluator
│   └── evaluate_fleurs_phoneme.py    # Google FLEURS (th_th) CER & SER evaluator
├── dataset/                          # Generated JSONL manifests, tokens.txt, audio symlinks
└── output/                           # Trained adapter.safetensors and prasaistt.cact
```

## Training Specification

- **Base model:** Whistle (`cactus-compute` default base checkpoint, 8 decoder layers)
- **Quantization-aware training:** CQ W4 STE + A8 (`act_bits=8, kv_bits=8`, matching `.cact` export)
- **LoRA config:** `rank=16`, `alpha=32`, 15 weight groups + 6,913 vocabulary rows (6,912 new Thai phoneme SentencePiece pieces + `th` language tag)
- **Phoneme representation:** Space-separated Thai syllables (`--mode hybrid --syllable-sep space`, keeping phinthu `ฺ`) built from `resources/custom_dict.tsv` -> `resources/data.csv` -> `pythainlp` `w2p` fallback
- **Dataset splits:**
  - `train.jsonl`: **10,498,502** clips (`594,231` combined Thai + `9,904,271` GigaSpeech2 Thai)
  - `validation.jsonl`: **19,168** clips (`11,063` combined Thai + `8,105` GigaSpeech2 Thai)
  - `test.jsonl`: **19,887** clips (`11,064` combined Thai + `8,823` GigaSpeech2 Thai)
- **Optimization:** 1 epoch (`328,078` steps on 2x RTX 4090), per-GPU batch size `16` (global batch size `32`), AdamW with warmup (`16,403` steps) + cosine decay (`lr=1e-3`), gradient clipping `1.0`, seed `0`, periodic adapter saves every `25,000` steps

## Prerequisites

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure external datasets are available (defaults live under `./data/` and `./checkpoints`; override via environment variables):
   - **Common Voice 27.0 Thai** (used in `dataset_whistle_combined`):
     Requires a Mozilla Data Collective API token (`MDC_API_KEY` from [mozilladatacollective.com](https://mozilladatacollective.com)) and `jq`:
     ```bash
     MDC_API_KEY="your_token" bash scripts/download_common_voice.sh
     ```
   - `SOURCE_COMBINED_DIR=./data/dataset_whistle_combined` (Common Voice 27.0 Thai + Thai Dialect + Thai Elderly + FLEURS + Isan)
   - `GIGASPEECH2_DIR=./data/gigaspeech2_th`
     - If not downloaded yet, run:
       ```bash
       bash scripts/download_gigaspeech2.sh "$GIGASPEECH2_DIR"
       ```
   - `CHECKPOINTS_DIR=./checkpoints` (optional local symlink for `whistle.safetensors`)

## Quick Start (Full End-to-End Replication)

Run inside `tmux` so training (~24–25h on 2x RTX 4090) persists across disconnects:

```bash
cd train_full_thai_phoneme_asr
tmux new -s prasaistt "bash run_full_pipeline.sh 2>&1 | tee pipeline.log"
```

Monitor progress:

```bash
tmux attach -t prasaistt
tail -f pipeline.log
```

### Overriding Paths or Skipping Completed Steps

`run_full_pipeline.sh` supports environment variables for all paths, hyperparameters, and step toggles:

```bash
# Example: skip extraction & conversion if dataset/ is already prepared
SKIP_EXTRACT=1 SKIP_CONVERT=1 bash run_full_pipeline.sh

# Example: custom dataset paths and different random seed
SOURCE_COMBINED_DIR=/path/to/dataset_whistle_combined \
GIGASPEECH2_DIR=/path/to/gigaspeech2_th \
SEED=42 \
bash run_full_pipeline.sh
```

Available toggles: `SKIP_EXTRACT`, `SKIP_CONVERT`, `SKIP_TRAIN`, `SKIP_BUILD`, `SKIP_EVAL`, `SKIP_FLEURS` (set to `1` to skip).

## Reference Results (PraSaiSTT)

Target metrics from the reference **PraSaiSTT** (**ปราศรัย Speech-To-Text**) run (`seed=0`, 1 epoch, 328,078 steps, final `val_loss=0.5166`, `.cact` size `31.30 MB`):

| Benchmark | Split | Clips | CER (%) | Syllable/Phoneme ER (%) |
| :--- | :--- | ---: | ---: | ---: |
| `test.jsonl` (limit 500/src) | Overall | 1,000 | 15.06 | 19.78 |
| `test.jsonl` (limit 500/src) | CommonVoice | 500 | 6.06 | 9.49 |
| `test.jsonl` (limit 500/src) | GigaSpeech2 | 500 | 23.89 | 30.21 |
| Google FLEURS (`th_th`) | All | 1,021 | 10.88 | 15.10 |
| Google FLEURS (`th_th`) | Pure-Thai | 880 | 9.19 | 13.20 |
