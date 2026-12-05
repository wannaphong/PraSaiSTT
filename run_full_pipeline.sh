#!/bin/bash
set -euo pipefail

# End-to-end training & evaluation pipeline for PraSaiSTT (ปราศรัย Speech-To-Text).
# All paths and hyperparameters can be overridden via environment variables.

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$BASE_DIR/scripts"
RESOURCES_DIR="$BASE_DIR/resources"
DATASET_DIR="${DATASET_DIR:-$BASE_DIR/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-$BASE_DIR/output}"
MODEL_NAME="${MODEL_NAME:-PraSaiSTT}"
MODEL_OUT="$OUTPUT_DIR/${MODEL_NAME}.cact"

# External data/checkpoint inputs (relative to BASE_DIR by default; override via env vars)
SOURCE_COMBINED_DIR="${SOURCE_COMBINED_DIR:-$BASE_DIR/data/dataset_whistle_combined}"
GIGASPEECH2_DIR="${GIGASPEECH2_DIR:-$BASE_DIR/data/gigaspeech2_th}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-$BASE_DIR/checkpoints}"
FLEURS_DIR="${FLEURS_DIR:-$BASE_DIR/data/fleurs_th}"

# Pipeline tuning parameters (PraSaiSTT reference configuration)
EXTRACT_JOBS="${EXTRACT_JOBS:-8}"
CONVERT_WORKERS="${CONVERT_WORKERS:-24}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"       # Per-GPU batch size (global = 32 on 2x RTX 4090)
LR="${LR:-1e-3}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
SEED="${SEED:-0}"
SAVE_EVERY="${SAVE_EVERY:-25000}"
EVAL_LIMIT_PER_SOURCE="${EVAL_LIMIT_PER_SOURCE:-500}"

# Optional step toggles (set to 1 to skip a step)
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
SKIP_CONVERT="${SKIP_CONVERT:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_FLEURS="${SKIP_FLEURS:-0}"

mkdir -p "$DATASET_DIR" "$OUTPUT_DIR"

if [ "$SKIP_EXTRACT" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 1/6: Extracting full GigaSpeech2 Thai (${EXTRACT_JOBS} workers, resumable)..."
    echo "============================================================"
    bash "$SCRIPTS_DIR/extract_gigaspeech2.sh" "$EXTRACT_JOBS" "$GIGASPEECH2_DIR"
fi

if [ "$SKIP_CONVERT" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 2/6: Converting combined + GigaSpeech2 Thai to space-separated Phonemes..."
    echo "============================================================"
    python3 "$SCRIPTS_DIR/convert_to_phoneme.py" \
        --source-dir "$SOURCE_COMBINED_DIR" \
        --gigaspeech2-dir "$GIGASPEECH2_DIR" \
        --output-dir "$DATASET_DIR" \
        --dict-path "$RESOURCES_DIR/data.csv" \
        --custom-dict "$RESOURCES_DIR/custom_dict.tsv" \
        --mode hybrid \
        --syllable-sep space \
        --workers "$CONVERT_WORKERS"

    if [ -d "$CHECKPOINTS_DIR" ]; then
        ln -sfn "$CHECKPOINTS_DIR" "$DATASET_DIR/checkpoints"
    fi
    cp "$DATASET_DIR/tokens.txt" "$OUTPUT_DIR/tokens.txt"
fi

if [ "$SKIP_TRAIN" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 3/6: Training ${MODEL_NAME} (epochs=${EPOCHS}, batch=${BATCH_SIZE}/gpu, lr=${LR}, seed=${SEED})..."
    echo "============================================================"
    cd "$DATASET_DIR"
    PYTHONUNBUFFERED=1 python3 "$SCRIPTS_DIR/train_2gpu.py" \
        train.jsonl \
        validation.jsonl \
        test.jsonl \
        --language th \
        --tokens tokens.txt \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --lr "$LR" \
        --lora-rank "$LORA_RANK" \
        --lora-alpha "$LORA_ALPHA" \
        --seed "$SEED" \
        --save-every "$SAVE_EVERY" \
        --out "$OUTPUT_DIR/adapter.safetensors"
    cd "$BASE_DIR"
fi

if [ "$SKIP_BUILD" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 4/6: Building standalone .cact model..."
    echo "============================================================"
    cactus whistle build \
        --lora "$OUTPUT_DIR/adapter.safetensors" \
        --out "$MODEL_OUT"
fi

if [ "$SKIP_EVAL" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 5/6: Evaluating on test.jsonl (${EVAL_LIMIT_PER_SOURCE} CommonVoice + ${EVAL_LIMIT_PER_SOURCE} GigaSpeech2 clips)..."
    echo "============================================================"
    python3 "$SCRIPTS_DIR/evaluate_phoneme.py" \
        --weights "$MODEL_OUT" \
        --test-jsonl "$DATASET_DIR/test.jsonl" \
        --out-json "$BASE_DIR/eval_results.json" \
        --limit-per-source "$EVAL_LIMIT_PER_SOURCE"
fi

if [ "$SKIP_FLEURS" != "1" ]; then
    echo "============================================================"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] STEP 6/6: Evaluating on Google FLEURS (th_th) test set..."
    echo "============================================================"
    python3 "$SCRIPTS_DIR/evaluate_fleurs_phoneme.py" \
        --weights "$MODEL_OUT" \
        --extract-dir "$FLEURS_DIR" \
        --dict-path "$RESOURCES_DIR/data.csv" \
        --custom-dict "$RESOURCES_DIR/custom_dict.tsv" \
        --out-json "$BASE_DIR/fleurs_eval_results.json"
fi

echo "============================================================"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] ALL DONE!"
echo "Model: $MODEL_OUT"
if [ -f "$MODEL_OUT" ] && [ -f "$OUTPUT_DIR/adapter.safetensors" ]; then
    sha256sum "$MODEL_OUT" "$OUTPUT_DIR/adapter.safetensors"
fi
echo "============================================================"
