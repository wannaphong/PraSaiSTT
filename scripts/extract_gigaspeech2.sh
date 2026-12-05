#!/bin/bash
set -euo pipefail

# Extract full GigaSpeech2 Thai (193 train shards + dev + test) in parallel with resumable markers.
# Usage: bash scripts/extract_gigaspeech2.sh [JOBS] [GIGASPEECH2_DIR]

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${1:-8}"
GIGASPEECH2_DIR="${2:-${GIGASPEECH2_DIR:-$BASE_DIR/data/gigaspeech2_th}}"
SRC_DIR="$GIGASPEECH2_DIR/data/th"
OUT_DIR="$GIGASPEECH2_DIR/extracted"
MARKER_DIR="$OUT_DIR/.done_markers"

mkdir -p "$OUT_DIR/train" "$MARKER_DIR"

echo "=== Extracting GigaSpeech2 Thai (jobs=$JOBS) ==="
echo "Source: $SRC_DIR"
echo "Dest:   $OUT_DIR"

# 1. Extract dev and test
if [ ! -f "$MARKER_DIR/dev.done" ]; then
    echo "Extracting dev.tar.gz..."
    tar -xzf "$SRC_DIR/dev.tar.gz" -C "$OUT_DIR"
    touch "$MARKER_DIR/dev.done"
fi

if [ ! -f "$MARKER_DIR/test.done" ]; then
    echo "Extracting test.tar.gz..."
    tar -xzf "$SRC_DIR/test.tar.gz" -C "$OUT_DIR"
    touch "$MARKER_DIR/test.done"
fi

# 2. Extract all train shards in parallel
TOTAL=$(ls "$SRC_DIR/train"/*.tar.gz | wc -l)
DONE_BEFORE=$(ls "$MARKER_DIR"/train_*.done 2>/dev/null | wc -l || true)
echo "Extracting train shards: $DONE_BEFORE/$TOTAL already done..."

ls "$SRC_DIR/train"/*.tar.gz | sort -V | xargs -P "$JOBS" -I {} bash -c '
    archive="$1"
    base=$(basename "$archive" .tar.gz)
    marker="'"$MARKER_DIR"'/train_${base}.done"
    if [ -f "$marker" ]; then
        exit 0
    fi
    tar -xzf "$archive" -C "'"$OUT_DIR"'/train"
    touch "$marker"
    done_cnt=$(ls "'"$MARKER_DIR"'"/train_*.done 2>/dev/null | wc -l)
    if (( done_cnt % 10 == 0 )); then
        echo "[$(date +%H:%M:%S)] Extracted $done_cnt / '"$TOTAL"' train shards"
    fi
' _ {}

DONE_AFTER=$(ls "$MARKER_DIR"/train_*.done 2>/dev/null | wc -l || true)
echo "=== GigaSpeech2 extraction complete: $DONE_AFTER/$TOTAL train shards + dev + test ==="
