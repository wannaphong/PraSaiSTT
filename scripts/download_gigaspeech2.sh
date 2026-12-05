#!/bin/bash
set -euo pipefail

# Download the full Thai subset of speechcolab/gigaspeech2 from Hugging Face.
# Usage: bash scripts/download_gigaspeech2.sh [DEST_DIR]

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${1:-${GIGASPEECH2_DIR:-$BASE_DIR/data/gigaspeech2_th}}"
mkdir -p "$DEST_DIR"

echo "=== Starting Full Thai Subset GigaSpeech2 Download at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
echo "Destination: $DEST_DIR"

hf download speechcolab/gigaspeech2 \
  --repo-type dataset \
  --include "data/th/*" \
  --local-dir "$DEST_DIR"

echo "=== Download Finished at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
