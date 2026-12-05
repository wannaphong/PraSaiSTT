#!/bin/bash
set -euo pipefail

# Download and extract Mozilla Common Voice Scripted Speech 27.0 (Thai)
# from Mozilla Data Collective, plus Thai Common Voice text-fix metadata.
#
# Prerequisites:
#   - curl, jq, tar, git
#   - Export your Mozilla Data Collective API token:
#       export MDC_API_KEY="your_api_key_here"
#     (Get an API key at https://mozilladatacollective.com)
#
# Usage:
#   MDC_API_KEY=... bash scripts/download_common_voice.sh [DEST_DIR]
#   SKIP_EXTRACT=1 MDC_API_KEY=... bash scripts/download_common_voice.sh [DEST_DIR]

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${1:-${COMMON_VOICE_DIR:-$BASE_DIR/data/common_voice}}"
DATASET_ID="${MDC_DATASET_ID:-cmu5x5tj000f2nq0755h8qcy5}"
ARCHIVE_NAME="common-voice-scripted-speech-27-0-thai-3aa1b7de.tar.gz"
ARCHIVE_PATH="$DEST_DIR/$ARCHIVE_NAME"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"

mkdir -p "$DEST_DIR"

if [ ! -f "$ARCHIVE_PATH" ]; then
    if [ -z "${MDC_API_KEY:-}" ]; then
        echo "ERROR: MDC_API_KEY environment variable is not set." >&2
        echo "Get an API token from https://mozilladatacollective.com and run:" >&2
        echo "  MDC_API_KEY=\"your_token\" bash scripts/download_common_voice.sh" >&2
        exit 1
    fi

    command -v curl >/dev/null 2>&1 || { echo "ERROR: curl is required." >&2; exit 1; }
    command -v jq >/dev/null 2>&1 || { echo "ERROR: jq is required." >&2; exit 1; }

    echo "=== Requesting presigned download URL for Common Voice 27.0 Thai ($DATASET_ID) ==="
    RESPONSE=$(curl -fsSL -X POST "https://mozilladatacollective.com/api/datasets/${DATASET_ID}/download" \
        -H "Authorization: Bearer ${MDC_API_KEY}" \
        -H "Content-Type: application/json")

    DOWNLOAD_URL=$(echo "$RESPONSE" | jq -r '.downloadUrl // empty')
    if [ -z "$DOWNLOAD_URL" ]; then
        echo "ERROR: Failed to obtain downloadUrl from Mozilla Data Collective API." >&2
        echo "Response: $RESPONSE" >&2
        exit 1
    fi

    echo "=== Downloading $ARCHIVE_NAME -> $ARCHIVE_PATH ==="
    curl -fL --retry 3 -C - -o "$ARCHIVE_PATH" "$DOWNLOAD_URL"
else
    echo "=== Archive already exists: $ARCHIVE_PATH (skipping download) ==="
fi

if [ "$SKIP_EXTRACT" != "1" ]; then
    if [ ! -d "$DEST_DIR/cv-corpus-27.0-2026-09-11/th" ]; then
        echo "=== Extracting $ARCHIVE_PATH -> $DEST_DIR ==="
        tar -xzf "$ARCHIVE_PATH" -C "$DEST_DIR"
    else
        echo "=== Already extracted: $DEST_DIR/cv-corpus-27.0-2026-09-11/th ==="
    fi
fi

# Clone Thai Common Voice sentence-cleaning metadata (db-lastest.db, list_file.tsv)
FIXES_DIR="$DEST_DIR/thai_commonvoice_dataset"
if [ ! -d "$FIXES_DIR" ]; then
    echo "=== Cloning wannaphong/thai_commonvoice_dataset -> $FIXES_DIR ==="
    git clone --depth 1 https://github.com/wannaphong/thai_commonvoice_dataset.git "$FIXES_DIR"
else
    echo "=== Already present: $FIXES_DIR ==="
fi

echo "=== Common Voice 27.0 Thai ready in $DEST_DIR ==="
