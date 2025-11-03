#!/bin/bash
# Script to generate predictions on test set

set -e

GPU_ID=${1:-0}

echo "========================================"
echo "Generating Predictions"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
BIN_DIR="$BASE_DIR/corpus-bin"
MODEL_DIR="$BASE_DIR/transformer"
OUTPUT_DIR="$BASE_DIR/output"

# Check if model exists
if [ ! -f "$MODEL_DIR/checkpoint_best.pt" ]; then
    echo "❌ Error: Trained model not found!"
    echo "Expected: $MODEL_DIR/checkpoint_best.pt"
    echo "Please run 3_train.sh first!"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Model: $MODEL_DIR/checkpoint_best.pt"
echo "Output: $OUTPUT_DIR"
echo "GPU: $GPU_ID"
echo ""
echo "Generating predictions on test set..."
echo ""

CUDA_VISIBLE_DEVICES=$GPU_ID fairseq-generate "$BIN_DIR" \
    --path "$MODEL_DIR/checkpoint_best.pt" \
    --gen-subset test \
    --beam 4 \
    --nbest 4 \
    --batch-size 512 \
    --source-lang mlt \
    --target-lang en \
    --num-workers 4 \
    --results-path "$OUTPUT_DIR" \
    > "$OUTPUT_DIR/generate.txt"

echo ""
echo "========================================"
echo "✓ Predictions generated!"
echo "========================================"
echo "Output file: $OUTPUT_DIR/generate.txt"
echo ""
echo "Next step: Analyze embeddings for clustering"
echo "  python ../analysis/analyze_embeddings.py"

