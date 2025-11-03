#!/bin/bash
# Script to binarize data for all splits using the joint vocabulary
# This prepares data for Fairseq training

set -e

echo "========================================"
echo "Binarizing Data for Training"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
CORPUS_DIR="$BASE_DIR/corpus"
BIN_DIR="$BASE_DIR/corpus-bin"

# Check if vocabulary exists
if [ ! -f "$BIN_DIR/dict.mlt.txt" ] || [ ! -f "$BIN_DIR/dict.en.txt" ]; then
    echo "❌ Error: Vocabulary not found!"
    echo "Please run 1_create_vocab.sh first!"
    exit 1
fi

echo "Using vocabulary from: $BIN_DIR"
echo ""

# Binarize all splits (train, valid, test)
for split in train valid test; do
    if [ ! -f "$CORPUS_DIR/${split}.mlt" ] || [ ! -f "$CORPUS_DIR/${split}.en" ]; then
        echo "⚠ Warning: $split split not found, skipping..."
        continue
    fi
    
    echo "Binarizing $split split..."
    
    # Remove old binary files for this split if they exist
    rm -f "$BIN_DIR/${split}.mlt-en.mlt.bin" "$BIN_DIR/${split}.mlt-en.mlt.idx"
    rm -f "$BIN_DIR/${split}.mlt-en.en.bin" "$BIN_DIR/${split}.mlt-en.en.idx"
    
    # Binarize using existing vocabulary
    fairseq-preprocess \
        --trainpref "$CORPUS_DIR/train" \
        --validpref "$CORPUS_DIR/valid" \
        --testpref "$CORPUS_DIR/test" \
        --source-lang mlt \
        --target-lang en \
        --srcdict "$BIN_DIR/dict.mlt.txt" \
        --tgtdict "$BIN_DIR/dict.en.txt" \
        --workers 8 \
        --destdir "$BIN_DIR"
    
    echo "✓ $split split binarized"
    echo ""
done

echo "========================================"
echo "✓ All data binarized successfully!"
echo "========================================"
echo "Binary files created in: $BIN_DIR"
echo ""
echo "Next step: Run 3_train.sh <gpu_id>"

