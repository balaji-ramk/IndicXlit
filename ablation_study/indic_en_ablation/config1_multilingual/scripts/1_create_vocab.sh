#!/bin/bash
# Script to create joint vocabulary for multilingual Indic→En model
# This creates a shared vocabulary across all Indic languages

set -e

echo "========================================"
echo "Creating Joint Vocabulary"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
CORPUS_DIR="$BASE_DIR/corpus"
BIN_DIR="$BASE_DIR/corpus-bin"

echo "Corpus directory: $CORPUS_DIR"
echo "Binary output directory: $BIN_DIR"

# Check if training data exists
if [ ! -f "$CORPUS_DIR/train.mlt" ] || [ ! -f "$CORPUS_DIR/train.en" ]; then
    echo "❌ Error: Training data not found!"
    echo "Expected files:"
    echo "  $CORPUS_DIR/train.mlt"
    echo "  $CORPUS_DIR/train.en"
    echo ""
    echo "Please run prepare_data.py first!"
    exit 1
fi

echo ""
echo "Creating vocabulary from training data..."
echo "Source language: mlt (multilingual Indic)"
echo "Target language: en (Roman/English)"

# Create joint vocabulary using fairseq-preprocess
fairseq-preprocess \
    --trainpref "$CORPUS_DIR/train" \
    --source-lang mlt \
    --target-lang en \
    --workers 8 \
    --destdir "$BIN_DIR"

echo ""
echo "========================================"
echo "✓ Vocabulary created successfully!"
echo "========================================"
echo "Output files:"
echo "  $BIN_DIR/dict.mlt.txt"
echo "  $BIN_DIR/dict.en.txt"
echo ""
echo "Vocabulary sizes:"
echo -n "  Indic (mlt): "
wc -l < "$BIN_DIR/dict.mlt.txt"
echo -n "  English (en): "
wc -l < "$BIN_DIR/dict.en.txt"
echo ""
echo "Next step: Run 2_binarize_data.sh"

