#!/bin/bash
# Training script for scaled-down multilingual Indic→En model
# Model parameters scaled down ~10x from original 11M to ~1.1M parameters
#
# Original config:
#   - embed_dim: 256, ffn_dim: 1024, layers: 6, heads: 4 (~11M params)
# Scaled-down config:
#   - embed_dim: 128, ffn_dim: 512, layers: 3, heads: 2 (~1.1M params)

set -e

# Get GPU ID from command line argument
GPU_ID=${1:-0}

echo "========================================"
echo "Training Scaled-Down Multilingual Model"
echo "========================================"
echo "GPU ID: $GPU_ID"
echo "Direction: Indic→En (transliteration)"
echo "Model size: ~1.1M parameters (10x smaller)"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
BIN_DIR="$BASE_DIR/corpus-bin"
MODEL_DIR="$BASE_DIR/transformer"
LANG_LIST="$SCRIPT_DIR/lang_list.txt"

# Check if binarized data exists
if [ ! -d "$BIN_DIR" ] || [ ! -f "$BIN_DIR/dict.mlt.txt" ]; then
    echo "❌ Error: Binarized data not found!"
    echo "Please run 2_binarize_data.sh first!"
    exit 1
fi

# Create model directory
mkdir -p "$MODEL_DIR"

# Check if lang_list.txt exists
if [ ! -f "$LANG_LIST" ]; then
    echo "❌ Error: lang_list.txt not found!"
    echo "Expected at: $LANG_LIST"
    exit 1
fi

echo ""
echo "Configuration:"
echo "  Corpus: $BIN_DIR"
echo "  Model output: $MODEL_DIR"
echo "  Language list: $LANG_LIST"
echo ""
echo "Architecture (scaled down ~10x):"
echo "  Encoder/Decoder layers: 3 (was 6)"
echo "  Embedding dimension: 128 (was 256)"
echo "  FFN dimension: 512 (was 1024)"
echo "  Attention heads: 2 (was 4)"
echo "  Batch size: 512 (was 1024)"
echo ""
echo "Training hyperparameters:"
echo "  Learning rate: 0.001"
echo "  LR scheduler: inverse_sqrt"
echo "  Warmup steps: 4000"
echo "  Max epochs: 50"
echo "  Dropout: 0.5"
echo ""
echo "Starting training..."
echo "========================================"
echo ""

# Note: For Indic→En single direction, we only have mlt→en pairs
# Since this is multilingual but not multi-directional, we use basic translation task
# If you want language-specific control, you'd need to add language tokens to source

CUDA_VISIBLE_DEVICES=$GPU_ID fairseq-train "$BIN_DIR" \
    --save-dir "$MODEL_DIR" \
    --arch transformer \
    --share-decoder-input-output-embed \
    --optimizer adam \
    --adam-betas "(0.9, 0.98)" \
    --clip-norm 0.0 \
    --lr 0.001 \
    --lr-scheduler inverse_sqrt \
    --warmup-updates 4000 \
    --warmup-init-lr 1e-07 \
    --dropout 0.5 \
    --weight-decay 0.0001 \
    --criterion label_smoothed_cross_entropy \
    --label-smoothing 0.1 \
    --max-tokens 8192 \
    --max-epoch 50 \
    --save-interval 1 \
    --keep-last-epochs 5 \
    --patience 10 \
    --encoder-layers 3 \
    --decoder-layers 3 \
    --encoder-embed-dim 128 \
    --decoder-embed-dim 128 \
    --encoder-ffn-embed-dim 512 \
    --decoder-ffn-embed-dim 512 \
    --encoder-attention-heads 2 \
    --decoder-attention-heads 2 \
    --encoder-normalize-before \
    --decoder-normalize-before \
    --activation-fn gelu \
    --num-workers 4 \
    --log-format simple \
    --log-interval 100 \
    --tensorboard-logdir "$MODEL_DIR/tensorboard" \
    2>&1 | tee "$MODEL_DIR/training.log"

echo ""
echo "========================================"
echo "✓ Training completed!"
echo "========================================"
echo "Model saved to: $MODEL_DIR"
echo "Training log: $MODEL_DIR/training.log"
echo ""
echo "Next steps:"
echo "1. Generate predictions: bash 4_generate.sh <gpu_id>"
echo "2. Analyze embeddings: python ../analysis/analyze_embeddings.py"

