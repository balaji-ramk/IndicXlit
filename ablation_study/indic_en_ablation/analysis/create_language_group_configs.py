"""
Create Config 2: Language Group Model Configurations

This script reads the language grouping recommendations from clustering analysis
and automatically generates:
1. Directory structure for each language group
2. Data preparation scripts for each group
3. Training scripts with separate tokenizers per group
4. Evaluation scripts

Usage:
    python create_language_group_configs.py [--groups_file language_groups.json]
"""

import argparse
import json
import shutil
from pathlib import Path


def load_language_groups(groups_file):
    """Load language group recommendations from JSON"""
    print(f"Loading language groups from: {groups_file}")
    
    with open(groups_file, 'r', encoding='utf-8') as f:
        groups = json.load(f)
    
    print(f"✓ Loaded {len(groups)} groups")
    for group_name, langs in groups.items():
        print(f"  {group_name}: {', '.join(langs)}")
    
    return groups


def create_group_structure(base_dir, groups):
    """Create directory structure for language groups"""
    print(f"\nCreating directory structure...")
    
    config2_dir = base_dir / 'config2_language_groups'
    config2_dir.mkdir(parents=True, exist_ok=True)
    
    for group_name in groups.keys():
        group_dir = config2_dir / group_name
        
        # Create subdirectories
        (group_dir / 'corpus').mkdir(parents=True, exist_ok=True)
        (group_dir / 'corpus-bin').mkdir(parents=True, exist_ok=True)
        (group_dir / 'transformer').mkdir(parents=True, exist_ok=True)
        (group_dir / 'output').mkdir(parents=True, exist_ok=True)
        (group_dir / 'scripts').mkdir(parents=True, exist_ok=True)
        
        print(f"  ✓ Created structure for {group_name}")
    
    return config2_dir


def create_lang_list_file(group_dir, lang_codes):
    """Create lang_list.txt for a group"""
    lang_list_path = group_dir / 'scripts' / 'lang_list.txt'
    
    with open(lang_list_path, 'w') as f:
        f.write('\n'.join(sorted(lang_codes)) + '\n')
    
    return lang_list_path


def create_data_prep_script(group_dir, group_name, lang_codes):
    """Create data preparation script for a language group"""
    
    script_content = f'''#!/usr/bin/env python3
"""
Data preparation for {group_name}
Languages: {', '.join(sorted(lang_codes))}
"""

import os
import sys
from pathlib import Path

# Language codes for this group
LANG_CODES = {sorted(lang_codes)}

def prepare_group_data(data_dir, output_dir, split='train'):
    """Prepare combined data for this language group"""
    
    all_indic_lines = []
    all_roman_lines = []
    
    print(f"\\n=== Processing {{split}} split for {group_name} ===")
    
    for lang_code in LANG_CODES:
        print(f"Processing {{lang_code}}...")
        
        indic_file = Path(data_dir) / f'{{lang_code}}-en' / f'{{split}}.{{lang_code}}'
        roman_file = Path(data_dir) / f'{{lang_code}}-en' / f'{{split}}.en'
        
        if not indic_file.exists() or not roman_file.exists():
            print(f"  Warning: Files not found for {{lang_code}}, skipping...")
            continue
        
        with open(indic_file, 'r', encoding='utf-8') as f:
            indic_lines = f.read().split('\\n')
        
        with open(roman_file, 'r', encoding='utf-8') as f:
            roman_lines = f.read().split('\\n')
        
        if len(indic_lines) != len(roman_lines):
            min_len = min(len(indic_lines), len(roman_lines))
            indic_lines = indic_lines[:min_len]
            roman_lines = roman_lines[:min_len]
        
        print(f"  Loaded {{len(indic_lines)}} pairs")
        
        all_indic_lines.extend(indic_lines)
        all_roman_lines.extend(roman_lines)
    
    print(f"\\nTotal pairs: {{len(all_indic_lines)}}")
    
    # Write combined files
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    indic_out = output_path / f'{{split}}.mlt'
    roman_out = output_path / f'{{split}}.en'
    
    with open(indic_out, 'w', encoding='utf-8') as f:
        f.write('\\n'.join(all_indic_lines))
    
    with open(roman_out, 'w', encoding='utf-8') as f:
        f.write('\\n'.join(all_roman_lines))
    
    print(f"✓ {{split}} data prepared!")
    return len(all_indic_lines)


if __name__ == '__main__':
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir.parent.parent / 'data_raw'
    corpus_dir = script_dir / 'corpus'
    
    print("="*60)
    print("Data Preparation: {group_name}")
    print("="*60)
    print(f"Languages: {{', '.join(LANG_CODES)}}")
    print(f"Data directory: {{data_dir}}")
    print(f"Output directory: {{corpus_dir}}")
    print("="*60)
    
    if not data_dir.exists():
        print(f"\\n❌ Error: Data directory not found: {{data_dir}}")
        sys.exit(1)
    
    for split in ['train', 'valid', 'test']:
        count = prepare_group_data(data_dir, corpus_dir, split)
        if count == 0 and split == 'train':
            print(f"\\n❌ Error: No training data found!")
            sys.exit(1)
    
    print("\\n" + "="*60)
    print("✓ All data prepared for {group_name}!")
    print("="*60)
    print("\\nNext: bash scripts/1_create_vocab.sh")
'''
    
    script_path = group_dir / 'scripts' / 'prepare_data.py'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    return script_path


def create_vocab_script(group_dir, group_name):
    """Create vocabulary creation script"""
    
    script_content = '''#!/bin/bash
# Create vocabulary for ''' + group_name + '''

set -e

echo "========================================"
echo "Creating Vocabulary for ''' + group_name + '''"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
CORPUS_DIR="$BASE_DIR/corpus"
BIN_DIR="$BASE_DIR/corpus-bin"

if [ ! -f "$CORPUS_DIR/train.mlt" ] || [ ! -f "$CORPUS_DIR/train.en" ]; then
    echo "❌ Error: Training data not found!"
    echo "Please run prepare_data.py first!"
    exit 1
fi

echo "Creating vocabulary..."

fairseq-preprocess \\
    --trainpref "$CORPUS_DIR/train" \\
    --source-lang mlt \\
    --target-lang en \\
    --workers 8 \\
    --destdir "$BIN_DIR"

echo ""
echo "✓ Vocabulary created!"
echo "  $BIN_DIR/dict.mlt.txt"
echo "  $BIN_DIR/dict.en.txt"
echo ""
echo "Next: bash 2_binarize_data.sh"
'''
    
    script_path = group_dir / 'scripts' / '1_create_vocab.sh'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    return script_path


def create_binarize_script(group_dir, group_name):
    """Create binarization script"""
    
    script_content = '''#!/bin/bash
# Binarize data for ''' + group_name + '''

set -e

echo "========================================"
echo "Binarizing Data for ''' + group_name + '''"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
CORPUS_DIR="$BASE_DIR/corpus"
BIN_DIR="$BASE_DIR/corpus-bin"

if [ ! -f "$BIN_DIR/dict.mlt.txt" ] || [ ! -f "$BIN_DIR/dict.en.txt" ]; then
    echo "❌ Error: Vocabulary not found!"
    echo "Please run 1_create_vocab.sh first!"
    exit 1
fi

echo "Binarizing data..."

fairseq-preprocess \\
    --trainpref "$CORPUS_DIR/train" \\
    --validpref "$CORPUS_DIR/valid" \\
    --testpref "$CORPUS_DIR/test" \\
    --source-lang mlt \\
    --target-lang en \\
    --srcdict "$BIN_DIR/dict.mlt.txt" \\
    --tgtdict "$BIN_DIR/dict.en.txt" \\
    --workers 8 \\
    --destdir "$BIN_DIR"

echo ""
echo "✓ Data binarized!"
echo ""
echo "Next: bash 3_train.sh <gpu_id>"
'''
    
    script_path = group_dir / 'scripts' / '2_binarize_data.sh'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    return script_path


def create_train_script(group_dir, group_name):
    """Create training script with scaled-down architecture"""
    
    script_content = '''#!/bin/bash
# Training script for ''' + group_name + ''' (scaled-down model)

set -e

GPU_ID=${1:-0}

echo "========================================"
echo "Training: ''' + group_name + '''"
echo "========================================"
echo "GPU: $GPU_ID"
echo "Model: ~1.1M parameters (scaled down)"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
BIN_DIR="$BASE_DIR/corpus-bin"
MODEL_DIR="$BASE_DIR/transformer"

if [ ! -d "$BIN_DIR" ] || [ ! -f "$BIN_DIR/dict.mlt.txt" ]; then
    echo "❌ Error: Binarized data not found!"
    echo "Please run 2_binarize_data.sh first!"
    exit 1
fi

mkdir -p "$MODEL_DIR"

echo ""
echo "Starting training..."
echo ""

CUDA_VISIBLE_DEVICES=$GPU_ID fairseq-train "$BIN_DIR" \\
    --save-dir "$MODEL_DIR" \\
    --arch transformer \\
    --share-decoder-input-output-embed \\
    --optimizer adam \\
    --adam-betas "(0.9, 0.98)" \\
    --clip-norm 0.0 \\
    --lr 0.001 \\
    --lr-scheduler inverse_sqrt \\
    --warmup-updates 4000 \\
    --warmup-init-lr 1e-07 \\
    --dropout 0.5 \\
    --weight-decay 0.0001 \\
    --criterion label_smoothed_cross_entropy \\
    --label-smoothing 0.1 \\
    --max-tokens 8192 \\
    --max-epoch 50 \\
    --save-interval 1 \\
    --keep-last-epochs 5 \\
    --patience 10 \\
    --encoder-layers 3 \\
    --decoder-layers 3 \\
    --encoder-embed-dim 128 \\
    --decoder-embed-dim 128 \\
    --encoder-ffn-embed-dim 512 \\
    --decoder-ffn-embed-dim 512 \\
    --encoder-attention-heads 2 \\
    --decoder-attention-heads 2 \\
    --encoder-normalize-before \\
    --decoder-normalize-before \\
    --activation-fn gelu \\
    --num-workers 4 \\
    --log-format simple \\
    --log-interval 100 \\
    --tensorboard-logdir "$MODEL_DIR/tensorboard" \\
    2>&1 | tee "$MODEL_DIR/training.log"

echo ""
echo "✓ Training completed!"
echo "Model: $MODEL_DIR/checkpoint_best.pt"
echo ""
echo "Next: bash 4_generate.sh <gpu_id>"
'''
    
    script_path = group_dir / 'scripts' / '3_train.sh'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    return script_path


def create_generate_script(group_dir, group_name):
    """Create generation script"""
    
    script_content = '''#!/bin/bash
# Generate predictions for ''' + group_name + '''

set -e

GPU_ID=${1:-0}

echo "========================================"
echo "Generating Predictions: ''' + group_name + '''"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
BIN_DIR="$BASE_DIR/corpus-bin"
MODEL_DIR="$BASE_DIR/transformer"
OUTPUT_DIR="$BASE_DIR/output"

if [ ! -f "$MODEL_DIR/checkpoint_best.pt" ]; then
    echo "❌ Error: Model not found!"
    echo "Please run 3_train.sh first!"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Generating predictions..."

CUDA_VISIBLE_DEVICES=$GPU_ID fairseq-generate "$BIN_DIR" \\
    --path "$MODEL_DIR/checkpoint_best.pt" \\
    --gen-subset test \\
    --beam 4 \\
    --nbest 4 \\
    --batch-size 512 \\
    --source-lang mlt \\
    --target-lang en \\
    --num-workers 4 \\
    --results-path "$OUTPUT_DIR" \\
    > "$OUTPUT_DIR/generate.txt"

echo ""
echo "✓ Predictions generated!"
echo "Output: $OUTPUT_DIR/generate.txt"
'''
    
    script_path = group_dir / 'scripts' / '4_generate.sh'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    return script_path


def create_master_scripts(config2_dir, groups):
    """Create master scripts to train/evaluate all groups"""
    
    # Master training script
    train_all_script = f'''#!/bin/bash
# Train all language group models

set -e

GPU_ID=${{1:-0}}

echo "========================================"
echo "Training All Language Group Models"
echo "========================================"
echo "Number of groups: {len(groups)}"
echo "GPU: $GPU_ID"
echo "========================================"
echo ""

'''
    
    for group_name in sorted(groups.keys()):
        train_all_script += f'''
echo "\\n>>> Training {group_name}..."
cd {group_name}
bash scripts/3_train.sh $GPU_ID
cd ..
echo "✓ {group_name} completed"
'''
    
    train_all_script += '''
echo ""
echo "========================================"
echo "✓ All models trained!"
echo "========================================"
'''
    
    train_all_path = config2_dir / 'train_all_groups.sh'
    with open(train_all_path, 'w') as f:
        f.write(train_all_script)
    
    print(f"  ✓ Created master training script: {train_all_path}")
    
    # Master generation script
    gen_all_script = f'''#!/bin/bash
# Generate predictions for all language groups

set -e

GPU_ID=${{1:-0}}

echo "========================================"
echo "Generating Predictions for All Groups"
echo "========================================"
echo ""

'''
    
    for group_name in sorted(groups.keys()):
        gen_all_script += f'''
echo ">>> Generating for {group_name}..."
cd {group_name}
bash scripts/4_generate.sh $GPU_ID
cd ..
'''
    
    gen_all_script += '''
echo ""
echo "✓ All predictions generated!"
'''
    
    gen_all_path = config2_dir / 'generate_all_groups.sh'
    with open(gen_all_path, 'w') as f:
        f.write(gen_all_script)
    
    print(f"  ✓ Created master generation script: {gen_all_path}")


def main():
    parser = argparse.ArgumentParser(description='Create language group configurations')
    parser.add_argument('--groups_file', type=str, default='language_groups.json',
                       help='Path to language groups JSON file')
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent
    groups_file = script_dir / args.groups_file
    base_dir = script_dir.parent
    
    print("="*60)
    print("Creating Config 2: Language Group Models")
    print("="*60)
    
    # Load language groups
    groups = load_language_groups(groups_file)
    
    # Create directory structure
    config2_dir = create_group_structure(base_dir, groups)
    
    # Create scripts for each group
    print(f"\nCreating scripts for each group...")
    for group_name, lang_codes in groups.items():
        group_dir = config2_dir / group_name
        
        print(f"\n  {group_name}:")
        
        create_lang_list_file(group_dir, lang_codes)
        print(f"    ✓ lang_list.txt")
        
        create_data_prep_script(group_dir, group_name, lang_codes)
        print(f"    ✓ prepare_data.py")
        
        create_vocab_script(group_dir, group_name)
        print(f"    ✓ 1_create_vocab.sh")
        
        create_binarize_script(group_dir, group_name)
        print(f"    ✓ 2_binarize_data.sh")
        
        create_train_script(group_dir, group_name)
        print(f"    ✓ 3_train.sh")
        
        create_generate_script(group_dir, group_name)
        print(f"    ✓ 4_generate.sh")
    
    # Create master scripts
    print(f"\nCreating master scripts...")
    create_master_scripts(config2_dir, groups)
    
    print("\n" + "="*60)
    print("✓ Config 2 setup complete!")
    print("="*60)
    print(f"\nCreated {len(groups)} language group configurations in:")
    print(f"  {config2_dir}")
    print("\nNext steps:")
    print("1. For each group, run:")
    print("   cd config2_language_groups/<group_name>")
    print("   python scripts/prepare_data.py")
    print("   bash scripts/1_create_vocab.sh")
    print("   bash scripts/2_binarize_data.sh")
    print("   bash scripts/3_train.sh 0")
    print("\n2. Or train all groups at once:")
    print("   cd config2_language_groups")
    print("   bash train_all_groups.sh 0")


if __name__ == '__main__':
    main()

