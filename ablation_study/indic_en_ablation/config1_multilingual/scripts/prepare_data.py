"""
Data preparation script for Indic→En transliteration
This script assumes you have downloaded the Aksharantar dataset and placed it in data_raw/
Expected format: data_raw/{lang_code}/ containing parallel files
"""

import os
import sys
from pathlib import Path

# Language codes and names
lang_abr_list = ['as', 'bn', 'brx', 'gom', 'gu', 'hi', 'kn', 'ks', 'mai', 'ml', 'mni', 'mr', 'ne', 'or', 'pa', 'sa', 'sd', 'si', 'ta', 'te', 'ur']
lang_list = ['Assamese', 'Bangla', 'Bodo', 'Konkani', 'Gujarati', 'Hindi', 'Kannada', 'Kashmiri', 'Maithili', 'Malayalam', 'Manipuri', 'Marathi', 'Nepali', 'Oriya', 'Punjabi', 'Sanskrit', 'Sindhi', 'Sinhala', 'Tamil', 'Telugu', 'Urdu']

def prepare_indic_to_en_data(data_dir, output_dir, split='train'):
    """
    Prepare data for Indic→En transliteration
    For Indic→En: source is Indic script, target is Roman script
    
    Args:
        data_dir: Path to raw data directory
        output_dir: Path to output directory
        split: 'train', 'valid', or 'test'
    """
    all_lang_lines_indic = []  # Source (Indic script)
    all_lang_lines_roman = []  # Target (Roman/English)
    
    print(f"\n=== Processing {split} split ===")
    
    for lang, lang_abr in zip(lang_list, lang_abr_list):
        print(f"Processing {lang} ({lang_abr})...")
        
        # Paths to input files
        # Assuming Aksharantar format: {lang_code}_train.json or similar
        # You may need to adjust this based on actual data format
        indic_file = Path(data_dir) / f'{lang_abr}-en' / f'{split}.{lang_abr}'
        roman_file = Path(data_dir) / f'{lang_abr}-en' / f'{split}.en'
        
        if not indic_file.exists() or not roman_file.exists():
            print(f"  Warning: Files not found for {lang_abr}, skipping...")
            print(f"    Looking for: {indic_file}")
            print(f"    Looking for: {roman_file}")
            continue
        
        # Read files
        with open(indic_file, 'r', encoding='utf-8') as f:
            indic_lines = f.read().split('\n')
        
        with open(roman_file, 'r', encoding='utf-8') as f:
            roman_lines = f.read().split('\n')
        
        if len(indic_lines) != len(roman_lines):
            print(f"  Warning: Line count mismatch for {lang_abr}")
            print(f"    Indic: {len(indic_lines)}, Roman: {len(roman_lines)}")
            # Take minimum
            min_len = min(len(indic_lines), len(roman_lines))
            indic_lines = indic_lines[:min_len]
            roman_lines = roman_lines[:min_len]
        
        print(f"  Loaded {len(indic_lines)} pairs")
        
        all_lang_lines_indic.extend(indic_lines)
        all_lang_lines_roman.extend(roman_lines)
    
    print(f"\nTotal pairs collected: {len(all_lang_lines_indic)}")
    
    # Write combined files for multilingual training
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # For Indic→En, we use 'mlt' (multilingual) for source and 'en' for target
    indic_out = output_path / f'{split}.mlt'
    roman_out = output_path / f'{split}.en'
    
    print(f"\nWriting to:")
    print(f"  {indic_out}")
    print(f"  {roman_out}")
    
    with open(indic_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_lang_lines_indic))
    
    with open(roman_out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_lang_lines_roman))
    
    print(f"✓ {split} data prepared successfully!")
    return len(all_lang_lines_indic)

def prepare_per_language_data(data_dir, output_base_dir, split='train'):
    """
    Prepare per-language data files for evaluation
    """
    print(f"\n=== Preparing per-language {split} files ===")
    
    for lang, lang_abr in zip(lang_list, lang_abr_list):
        print(f"Processing {lang} ({lang_abr})...")
        
        # Input files
        indic_file = Path(data_dir) / f'{lang_abr}-en' / f'{split}.{lang_abr}'
        roman_file = Path(data_dir) / f'{lang_abr}-en' / f'{split}.en'
        
        if not indic_file.exists() or not roman_file.exists():
            print(f"  Skipping {lang_abr} (files not found)")
            continue
        
        # Output directory for this language
        lang_output_dir = Path(output_base_dir) / f'per_lang_{split}' / lang_abr
        lang_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files
        with open(indic_file, 'r', encoding='utf-8') as f:
            indic_content = f.read()
        with open(roman_file, 'r', encoding='utf-8') as f:
            roman_content = f.read()
        
        with open(lang_output_dir / f'{split}.{lang_abr}', 'w', encoding='utf-8') as f:
            f.write(indic_content)
        with open(lang_output_dir / f'{split}.en', 'w', encoding='utf-8') as f:
            f.write(roman_content)
        
        print(f"  ✓ Saved to {lang_output_dir}")

if __name__ == '__main__':
    # Adjust these paths as needed
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / 'data_raw'
    corpus_dir = script_dir / 'config1_multilingual' / 'corpus'
    
    print("="*60)
    print("Indic→En Data Preparation Script")
    print("="*60)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {corpus_dir}")
    print("="*60)
    
    if not data_dir.exists():
        print(f"\n❌ Error: Data directory not found: {data_dir}")
        print("\nPlease download the Aksharantar dataset and organize it as:")
        print("  data_raw/")
        print("    as-en/")
        print("      train.as, train.en, valid.as, valid.en, test.as, test.en")
        print("    bn-en/")
        print("      train.bn, train.en, valid.bn, valid.en, test.bn, test.en")
        print("    ...")
        sys.exit(1)
    
    # Prepare combined data for each split
    for split in ['train', 'valid', 'test']:
        count = prepare_indic_to_en_data(data_dir, corpus_dir, split)
        if count == 0 and split == 'train':
            print(f"\n❌ Error: No training data found!")
            sys.exit(1)
    
    # Also prepare per-language files for evaluation
    for split in ['valid', 'test']:
        prepare_per_language_data(data_dir, corpus_dir, split)
    
    print("\n" + "="*60)
    print("✓ All data prepared successfully!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run vocabulary creation: bash scripts/1_create_vocab.sh")
    print("2. Run data binarization: bash scripts/2_binarize_data.sh")
    print("3. Start training: bash scripts/3_train.sh 0")

