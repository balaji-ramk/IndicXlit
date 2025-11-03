#!/usr/bin/env python3
"""
Quick verification script to check if the ablation study is set up correctly.
Run this before starting your experiments.
"""

import os
from pathlib import Path
import sys

def check_file(filepath, description):
    """Check if a file exists"""
    if Path(filepath).exists():
        print(f"  ✓ {description}")
        return True
    else:
        print(f"  ✗ MISSING: {description}")
        print(f"    Expected: {filepath}")
        return False

def check_dir(dirpath, description):
    """Check if a directory exists"""
    if Path(dirpath).exists() and Path(dirpath).is_dir():
        print(f"  ✓ {description}")
        return True
    else:
        print(f"  ✗ MISSING: {description}")
        print(f"    Expected: {dirpath}")
        return False

def main():
    print("="*60)
    print("Ablation Study Setup Verification")
    print("="*60)
    
    script_dir = Path(__file__).parent
    all_good = True
    
    # Check Config 1
    print("\n📦 Config 1 (Multilingual Model):")
    all_good &= check_dir(script_dir / "config1_multilingual", "Base directory")
    all_good &= check_dir(script_dir / "config1_multilingual/scripts", "Scripts directory")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/prepare_data.py", "Data prep script")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/1_create_vocab.sh", "Vocab script")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/2_binarize_data.sh", "Binarize script")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/3_train.sh", "Training script")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/4_generate.sh", "Generation script")
    all_good &= check_file(script_dir / "config1_multilingual/scripts/lang_list.txt", "Language list")
    
    # Check Analysis
    print("\n🧬 Analysis Tools:")
    all_good &= check_dir(script_dir / "analysis", "Analysis directory")
    all_good &= check_file(script_dir / "analysis/analyze_embeddings.py", "Embedding analysis script")
    all_good &= check_file(script_dir / "analysis/create_language_group_configs.py", "Config generator script")
    
    # Check Config 2
    print("\n🎯 Config 2 (Group Models):")
    all_good &= check_dir(script_dir / "config2_language_groups", "Base directory")
    
    # Check Evaluation
    print("\n📊 Evaluation:")
    all_good &= check_dir(script_dir / "evaluation", "Evaluation directory")
    all_good &= check_file(script_dir / "evaluation/compare_configs.py", "Comparison script")
    
    # Check Documentation
    print("\n📚 Documentation:")
    all_good &= check_file(script_dir / "README.md", "Main README")
    all_good &= check_file(script_dir / "QUICKSTART.md", "Quick start guide")
    all_good &= check_file(script_dir / "COLAB_GUIDE.md", "Colab guide")
    all_good &= check_file(script_dir / "requirements.txt", "Dependencies list")
    
    # Check for data
    print("\n💾 Data:")
    data_dir = script_dir / "data_raw"
    if data_dir.exists():
        lang_dirs = [d for d in data_dir.iterdir() if d.is_dir() and '-en' in d.name]
        if lang_dirs:
            print(f"  ✓ Data directory with {len(lang_dirs)} language pairs")
        else:
            print(f"  ⚠️  Data directory exists but no language pairs found")
            print(f"    Run: python config1_multilingual/scripts/prepare_data.py")
            all_good = False
    else:
        print(f"  ℹ️  Data not yet downloaded (expected)")
        print(f"    Will be downloaded by prepare_data.py")
    
    # Check Python dependencies
    print("\n🐍 Python Dependencies:")
    try:
        import torch
        print(f"  ✓ PyTorch installed")
    except ImportError:
        print(f"  ✗ PyTorch not installed")
        all_good = False
    
    try:
        import fairseq
        print(f"  ✓ Fairseq installed")
    except ImportError:
        print(f"  ✗ Fairseq not installed")
        print(f"    Run: pip install fairseq")
        all_good = False
    
    # Summary
    print("\n" + "="*60)
    if all_good:
        print("✅ All checks passed! You're ready to run the experiments.")
        print("\nNext steps:")
        print("  1. Download data: python config1_multilingual/scripts/prepare_data.py")
        print("  2. Train Config 1: bash config1_multilingual/scripts/3_train.sh 0")
        print("  3. Or see QUICKSTART.md for detailed instructions")
    else:
        print("⚠️  Some issues found. Please fix them before proceeding.")
        print("\nTo install missing dependencies:")
        print("  pip install -r requirements.txt")
    print("="*60)
    
    return 0 if all_good else 1

if __name__ == '__main__':
    sys.exit(main())

