"""
Evaluation and Comparison Script

Compares the performance of:
- Config 1: Single multilingual model
- Config 2: Multiple language-group models

Metrics:
- Accuracy (exact match)
- Character Error Rate (CER)
- Word Error Rate (WER)
- Inference speed
- Model size

Usage:
    python compare_configs.py
"""

import argparse
import json
import re
from pathlib import Path
from collections import defaultdict
import time

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def parse_fairseq_output(output_file):
    """Parse Fairseq generate output file"""
    
    results = {}
    
    with open(output_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_id = None
    for line in lines:
        line = line.strip()
        
        # Source line
        if line.startswith('S-'):
            match = re.match(r'S-(\d+)\t(.+)', line)
            if match:
                current_id = int(match.group(1))
                source = match.group(2).strip()
                results[current_id] = {
                    'source': source,
                    'target': None,
                    'hypothesis': None
                }
        
        # Target line
        elif line.startswith('T-'):
            match = re.match(r'T-(\d+)\t(.+)', line)
            if match:
                current_id = int(match.group(1))
                target = match.group(2).strip()
                if current_id in results:
                    results[current_id]['target'] = target
        
        # Hypothesis line (best prediction)
        elif line.startswith('H-'):
            match = re.match(r'H-(\d+)\t([-\d.]+)\t(.+)', line)
            if match:
                current_id = int(match.group(1))
                score = float(match.group(2))
                hypothesis = match.group(3).strip()
                if current_id in results:
                    if results[current_id]['hypothesis'] is None:
                        results[current_id]['hypothesis'] = hypothesis
                        results[current_id]['score'] = score
    
    return results


def compute_exact_match(predictions):
    """Compute exact match accuracy"""
    
    correct = 0
    total = 0
    
    for pred_id, pred_data in predictions.items():
        if pred_data['target'] is None or pred_data['hypothesis'] is None:
            continue
        
        target = pred_data['target'].replace(' ', '')
        hypothesis = pred_data['hypothesis'].replace(' ', '')
        
        if target == hypothesis:
            correct += 1
        total += 1
    
    accuracy = correct / total if total > 0 else 0
    return accuracy, correct, total


def compute_cer(predictions):
    """Compute Character Error Rate"""
    
    total_distance = 0
    total_chars = 0
    
    for pred_id, pred_data in predictions.items():
        if pred_data['target'] is None or pred_data['hypothesis'] is None:
            continue
        
        target = pred_data['target'].replace(' ', '')
        hypothesis = pred_data['hypothesis'].replace(' ', '')
        
        # Levenshtein distance
        distance = levenshtein_distance(target, hypothesis)
        total_distance += distance
        total_chars += len(target)
    
    cer = total_distance / total_chars if total_chars > 0 else 0
    return cer


def levenshtein_distance(s1, s2):
    """Compute Levenshtein distance between two strings"""
    
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def get_model_size(model_path):
    """Get model file size in MB"""
    
    if not Path(model_path).exists():
        return None
    
    size_bytes = Path(model_path).stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    return size_mb


def evaluate_config(config_name, output_file, model_path=None):
    """Evaluate a single configuration"""
    
    print(f"\nEvaluating {config_name}...")
    
    if not Path(output_file).exists():
        print(f"  ⚠ Warning: Output file not found: {output_file}")
        return None
    
    # Parse predictions
    predictions = parse_fairseq_output(output_file)
    print(f"  Parsed {len(predictions)} predictions")
    
    # Compute metrics
    accuracy, correct, total = compute_exact_match(predictions)
    cer = compute_cer(predictions)
    
    # Get model size
    model_size = get_model_size(model_path) if model_path else None
    
    results = {
        'config': config_name,
        'accuracy': accuracy * 100,  # Convert to percentage
        'correct': correct,
        'total': total,
        'cer': cer * 100,  # Convert to percentage
        'model_size_mb': model_size,
        'num_predictions': len(predictions)
    }
    
    print(f"  Accuracy: {accuracy*100:.2f}% ({correct}/{total})")
    print(f"  CER: {cer*100:.2f}%")
    if model_size:
        print(f"  Model size: {model_size:.2f} MB")
    
    return results


def compare_configs(config1_results, config2_results_list):
    """Compare Config 1 vs Config 2 (multiple groups)"""
    
    print("\n" + "="*60)
    print("Configuration Comparison")
    print("="*60)
    
    # Aggregate Config 2 results
    config2_total_correct = sum(r['correct'] for r in config2_results_list if r)
    config2_total_samples = sum(r['total'] for r in config2_results_list if r)
    config2_avg_accuracy = (config2_total_correct / config2_total_samples * 100) if config2_total_samples > 0 else 0
    
    config2_total_cer = sum(r['cer'] * r['total'] for r in config2_results_list if r)
    config2_avg_cer = config2_total_cer / config2_total_samples if config2_total_samples > 0 else 0
    
    config2_total_size = sum(r['model_size_mb'] for r in config2_results_list if r and r['model_size_mb'])
    
    print(f"\nConfig 1: Single Multilingual Model")
    print(f"  Accuracy: {config1_results['accuracy']:.2f}%")
    print(f"  CER: {config1_results['cer']:.2f}%")
    print(f"  Model Size: {config1_results['model_size_mb']:.2f} MB")
    
    print(f"\nConfig 2: Multiple Language-Group Models")
    print(f"  Number of models: {len(config2_results_list)}")
    print(f"  Average Accuracy: {config2_avg_accuracy:.2f}%")
    print(f"  Average CER: {config2_avg_cer:.2f}%")
    print(f"  Total Model Size: {config2_total_size:.2f} MB")
    
    print(f"\nComparison:")
    accuracy_diff = config2_avg_accuracy - config1_results['accuracy']
    cer_diff = config1_results['cer'] - config2_avg_cer  # Lower is better, so flip sign
    size_diff = config2_total_size - config1_results['model_size_mb']
    
    print(f"  Accuracy difference: {accuracy_diff:+.2f}%")
    print(f"  CER improvement: {cer_diff:+.2f}%")
    print(f"  Size overhead: {size_diff:+.2f} MB ({size_diff/config1_results['model_size_mb']*100:+.1f}%)")
    
    # Determine winner
    if accuracy_diff > 1.0:
        print(f"\n✓ Config 2 achieves {accuracy_diff:.2f}% better accuracy")
    elif accuracy_diff < -1.0:
        print(f"\n✓ Config 1 achieves {-accuracy_diff:.2f}% better accuracy")
    else:
        print(f"\n≈ Comparable accuracy (difference < 1%)")
    
    return {
        'config1': config1_results,
        'config2_aggregate': {
            'accuracy': config2_avg_accuracy,
            'cer': config2_avg_cer,
            'model_size_mb': config2_total_size,
            'num_models': len(config2_results_list)
        },
        'config2_individual': config2_results_list
    }


def plot_comparison(comparison_data, output_dir):
    """Create comparison plots"""
    
    print(f"\nGenerating comparison plots...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Accuracy comparison
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    configs = ['Config 1\n(Single Model)', 'Config 2\n(Group Models)']
    accuracies = [
        comparison_data['config1']['accuracy'],
        comparison_data['config2_aggregate']['accuracy']
    ]
    cers = [
        comparison_data['config1']['cer'],
        comparison_data['config2_aggregate']['cer']
    ]
    
    ax[0].bar(configs, accuracies, color=['#3498db', '#e74c3c'])
    ax[0].set_ylabel('Accuracy (%)', fontsize=12)
    ax[0].set_title('Transliteration Accuracy', fontsize=14, fontweight='bold')
    ax[0].set_ylim([0, 100])
    for i, v in enumerate(accuracies):
        ax[0].text(i, v + 1, f'{v:.2f}%', ha='center', fontweight='bold')
    
    ax[1].bar(configs, cers, color=['#3498db', '#e74c3c'])
    ax[1].set_ylabel('Character Error Rate (%)', fontsize=12)
    ax[1].set_title('Character Error Rate (Lower is Better)', fontsize=14, fontweight='bold')
    for i, v in enumerate(cers):
        ax[1].text(i, v + 0.5, f'{v:.2f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {output_dir / 'accuracy_comparison.png'}")
    plt.close()
    
    # Model size comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sizes = [
        comparison_data['config1']['model_size_mb'],
        comparison_data['config2_aggregate']['model_size_mb']
    ]
    
    ax.bar(configs, sizes, color=['#3498db', '#e74c3c'])
    ax.set_ylabel('Model Size (MB)', fontsize=12)
    ax.set_title('Total Model Size', fontsize=14, fontweight='bold')
    for i, v in enumerate(sizes):
        ax.text(i, v + 5, f'{v:.1f} MB', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'size_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {output_dir / 'size_comparison.png'}")
    plt.close()
    
    # Per-group results for Config 2
    if comparison_data['config2_individual']:
        group_names = [r['config'] for r in comparison_data['config2_individual'] if r]
        group_accuracies = [r['accuracy'] for r in comparison_data['config2_individual'] if r]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(range(len(group_names)), group_accuracies, color='#e74c3c', alpha=0.7)
        ax.axhline(y=comparison_data['config1']['accuracy'], 
                   color='#3498db', linestyle='--', linewidth=2, 
                   label='Config 1 (Multilingual)')
        
        ax.set_xlabel('Language Group', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title('Config 2: Per-Group Performance', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(group_names)))
        ax.set_xticklabels(group_names, rotation=45, ha='right')
        ax.legend()
        
        for i, v in enumerate(group_accuracies):
            ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'per_group_accuracy.png', dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_dir / 'per_group_accuracy.png'}")
        plt.close()


def save_results(comparison_data, output_file):
    """Save comparison results to JSON"""
    
    print(f"\nSaving results to: {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_data, f, indent=2)
    
    print(f"✓ Results saved")


def main():
    parser = argparse.ArgumentParser(description='Compare Config 1 vs Config 2')
    parser.add_argument('--config1_output', type=str,
                       default='../config1_multilingual/output/generate.txt',
                       help='Config 1 generation output file')
    parser.add_argument('--config1_model', type=str,
                       default='../config1_multilingual/transformer/checkpoint_best.pt',
                       help='Config 1 model checkpoint')
    parser.add_argument('--config2_dir', type=str,
                       default='../config2_language_groups',
                       help='Config 2 base directory')
    parser.add_argument('--output_dir', type=str, default='.',
                       help='Output directory for plots and results')
    
    args = parser.parse_args()
    
    script_dir = Path(__file__).parent
    config1_output = script_dir / args.config1_output
    config1_model = script_dir / args.config1_model
    config2_dir = script_dir / args.config2_dir
    output_dir = Path(args.output_dir)
    
    print("="*60)
    print("Ablation Study: Config Comparison")
    print("="*60)
    
    # Evaluate Config 1
    config1_results = evaluate_config(
        'Config 1 (Multilingual)',
        config1_output,
        config1_model
    )
    
    if config1_results is None:
        print("\n❌ Error: Could not evaluate Config 1")
        return
    
    # Evaluate Config 2 (all groups)
    print(f"\n--- Config 2: Language Groups ---")
    config2_results_list = []
    
    if config2_dir.exists():
        for group_dir in sorted(config2_dir.iterdir()):
            if group_dir.is_dir() and group_dir.name.startswith('group_'):
                output_file = group_dir / 'output' / 'generate.txt'
                model_file = group_dir / 'transformer' / 'checkpoint_best.pt'
                
                results = evaluate_config(
                    group_dir.name,
                    output_file,
                    model_file
                )
                
                if results:
                    config2_results_list.append(results)
    else:
        print(f"\n⚠ Warning: Config 2 directory not found: {config2_dir}")
        print("  Please train Config 2 models first")
    
    # Compare configurations
    if config2_results_list:
        comparison_data = compare_configs(config1_results, config2_results_list)
        
        # Generate plots
        plot_comparison(comparison_data, output_dir)
        
        # Save results
        save_results(comparison_data, output_dir / 'comparison_results.json')
    else:
        print("\n⚠ No Config 2 results found to compare")
    
    print("\n" + "="*60)
    print("✓ Evaluation complete!")
    print("="*60)


if __name__ == '__main__':
    main()

