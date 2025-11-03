"""
Indic→En Transliteration Ablation Study - Colab Version

To use this in Google Colab:
1. Upload this file to Colab
2. Or copy-paste cells into Colab notebook cells
3. Make sure to enable GPU: Runtime → Change runtime type → GPU

Each section can be run as a separate cell in Colab.
"""

# ============================================================================
# CELL 1: Check GPU
# ============================================================================
get_ipython().system('nvidia-smi')


# ============================================================================
# CELL 2: Install Dependencies
# ============================================================================
print("Installing Fairseq and dependencies...")
get_ipython().system('pip install -q fairseq')
get_ipython().system('pip install -q datasets huggingface_hub')
get_ipython().system('pip install -q matplotlib seaborn scikit-learn scipy pandas')
print("✓ Installation complete!")


# ============================================================================
# CELL 3: Mount Google Drive
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

import os
os.chdir('/content')
get_ipython().system('mkdir -p indic_en_ablation')
os.chdir('/content/indic_en_ablation')


# ============================================================================
# CELL 4: Upload Scripts
# ============================================================================
from google.colab import files
import zipfile

print("Please upload indic_en_ablation.zip (or upload files manually)")
uploaded = files.upload()

for filename in uploaded.keys():
    if filename.endswith('.zip'):
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall('.')
        print(f"✓ Extracted {filename}")

get_ipython().system('ls -la')


# ============================================================================
# CELL 5: Download Aksharantar Dataset
# ============================================================================
from datasets import load_dataset
from pathlib import Path

LANGUAGES = [
    'as', 'bn', 'brx', 'gom', 'gu', 'hi', 'kn', 'ks', 'mai',
    'ml', 'mni', 'mr', 'ne', 'or', 'pa', 'sa', 'sd', 'si',
    'ta', 'te', 'ur'
]

print("Downloading Aksharantar dataset...")
data_dir = Path('data_raw')
data_dir.mkdir(exist_ok=True)

dataset = load_dataset('ai4bharat/Aksharantar', 'all')

print("\nProcessing and saving data...")
for lang_code in LANGUAGES:
    lang_dir = data_dir / f'{lang_code}-en'
    lang_dir.mkdir(exist_ok=True)
    
    for split in ['train', 'validation', 'test']:
        lang_data = [item for item in dataset[split] if item['language'] == lang_code]
        
        if not lang_data:
            continue
        
        native_lines = [' '.join(list(item['native'])) for item in lang_data]
        roman_lines = [' '.join(list(item['roman'])) for item in lang_data]
        
        split_name = 'valid' if split == 'validation' else split
        
        with open(lang_dir / f'{split_name}.{lang_code}', 'w', encoding='utf-8') as f:
            f.write('\n'.join(native_lines))
        
        with open(lang_dir / f'{split_name}.en', 'w', encoding='utf-8') as f:
            f.write('\n'.join(roman_lines))
        
        print(f"  ✓ {lang_code} {split}: {len(native_lines)} pairs")

print("\n✓ Dataset ready!")


# ============================================================================
# CELL 6: Prepare Config 1 Data
# ============================================================================
os.chdir('/content/indic_en_ablation/config1_multilingual')
get_ipython().system('python scripts/prepare_data.py')


# ============================================================================
# CELL 7: Create Vocabulary
# ============================================================================
get_ipython().system('bash scripts/1_create_vocab.sh')


# ============================================================================
# CELL 8: Binarize Data
# ============================================================================
get_ipython().system('bash scripts/2_binarize_data.sh')


# ============================================================================
# CELL 9: Train Config 1 (2-4 hours)
# ============================================================================
print("Training Config 1 - This will take 2-4 hours...")
get_ipython().system('bash scripts/3_train.sh 0')
print("\n✓ Training complete!")


# ============================================================================
# CELL 10: Generate Predictions
# ============================================================================
get_ipython().system('bash scripts/4_generate.sh 0')


# ============================================================================
# CELL 11: Save Checkpoint to Drive
# ============================================================================
import shutil
drive_path = '/content/drive/MyDrive/indic_xlit_ablation/config1_checkpoint'
get_ipython().system('mkdir -p {drive_path}')
shutil.copy('transformer/checkpoint_best.pt', f'{drive_path}/checkpoint_best.pt')
print(f"✓ Checkpoint saved to {drive_path}")


# ============================================================================
# CELL 12: Clustering Analysis
# ============================================================================
os.chdir('/content/indic_en_ablation/analysis')

for n_groups in [2, 3, 4]:
    print(f"\n{'='*60}")
    print(f"Clustering with {n_groups} groups")
    print('='*60)
    get_ipython().system('python analyze_embeddings.py --n_groups {n_groups} --output_dir results_{n_groups}_groups')

print("\n✓ Clustering complete!")


# ============================================================================
# CELL 13: Display Clustering Results
# ============================================================================
from IPython.display import Image, display
import json

n_groups = 4  # Change this to view different groupings
results_dir = f'results_{n_groups}_groups'

print("Dendrogram:")
display(Image(filename=f'{results_dir}/dendrogram.png'))

print("\nSimilarity Matrix:")
display(Image(filename=f'{results_dir}/similarity_matrix.png'))

print("\n2D Projection:")
display(Image(filename=f'{results_dir}/2d_projection.png'))

# Show groups
with open(f'{results_dir}/language_groups.json', 'r') as f:
    groups = json.load(f)

print("\nRecommended Language Groups:")
print("="*60)
for group_name, langs in groups.items():
    print(f"\n{group_name.upper()}:")
    print(f"  Languages: {', '.join(langs)}")
    print(f"  Count: {len(langs)}")


# ============================================================================
# CELL 14: Create Config 2 Structure
# ============================================================================
n_groups = 4  # Should match your chosen number
results_dir = f'results_{n_groups}_groups'

print("Creating Config 2 configurations...")
get_ipython().system('python create_language_group_configs.py --groups_file {results_dir}/language_groups.json')
print("\n✓ Config 2 structure created!")


# ============================================================================
# CELL 15: Train Single Group (Test)
# ============================================================================
os.chdir('/content/indic_en_ablation/config2_language_groups')

groups = [d for d in os.listdir('.') if os.path.isdir(d) and d.startswith('group_')]
test_group = sorted(groups)[0]

print(f"Training {test_group} as a test...")
os.chdir(test_group)

get_ipython().system('python scripts/prepare_data.py')
get_ipython().system('bash scripts/1_create_vocab.sh')
get_ipython().system('bash scripts/2_binarize_data.sh')
get_ipython().system('bash scripts/3_train.sh 0')

print(f"\n✓ {test_group} training complete!")


# ============================================================================
# CELL 16: Train All Groups (LONG - 6-12 hours)
# ============================================================================
# WARNING: This takes a long time!
response = input("Train all groups? This will take 6-12 hours. (yes/no): ")

if response.lower() == 'yes':
    os.chdir('/content/indic_en_ablation/config2_language_groups')
    
    groups = [d for d in os.listdir('.') if os.path.isdir(d) and d.startswith('group_')]
    
    for i, group in enumerate(sorted(groups)):
        print(f"\n{'='*60}")
        print(f"Training {group} ({i+1}/{len(groups)})")
        print('='*60)
        
        os.chdir(group)
        
        get_ipython().system('python scripts/prepare_data.py')
        get_ipython().system('bash scripts/1_create_vocab.sh')
        get_ipython().system('bash scripts/2_binarize_data.sh')
        get_ipython().system('bash scripts/3_train.sh 0')
        get_ipython().system('bash scripts/4_generate.sh 0')
        
        os.chdir('..')
        print(f"\n✓ {group} complete!")
    
    print("\n✓ All groups trained!")


# ============================================================================
# CELL 17: Compare Configurations
# ============================================================================
os.chdir('/content/indic_en_ablation/evaluation')

print("Comparing configurations...")
get_ipython().system('python compare_configs.py')
print("\n✓ Comparison complete!")


# ============================================================================
# CELL 18: Display Results
# ============================================================================
from IPython.display import Image, display

print("Accuracy Comparison:")
display(Image(filename='accuracy_comparison.png'))

print("\nModel Size Comparison:")
display(Image(filename='size_comparison.png'))

print("\nPer-Group Accuracy:")
display(Image(filename='per_group_accuracy.png'))


# ============================================================================
# CELL 19: Detailed Results
# ============================================================================
import json
import pandas as pd

with open('comparison_results.json', 'r') as f:
    results = json.load(f)

print("="*60)
print("DETAILED RESULTS")
print("="*60)

print("\nConfig 1 (Single Multilingual Model):")
print(f"  Accuracy: {results['config1']['accuracy']:.2f}%")
print(f"  CER: {results['config1']['cer']:.2f}%")
print(f"  Model Size: {results['config1']['model_size_mb']:.2f} MB")

print("\nConfig 2 (Language Groups):")
print(f"  Accuracy: {results['config2_aggregate']['accuracy']:.2f}%")
print(f"  CER: {results['config2_aggregate']['cer']:.2f}%")
print(f"  Total Model Size: {results['config2_aggregate']['model_size_mb']:.2f} MB")

print("\nPer-Group Breakdown:")
df = pd.DataFrame(results['config2_individual'])
print(df[['config', 'accuracy', 'cer', 'model_size_mb', 'total']].to_string(index=False))

accuracy_diff = results['config2_aggregate']['accuracy'] - results['config1']['accuracy']
print("\n" + "="*60)
print("ANALYSIS")
print("="*60)

if accuracy_diff > 1.0:
    print(f"✓ Config 2 wins with {accuracy_diff:.2f}% better accuracy")
elif accuracy_diff < -1.0:
    print(f"✓ Config 1 wins with {-accuracy_diff:.2f}% better accuracy")
else:
    print("≈ Both configs perform similarly")


# ============================================================================
# CELL 20: Download Results
# ============================================================================
os.chdir('/content/indic_en_ablation')

import shutil

print("Creating results archive...")
get_ipython().system('mkdir -p results_package')
get_ipython().system('cp -r analysis/results_*_groups results_package/')
get_ipython().system('cp -r evaluation/*.png results_package/')
get_ipython().system('cp evaluation/comparison_results.json results_package/')

shutil.make_archive('ablation_results', 'zip', 'results_package')

from google.colab import files
files.download('ablation_results.zip')

print("\n✓ Download started!")


# ============================================================================
# CELL 21: Save to Google Drive
# ============================================================================
import shutil

drive_path = '/content/drive/MyDrive/indic_xlit_ablation_results'
get_ipython().system('mkdir -p {drive_path}')

shutil.copytree('results_package', f'{drive_path}/results', dirs_exist_ok=True)

print(f"\n✓ Results saved to: {drive_path}")

