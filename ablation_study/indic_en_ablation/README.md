# Indic→En Ablation Study: Single vs Multi-Model Transliteration

This directory contains a complete ablation study comparing two strategies for Indic-to-English transliteration:

- **Config 1**: Single multilingual model for all languages
- **Config 2**: Multiple language-group models with separate tokenizers

All models use a **scaled-down architecture** (~1.1M parameters, 10x smaller than the original 11M model).

## 🎯 Experiment Goals

1. **Compare single vs multi-model approaches** for transliteration
2. **Analyze language similarities** through embedding clustering
3. **Determine optimal language groupings** based on learned representations
4. **Evaluate trade-offs** between model size, accuracy, and specialization

---

## 📁 Directory Structure

```
indic_en_ablation/
├── README.md                          # This file
├── data_raw/                          # Raw Aksharantar dataset (you provide)
│   ├── as-en/                        # Assamese-English pairs
│   │   ├── train.as, train.en
│   │   ├── valid.as, valid.en
│   │   └── test.as, test.en
│   ├── bn-en/                        # Bengali-English pairs
│   └── ...                           # Other language pairs
│
├── config1_multilingual/             # Config 1: Single model
│   ├── corpus/                       # Combined training data
│   ├── corpus-bin/                   # Binarized data for Fairseq
│   ├── transformer/                  # Trained model
│   ├── output/                       # Generation outputs
│   └── scripts/                      # Training/evaluation scripts
│       ├── lang_list.txt
│       ├── prepare_data.py
│       ├── 1_create_vocab.sh
│       ├── 2_binarize_data.sh
│       ├── 3_train.sh
│       └── 4_generate.sh
│
├── analysis/                         # Clustering analysis tools
│   ├── analyze_embeddings.py        # Extract & cluster embeddings
│   ├── create_language_group_configs.py  # Generate Config 2 setup
│   ├── dendrogram.png               # Output: clustering visualization
│   ├── similarity_matrix.png        # Output: pairwise similarities
│   ├── 2d_projection.png            # Output: t-SNE projection
│   └── language_groups.json         # Output: recommended groups
│
├── config2_language_groups/         # Config 2: Multiple group models
│   ├── group_1/                     # First language group
│   │   ├── corpus/
│   │   ├── corpus-bin/
│   │   ├── transformer/
│   │   ├── output/
│   │   └── scripts/
│   ├── group_2/                     # Second language group
│   └── ...                          # Additional groups
│
└── evaluation/                      # Comparison & evaluation
    ├── compare_configs.py           # Main comparison script
    ├── accuracy_comparison.png      # Output: accuracy plots
    ├── size_comparison.png          # Output: model size plots
    └── comparison_results.json      # Output: detailed results
```

---

## 🚀 Quick Start Guide

### Prerequisites

```bash
# Install Fairseq
git clone https://github.com/pytorch/fairseq.git
cd fairseq
pip install --editable ./

# Install dependencies
pip install torch numpy scipy matplotlib seaborn scikit-learn pandas
```

### Step 0: Prepare Dataset

Download the Aksharantar dataset from [HuggingFace](https://huggingface.co/datasets/ai4bharat/Aksharantar) and organize it in `data_raw/`:

```
data_raw/
├── as-en/
│   ├── train.as   # Indic script (space-separated characters)
│   ├── train.en   # Roman script (space-separated characters)
│   ├── valid.as, valid.en
│   └── test.as, test.en
├── bn-en/
│   └── ...
└── ... (all 21 language pairs)
```

**Format**: Each line should have space-separated characters:
```
# Example: train.hi (Hindi)
न म स ्क ा र

# Example: train.en (Roman)
n a m a s k a r
```

---

## 🔧 Config 1: Single Multilingual Model

Train a single scaled-down model for all Indic→En transliteration.

### Step 1: Prepare Data

```bash
cd config1_multilingual
python scripts/prepare_data.py
```

This combines all language pairs into:
- `corpus/train.mlt` (multilingual Indic source)
- `corpus/train.en` (Roman target)

### Step 2: Create Vocabulary

```bash
bash scripts/1_create_vocab.sh
```

Creates joint vocabulary in `corpus-bin/dict.{mlt,en}.txt`

### Step 3: Binarize Data

```bash
bash scripts/2_binarize_data.sh
```

Converts text data to Fairseq binary format.

### Step 4: Train Model

```bash
bash scripts/3_train.sh 0  # 0 = GPU ID
```

**Training Configuration:**
- Architecture: Transformer (scaled down)
- Encoder/Decoder layers: 3 (was 6)
- Embedding dim: 128 (was 256)
- FFN dim: 512 (was 1024)
- Attention heads: 2 (was 4)
- **Total parameters: ~1.1M** (was ~11M)
- Max epochs: 50
- Batch size: 512
- Learning rate: 0.001 (inverse sqrt scheduler)

Training takes approximately **2-4 hours** on a single GPU (depends on data size).

### Step 5: Generate Predictions

```bash
bash scripts/4_generate.sh 0
```

Generates predictions on test set → `output/generate.txt`

---

## 🧬 Clustering Analysis

Analyze the trained model to determine language groupings.

### Step 1: Extract and Cluster Embeddings

```bash
cd analysis
python analyze_embeddings.py --n_groups 4
```

**What it does:**
1. Loads trained model from Config 1
2. Extracts character embeddings from encoder
3. Computes language-specific representations
4. Performs hierarchical clustering
5. Generates visualizations

**Outputs:**
- `dendrogram.png` - Hierarchical clustering tree
- `similarity_matrix.png` - Pairwise language similarities
- `2d_projection.png` - t-SNE visualization
- `language_groups.json` - Recommended language groupings

### Step 2: Review Results

Examine the dendrogram and decide on the number of groups:

```bash
# Try different numbers of groups
python analyze_embeddings.py --n_groups 2  # Script-based split
python analyze_embeddings.py --n_groups 3  # Fine-grained split
python analyze_embeddings.py --n_groups 5  # Very fine-grained
```

Expected groupings (examples):
- **Script-based**: Devanagari, Dravidian, Bengali-Assamese, Perso-Arabic, etc.
- **Geographic**: North Indian, South Indian
- **Linguistic**: Indo-Aryan, Dravidian, Language isolates

---

## 🎯 Config 2: Language-Group Models

Train separate models for each language group with **individual tokenizers**.

### Step 1: Generate Configurations

After clustering analysis, automatically generate Config 2 setup:

```bash
cd analysis
python create_language_group_configs.py --groups_file language_groups.json
```

This creates complete setup for each language group in `config2_language_groups/`.

### Step 2: Train All Groups

**Option A: Train all groups sequentially**

```bash
cd config2_language_groups
bash train_all_groups.sh 0  # 0 = GPU ID
```

**Option B: Train groups individually**

```bash
cd config2_language_groups/group_1

# Prepare data for this group
python scripts/prepare_data.py

# Create group-specific vocabulary
bash scripts/1_create_vocab.sh

# Binarize data
bash scripts/2_binarize_data.sh

# Train model
bash scripts/3_train.sh 0

# Generate predictions
bash scripts/4_generate.sh 0
```

Repeat for each group.

### Step 3: Generate Predictions

```bash
cd config2_language_groups
bash generate_all_groups.sh 0
```

---

## 📊 Evaluation & Comparison

Compare performance of Config 1 vs Config 2.

### Run Comparison

```bash
cd evaluation
python compare_configs.py
```

**Metrics Computed:**
- **Accuracy**: Exact match percentage
- **Character Error Rate (CER)**: Edit distance metric
- **Model Size**: Total parameters and disk space
- **Per-language performance**: Individual language results

**Outputs:**
- `accuracy_comparison.png` - Config 1 vs Config 2 accuracy
- `size_comparison.png` - Model size comparison
- `per_group_accuracy.png` - Config 2 per-group results
- `comparison_results.json` - Detailed numerical results

### Interpret Results

**If Config 2 is better:**
- ✅ Language-specific models improve accuracy
- ✅ Specialized tokenizers capture language nuances
- ⚠️ Trade-off: Larger total model size

**If Config 1 is better:**
- ✅ Multilingual transfer learning helps
- ✅ Single compact model is more practical
- ⚠️ Some languages may benefit from specialization

**If similar:**
- ≈ Language similarities are high enough for shared modeling
- ≈ Consider Config 1 for simplicity

---

## 🔍 Advanced Analysis

### Extract Per-Language Results

```python
# In evaluation/
python -c "
import json
with open('comparison_results.json') as f:
    data = json.load(f)
    
for group in data['config2_individual']:
    print(f\"{group['config']}: {group['accuracy']:.2f}%\")
"
```

### Analyze Language Similarities

```python
# In analysis/
python -c "
import json
import numpy as np

# Load embeddings and compute pairwise distances
# Identify most/least similar language pairs
"
```

### Parameter Count Verification

```python
import torch

checkpoint = torch.load('config1_multilingual/transformer/checkpoint_best.pt')
model_state = checkpoint['model']

total_params = sum(p.numel() for p in model_state.values() if isinstance(p, torch.Tensor))
print(f"Total parameters: {total_params:,}")  # Should be ~1.1M
```

---

## 📝 Expected Results

### Model Sizes

| Configuration | # Models | Params/Model | Total Params |
|---------------|----------|--------------|--------------|
| Config 1      | 1        | ~1.1M        | ~1.1M        |
| Config 2 (4 groups) | 4  | ~1.1M        | ~4.4M        |

### Accuracy Expectations

Based on the original paper and similar ablation studies:

- **Config 1**: 50-70% exact match (varies by language)
- **Config 2**: ±2-5% difference from Config 1
- **Per-language variance**: High-resource languages (hi, bn, ta) perform better

### Training Time

- **Config 1**: 2-4 hours (single training run)
- **Config 2**: 6-12 hours (4 groups × 2-3 hours each)

---

## 🐛 Troubleshooting

### Issue: Out of Memory

**Solution**: Reduce batch size in training scripts
```bash
# In 3_train.sh, change:
--max-tokens 8192  # to  --max-tokens 4096
```

### Issue: Data Not Found

**Solution**: Check data format
```bash
# Each file should have space-separated characters
head -n 1 data_raw/hi-en/train.hi
# Expected: न म स ्क ा र

# If characters are not separated, preprocess:
python -c "
with open('train.hi') as f:
    for line in f:
        print(' '.join(line.strip()))
"
```

### Issue: Vocabulary Too Large

**Solution**: Add frequency threshold
```bash
# In 1_create_vocab.sh, add:
--thresholdtgt 5 --thresholdsrc 5  # Keep only tokens appearing ≥5 times
```

### Issue: Clustering Fails

**Solution**: Check model embeddings
```python
import torch
checkpoint = torch.load('config1_multilingual/transformer/checkpoint_best.pt')
print(checkpoint['model'].keys())  # Should include 'encoder.embed_tokens.weight'
```

---

## ☁️ Running on Google Colab

**No local GPU? No problem!** Run this entire study on Google Colab for free.

### Quick Start:

1. **Open Google Colab**: https://colab.research.google.com/
2. **Enable GPU**: Runtime → Change runtime type → GPU → Save
3. **Use provided notebook**: See `COLAB_GUIDE.md` for detailed instructions

### Simple Colab Setup:

```python
# Cell 1: Install dependencies
!pip install fairseq datasets huggingface_hub matplotlib seaborn scikit-learn scipy pandas

# Cell 2: Upload scripts
from google.colab import files
uploaded = files.upload()  # Upload indic_en_ablation.zip

# Cell 3: Run the study
# Follow steps in colab_notebook.py or COLAB_GUIDE.md
```

**See full guide**: [`COLAB_GUIDE.md`](COLAB_GUIDE.md)

**Colab script**: [`colab_notebook.py`](colab_notebook.py) - Copy cells into Colab notebook

---

## 📚 References

- [IndicXlit Paper](https://arxiv.org/abs/2205.03018)
- [Aksharantar Dataset](https://huggingface.co/datasets/ai4bharat/Aksharantar)
- [Fairseq Documentation](https://fairseq.readthedocs.io/)
- [Google Colab](https://colab.research.google.com/)

---

## 📄 Citation

If you use this code for your research, please cite:

```bibtex
@article{Madhani2022AksharantarTB,
  title={Aksharantar: Towards building open transliteration tools for the next billion users},
  author={Yash Madhani and Sushane Parthan and Priyanka A. Bedekar and Ruchi Khapra and Vivek Seshadri and Anoop Kunchukuttan and Pratyush Kumar and Mitesh M. Khapra},
  journal={ArXiv},
  year={2022},
  volume={abs/2205.03018}
}
```

---

## 🤝 Contributing

Issues and improvements welcome! Please open an issue or PR on the main repository.

---

## 📧 Contact

For questions about this ablation study setup, please refer to the main IndicXlit repository.

**Happy experimenting! 🚀**

