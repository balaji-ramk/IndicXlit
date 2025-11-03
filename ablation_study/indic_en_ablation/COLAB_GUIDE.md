# Google Colab Guide for Indic→En Ablation Study

This guide explains how to run the entire ablation study on Google Colab.

## 🚀 Quick Start (3 Steps)

### Option A: Using the Jupyter Notebook

1. **Upload the notebook to Google Colab**:
   - Go to [Google Colab](https://colab.research.google.com/)
   - Upload `indic_en_ablation_colab.ipynb`
   - Or: File → Open notebook → Upload → Select the .ipynb file

2. **Enable GPU**:
   - Runtime → Change runtime type → Hardware accelerator: **GPU** → Save

3. **Run all cells**:
   - Runtime → Run all
   - Or manually execute each cell in order

That's it! The notebook will:
- Install dependencies
- Download Aksharantar dataset
- Train both configs
- Perform clustering analysis
- Compare results

**Total time**: ~4-8 hours

---

## 📦 Option B: Manual Setup (More Control)

If you prefer to run scripts manually instead of using the notebook:

### 1. Prepare Your Files

**Option 1: Upload a ZIP file**
```bash
# On your local machine, create a ZIP:
cd ablation_study/indic_en_ablation
zip -r indic_en_ablation.zip config1_multilingual/ config2_language_groups/ analysis/ evaluation/ *.md

# Then upload to Colab using the file upload widget
```

**Option 2: Clone from GitHub**
```python
# In a Colab cell:
!git clone https://github.com/YOUR_USERNAME/indic-xlit.git
!cp -r indic-xlit/ablation_study/indic_en_ablation /content/
```

### 2. Setup Environment

```python
# Check GPU
!nvidia-smi

# Install Fairseq
!pip install fairseq

# Install dependencies
!pip install datasets huggingface_hub matplotlib seaborn scikit-learn scipy pandas

# Set working directory
import os
os.chdir('/content/indic_en_ablation')
```

### 3. Download Dataset

```python
from datasets import load_dataset
from pathlib import Path

# Create data directory
!mkdir -p data_raw

# Download Aksharantar
dataset = load_dataset('ai4bharat/Aksharantar', 'all')

# Process and save (see full code in notebook cell)
# This downloads ~26M word pairs for 21 languages
```

### 4. Run Config 1

```bash
cd config1_multilingual

# Prepare data
python scripts/prepare_data.py

# Create vocabulary
bash scripts/1_create_vocab.sh

# Binarize
bash scripts/2_binarize_data.sh

# Train (2-4 hours)
bash scripts/3_train.sh 0

# Generate predictions
bash scripts/4_generate.sh 0
```

### 5. Clustering Analysis

```bash
cd ../analysis

# Analyze embeddings
python analyze_embeddings.py --n_groups 4

# View results
ls -la *.png language_groups.json
```

### 6. Create and Train Config 2

```bash
# Generate Config 2 setup
python create_language_group_configs.py

cd ../config2_language_groups

# Train all groups (or one by one)
bash train_all_groups.sh 0
```

### 7. Compare Results

```bash
cd ../evaluation

# Run comparison
python compare_configs.py

# View plots
ls -la *.png comparison_results.json
```

---

## 💾 Saving Your Work

### Save to Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')

# Copy important files
!mkdir -p /content/drive/MyDrive/indic_xlit_ablation

# Save checkpoints
!cp config1_multilingual/transformer/checkpoint_best.pt \
   /content/drive/MyDrive/indic_xlit_ablation/

# Save results
!cp -r evaluation/*.png \
   /content/drive/MyDrive/indic_xlit_ablation/results/
```

### Download Results Locally

```python
from google.colab import files
import shutil

# Create ZIP of results
shutil.make_archive('results', 'zip', 'evaluation')
files.download('results.zip')
```

---

## ⚙️ Colab-Specific Tips

### 1. GPU Selection

Free Colab GPUs (T4) are sufficient, but may be slow. For faster training:
- **Colab Pro**: ~$10/month, better GPUs (V100, A100)
- **Colab Pro+**: ~$50/month, longest runtimes

### 2. Session Management

Colab sessions timeout after **12 hours** (free) or **24 hours** (Pro).

**To prevent timeout**:
```python
# Add to a cell and run periodically
import time
while True:
    print("Keep-alive ping")
    time.sleep(300)  # Every 5 minutes
```

**Or**: Use this JavaScript snippet (in browser console):
```javascript
function KeepClicking(){
  console.log("Clicking");
  document.querySelector("colab-connect-button").click()
}
setInterval(KeepClicking, 60000)
```

### 3. Checkpoint Frequently

```python
# After training Config 1
!cp config1_multilingual/transformer/checkpoint_best.pt \
   /content/drive/MyDrive/backup_checkpoint.pt

# Resume from checkpoint if session dies
# (Fairseq will auto-resume if checkpoint exists)
```

### 4. Memory Management

If you run out of RAM:

```python
# Clear Python memory
import gc
import torch

del model  # Delete large objects
gc.collect()
torch.cuda.empty_cache()
```

Reduce batch size in training scripts:
```bash
# In 3_train.sh, change:
--max-tokens 4096  # instead of 8192
```

### 5. Disk Space

Colab has ~100GB disk. Monitor usage:

```bash
!df -h
!du -sh *
```

Clean up if needed:
```bash
# Remove intermediate files
!rm -rf config1_multilingual/corpus-bin/*.bin
```

---

## 🐛 Common Issues

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size
```bash
# Edit train scripts, change:
--max-tokens 2048  # smaller batches
```

### Issue: "Session disconnected"

**Solution**: 
1. Save checkpoint to Drive (see above)
2. Reconnect and resume
3. Fairseq auto-resumes from last checkpoint

### Issue: "Dataset download fails"

**Solution**: Use Kaggle dataset
```python
# Alternative data source
!pip install kaggle
!kaggle datasets download -d ai4bharat/aksharantar
!unzip aksharantar.zip -d data_raw/
```

### Issue: "Fairseq not found"

**Solution**: Install from source
```bash
!git clone https://github.com/pytorch/fairseq
!cd fairseq && pip install --editable ./
```

---

## 📊 Expected Results Timeline

| Step | Time | Disk Usage | RAM Usage |
|------|------|------------|-----------|
| Dataset download | 5-10 min | ~2 GB | ~4 GB |
| Config 1 training | 2-4 hours | ~5 GB | ~8 GB |
| Clustering analysis | 2-5 min | ~100 MB | ~4 GB |
| Config 2 training (4 groups) | 6-12 hours | ~15 GB | ~8 GB each |
| Evaluation | 5-10 min | ~500 MB | ~2 GB |

**Total**: 8-16 hours for complete study

---

## 🎯 Recommended Workflow for Colab

### Day 1 (4-5 hours):
1. Setup environment (10 min)
2. Download dataset (10 min)
3. Train Config 1 (2-4 hours)
4. Run clustering analysis (5 min)
5. **Save checkpoint to Drive**

### Day 2 (6-12 hours):
1. Restore from Drive if needed
2. Create Config 2 setup (5 min)
3. Train Config 2 groups (6-12 hours)
   - Or train 1-2 groups per session
4. **Save checkpoints after each group**

### Day 3 (30 min):
1. Generate predictions for all models
2. Run comparison
3. Download results

---

## 📝 Monitoring Training

### View training logs:
```bash
# Real-time log viewing
!tail -f config1_multilingual/transformer/training.log
```

### Check training progress:
```python
# Parse training log
with open('config1_multilingual/transformer/training.log') as f:
    for line in f:
        if 'valid' in line:
            print(line.strip())
```

### TensorBoard (optional):
```python
%load_ext tensorboard
%tensorboard --logdir config1_multilingual/transformer/tensorboard
```

---

## 🔗 Useful Links

- [Google Colab](https://colab.research.google.com/)
- [Aksharantar on HuggingFace](https://huggingface.co/datasets/ai4bharat/Aksharantar)
- [Fairseq Documentation](https://fairseq.readthedocs.io/)
- [Original IndicXlit Paper](https://arxiv.org/abs/2205.03018)

---

## ✅ Checklist

Before starting:
- [ ] GPU enabled in Colab
- [ ] Google Drive mounted (for saving)
- [ ] Sufficient time allocated (split across days if needed)
- [ ] Dataset downloaded or accessible
- [ ] All scripts uploaded to Colab

During training:
- [ ] Monitor GPU usage (!nvidia-smi)
- [ ] Save checkpoints periodically
- [ ] Keep browser tab active or use keep-alive
- [ ] Check disk space (!df -h)

After completion:
- [ ] Download all results
- [ ] Save models to Drive
- [ ] Document findings
- [ ] Clean up Colab workspace

---

**Need help?** Open an issue on GitHub or check the main README.md

**Happy experimenting! 🚀**

