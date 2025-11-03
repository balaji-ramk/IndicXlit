# 🚀 Quick Start Guide

Choose your platform and follow the steps!

---

## Option 1: Google Colab (Recommended for Beginners)

**Best for**: No local GPU, easy setup, free tier available

### Steps:

1. **Go to**: https://colab.research.google.com/
2. **Enable GPU**: Runtime → Change runtime type → GPU
3. **Copy-paste cells from** `colab_notebook.py` into Colab cells
4. **Run cells** in order (or Runtime → Run all)

**Time**: ~4-8 hours total
**Cost**: Free (or $10/month for Colab Pro)

📘 **Detailed guide**: See [`COLAB_GUIDE.md`](COLAB_GUIDE.md)

---

## Option 2: Local Machine

**Best for**: Have a local GPU, want full control

### Prerequisites:
- NVIDIA GPU with 8GB+ VRAM
- CUDA installed
- Python 3.8+

### Steps:

```bash
# 1. Install dependencies
pip install fairseq datasets huggingface_hub matplotlib seaborn scikit-learn scipy pandas

# 2. Download dataset (automated in prepare_data.py)
cd config1_multilingual
python scripts/prepare_data.py  # Downloads from HuggingFace

# 3. Train Config 1
bash scripts/1_create_vocab.sh
bash scripts/2_binarize_data.sh
bash scripts/3_train.sh 0  # 0 = GPU ID

# 4. Analyze embeddings
cd ../analysis
python analyze_embeddings.py --n_groups 4

# 5. Create Config 2
python create_language_group_configs.py

# 6. Train Config 2
cd ../config2_language_groups
bash train_all_groups.sh 0

# 7. Compare
cd ../evaluation
python compare_configs.py
```

**Time**: 8-16 hours total

📘 **Detailed guide**: See [`README.md`](README.md)

---

## Option 3: Kaggle Notebooks

**Best for**: Alternative to Colab, better GPUs sometimes

### Steps:

1. Create new notebook at https://www.kaggle.com/
2. Enable GPU in settings
3. Upload `colab_notebook.py` and convert cells
4. Or manually follow steps from README.md

Similar to Colab but with different resource limits.

---

## What You'll Get

After completion, you'll have:

✅ **2 trained models**: Single vs multi-model comparison  
✅ **Clustering analysis**: Language similarity visualizations  
✅ **Performance metrics**: Accuracy, CER, model sizes  
✅ **Comparison plots**: Visual comparisons of configs  
✅ **Insights**: Which strategy works better for your use case  

---

## Time Breakdown

| Step | Time | Can Skip? |
|------|------|-----------|
| Setup & data download | 15 min | No |
| Config 1 training | 2-4 hours | No |
| Clustering analysis | 5 min | No |
| Config 2 training | 6-12 hours | Partial* |
| Evaluation | 10 min | No |

\* You can train just 1-2 groups instead of all 4 for faster testing

---

## Minimal Test Run (30 min)

Want to test the pipeline without full training?

```bash
# Use tiny subset of data
cd config1_multilingual/corpus
head -n 1000 train.mlt > train_small.mlt
head -n 1000 train.en > train_small.en
mv train.mlt train.mlt.backup
mv train.en train.en.backup
mv train_small.mlt train.mlt
mv train_small.en train.en

# Train for just 2 epochs
# Edit scripts/3_train.sh: change --max-epoch 50 to --max-epoch 2

# Run pipeline
bash scripts/1_create_vocab.sh
bash scripts/2_binarize_data.sh
bash scripts/3_train.sh 0  # Will finish in ~15 min
```

---

## Need Help?

- 📖 **Full README**: [`README.md`](README.md)
- ☁️ **Colab Guide**: [`COLAB_GUIDE.md`](COLAB_GUIDE.md)
- 🐛 **Troubleshooting**: See README.md → Troubleshooting section
- 💬 **Issues**: Open issue on main IndicXlit repo

---

## Next Steps After Completion

1. **Adjust parameters**: Try different model sizes, group numbers
2. **Add languages**: Include more Indic languages
3. **Different clustering**: Try different clustering methods
4. **Production deployment**: Use best model for your application
5. **Scale up**: Train with full 11M parameter model

Happy experimenting! 🎉

