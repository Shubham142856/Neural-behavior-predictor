# Beha2Vec 150-Epoch Training Guide

## Overview

The Beha2Vec model requires **minimum 150 epochs** of training to properly form clusters for the neural behavior predictor pipeline. Previous versions with only 10 epochs are insufficient for clustering convergence.

## Why 150 Epochs?

- **10 epochs**: Model learns basic URL patterns but clusters are unstable
- **150 epochs**: Sufficient for:
  - Proper embedding space formation
  - Stable cluster separation
  - Convergence of triplet loss
  - High-quality user behavior representations

## Training Setup

### Quick Start (Recommended)

Use the dedicated 150-epoch training script:

```bash
cd beha2vec/
python train_150epochs.py
```

This script:
- ✅ Loads preprocessed user sequences
- ✅ Creates TripletDataset with 150 epochs configuration
- ✅ Trains transformer with triplet margin loss
- ✅ Saves model to `models/beha2vec_state.json`
- ✅ Updates model state with training metadata

### Manual Training (Alternative)

If you want to use `main.py`:

1. The epoch count is now set to 150 in `main.py` (was 5)
2. Run stage 2:
```bash
python main.py  # Runs all stages, stage 2 trains with 150 epochs
```

## Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Epochs** | 150 | Minimum for cluster formation |
| **Batch Size** | 2 | Small batches for triplet mining |
| **Learning Rate** | 1e-4 | Stable convergence |
| **Embedding Dim** | 128 | REQUIRED for downstream modules |
| **URL Vocab** | 1000 | Hash-based URL encoding |
| **Theme Vocab** | 50 | Page theme categories |
| **Loss Function** | Triplet Margin | Metric learning |

## Training Timeline

On typical hardware:
- **GPU (NVIDIA)**: ~2-4 hours
- **CPU**: ~8-16 hours

Progress is shown with tqdm progress bar for each epoch.

## Output Files

After successful training:

```
models/
├── beha2vec_state.json          ← State metadata (updated)
└── beha2vec_state.pt (or .pth) ← PyTorch weights
```

And in beha2vec/data/output/:
```
output/
├── model.pth                    ← Full trained model
├── user_url_embeddings.csv      ← Generated embeddings
└── training_history.json        ← Loss curves
```

## Verification

After training, verify the model is ready:

```python
from scripts.user_behavior_transformer import UserBehaviorTransformer
from scripts.embedding_generation import EmbeddingGenerator

# Load model
model = torch.load("data/output/model.pth")
model.eval()

# Test embedding generation
generator = EmbeddingGenerator(model)
# Generate embeddings for downstream clustering
```

## Integration with Pipeline

Once trained with 150 epochs, the model integrates with:

1. **Module 2 (Beha2Vec Embedder)** - Uses these embeddings
2. **Module 3 (ELCRec Clustering)** - Clusters the embeddings
3. **Module 4 (FlowBoost)** - Uses clusters for trajectory prediction
4. **Module 5 (LLM)** - Context-aware nudge generation

## Troubleshooting

### "Training too slow"
- Reduce batch size if OOM errors occur
- Use GPU if available: model will auto-detect

### "Loss not decreasing"
- Check learning rate (1e-4 is recommended)
- Verify dataset has sufficient samples (73+ users helps)
- Run for full 150 epochs before judging

### "CUDA out of memory"
- Set `BATCH_SIZE = 1` in train_150epochs.py
- Or use CPU: Remove GPU requirements from main.py

## Advanced: Custom Epoch Count

To use a different epoch count:

```python
# In train_150epochs.py, change:
NUM_EPOCHS = 150  # ← Change this value

# Common values:
# 100  = Quick test (marginal clustering)
# 150  = Recommended production
# 200+ = Enhanced fine-tuning
```

## Files Modified

- `beha2vec/main.py` - Updated epoch count from 5 to 150
- `beha2vec/train_150epochs.py` - NEW: Dedicated training script
- `models/beha2vec_state.json` - Updated metadata to reflect 150 epochs

---

**Last Updated:** April 1, 2026  
**Status:** Ready for deployment  
**Next Step:** Run `python train_150epochs.py` to begin training
