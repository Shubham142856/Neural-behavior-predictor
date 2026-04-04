#!/usr/bin/env python3
"""
Training script for Beha2Vec model with 150 epochs minimum
This ensures proper cluster formation for the neural behavior predictor
"""

import sys
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from scripts.model_training import TripletDataset, TransformerModelTrainer, triplet_collate_fn

# Configuration
NUM_EPOCHS = 150
BATCH_SIZE = 2
LEARNING_RATE = 1e-4
URL_VOCAB_SIZE = 1000
THEME_VOCAB_SIZE = 50
EMBEDDING_DIM = 128
MAX_SEQ_LEN = 512

# Paths
BEHA2VEC_DIR = Path(__file__).parent
PROJECT_ROOT = BEHA2VEC_DIR.parent
DATA_DIR = BEHA2VEC_DIR / "data"
OUTPUT_DIR = DATA_DIR / "output"
MODEL_PATH = PROJECT_ROOT / "models" / "beha2vec_state.json"
MODEL_PT_PATH = OUTPUT_DIR / "model.pth"
USER_SEQUENCES_CSV = OUTPUT_DIR / "user_sequences.csv"


def train_with_150_epochs():
    """Train Beha2Vec model with 150 epochs for proper clustering."""
    
    print("=" * 70)
    print("Beha2Vec Model Training - 150 Epochs (Clustering-Ready)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Embedding Dim: {EMBEDDING_DIM}")
    print(f"  URL Vocab: {URL_VOCAB_SIZE}")
    print(f"  Theme Vocab: {THEME_VOCAB_SIZE}")
    print(f"\nPaths:")
    print(f"  Input CSV: {USER_SEQUENCES_CSV}")
    print(f"  Model Save: {MODEL_PT_PATH}")
    print(f"  State JSON: {MODEL_PATH}\n")
    
    # Check if input data exists
    if not USER_SEQUENCES_CSV.exists():
        print(f"❌ ERROR: User sequences CSV not found at {USER_SEQUENCES_CSV}")
        print("Please run stage 1 (data preprocessing) first.")
        return False
    
    try:
        # Step 1: Create dataset
        print("Step 1: Creating TripletDataset...")
        dataset = TripletDataset(
            user_sequences_csv=str(USER_SEQUENCES_CSV),
            url_vocab_size=URL_VOCAB_SIZE,
            theme_vocab_size=THEME_VOCAB_SIZE,
            use_theme=True,
            use_type=True,
            max_seq_len=MAX_SEQ_LEN
        )
        print(f"✓ Dataset created with {len(dataset)} user sessions")
        
        # Step 2: Create DataLoader
        print(f"\nStep 2: Creating DataLoader (batch_size={BATCH_SIZE})...")
        dataloader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=triplet_collate_fn
        )
        print(f"✓ DataLoader ready with {len(dataloader)} batches")
        
        # Step 3: Initialize trainer
        print(f"\nStep 3: Initializing TransformerModelTrainer...")
        trainer = TransformerModelTrainer(
            url_vocab_size=URL_VOCAB_SIZE,
            theme_vocab_size=THEME_VOCAB_SIZE,
            type_dim=3,
            embedding_dim=EMBEDDING_DIM,
            n_heads=4,
            n_layers=2,
            combined_dim=EMBEDDING_DIM,
            learning_rate=LEARNING_RATE,
            max_seq_len=MAX_SEQ_LEN
        )
        print(f"✓ Trainer initialized with model")
        
        # Step 4: Train with 150 epochs
        print(f"\nStep 4: Training model with {NUM_EPOCHS} epochs...")
        print("         This will take several minutes depending on your hardware")
        print("         Press Ctrl+C to cancel\n")
        
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        trainer.train(dataloader, NUM_EPOCHS, str(MODEL_PT_PATH))
        
        print(f"\n✓ Model training completed!")
        print(f"  Model saved to: {MODEL_PT_PATH}")
        
        # Step 5: Update state JSON
        print(f"\nStep 5: Updating model state file...")
        state_data = {
            "embedding_dim": EMBEDDING_DIM,
            "learning_rate": LEARNING_RATE,
            "training_epochs_target": NUM_EPOCHS,
            "training_epochs_current": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "url_vocab_size": URL_VOCAB_SIZE,
            "theme_vocab_size": THEME_VOCAB_SIZE,
            "description": f"Beha2Vec transformer model - Trained with {NUM_EPOCHS} epochs for cluster formation",
            "model_path": str(MODEL_PT_PATH),
            "status": "ready",
            "training_history": []
        }
        
        PROJECT_ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, 'w') as f:
            json.dump(state_data, f, indent=2)
        print(f"✓ State file updated: {MODEL_PATH}")
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS: Model trained with 150 epochs and ready for clustering!")
        print("=" * 70)
        print(f"\nNext steps:")
        print(f"1. Run embedding generation")
        print(f"2. Use embeddings for clustering in ELCRec")
        print(f"3. Generate trajectory predictions with FlowBoost")
        print()
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR during training: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = train_with_150_epochs()
    sys.exit(0 if success else 1)
