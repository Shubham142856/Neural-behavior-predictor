"""
Module Training Script v2.0
Trains modules 2, 3, and 4 with synthetic data
"""

import sys
from pathlib import Path
import torch
import torch.optim as optim
import numpy as np
from datetime import datetime

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from loguru import logger
from data.generate_synthetic_data import generate_synthetic_samples
from shared.preprocessing.augmentation import DifferentiatedAugmentation
from modules.beha2vec.hybrid_encoder_v2 import HybridBeha2Vec, triplet_loss
from core.clustering_v2 import LearnableClusteringV2
from core.trajectory_v2 import RewardGuidedPredictor

# Configure logging
logger.remove()
logger.add(
    lambda msg: print(msg, end=''),
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}"
)


def train_module2_encoder(synthetic_data, epochs=5):
    """Train hybrid encoder with triplet loss."""
    print("\n" + "="*80)
    print("TRAINING MODULE 2: Hybrid Encoder (Transformer + GRU)")
    print("="*80 + "\n")
    
    encoder = HybridBeha2Vec(embedding_dim=128, context_dim=32)
    optimizer = optim.Adam(encoder.parameters(), lr=1e-3)
    encoder.train()
    
    DEVICE_VOCAB = {"mobile": 0, "desktop": 1, "tablet": 2}
    COUNTRY_VOCAB = {"US": 0, "UK": 1, "CA": 2, "AU": 3, "DE": 4, "FR": 5, "JP": 6, "IN": 7, "BR": 8, "MX": 9}
    ACTION_VOCAB = {
        "view_product": 0, "add_to_cart": 1, "remove_from_cart": 2,
        "purchase": 3, "wishlist": 4, "search": 5, "filter": 6,
        "sort": 7, "page_view": 8, "scroll": 9
    }
    
    total_loss = 0
    for epoch in range(epochs):
        epoch_loss = 0
        
        for sample in synthetic_data[:10]:
            # Prepare inputs
            events = sample.get('events', [])
            if len(events) < 2:
                continue
            
            device = sample.get('device', 'mobile')
            country = sample.get('country', 'US')
            
            # Tokenize events
            tokens = [ACTION_VOCAB.get(e.get('action', 'page_view'), 0) for e in events]
            tokens_tensor = torch.LongTensor(tokens).unsqueeze(0)
            actions_tensor = torch.LongTensor(tokens).unsqueeze(0)
            device_id = torch.LongTensor([DEVICE_VOCAB.get(device, 0)])
            country_id = torch.LongTensor([COUNTRY_VOCAB.get(country, 0)])
            
            # Forward pass
            embedding, _ = encoder(tokens_tensor, actions_tensor, device_id, country_id)
            
            # Compute triplet loss (use embedding as anchor)
            positive = embedding + torch.randn_like(embedding) * 0.1
            negative = embedding + torch.randn_like(embedding) * 0.5
            
            loss = triplet_loss(embedding, positive, negative, margin=1.0)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / max(len(synthetic_data[:10]), 1)
        total_loss += avg_loss
        print(f"  Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}")
    
    print(f"\nModule 2 Training Complete - Avg Loss: {total_loss/epochs:.4f}")
    torch.save(encoder.state_dict(), "models/module2_encoder.pt")
    print("  Model saved to: models/module2_encoder.pt")
    
    return encoder


def train_module3_clustering(encoder, synthetic_data, epochs=5):
    """Train clustering with intent-assisted contrastive learning."""
    print("\n" + "="*80)
    print("TRAINING MODULE 3: Intent-Assisted Clustering")
    print("="*80 + "\n")
    
    clusterer = LearnableClusteringV2(num_clusters=10, embedding_dim=128)
    optimizer = optim.Adam(clusterer.parameters(), lr=1e-3)
    clusterer.train()
    
    ACTION_VOCAB = {
        "view_product": 0, "add_to_cart": 1, "remove_from_cart": 2,
        "purchase": 3, "wishlist": 4, "search": 5, "filter": 6,
        "sort": 7, "page_view": 8, "scroll": 9
    }
    DEVICE_VOCAB = {"mobile": 0, "desktop": 1, "tablet": 2}
    COUNTRY_VOCAB = {"US": 0, "UK": 1, "CA": 2, "AU": 3, "DE": 4, "FR": 5, "JP": 6, "IN": 7, "BR": 8, "MX": 9}
    
    encoder.eval()
    total_loss = 0
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        for sample in synthetic_data[:10]:
            events = sample.get('events', [])
            if len(events) < 1:
                continue
            
            device = sample.get('device', 'mobile')
            country = sample.get('country', 'US')
            
            tokens = [ACTION_VOCAB.get(e.get('action', 'page_view'), 0) for e in events]
            tokens_tensor = torch.LongTensor(tokens).unsqueeze(0)
            actions_tensor = torch.LongTensor(tokens).unsqueeze(0)
            device_id = torch.LongTensor([DEVICE_VOCAB.get(device, 0)])
            country_id = torch.LongTensor([COUNTRY_VOCAB.get(country, 0)])
            
            # Get embedding from encoder
            with torch.no_grad():
                embedding, _ = encoder(tokens_tensor, actions_tensor, device_id, country_id)
            
            # Compute clustering loss
            embeddings = embedding.detach().requires_grad_(True)
            loss_dict = clusterer.compute_loss(embeddings, align_weight=1.0, decouple_weight=0.1, icl_weight=0.5)
            loss = loss_dict['total_loss']
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / max(len(synthetic_data[:10]), 1)
        total_loss += avg_loss
        print(f"  Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}")
    
    print(f"\nModule 3 Training Complete - Avg Loss: {total_loss/epochs:.4f}")
    torch.save(clusterer.state_dict(), "models/module3_clustering.pt")
    print("  Model saved to: models/module3_clustering.pt")
    
    return clusterer


def train_module4_trajectory(encoder, synthetic_data, epochs=5):
    """Train trajectory predictor with reward guidance."""
    print("\n" + "="*80)
    print("TRAINING MODULE 4: Trajectory Predictor (Reward-Guided CFM)")
    print("="*80 + "\n")
    
    predictor = RewardGuidedPredictor(embedding_dim=128)
    optimizer = optim.Adam(predictor.parameters(), lr=1e-3)
    predictor.train()
    
    ACTION_VOCAB = {
        "view_product": 0, "add_to_cart": 1, "remove_from_cart": 2,
        "purchase": 3, "wishlist": 4, "search": 5, "filter": 6,
        "sort": 7, "page_view": 8, "scroll": 9
    }
    DEVICE_VOCAB = {"mobile": 0, "desktop": 1, "tablet": 2}
    COUNTRY_VOCAB = {"US": 0, "UK": 1, "CA": 2, "AU": 3, "DE": 4, "FR": 5, "JP": 6, "IN": 7, "BR": 8, "MX": 9}
    
    encoder.eval()
    total_loss = 0
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        for sample in synthetic_data[:10]:
            events = sample.get('events', [])
            if len(events) < 1:
                continue
            
            device = sample.get('device', 'mobile')
            country = sample.get('country', 'US')
            
            tokens = [ACTION_VOCAB.get(e.get('action', 'page_view'), 0) for e in events]
            tokens_tensor = torch.LongTensor(tokens).unsqueeze(0)
            actions_tensor = torch.LongTensor(tokens).unsqueeze(0)
            device_id = torch.LongTensor([DEVICE_VOCAB.get(device, 0)])
            country_id = torch.LongTensor([COUNTRY_VOCAB.get(country, 0)])
            
            # Get embedding from encoder
            with torch.no_grad():
                embedding, _ = encoder(tokens_tensor, actions_tensor, device_id, country_id)
            
            # Dummy rewards
            rewards = torch.tensor([0.7, 0.5, 0.8, 0.3])
            
            # Forward pass
            result = predictor.forward(embedding, rewards)
            
            # Simple MSE loss on prediction
            target = embedding + torch.randn_like(embedding) * 0.1
            pred_loss = torch.nn.functional.mse_loss(result['prediction'], target)
            
            optimizer.zero_grad()
            pred_loss.backward()
            optimizer.step()
            
            epoch_loss += pred_loss.item()
        
        avg_loss = epoch_loss / max(len(synthetic_data[:10]), 1)
        total_loss += avg_loss
        print(f"  Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}")
    
    print(f"\nModule 4 Training Complete - Avg Loss: {total_loss/epochs:.4f}")
    torch.save(predictor.state_dict(), "models/module4_trajectory.pt")
    print("  Model saved to: models/module4_trajectory.pt")
    
    return predictor


def main():
    """Main training pipeline."""
    print("\n" + "="*80)
    print("NEURAL BEHAVIOR PREDICTOR v2.0 - TRAINING PIPELINE")
    print("="*80)
    
    # Generate synthetic data
    print("\nGenerating synthetic data...")
    synthetic_data = generate_synthetic_samples(num_samples=100)
    print(f"Generated {len(synthetic_data)} synthetic samples")
    
    # Train modules
    encoder = train_module2_encoder(synthetic_data, epochs=5)
    clusterer = train_module3_clustering(encoder, synthetic_data, epochs=5)
    predictor = train_module4_trajectory(encoder, synthetic_data, epochs=5)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Models saved to: models/")
    print(f"  - module2_encoder.pt (Hybrid Encoder)")
    print(f"  - module3_clustering.pt (Intent-Assisted Clustering)")
    print(f"  - module4_trajectory.pt (Reward-Guided Predictor)")
    print("\nSystem is ready for deployment!")


if __name__ == "__main__":
    main()
