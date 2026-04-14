"""
Module 2 Enhancement: Hybrid Encoder with Triplet Loss and FiLM Modulation

Implements:
1. Dual-Encoder Fusion: Transformer (global) + GRU (temporal)
2. Weighted Fusion Layer: z = z_G + γ * z_T to prevent embedding collapse
3. Triplet Loss Optimization: Groups similar journeys, separates dissimilar ones
4. FiLM (Feature-wise Linear Modulation): Context injection (device, geography)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional
from loguru import logger


class FiLMModulation(nn.Module):
    """Feature-wise Linear Modulation (FiLM) for context injection."""
    
    def __init__(self, feature_dim: int, context_dim: int):
        super().__init__()
        self.gamma_net = nn.Linear(context_dim, feature_dim)
        self.beta_net = nn.Linear(context_dim, feature_dim)
        
    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Apply FiLM to features using context.
        
        Args:
            features: (batch, feature_dim)
            context: (batch, context_dim)
            
        Returns:
            modulated features: (batch, feature_dim)
        """
        gamma = self.gamma_net(context)  # (batch, feature_dim)
        beta = self.beta_net(context)    # (batch, feature_dim)
        return features * (1.0 + gamma) + beta


class ContextInjectionTransformer(nn.Module):
    """Transformer with FiLM context injection."""
    
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2, 
                 context_dim: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(1000, d_model)  # URL vocab
        self.positional_encoding = nn.Parameter(torch.randn(1, 100, d_model))
        
        self.transformer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=256,
            batch_first=True
        )
        self.transformer_stack = nn.TransformerEncoder(self.transformer, num_layers)
        
        # FiLM for context modulation
        self.film = FiLMModulation(d_model, context_dim)
        
    def forward(self, token_ids: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode with optional context modulation.
        
        Args:
            token_ids: (batch, seq_len)
            context: (batch, context_dim) - optional device/country context
            
        Returns:
            (batch, d_model)
        """
        x = self.embedding(token_ids)  # (batch, seq_len, d_model)
        x = x + self.positional_encoding[:, :x.size(1), :]
        
        # Transformer encoding
        x = self.transformer_stack(x)  # (batch, seq_len, d_model)
        
        # Pool to sequence representation
        global_feat = x.mean(dim=1)  # (batch, d_model)
        
        # Apply FiLM context modulation if context provided
        if context is not None:
            global_feat = self.film(global_feat, context)
        
        return global_feat


class TemporalGRUEncoder(nn.Module):
    """GRU-based temporal encoder for short-term dynamics."""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        # Use non-bidirectional GRU for simplicity
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode temporal dynamics using GRU.
        
        Args:
            x: (batch, seq_len, input_dim)
            
        Returns:
            (batch, hidden_dim)
        """
        # GRU returns (output, hidden)
        # hidden: (num_layers, batch, hidden_dim)
        _, hidden = self.gru(x)
        
        # Take the last layer's hidden state
        temporal_feat = hidden[-1]  # (batch, hidden_dim)
        return temporal_feat


class DualEncoderFusion(nn.Module):
    """Fuse global (Transformer) and temporal (GRU) encoders with learnable weight."""
    
    def __init__(self, embedding_dim: int = 128, context_dim: int = 32):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Initialize encoders
        self.transformer_encoder = ContextInjectionTransformer(
            d_model=embedding_dim,
            context_dim=context_dim
        )
        self.gru_encoder = TemporalGRUEncoder(
            input_dim=embedding_dim,
            hidden_dim=embedding_dim
        )
        
        # Learnable fusion weight (γ)
        self.gamma = nn.Parameter(torch.tensor(0.5))
        
        # Final projection
        self.fusion_projection = nn.Linear(embedding_dim * 2, embedding_dim)  # Combine both outputs
        
    def forward(self, token_ids: torch.Tensor, actions: torch.Tensor, 
                context: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Fuse global and temporal encodings.
        
        Args:
            token_ids: (batch, seq_len) - URL/action tokens
            actions: (batch, seq_len, embedding_dim) - action embeddings
            context: (batch, context_dim) - device/country context
            
        Returns:
            fused_embedding: (batch, embedding_dim)
            components: dict with z_G, z_T, gamma for analysis
        """
        # Global features from Transformer
        z_G = self.transformer_encoder(token_ids, context)  # (batch, embedding_dim)
        
        # Temporal features from GRU (expects sequence of embeddings)
        z_T = self.gru_encoder(actions)  # (batch, embedding_dim)
        
        # Weighted fusion: z = z_G + γ * z_T
        gamma_clipped = torch.sigmoid(self.gamma)  # Ensure gamma in (0,1)
        z_fused = z_G + gamma_clipped * z_T  # (batch, embedding_dim)
        z_fused = self.fusion_projection(torch.cat([z_G, z_T], dim=1))  # Concatenate then project
        
        return z_fused, {
            'z_G': z_G,
            'z_T': z_T,
            'gamma': gamma_clipped,
            'z_fused': z_fused
        }


def triplet_loss(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor,
                 margin: float = 1.0) -> torch.Tensor:
    """
    Triplet Loss for metric learning.
    
    min_loss || z_a - z_p ||^2 + margin >= || z_a - z_n ||^2
    
    Groups similar journeys (anchor/positive) close together while pushing
    dissimilar ones (negatives) far apart.
    
    Args:
        anchor: (batch, embedding_dim) - reference behavior
        positive: (batch, embedding_dim) - similar behavior
        negative: (batch, embedding_dim) - dissimilar behavior
        margin: minimum distance between similar and dissimilar
        
    Returns:
        scalar triplet loss
    """
    pos_distance = F.pairwise_distance(anchor, positive)  # (batch,)
    neg_distance = F.pairwise_distance(anchor, negative)  # (batch,)
    
    # max(0, margin + pos_dist - neg_dist)
    loss = F.relu(margin + pos_distance - neg_distance)
    
    return loss.mean()


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, 
                     temperature: float = 0.07) -> torch.Tensor:
    """
    Contrastive loss (NT-Xent).
    
    For comparing embeddings z1 and z2 from same or different samples.
    """
    batch_size = z1.shape[0]
    
    # Normalize
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    
    # Similarity matrix
    logits = torch.matmul(z1, z2.T) / temperature
    
    # Labels: diagonal should be 1 (same sample)
    labels = torch.eye(batch_size, device=z1.device)
    
    # Cross-entropy loss
    loss_i = F.cross_entropy(logits, labels)
    loss_j = F.cross_entropy(logits.T, labels)
    
    return (loss_i + loss_j) / 2


class HybridBeha2Vec(nn.Module):
    """Full Hybrid Beha2Vec with Triplet Loss optimization."""
    
    def __init__(self, embedding_dim: int = 128, context_dim: int = 32):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.context_dim = context_dim
        
        # Action embedding vocabulary
        self.action_embedding = nn.Embedding(100, embedding_dim)
        
        # Dual encoder fusion
        self.dual_encoder = DualEncoderFusion(embedding_dim, context_dim)
        
        # Device/country context embedding
        self.device_embedding = nn.Embedding(5, context_dim // 2)  # mobile, tablet, desktop, etc.
        self.country_embedding = nn.Embedding(20, context_dim // 2)
        
        logger.info(f"✓ HybridBeha2Vec initialized (dim={embedding_dim}, context_dim={context_dim})")
    
    def encode_context(self, device_id: torch.Tensor, country_id: torch.Tensor) -> torch.Tensor:
        """Encode device and country context."""
        dev_emb = self.device_embedding(device_id)
        country_emb = self.country_embedding(country_id)
        return torch.cat([dev_emb, country_emb], dim=1)  # (batch, context_dim)
    
    def forward(self, token_ids: torch.Tensor, actions: torch.Tensor,
                device_id: Optional[torch.Tensor] = None,
                country_id: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Encode user behavior to hybrid embedding.
        
        Args:
            token_ids: (batch, seq_len) - URL tokens
            actions: (batch, seq_len) - action IDs
            device_id: (batch,) - device type
            country_id: (batch,) - country code
            
        Returns:
            embedding: (batch, embedding_dim)
            metadata: dict with components for analysis
        """
        # Embed actions
        action_features = self.action_embedding(actions)  # (batch, seq_len, embedding_dim)
        
        # Encode context if provided
        context = None
        if device_id is not None and country_id is not None:
            context = self.encode_context(device_id, country_id)  # (batch, context_dim)
        
        # Dual encoder fusion
        embedding, fusion_info = self.dual_encoder(token_ids, action_features, context)
        
        return embedding, {
            'fusion': fusion_info,
            'context': context,
            'device_id': device_id,
            'country_id': country_id
        }
    
    def compute_triplet_loss(self, anchor: torch.Tensor, positive: torch.Tensor,
                            negative: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
        """Compute triplet loss for metric learning."""
        return triplet_loss(anchor, positive, negative, margin)


if __name__ == "__main__":
    print("Testing Hybrid Beha2Vec...\n")
    
    # Create model
    model = HybridBeha2Vec(embedding_dim=128, context_dim=32)
    model.eval()
    
    batch_size = 4
    seq_len = 10
    
    # Sample inputs
    token_ids = torch.randint(0, 100, (batch_size, seq_len))
    actions = torch.randint(0, 100, (batch_size, seq_len))
    device_id = torch.randint(0, 3, (batch_size,))
    country_id = torch.randint(0, 10, (batch_size,))
    
    # Forward pass
    with torch.no_grad():
        embedding, metadata = model(token_ids, actions, device_id, country_id)
    
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding norm: {embedding.norm(dim=1).mean().item():.3f}")
    print(f"Fusion weight (γ): {metadata['fusion']['gamma'].item():.3f}")
    print(f"Global feature norm: {metadata['fusion']['z_G'].norm(dim=1).mean().item():.3f}")
    print(f"Temporal feature norm: {metadata['fusion']['z_T'].norm(dim=1).mean().item():.3f}")
    
    # Test triplet loss
    print("\nTesting Triplet Loss...")
    anchor = embedding[0:1]
    positive = embedding[1:2]
    negative = embedding[2:3]
    
    loss = model.compute_triplet_loss(anchor, positive, negative, margin=1.0)
    print(f"Triplet loss: {loss.item():.4f}")
    
    print("\n✓ Hybrid Beha2Vec module ready!")
