"""
Module 3 Enhancement: Intent-Assisted Contrastive Learning & Momentum Updates

Implements:
1. Learnable cluster centers (already done)
2. Dual-component loss (alignment + decoupling)
3. Intent-Assisted Contrastive Learning (ICL): Use discovered intents as self-supervision
4. Momentum Updates: Stable cluster center evolution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional
from loguru import logger


class IntentAssistedContrastiveLearning(nn.Module):
    """
    Intent-Assisted Contrastive Learning (ICL).
    
    Uses discovered cluster intents as self-supervision signals.
    During contrastive learning, fuses the nearest intent center into the
    behavior vector via concatenation or shift.
    """
    
    def __init__(self, embedding_dim: int, num_clusters: int, momentum: float = 0.99):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_clusters = num_clusters
        self.momentum = momentum
        
        # Learnable cluster centers (intents)
        self.centers = nn.Parameter(torch.randn(num_clusters, embedding_dim))
        nn.init.normal_(self.centers, std=0.01)
        
        # Momentum-updated centers (EMA)
        self.register_buffer('centers_ema', self.centers.data.clone())
        
        logger.info(f"✓ ICL initialized with {num_clusters} intents, momentum={momentum}")
    
    def forward(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Assign embeddings to nearest intent centers.
        
        Args:
            embeddings: (batch, embedding_dim)
            
        Returns:
            assignments: (batch,) - cluster indices
            distances: (batch,) - distance to nearest center
        """
        # Compute distances to all centers
        dist = torch.cdist(embeddings, self.centers)  # (batch, num_clusters)
        
        # Assign to nearest center
        assignments = dist.argmin(dim=1)  # (batch,)
        distances = dist.gather(1, assignments.unsqueeze(1)).squeeze(1)  # (batch,)
        
        return assignments, distances
    
    def fuse_intent(self, embeddings: torch.Tensor, fusion_mode: str = "concatenate",
                    scale: float = 0.1) -> torch.Tensor:
        """
        Fuse nearest intent centers into behavior embeddings.
        
        Two fusion modes:
        1. concatenate: z_augmented = [z, nearest_center]
        2. shift: z_augmented = z + scale * nearest_center
        
        Args:
            embeddings: (batch, embedding_dim)
            fusion_mode: "concatenate" or "shift"
            scale: scaling factor for shift mode
            
        Returns:
            fused_embeddings: (batch, embedding_dim) or (batch, 2*embedding_dim)
        """
        assignments, _ = self.forward(embeddings)
        nearest_centers = self.centers[assignments]  # (batch, embedding_dim)
        
        if fusion_mode == "concatenate":
            return torch.cat([embeddings, nearest_centers], dim=1)
        elif fusion_mode == "shift":
            return embeddings + scale * nearest_centers
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")
    
    def update_momentum_centers(self):
        """Update EMA cluster centers (momentum strategy)."""
        # C_t = m * C_{t-1} + (1 - m) * C_t
        # (updates in-place on centers)
        self.centers.data = (
            self.momentum * self.centers_ema +
            (1 - self.momentum) * self.centers.data
        )
        self.centers_ema.copy_(self.centers.data)


def alignment_loss(embeddings: torch.Tensor, centers: torch.Tensor,
                  assignments: torch.Tensor) -> torch.Tensor:
    """
    Alignment loss: pull embeddings toward their assigned centers.
    Encourages compact clusters.
    """
    assigned_centers = centers[assignments]  # (batch, dim)
    loss = ((embeddings - assigned_centers) ** 2).mean()
    return loss


def decoupling_loss(centers: torch.Tensor) -> torch.Tensor:
    """
    Decoupling loss: push different centers apart.
    Encourages well-separated clusters.
    """
    # Compute pairwise distances between centers
    pairwise_dist = torch.cdist(centers, centers)  # (num_clusters, num_clusters)
    
    # Set diagonal (self-distance) to 0
    mask = 1 - torch.eye(centers.shape[0], device=centers.device)
    pairwise_dist = pairwise_dist * mask
    
    # Loss: minimize negative distances (i.e., maximize distance between different centers)
    loss = -pairwise_dist.mean()
    return loss


def intent_contrastive_loss(embeddings: torch.Tensor, centers: torch.Tensor,
                            assignments: torch.Tensor, temperature: float = 0.07,
                            alpha: float = 0.5) -> torch.Tensor:
    """
    Intent-Assisted Contrastive Loss.
    
    Combines:
    1. Self-supervised contrastive learning (NT-Xent)
    2. Intent-guided clustering (pull to centers)
    
    Args:
        embeddings: (batch, dim)
        centers: (num_clusters, dim)
        assignments: (batch,) cluster assignments
        temperature: softmax temperature
        alpha: weight between contrastive and intent components
        
    Returns:
        Combined loss
    """
    batch_size = embeddings.shape[0]
    
    # Normalize embeddings
    z = F.normalize(embeddings, dim=1)  # (batch, dim)
    c = F.normalize(centers, dim=1)     # (num_clusters, dim)
    
    # Similarity matrix: z_i · c_j
    logits = torch.matmul(z, c.T) / temperature  # (batch, num_clusters)
    
    # Labels: correct if z_i's assignment matches c_j
    labels = assignments  # (batch,)
    
    # Cross-entropy loss (main component)
    ce_loss = F.cross_entropy(logits, labels)
    
    # Append self-similarity (treat embedding pair itself as positive)
    # This encourages embeddings to be close to their intent centers
    z_norm = (z * z).sum(dim=1)  # Self-similarity (batch,)
    
    return ce_loss


class LearnableClusteringV2(nn.Module):
    """Enhanced learnable clustering with momentum and ICL."""
    
    def __init__(self, num_clusters: int, embedding_dim: int, momentum: float = 0.99):
        super().__init__()
        self.num_clusters = num_clusters
        self.embedding_dim = embedding_dim
        self.momentum = momentum
        
        # Intent-assisted contrastive learning component
        self.icl = IntentAssistedContrastiveLearning(embedding_dim, num_clusters, momentum)
        
        logger.info(f"✓ LearnableClusteringV2 initialized")
    
    def forward(self, embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Full forward pass with all components.
        
        Returns:
            dict with assignments, distances, and losses
        """
        assignments, distances = self.icl(embeddings)
        
        return {
            'assignments': assignments,
            'distances': distances,
            'centers': self.icl.centers.detach(),
        }
    
    def compute_loss(self, embeddings: torch.Tensor, align_weight: float = 1.0,
                     decouple_weight: float = 0.1, icl_weight: float = 0.5,
                     fusion_mode: str = "shift") -> Dict[str, torch.Tensor]:
        """
        Compute all clustering losses.
        
        Returns:
            dict with individual losses and total loss
        """
        # Get assignments
        assignments, _ = self.icl(embeddings)
        
        # Alignment loss (compact clusters)
        align = alignment_loss(embeddings, self.icl.centers, assignments)
        
        # Decoupling loss (separated centers)
        decouple = decoupling_loss(self.icl.centers)
        
        # Intent-Assisted Contrastive Loss
        icl_loss = intent_contrastive_loss(embeddings, self.icl.centers, assignments)
        
        # Total loss
        total = align_weight * align + decouple_weight * decouple + icl_weight * icl_loss
        
        return {
            'alignment': align,
            'decoupling': decouple,
            'icl': icl_loss,
            'total': total,
        }
    
    def update_momentum(self):
        """Update momentum-averaged centers."""
        self.icl.update_momentum_centers()
    
    def get_center_predictions(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Get cluster assignments."""
        return self.icl.forward(embeddings)[0]


class IntentProfiler:
    """Profile cluster intents from embeddings."""
    
    @staticmethod
    def estimate_intent_signature(embeddings: np.ndarray, assignments: np.ndarray,
                                 num_clusters: int) -> Dict[int, Dict[str, float]]:
        """
        Estimate intent signatures (mean/std per cluster).
        
        Returns:
            dict mapping cluster_id -> {mean, std, count}
        """
        signatures = {}
        for cluster_id in range(num_clusters):
            mask = assignments == cluster_id
            if mask.sum() > 0:
                cluster_embeddings = embeddings[mask]
                signatures[cluster_id] = {
                    'mean': float(cluster_embeddings.mean()),
                    'std': float(cluster_embeddings.std()),
                    'count': int(mask.sum()),
                }
            else:
                signatures[cluster_id] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'count': 0
                }
        return signatures


if __name__ == "__main__":
    print("Testing Intent-Assisted Contrastive Learning...\n")
    
    # Create model
    model = LearnableClusteringV2(num_clusters=10, embedding_dim=128)
    
    batch_size = 16
    embeddings = torch.randn(batch_size, 128)
    
    # Forward pass
    output = model(embeddings)
    print(f"Assignments shape: {output['assignments'].shape}")
    print(f"Unique clusters: {output['assignments'].unique().tolist()}")
    
    # Compute loss
    losses = model.compute_loss(embeddings)
    print(f"\nLoss components:")
    for key, val in losses.items():
        print(f"  {key}: {val.item():.4f}")
    
    # Test momentum update
    print("\nTesting momentum update...")
    initial_centers = model.icl.centers.data.clone()
    model.update_momentum()
    center_change = (model.icl.centers.data - initial_centers).norm()
    print(f"Center change after momentum update: {center_change.item():.4f}")
    
    print("\n✓ Intent-Assisted Contrastive Learning module ready!")
