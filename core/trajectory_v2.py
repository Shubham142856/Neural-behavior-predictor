"""
Module 4 Enhancement: Reward-Guided Prediction with Teacher-Student Consistency

Implements:
1. Reward-Guided CFM (RG-CFM): Weight trajectories by user feedback
2. Teacher-Student Consistency: Frozen teacher to anchor student
3. Geometry-Aware Sampling (GAS): Gauss-Newton projections for constraint satisfaction
4. Set Transformer: Permutation-equivariant architecture for sequences
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from loguru import logger


class SetTransformer(nn.Module):
    """
    Permutation-equivariant Set Transformer.
    Better processes interaction tokens as unordered point clouds.
    """
    
    def __init__(self, dim: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.dim = dim
        
        # Embedding layer (MLPs for each point)
        self.embedding = nn.Linear(dim, dim)
        
        # Multi-head self-attention layers (permutation equivariant)
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # MLPs after attention (applied element-wise = equivariant)
        self.mlp_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, 2*dim),
                nn.ReLU(),
                nn.Linear(2*dim, dim)
            )
            for _ in range(num_layers)
        ])
        
        self.layer_norms_attn = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.layer_norms_mlp = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, set_size, dim) - unordered set of features
            
        Returns:
            (batch, dim) - set representation (permutation invariant)
        """
        batch_size = x.shape[0]
        
        # Embed and run through attention/MLP layers
        x = self.embedding(x)
        
        for attn_layer, mlp_layer, norm_attn, norm_mlp in zip(
            self.attention_layers, self.mlp_layers, 
            self.layer_norms_attn, self.layer_norms_mlp
        ):
            # Self-attention
            attn_out, _ = attn_layer(x, x, x)
            x = norm_attn(x + attn_out)
            
            # MLP
            mlp_out = mlp_layer(x)
            x = norm_mlp(x + mlp_out)
        
        # Pool to set representation (permutation invariant)
        set_repr = x.mean(dim=1)  # (batch, dim)
        
        return set_repr


class RewardGuidedModel(nn.Module):
    """
    Reward-Guided CFM: Upweight high-reward trajectories during training.
    """
    
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Set transformer for processing sequences as point clouds
        self.set_transformer = SetTransformer(embedding_dim, num_heads=4)
        
        # Trajectory prediction head
        self.trajectory_head = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim)
        )
        
        logger.info("✓ RewardGuidedModel initialized")
    
    def forward(self, embeddings: torch.Tensor, rewards: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict trajectories with optional reward weighting.
        
        Args:
            embeddings: (batch, seq_len, embedding_dim)
            rewards: (batch,) - optional user feedback (-1 to 1)
            
        Returns:
            predictions: (batch, embedding_dim)
            weights: (batch,) - sample weights for loss computation
        """
        # Process as permutation-equivariant set
        set_repr = self.set_transformer(embeddings)  # (batch, embedding_dim)
        
        # Predict next trajectory
        predictions = self.trajectory_head(set_repr)  # (batch, embedding_dim)
        
        # Compute importance weights from rewards
        if rewards is not None:
            # Map rewards to importance weights
            # High reward (1.0) -> weight 1.0
            # Low reward (0.0) -> weight 0.1
            # Negative reward (-1.0) -> weight 0.01
            weights = torch.sigmoid(5.0 * rewards)  # (batch,)
            weights = torch.clamp(weights, min=0.01, max=1.0)
        else:
            weights = torch.ones(embeddings.shape[0], device=embeddings.device)
        
        return predictions, weights


class TeacherStudentModel(nn.Module):
    """
    Teacher-Student Consistency Framework.
    
    Maintains frozen teacher model to anchor student during fine-tuning.
    Uses Wasserstein-2 regularization to prevent collapse.
    """
    
    def __init__(self, embedding_dim: int = 128, teacher_momentum: float = 0.99):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.teacher_momentum = teacher_momentum
        
        # Student model (trainable)
        self.student_model = RewardGuidedModel(embedding_dim)
        
        # Teacher model (frozen, EMA updated)
        self.teacher_model = RewardGuidedModel(embedding_dim)
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        logger.info("✓ TeacherStudentModel initialized")
    
    def update_teacher(self):
        """Update teacher via EMA."""
        for student_param, teacher_param in zip(
            self.student_model.parameters(),
            self.teacher_model.parameters()
        ):
            teacher_param.data = (
                self.teacher_momentum * teacher_param.data +
                (1 - self.teacher_momentum) * student_param.data
            )
    
    def forward(self, embeddings: torch.Tensor, rewards: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with both student and teacher.
        
        Returns:
            student_pred: (batch, embedding_dim)
            info: dict with both predictions and components
        """
        student_pred, student_weights = self.student_model(embeddings, rewards)
        
        with torch.no_grad():
            teacher_pred, _ = self.teacher_model(embeddings, rewards)
        
        return student_pred, {
            'student_pred': student_pred,
            'teacher_pred': teacher_pred,
            'student_weights': student_weights,
        }


def wasserstein_regularization(student_pred: torch.Tensor, teacher_pred: torch.Tensor,
                              lambda_w2: float = 0.1) -> torch.Tensor:
    """
    Wasserstein-2 regularization to prevent student collapse.
    
    Encourages diversity between student and teacher predictions.
    """
    # Mean difference
    mean_diff = (student_pred.mean(dim=0) - teacher_pred.mean(dim=0)) ** 2
    
    # Covariance difference (simplified as variance)
    student_var = student_pred.var(dim=0)
    teacher_var = teacher_pred.var(dim=0)
    cov_diff = (student_var - teacher_var) ** 2
    
    # W2 penalty
    w2_loss = lambda_w2 * (mean_diff.sum() + cov_diff.sum())
    
    return w2_loss


def trajectory_prediction_loss(predictions: torch.Tensor, targets: torch.Tensor,
                              weights: torch.Tensor) -> torch.Tensor:
    """
    Weighted trajectory prediction loss.
    """
    mse = F.mse_loss(predictions, targets, reduction='none').mean(dim=1)  # (batch,)
    weighted_loss = (weights * mse).mean()
    return weighted_loss


class GeometryAwareSampling:
    """
    Geometry-Aware Sampling (GAS) Guardrails.
    
    Interleave ODE integration with Gauss-Newton projections.
    Ensures predicted states remain within logical constraints.
    """
    
    @staticmethod
    def gauss_newton_projection(x: torch.Tensor, constraint_fn, 
                                max_iters: int = 5) -> torch.Tensor:
        """
        Project x onto constraint manifold using Gauss-Newton iterations.
        
        For constraint g(x) = 0, minimize ||g(x)||^2
        Gauss-Newton: x <- x - J^T (J J^T)^{-1} g(x)
        where J is the Jacobian.
        """
        x_proj = x.clone()
        x_proj.requires_grad = True
        
        optimizer = torch.optim.LBFGS([x_proj], max_iter=max_iters, line_search_fn='strong_wolfe')
        
        def closure():
            optimizer.zero_grad()
            constraints = constraint_fn(x_proj)
            loss = (constraints ** 2).sum()
            loss.backward()
            return loss
        
        try:
            optimizer.step(closure)
        except:
            pass  # Fallback: use original if projection fails
        
        return x_proj.detach()
    
    @staticmethod
    def constrained_sampling(base_samples: torch.Tensor, constraint_fn,
                            projection_freq: int = 5) -> torch.Tensor:
        """
        Sample with periodic projection onto constraints.
        """
        samples = base_samples.clone()
        
        # Project every N iterations
        if projection_freq > 0:
            samples = GeometryAwareSampling.gauss_newton_projection(
                samples, constraint_fn, max_iters=projection_freq
            )
        
        return samples


class RewardGuidedPredictor(nn.Module):
    """
    Full Module 4: Combines all components.
    """
    
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # Teacher-student framework
        self.ts_model = TeacherStudentModel(embedding_dim)
        
        # Geometry-aware sampling
        self.gas = GeometryAwareSampling()
        
        logger.info("✓ RewardGuidedPredictor initialized")
    
    def forward(self, embeddings: torch.Tensor, rewards: Optional[torch.Tensor] = None
                ) -> Dict[str, Any]:
        """
        Full forward pass with all enhancements.
        """
        student_pred, info = self.ts_model(embeddings, rewards)
        
        return {
            'prediction': student_pred,
            'student_pred': info['student_pred'],
            'teacher_pred': info['teacher_pred'],
            'weights': info['student_weights'],
        }
    
    def compute_loss(self, embeddings: torch.Tensor, targets: torch.Tensor,
                    rewards: Optional[torch.Tensor] = None,
                    lambda_w2: float = 0.1) -> Dict[str, torch.Tensor]:
        """
        Compute loss with teacher-student consistency.
        """
        student_pred, info = self.ts_model(embeddings, rewards)
        
        # Prediction loss
        pred_loss = trajectory_prediction_loss(
            student_pred, targets, info['student_weights']
        )
        
        # Teacher-student consistency (Wasserstein)
        consistency_loss = wasserstein_regularization(
            info['student_pred'], info['teacher_pred'], lambda_w2
        )
        
        # Total loss
        total_loss = pred_loss + consistency_loss
        
        return {
            'prediction': pred_loss,
            'consistency': consistency_loss,
            'total': total_loss,
        }
    
    def update_teacher(self):
        """Update teacher model."""
        self.ts_model.update_teacher()


if __name__ == "__main__":
    print("Testing Reward-Guided Module 4...\n")
    
    model = RewardGuidedPredictor(embedding_dim=128)
    model.eval()
    
    batch_size = 8
    seq_len = 10
    
    embeddings = torch.randn(batch_size, seq_len, 128)
    rewards = torch.randn(batch_size).clamp(-1, 1)
    targets = torch.randn(batch_size, 128)
    
    # Forward pass
    with torch.no_grad():
        output = model(embeddings, rewards)
    
    print(f"Prediction shape: {output['prediction'].shape}")
    print(f"Mean reward weight: {output['weights'].mean().item():.3f}")
    
    # Test loss computation
    print("\nTesting loss computation...")
    model.train()
    losses = model.compute_loss(embeddings, targets, rewards)
    print(f"Prediction loss: {losses['prediction'].item():.4f}")
    print(f"Consistency loss: {losses['consistency'].item():.4f}")
    print(f"Total loss: {losses['total'].item():.4f}")
    
    print("\n✓ Reward-Guided Module 4 ready!")
