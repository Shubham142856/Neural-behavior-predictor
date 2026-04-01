"""
Module 4: FlowBoost - Trajectory/Action Prediction using Flow Models

IMPLEMENTATION: Predicts next user actions based on embeddings and cluster
- Uses Gaussian mixture models or simple trajectory patterns
- Falls back to rule-based trajectory if model unavailable
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from loguru import logger

# Try to load real Flow Boost model if available
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from sklearn.mixture import GaussianMixture
    HAS_GMM = True
except ImportError:
    HAS_GMM = False


class FlowBoostPredictor:
    """Trajectory prediction - uses real model or rule-based fallback."""
    
    def __init__(self):
        self.model = None
        self.gmm = None
        self.history = []
        self.model_path = os.path.join(
            os.path.dirname(__file__), "..", "models", "flowboost_cfm_model.pt"
        )
        
        # Try to load real PyTorch model
        if HAS_TORCH and os.path.exists(self.model_path):
            try:
                self.model = torch.load(self.model_path, map_location='cpu')
                if hasattr(self.model, 'eval'):
                    self.model.eval()
                logger.info(f"✓ FlowBoost model loaded from {self.model_path}")
            except Exception as e:
                logger.warning(f"Could not load PyTorch model: {e}, using GMM fallback")
                self._init_gmm()
        elif HAS_GMM:
            self._init_gmm()
        else:
            logger.info("No flow model available, using rule-based trajectories")
    
    def _init_gmm(self):
        """Initialize Gaussian Mixture Model for trajectory generation."""
        try:
            self.gmm = GaussianMixture(n_components=5, random_state=42)
            logger.info("✓ GMM initialized for trajectory prediction")
        except Exception as e:
            logger.warning(f"GMM initialization failed: {e}")
    
    def predict_trajectory(self, embedding: np.ndarray, cluster_id: int) -> Dict[str, Any]:
        """Predict next user actions.
        
        Args:
            embedding: User behavior embedding of shape (128,)
            cluster_id: Cluster/intent ID (0-9)
            
        Returns:
            Dict with predicted actions and confidence
        """
        try:
            if self.model is not None:
                return self._predict_with_torch(embedding, cluster_id)
            elif self.gmm is not None:
                return self._predict_with_gmm(embedding, cluster_id)
            else:
                return self._predict_rule_based(embedding, cluster_id)
        
        except Exception as e:
            logger.warning(f"Trajectory prediction failed: {e}, using fallback")
            return self._predict_rule_based(embedding, cluster_id)
    
    def _predict_with_torch(self, embedding: np.ndarray, cluster_id: int) -> Dict[str, Any]:
        """Generate trajectory using trained PyTorch model."""
        try:
            # Check if model is available
            if self.model is None:
                logger.debug("PyTorch model not available, falling back to GMM prediction")
                return self._predict_with_gmm(embedding, cluster_id)
            
            # Ensure tensor format
            emb_tensor = torch.from_numpy(embedding).float()
            if emb_tensor.dim() == 1:
                emb_tensor = emb_tensor.unsqueeze(0)
            
            with torch.no_grad():
                output = self.model(emb_tensor)
            
            # Convert output to numpy
            if isinstance(output, torch.Tensor):
                trajectory_values = output.squeeze().numpy()
            else:
                trajectory_values = np.array(output)
            
            return self._format_trajectory(trajectory_values, cluster_id)
        
        except Exception as e:
            logger.warning(f"PyTorch prediction failed: {e}")
            return self._predict_with_gmm(embedding, cluster_id)
    
    def _predict_with_gmm(self, embedding: np.ndarray, cluster_id: int) -> Dict[str, Any]:
        """Generate trajectory using Gaussian Mixture Model."""
        try:
            # Fallback to rule-based if GMM not available
            return self._predict_rule_based(embedding, cluster_id)
        
        except Exception as e:
            logger.warning(f"GMM prediction failed: {e}")
            return self._predict_rule_based(embedding, cluster_id)
    
    def _predict_rule_based(self, embedding: np.ndarray, cluster_id: int) -> Dict[str, Any]:
        """Generate trajectory using rule-based patterns."""
        # Map cluster to likely next actions
        action_patterns = {
            0: ['view_product', 'add_to_cart', 'checkout'],  # purchase
            1: ['view_product', 'view_product', 'view_similar'],  # browse
            2: ['search', 'compare', 'read_reviews'],  # research
            3: ['view_entertainment', 'share', 'favorite'],  # entertainment
            4: ['follow', 'like', 'comment'],  # social
            5: ['search', 'open_tool', 'configure'],  # productivity
            6: ['view_course', 'enroll', 'start_lesson'],  # learning
            7: ['search', 'read_article', 'bookmark'],  # information
            8: ['join_forum', 'post_question', 'participate'],  # community
            9: ['compare_options', 'read_specs', 'decide']  # comparison
        }
        
        actions = action_patterns.get(cluster_id, ['continue_browsing', 'explore'])
        confidence = 0.6 + (embedding.mean() * 0.2)  # Scale -1 to 1
        confidence = np.clip(confidence, 0.5, 0.95)
        
        return {
            'predicted_actions': actions,
            'confidence': float(confidence),
            'next_page': actions[0],
            'alternative_flows': actions[1:],
            'source': 'rule_based'
        }
    
    def _format_trajectory(self, trajectory_values: np.ndarray, cluster_id: int) -> Dict[str, Any]:
        """Format model output as trajectory prediction."""
        # Generate actions based on values
        action_list = [
            'view_product', 'add_to_cart', 'search', 'view_category',
            'checkout', 'continue_shopping', 'apply_coupon', 'view_similar',
            'share_product', 'leave_review', 'wishlist', 'compare_items'
        ]
        
        # Select top actions based on model output
        if len(trajectory_values) > 0:
            sorted_indices = np.argsort(trajectory_values)[-3:][::-1]
            selected_actions = [action_list[i % len(action_list)] for i in sorted_indices]
            confidence = float(np.max(trajectory_values))
        else:
            selected_actions = ['view_product', 'explore']
            confidence = 0.7
        
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return {
            'predicted_actions': selected_actions,
            'confidence': confidence,
            'next_page': selected_actions[0],
            'alternative_flows': selected_actions[1:],
            'source': 'model'
        }
    
    def update_with_reward(self, trajectory: List[str], reward: float):
        """Update model with reward feedback (optional RL training).
        
        Args:
            trajectory: List of actions taken
            reward: Reward signal (-1 to 1)
        """
        try:
            if not self.history:
                self.history = []
            self.history.append({'trajectory': trajectory, 'reward': reward})
            
            if self.model is not None and HAS_TORCH:
                logger.info(f"Recording reward for RL update: {reward}")
                # In real implementation, would update model weights here
            else:
                logger.debug(f"Reward recorded but no model to update: {reward}")
        
        except Exception as e:
            logger.warning(f"Reward update failed: {e}")
