"""
Module 2: Beha2Vec - Real Behavioral Embedding Generation

REAL IMPLEMENTATION:
- Uses transformer-based behavioral embeddings
- Model: models/beha2vec_state.json
- Falls back to feature-based embeddings if model not available
"""

import sys
import json
from pathlib import Path
import numpy as np
from typing import List, Dict, Any
from loguru import logger

# Try to import real beha2vec components
try:
    project_root = Path(__file__).parent.parent
    beha2vec_path = project_root / "modules" / "beha2vec"
    sys.path.insert(0, str(beha2vec_path))
    from scripts.user_behavior_transformer import UserBehaviorTransformer
    HAS_TRANSFORMER = True
except (ImportError, ModuleNotFoundError):
    HAS_TRANSFORMER = False
    UserBehaviorTransformer = None


class BehaEmbedder:
    """Behavioral Embedder - uses real model or feature-based fallback."""
    
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.model = None
        self.use_feature_based = False
        self.vocab_map = {}
        
        # Try to load real transformer model
        project_root = Path(__file__).parent.parent
        model_path = project_root / "models" / "beha2vec_state.json"
        
        if HAS_TRANSFORMER and model_path.exists():
            try:
                self._load_transformer_model(model_path)
                logger.info(f"✓ Transformer model loaded from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load transformer model, using feature-based embeddings: {e}")
                self.use_feature_based = True
        else:
            logger.info("Using feature-based embeddings (transformer model not available)")
            self.use_feature_based = True
    
    def _load_transformer_model(self, model_path: Path):
        """Load transformer model from JSON state file."""
        try:
            import torch
            
            # Check if transformer class is available
            if not HAS_TRANSFORMER or UserBehaviorTransformer is None:
                logger.warning("UserBehaviorTransformer not available, using feature-based embeddings")
                self.model = None
                self.use_feature_based = True
                return
            
            with open(model_path) as f:
                state_data = json.load(f)
            
            # Create model with saved config
            config = state_data.get('config', {})
            self.model = UserBehaviorTransformer(
                url_vocab_size=config.get('url_vocab_size', 1000),
                embedding_dim=config.get('embedding_dim', self.embedding_dim),
                n_heads=config.get('n_heads', 4),
                n_layers=config.get('n_layers', 2),
            )
            
            # Load state dict if available
            if 'state_dict' in state_data:
                # Convert string keys to proper format if needed
                state_dict = state_data['state_dict']
                self.model.load_state_dict(state_dict)
            
            self.vocab_map = state_data.get('vocab_map', {})
            self.model.eval()
            logger.info("Transformer model loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load transformer model: {e}")
            self.model = None
            self.use_feature_based = True
    
    def encode(self, events: List[Dict[str, Any]]) -> np.ndarray:
        """
        Encode user behavior to embedding.
        
        Args:
            events: List of user behavior events or event dict
            
        Returns:
            Embedding array of shape (embedding_dim,)
        """
        if isinstance(events, dict):
            # If single event dict passed, treat as single event
            events = [events]
        
        if not events:
            return np.random.randn(self.embedding_dim).astype(np.float32)
        
        if self.use_feature_based:
            return self._feature_based_embedding(events)
        else:
            try:
                return self._transformer_embedding(events)
            except Exception as e:
                logger.warning(f"Transformer embedding failed: {e}, falling back to features")
                return self._feature_based_embedding(events)
    
    def _feature_based_embedding(self, events: List[Dict[str, Any]]) -> np.ndarray:
        """Generate embedding from URL and event features."""
        embedding = np.zeros(self.embedding_dim, dtype=np.float32)
        
        urls = []
        event_types = []
        for event in events:
            if isinstance(event, dict):
                urls.append(event.get('url', event.get('page_location', '')))
                event_types.append(event.get('event_name', 'page_view'))
            else:
                urls.append(str(event))
        
        # Hash URLs to indices
        url_indices = []
        for url in urls:
            url_hash = hash(url) % 1000
            url_indices.append(url_hash / 1000.0)
        
        # Event type features
        type_scores = {}
        for et in event_types:
            type_scores[et] = type_scores.get(et, 0) + 1
        
        # Create feature vector
        if url_indices:
            # URL statistical features
            embedding[0:5] = [
                np.mean(url_indices),
                np.std(url_indices) if len(url_indices) > 1 else 0,
                np.min(url_indices),
                np.max(url_indices),
                len(set(urls)) / max(len(urls), 1)
            ]
        
        # Event type features
        if type_scores:
            type_list = sorted(type_scores.items(), key=lambda x: x[1], reverse=True)
            for i, (et, score) in enumerate(type_list[:5]):
                if i < len(embedding) - 5:
                    embedding[5 + i] = score / len(events)
        
        # Sequence length and diversity
        embedding[10:15] = [
            len(events) / 100.0,
            len(set(event_types)) / max(len(event_types), 1),
            len(urls) / 100.0,
            len(set(urls)) / max(len(urls), 1),
            0.5
        ]
        
        # Fill remaining with small random values
        if self.embedding_dim > 15:
            embedding[15:] = np.random.randn(self.embedding_dim - 15).astype(np.float32) * 0.1
        
        return embedding / (np.linalg.norm(embedding) + 1e-8)
    
    def _transformer_embedding(self, events: List[Dict[str, Any]]) -> np.ndarray:
        """Generate embedding using transformer model."""
        try:
            import torch
            
            # Check if model is available
            if self.model is None:
                logger.debug("Transformer model not available, falling back to feature-based embedding")
                return self._feature_based_embedding(events)
            
            # Convert events to URL sequence
            urls = []
            for event in events:
                if isinstance(event, dict):
                    url = event.get('url', event.get('page_location', ''))
                else:
                    url = str(event)
                urls.append(url)
            
            # Hash URLs to vocabulary indices
            url_indices = []
            for url in urls:
                idx = hash(url) % 1000
                url_indices.append(idx)
            
            # Create tensor
            url_tensor = torch.tensor(url_indices[:512], dtype=torch.long).unsqueeze(0)
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.model(url_tensor)
            
            return embedding.squeeze().numpy().astype(np.float32)
        except Exception as e:
            logger.warning(f"Transformer embedding failed: {e}")
            return self._feature_based_embedding(events)
