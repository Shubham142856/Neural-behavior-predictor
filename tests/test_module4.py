import pytest
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.trajectory_v2 import RewardGuidedPredictor
from loguru import logger

@pytest.fixture
def predictor():
    return RewardGuidedPredictor(sequence_dim=128)

class TestModule4:
    def test_forward_shape(self, predictor):
        embeddings = torch.randn(4, 128)
        with torch.no_grad():
            pred, weights = predictor(embeddings)
        assert pred.shape == (4, 128)
        logger.info(f"Shape: {pred.shape}")
    
    def test_weight_bounds(self, predictor):
        embeddings = torch.randn(10, 128)
        rewards = torch.randn(10, 1)
        _, weights = predictor(embeddings, rewards)
        assert weights.min() >= 0.01 and weights.max() <= 1.0
        logger.info(f"Bounds: [{weights.min():.4f}, {weights.max():.4f}]")
