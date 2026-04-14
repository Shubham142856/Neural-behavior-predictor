import pytest
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.clustering_v2 import LearnableClusteringV2
from loguru import logger

@pytest.fixture
def clusterer():
    return LearnableClusteringV2(embedding_dim=128, n_clusters=10)

class TestModule3:
    def test_forward_shape(self, clusterer):
        embeddings = torch.randn(8, 128)
        with torch.no_grad():
            assignments = clusterer(embeddings)
        assert assignments.shape == (8,)
        logger.info(f"Shape: {assignments.shape}")
    
    def test_compute_loss(self, clusterer):
        embeddings = torch.randn(8, 128, requires_grad=True)
        loss_dict = clusterer.compute_loss(embeddings)
        assert "total_loss" in loss_dict
        logger.info(f"Loss: {loss_dict['total_loss'].item():.4f}")
