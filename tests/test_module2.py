import pytest
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from modules.beha2vec.hybrid_encoder_v2 import HybridBeha2Vec
from loguru import logger

@pytest.fixture
def encoder():
    return HybridBeha2Vec(vocab_size=100, embedding_dim=128)

class TestModule2:
    def test_forward_shape(self, encoder):
        token_ids = torch.randint(0, 100, (4, 10))
        with torch.no_grad():
            embedding, info = encoder(token_ids)
        assert embedding.shape == (4, 128)
        logger.info(f"Shape: {embedding.shape}")
    
    def test_gamma_bounds(self, encoder):
        token_ids = torch.randint(0, 100, (3, 8))
        with torch.no_grad():
            _, info = encoder(token_ids)
        gamma = info["fusion"]["gamma"].item()
        assert 0 < gamma < 1
        logger.info(f"Gamma: {gamma:.4f}")
