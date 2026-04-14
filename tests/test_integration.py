import pytest
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from shared.preprocessing.augmentation import DifferentiatedAugmentation
from modules.beha2vec.hybrid_encoder_v2 import HybridBeha2Vec
from core.clustering_v2 import LearnableClusteringV2
from core.trajectory_v2 import RewardGuidedPredictor
from core.orchestrator_v2 import AgentOrchestratorV2
from loguru import logger

@pytest.fixture
def all_modules():
    return {
        "m1": DifferentiatedAugmentation(threshold=5),
        "m2": HybridBeha2Vec(vocab_size=100, embedding_dim=128),
        "m3": LearnableClusteringV2(embedding_dim=128, n_clusters=10),
        "m4": RewardGuidedPredictor(sequence_dim=128),
        "m5": AgentOrchestratorV2(num_clusters=10),
    }

class TestFullPipeline:
    def test_end_to_end(self, all_modules):
        logger.info("Full Pipeline E2E")
        events = [{"action": "search"}, {"action": "view"}]
        augmented = all_modules["m1"].augment(events)
        tokens = torch.randint(0, 100, (1, len(augmented)))
        with torch.no_grad():
            emb, _ = all_modules["m2"](tokens)
            cluster = all_modules["m3"](emb)
            pred, weight = all_modules["m4"](emb)
        persona = all_modules["m5"].dynamic_persona_synthesis.synthesize_persona(int(cluster.item()), {}, len(events))
        logger.info("Pipeline complete")
