import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from core.orchestrator_v2 import AgentOrchestratorV2
from loguru import logger

@pytest.fixture
def orchestrator():
    return AgentOrchestratorV2(num_clusters=10)

class TestModule5:
    def test_persona_synthesis(self, orchestrator):
        persona = orchestrator.dynamic_persona_synthesis.synthesize_persona(0, {"mean": 0.7}, 100)
        assert isinstance(persona, dict)
        logger.info("Persona created")
    
    def test_persona_caching(self, orchestrator):
        p1 = orchestrator.dynamic_persona_synthesis.synthesize_persona(1, {"mean": 0.5}, 50)
        p2 = orchestrator.dynamic_persona_synthesis.synthesize_persona(1, {"mean": 0.5}, 50)
        assert p1 == p2
        logger.info("Cached")
