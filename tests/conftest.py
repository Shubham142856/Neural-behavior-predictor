import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

@pytest.fixture(scope="session")
def project_root():
    return Path(__file__).parent.parent
