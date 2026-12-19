import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from tiny import make_tiny_model  # noqa: E402


@pytest.fixture(scope="session")
def tiny_qwen3(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("models"), "qwen3")


@pytest.fixture(scope="session")
def tiny_gemma3(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("models"), "gemma3")
