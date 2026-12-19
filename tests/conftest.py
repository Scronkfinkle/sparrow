# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Test setup: CPU only (a long GPU job may be running) unless ``--gpu`` is given; tiny model fixtures."""

import os
import sys

GPU = "--gpu" in sys.argv
if not GPU:  # before anything imports torch: stage1/fold pick cuda when it is visible
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from tiny import make_tiny_model


def pytest_addoption(parser):
    parser.addoption("--gpu", action="store_true", default=False,
                     help="also run the @pytest.mark.gpu tests (real models on the GPU)")


def pytest_configure(config):
    if config.getoption("--gpu") and config.option.markexpr.replace('"', "'") == "not gpu":
        config.option.markexpr = ""  # drop the default `-m 'not gpu'` of pyproject's addopts


@pytest.fixture(scope="session")
def tiny_qwen3(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("models"), "qwen3")


@pytest.fixture(scope="session")
def tiny_gemma3(tmp_path_factory):
    return make_tiny_model(tmp_path_factory.mktemp("models"), "gemma3")
