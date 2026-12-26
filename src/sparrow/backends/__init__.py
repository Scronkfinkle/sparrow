# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Optional high-throughput generation backends (native vLLM and isolated subprocess vLLM)."""

from sparrow.backends.vllm_backend import (
    GenerationBackend,
    NativeVLLMBackend,
    RemoteVLLMBackend,
    SubprocessVLLMBackend,
    create_backend,
    vllm_available,
)

__all__ = [
    "GenerationBackend",
    "NativeVLLMBackend",
    "RemoteVLLMBackend",
    "SubprocessVLLMBackend",
    "create_backend",
    "vllm_available",
]
