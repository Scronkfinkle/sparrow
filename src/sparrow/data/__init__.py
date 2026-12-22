# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Dataset preparation: fetching public Hugging Face corpora, scrubbing, and reproducing extremes108."""

from .fetch import (
    DATASETS,
    DatasetEntry,
    FetchResult,
    build_extremes108,
    default_data_dir,
    fetch_datasets,
    load_extremes108_manifest,
    scrub_dataframe,
    text_digest,
    verify_data_dir,
)

__all__ = [
    "DATASETS",
    "DatasetEntry",
    "FetchResult",
    "build_extremes108",
    "default_data_dir",
    "fetch_datasets",
    "load_extremes108_manifest",
    "scrub_dataframe",
    "text_digest",
    "verify_data_dir",
]
