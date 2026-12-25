# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Standalone vLLM offline batch generation worker (invoked via ``python -m sparrow.backends.vllm_worker``).

Reads pre-tokenized ``prompt_token_ids`` from a JSON job spec and writes exact generated
output token IDs back to JSON, preserving 100% tokenizer/chat-template parity with SPARROW
while harnessing vLLM's PagedAttention, continuous batching, CUDA graphs, fused MoE kernels,
automatic prefix caching, and optional PEFT LoRA hot-swapping.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [sparrow.vllm_worker] %(message)s")
log = logging.getLogger("sparrow.vllm_worker")


def build_sampling_params(sampling: dict[str, Any], stop_token_ids: list[int] | None = None):
    """Build a ``vllm.SamplingParams`` object from a SPARROW sampling dict."""
    from vllm import SamplingParams

    temp = float(sampling.get("temperature", 0.0))
    kw: dict[str, Any] = {
        "max_tokens": int(sampling["max_tokens"]),
        "temperature": temp,
        "skip_special_tokens": False,
        "detokenize": False,
    }
    if temp > 0:
        kw["top_p"] = float(sampling.get("top_p", 1.0))
        if sampling.get("top_k") is not None:
            kw["top_k"] = int(sampling["top_k"])
        if sampling.get("min_p") is not None and float(sampling["min_p"]) > 0:
            kw["min_p"] = float(sampling["min_p"])
        if sampling.get("seed") is not None:
            kw["seed"] = int(sampling["seed"])
    stops = stop_token_ids if stop_token_ids is not None else sampling.get("stop_token_ids")
    if stops:
        kw["stop_token_ids"] = [int(x) for x in stops]
    return SamplingParams(**kw)


def run_jobs(args: argparse.Namespace) -> None:
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    jobs: list[dict[str, Any]] = json.loads(Path(args.inp).read_text())
    any_lora = any(j.get("lora_dir") for j in jobs)
    max_lora_rank = max((int(j.get("lora_rank", 128)) for j in jobs if j.get("lora_dir")), default=128)

    t_boot = time.time()
    llm_kw: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_mem,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "enforce_eager": args.enforce_eager,
    }
    if args.language_model_only:
        llm_kw["language_model_only"] = True
    if any_lora or args.enable_lora:
        llm_kw["enable_lora"] = True
        llm_kw["max_lora_rank"] = max(128, max_lora_rank)

    log.info("Booting vLLM (%s, tp=%d, max_len=%d, lora=%s)...",
             args.model, args.tp, args.max_model_len, bool(llm_kw.get("enable_lora")))
    try:
        llm = LLM(**llm_kw)
    except Exception as exc:
        if args.language_model_only:
            log.warning("language_model_only failed (%s); retrying without it...", exc)
            llm_kw.pop("language_model_only", None)
            llm = LLM(**llm_kw)
        else:
            raise
    log.info("vLLM ready in %.1fs", time.time() - t_boot)

    lora_req_cls = None
    if any_lora:
        from vllm.lora.request import LoRARequest

        lora_req_cls = LoRARequest

    results: dict[str, list[list[int]]] = {}
    for idx, job in enumerate(jobs):
        name = str(job["name"])
        tok_lists: list[list[int]] = job["prompt_token_ids"]
        sp = build_sampling_params(job["sampling"])
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in tok_lists]
        gen_kw: dict[str, Any] = {"use_tqdm": False}
        if job.get("lora_dir") and lora_req_cls is not None:
            lora_id = int(job.get("lora_id") or (idx + 1))
            gen_kw["lora_request"] = lora_req_cls(f"sparrow_{lora_id}", lora_id, str(job["lora_dir"]))
        t0 = time.time()
        outputs = llm.generate(prompts, sp, **gen_kw)
        out_ids = [list(o.outputs[0].token_ids) for o in outputs]
        n_gen = sum(len(x) for x in out_ids)
        dt = max(0.01, time.time() - t0)
        log.info("Job %-16s: %4d prompts, %7d gen toks in %5.1fs (%6.0f tok/s)",
                 name, len(tok_lists), n_gen, dt, n_gen / dt)
        results[name] = out_ids

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results))
    tmp.replace(out_path)
    log.info("Wrote vLLM outputs to %s (total %.1fs)", out_path, time.time() - t_boot)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SPARROW vLLM offline batch generation worker.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--enable-lora", action="store_true")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run_jobs(parse_args(argv))


if __name__ == "__main__":
    main()
