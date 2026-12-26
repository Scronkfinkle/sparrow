# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Persistent local vLLM HTTP server with in-place BF16 weight-delta hot-patching.

Designed for models whose vLLM implementation does not expose ``SupportsLoRA`` (e.g. Mistral 5
NemoChonk with MXFP4 routed experts + pure-BF16 attention/latent-MoE writers), or when you want
zero-overhead LoRA-merged inference with MTP speculative decoding and CUDA graphs across trials.

Run in the vLLM Python environment (typically on a dedicated GPU):
    python -m sparrow.backends.vllm_patch_server \
        --model /graveyard/nemochonk-95b-preview \
        --tokenizer-mode mistral --config-format mistral --load-format mistral \
        --language-model-only --mtp-tokens 3 --port 8099
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger("sparrow.vllm_patch_server")

_LAYER_PARAM_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+?)\.weight$")
_LORA_KEY_RE = re.compile(r"layers\.(\d+)\.(.+?)\.(lora_[AB])(?:\.[^.]+)?\.weight$")


def _classify_writer(subpath: str) -> str | None:
    if subpath.endswith(("self_attn.o_proj", "self_attn.out_proj", "attention.wo")):
        return "attn"
    if subpath.endswith(("mlp.routed_expert_up_proj", "mlp.fc2_latent_proj", "mlp.down_proj")):
        return "mlp"
    return None


class BF16PatchExtension:
    """vLLM v1 Worker extension: snapshots editable BF16 writers and applies PEFT LoRA deltas in place."""

    def init_bf16_base(self) -> dict[str, Any]:
        model = self.model_runner.model
        writers: dict[tuple[int, str], torch.nn.Parameter] = {}
        bases: dict[tuple[int, str], torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.dtype != torch.bfloat16:
                continue
            m = _LAYER_PARAM_RE.search(name)
            if not m:
                continue
            kind = _classify_writer(m.group(2))
            if kind is None:
                continue
            key = (int(m.group(1)), kind)
            writers[key] = param
            cpu_copy = param.detach().to("cpu", copy=True)
            bases[key] = cpu_copy.pin_memory() if torch.cuda.is_available() else cpu_copy
        self._sparrow_writers = writers
        self._sparrow_bases = bases
        self._sparrow_dirty: set[tuple[int, str]] = set()
        self._sparrow_active_dir: str | None = None
        return {
            "n_writers": len(writers),
            "n_attn": sum(1 for _, k in writers if k == "attn"),
            "n_mlp": sum(1 for _, k in writers if k == "mlp"),
        }

    def apply_lora_dir(self, lora_dir: str | None) -> dict[str, Any]:
        if not hasattr(self, "_sparrow_writers"):
            self.init_bf16_base()
        norm_dir = str(Path(lora_dir).resolve()) if lora_dir else None
        if norm_dir == self._sparrow_active_dir:
            return {"changed": False, "n_patched": len(self._sparrow_dirty)}

        t0 = time.perf_counter()
        # 1. Restore any previously patched writers back to exact base BF16 weights.
        for key in self._sparrow_dirty:
            self._sparrow_writers[key].data.copy_(self._sparrow_bases[key], non_blocking=True)
        self._sparrow_dirty.clear()

        # 2. If an edit is requested, merge its PEFT LoRA deltas into the corresponding BF16 writers.
        n_patched = 0
        if norm_dir is not None:
            from safetensors import safe_open

            lpath = Path(norm_dir)
            cfg = json.loads((lpath / "adapter_config.json").read_text())
            scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
            sf_path = lpath / "adapter_model.safetensors"
            pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    m = _LORA_KEY_RE.search(k)
                    if not m:
                        continue
                    kind = _classify_writer(m.group(2))
                    if kind is None:
                        continue
                    key = (int(m.group(1)), kind)
                    pairs.setdefault(key, {})[m.group(3)] = f.get_tensor(k)

            for key, ab in pairs.items():
                if "lora_A" not in ab or "lora_B" not in ab:
                    continue
                if key not in self._sparrow_writers:
                    raise KeyError(f"vLLM model has no editable BF16 writer for {key}")
                param = self._sparrow_writers[key]
                base = self._sparrow_bases[key]
                A = ab["lora_A"].to(param.device, torch.float32)
                B = ab["lora_B"].to(param.device, torch.float32)
                dW = (B @ A) * scaling
                if tuple(dW.shape) != tuple(param.shape):
                    raise ValueError(f"Shape mismatch for {key}: dW={tuple(dW.shape)} vs param={tuple(param.shape)}")
                if float(dW.abs().max()) == 0.0:
                    continue
                merged = (base.to(param.device, torch.float32) + dW).to(param.dtype)
                param.data.copy_(merged)
                self._sparrow_dirty.add(key)
                n_patched += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._sparrow_active_dir = norm_dir
        return {"changed": True, "n_patched": n_patched, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def _build_sampling_params(sampling: dict[str, Any], stop_token_ids: list[int] | None):
    from vllm import SamplingParams

    temp = float(sampling.get("temperature", 0.0))
    kw: dict[str, Any] = {
        "max_tokens": int(sampling.get("max_tokens", 128)),
        "temperature": temp,
        "skip_special_tokens": False,
    }
    if temp > 0.0:
        if sampling.get("top_p") is not None:
            kw["top_p"] = float(sampling["top_p"])
        if sampling.get("top_k") is not None:
            kw["top_k"] = int(sampling["top_k"])
        if sampling.get("min_p") is not None and float(sampling["min_p"]) > 0.0:
            kw["min_p"] = float(sampling["min_p"])
        if sampling.get("seed") is not None:
            kw["seed"] = int(sampling["seed"])
    if stop_token_ids:
        kw["stop_token_ids"] = [int(x) for x in stop_token_ids]
    return SamplingParams(**kw)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Persistent vLLM HTTP server with in-place BF16 delta patching")
    p.add_argument("--model", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--tokenizer-mode", default=None)
    p.add_argument("--config-format", default=None)
    p.add_argument("--load-format", default=None)
    p.add_argument("--language-model-only", action="store_true")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--mtp-tokens", type=int, default=0)
    args = p.parse_args(argv)

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    kw: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_mem,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "enforce_eager": args.enforce_eager,
        "worker_extension_cls": "sparrow.backends.vllm_patch_server.BF16PatchExtension",
    }
    if args.tokenizer_mode:
        kw["tokenizer_mode"] = args.tokenizer_mode
    if args.config_format:
        kw["config_format"] = args.config_format
    if args.load_format:
        kw["load_format"] = args.load_format
    if args.language_model_only:
        kw["language_model_only"] = True
    if args.mtp_tokens > 0:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.mtp_tokens}

    t0 = time.time()
    llm = LLM(**kw)
    info = llm.collective_rpc("init_bf16_base")[0]
    log.info("vLLM ready in %.1fs: %s", time.time() - t0, info)

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": args.model, **info})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt_ids = req["prompt_token_ids"]
                sampling = req.get("sampling") or {}
                stop_ids = req.get("stop_token_ids")
                lora_dir = req.get("lora_dir")

                with lock:
                    patch_res = llm.collective_rpc("apply_lora_dir", args=(lora_dir,))[0]
                    if patch_res.get("changed"):
                        llm.reset_prefix_cache()
                        log.info(
                            "patched lora_dir=%s -> %d writers in %.1fms",
                            Path(lora_dir).name if lora_dir else "BASE",
                            patch_res["n_patched"],
                            patch_res.get("ms", 0.0),
                        )
                    if not prompt_ids:
                        self._send(200, {"token_ids": []})
                        return
                    sp = _build_sampling_params(sampling, stop_ids)
                    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
                    t_gen = time.perf_counter()
                    outputs = llm.generate(prompts, sp, use_tqdm=False)
                    out_ids = [list(o.outputs[0].token_ids) for o in outputs]
                    dt = time.perf_counter() - t_gen
                    ntok = sum(len(x) for x in out_ids)
                    log.info(
                        "generate n=%d max=%d -> %d tok in %.2fs (%.0f tok/s)",
                        len(prompts),
                        sp.max_tokens,
                        ntok,
                        dt,
                        ntok / max(dt, 1e-6),
                    )
                self._send(200, {"token_ids": out_ids})
            except Exception as exc:
                log.exception("generate failed")
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("listening on http://%s:%d", args.host, args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
