# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Hybrid vLLM generation backends for SPARROW.

Supports two execution modes behind a uniform ``GenerationBackend`` protocol:
  1. ``NativeVLLMBackend``: in-process ``vllm.LLM`` with PEFT LoRA hot-swapping (``enable_lora=True``),
     automatic prefix caching, and optional sleep/wake VRAM sharing.
  2. ``SubprocessVLLMBackend``: invokes ``sparrow.backends.vllm_worker`` in an isolated Python
     environment (``ModelSpec.vllm_python``), eliminating ``transformers`` / ``vllm`` dependency
     conflicts and cleanly releasing GPU memory between forward-pass capture and batch generation.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from sparrow.config import ModelSpec

log = logging.getLogger(__name__)


def vllm_available(vllm_python: str | None = None) -> bool:
    """Return True if vLLM is importable in-process or via an external ``vllm_python`` interpreter."""
    if vllm_python:
        p = Path(os.path.expandvars(vllm_python)).expanduser()
        return p.is_file() and os.access(p, os.X_OK)
    return importlib.util.find_spec("vllm") is not None


@runtime_checkable
class GenerationBackend(Protocol):
    """Token-ID generation interface preserving 100% SPARROW tokenizer/template parity."""

    def generate_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        *,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_token_ids: list[int] | None = None,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
        lora_rank: int = 128,
    ) -> list[list[int]]: ...

    def close(self) -> None: ...


class NativeVLLMBackend:
    """In-process ``vllm.LLM`` engine with lazy boot and LoRA hot-swapping."""

    def __init__(self, spec: ModelSpec, max_lora_rank: int = 128):
        self.spec = spec
        self.max_lora_rank = max(128, int(max_lora_rank))
        self._llm: Any = None
        self._sleeping = False

    def _ensure_engine(self) -> Any:
        if self._llm is not None:
            if self._sleeping and hasattr(self._llm, "wake_up"):
                self._llm.wake_up()
                self._sleeping = False
            return self._llm
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from vllm import LLM

        kw: dict[str, Any] = {
            "model": self.spec.path,
            "tensor_parallel_size": int(self.spec.vllm_tp),
            "dtype": self.spec.dtype,
            "max_model_len": int(self.spec.vllm_max_model_len),
            "max_num_seqs": int(self.spec.vllm_max_num_seqs),
            "gpu_memory_utilization": float(self.spec.vllm_gpu_mem),
            "enable_prefix_caching": True,
            "trust_remote_code": True,
            "enforce_eager": bool(self.spec.vllm_enforce_eager),
        }
        if self.spec.vllm_language_model_only:
            kw["language_model_only"] = True
        if self.spec.vllm_enable_lora:
            kw["enable_lora"] = True
            kw["max_lora_rank"] = self.max_lora_rank
        try:
            self._llm = LLM(**kw)
        except Exception as exc:
            if self.spec.vllm_language_model_only:
                log.warning("vLLM language_model_only failed (%s); retrying without it", exc)
                kw.pop("language_model_only", None)
                self._llm = LLM(**kw)
            else:
                raise
        return self._llm

    def sleep(self, level: int = 1) -> None:
        """Offload vLLM KV cache / weights if supported by the installed vLLM version."""
        if self._llm is not None and not self._sleeping and hasattr(self._llm, "sleep"):
            self._llm.sleep(level=level)
            self._sleeping = True

    def generate_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        *,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_token_ids: list[int] | None = None,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
        lora_rank: int = 128,
    ) -> list[list[int]]:
        if not prompt_token_ids:
            return []
        from vllm.inputs import TokensPrompt

        from sparrow.backends.vllm_worker import build_sampling_params

        llm = self._ensure_engine()
        sp_dict = {**sampling, "max_tokens": int(max_new_tokens)}
        sp = build_sampling_params(sp_dict, stop_token_ids=stop_token_ids)
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_token_ids]
        gen_kw: dict[str, Any] = {"use_tqdm": False}
        if lora_dir is not None:
            if not self.spec.vllm_enable_lora:
                raise RuntimeError("LoRA edit is active but ModelSpec.vllm_enable_lora is False")
            from vllm.lora.request import LoRARequest

            lid = int(lora_id or 1)
            gen_kw["lora_request"] = LoRARequest(f"sparrow_{lid}", lid, str(lora_dir))
        outputs = llm.generate(prompts, sp, **gen_kw)
        return [list(o.outputs[0].token_ids) for o in outputs]

    def close(self) -> None:
        self._llm = None
        self._sleeping = False


class SubprocessVLLMBackend:
    """Isolated-venv vLLM worker communicating via atomic JSON token-ID files."""

    def __init__(self, spec: ModelSpec, python_exe: str | None = None):
        self.spec = spec
        raw = python_exe or spec.vllm_python or sys.executable
        self.python_exe = str(Path(os.path.expandvars(raw)).expanduser())

    def _worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # Ensure the isolated interpreter can import `sparrow.backends.vllm_worker` even without editable install.
        pkg_root = str(Path(__file__).resolve().parents[2])
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{prev}" if prev else pkg_root
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        return env

    def generate_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        *,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_token_ids: list[int] | None = None,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
        lora_rank: int = 128,
    ) -> list[list[int]]:
        if not prompt_token_ids:
            return []
        worker_script = Path(__file__).resolve().with_name("vllm_worker.py")
        with tempfile.TemporaryDirectory(prefix="sparrow_vllm_") as tmp:
            tmp_dir = Path(tmp)
            in_path = tmp_dir / "jobs.json"
            out_path = tmp_dir / "out.json"
            job: dict[str, Any] = {
                "name": "batch",
                "prompt_token_ids": prompt_token_ids,
                "sampling": {
                    **sampling,
                    "max_tokens": int(max_new_tokens),
                    **({"stop_token_ids": [int(x) for x in stop_token_ids]} if stop_token_ids else {}),
                },
            }
            if lora_dir is not None:
                job["lora_dir"] = str(lora_dir)
                job["lora_id"] = int(lora_id or 1)
                job["lora_rank"] = int(lora_rank)
            in_path.write_text(json.dumps([job]))

            cmd = [
                self.python_exe,
                str(worker_script),
                "--model", self.spec.path,
                "--dtype", self.spec.dtype,
                "--tp", str(int(self.spec.vllm_tp)),
                "--max-model-len", str(int(self.spec.vllm_max_model_len)),
                "--max-num-seqs", str(int(self.spec.vllm_max_num_seqs)),
                "--gpu-mem", str(float(self.spec.vllm_gpu_mem)),
                "--in", str(in_path),
                "--out", str(out_path),
            ]
            if self.spec.vllm_language_model_only:
                cmd.append("--language-model-only")
            if self.spec.vllm_enforce_eager:
                cmd.append("--enforce-eager")
            if lora_dir is not None and self.spec.vllm_enable_lora:
                cmd.append("--enable-lora")

            proc = subprocess.run(cmd, check=False, env=self._worker_env(), capture_output=True, text=True)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
                raise RuntimeError(f"vLLM worker exited with code {proc.returncode}:\n{tail}")
            data = json.loads(out_path.read_text())
            return data["batch"]

    def close(self) -> None:
        return None


class RemoteVLLMBackend:
    """HTTP client for a persistent ``sparrow.backends.vllm_patch_server`` process (zero model reloads)."""

    def __init__(self, spec: ModelSpec, url: str | None = None, timeout: float = 1800.0):
        self.spec = spec
        raw = url or getattr(spec, "vllm_url", None)
        if not raw:
            raise ValueError("RemoteVLLMBackend requires ModelSpec.vllm_url")
        self.url = raw.rstrip("/")
        self.timeout = float(timeout)

    def generate_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        *,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_token_ids: list[int] | None = None,
        lora_dir: Path | None = None,
        lora_id: int | None = None,
        lora_rank: int = 128,
    ) -> list[list[int]]:
        if not prompt_token_ids:
            return []
        import urllib.request

        payload: dict[str, Any] = {
            "prompt_token_ids": prompt_token_ids,
            "sampling": {**sampling, "max_tokens": int(max_new_tokens)},
            "stop_token_ids": [int(x) for x in stop_token_ids] if stop_token_ids else None,
            "lora_dir": str(lora_dir) if lora_dir is not None else None,
        }
        req = urllib.request.Request(
            f"{self.url}/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"vLLM patch server error: {data['error']}")
        return data["token_ids"]

    def health(self) -> dict[str, Any]:
        import urllib.request

        with urllib.request.urlopen(f"{self.url}/health", timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def verify_base(self) -> dict[str, Any]:
        import urllib.request

        with urllib.request.urlopen(f"{self.url}/verify_base", timeout=60.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def close(self) -> None:
        return None


def create_backend(spec: ModelSpec) -> GenerationBackend | None:
    """Resolve ``spec.backend`` into a ``GenerationBackend`` (or ``None`` for standard HF PyTorch)."""
    mode = getattr(spec, "backend", "hf")
    if mode == "hf":
        return None
    if mode == "vllm_http":
        return RemoteVLLMBackend(spec)
    if mode == "vllm_subprocess":
        return SubprocessVLLMBackend(spec)
    if mode == "vllm":
        if getattr(spec, "vllm_url", None):
            return RemoteVLLMBackend(spec)
        if spec.vllm_python:
            log.info("ModelSpec.vllm_python set (%s); using isolated SubprocessVLLMBackend", spec.vllm_python)
            return SubprocessVLLMBackend(spec)
        if not vllm_available():
            raise RuntimeError(
                "backend='vllm' requested, but vllm is not importable in this Python environment. "
                "Install `pip install 'sparrow[vllm]'` or set `vllm_python = '/path/to/vllm/bin/python'`."
            )
        return NativeVLLMBackend(spec)
    if mode == "auto":
        if getattr(spec, "vllm_url", None):
            return RemoteVLLMBackend(spec)
        if spec.vllm_python and vllm_available(spec.vllm_python):
            return SubprocessVLLMBackend(spec)
        if vllm_available():
            return NativeVLLMBackend(spec)
        log.info("backend='auto': vllm not found; falling back to PyTorch/transformers backend")
        return None
    raise ValueError(f"unknown generation backend: {mode!r}")


class EphemeralLoraCache:
    """Caches exported PEFT LoRA directories keyed by active edit tensor hash for fast vLLM hot-swap."""

    def __init__(self, max_entries: int = 4) -> None:
        self._root: Path | None = None
        self._entries: dict[str, tuple[Path, int]] = {}
        self._order: list[str] = []
        self._next_id = 1
        self._max_entries = max(1, int(max_entries))

    @staticmethod
    def _base_tmp_dir() -> str | None:
        shm = Path("/dev/shm")
        if shm.is_dir():
            try:
                if shutil.disk_usage(shm).free >= 2 * (1024**3):
                    return str(shm)
            except OSError:
                pass
        return None

    def export(self, adapter: Any, edit_hash: str) -> tuple[Path, int]:
        if edit_hash in self._entries:
            return self._entries[edit_hash]
        if self._root is None:
            self._root = Path(tempfile.mkdtemp(prefix="sparrow_lora_cache_", dir=self._base_tmp_dir()))
        lid = self._next_id
        self._next_id += 1
        out = self._root / f"edit_{lid}_{edit_hash[:12]}"
        out.mkdir(parents=True, exist_ok=True)
        adapter._peft.save_pretrained(str(out))
        self._entries[edit_hash] = (out, lid)
        self._order.append(edit_hash)
        while len(self._order) > self._max_entries:
            old_key = self._order.pop(0)
            old_dir, _ = self._entries.pop(old_key, (None, 0))
            if old_dir is not None and old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
        return out, lid

    def cleanup(self) -> None:
        if self._root is not None and self._root.exists():
            shutil.rmtree(self._root, ignore_errors=True)
        self._root = None
        self._entries.clear()
        self._order.clear()
