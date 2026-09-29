"""Local GGUF models through llama-cpp-python (API checked against llama-cpp-python 0.3.35)."""
from __future__ import annotations

import gc
import os
from pathlib import Path

from commentary.config import LLMConfig
from commentary.errors import ProviderError
from commentary.logging_setup import get_logger

_log = get_logger("LLM")


class LlamaCppProvider:
    def __init__(self, cfg: LLMConfig, model_path: Path) -> None:
        self._cfg = cfg
        self._path = model_path
        self._llm = None

    @property
    def fingerprint(self) -> str:
        c = self._cfg
        try:
            st = self._path.stat()
            ident = f"{self._path.name}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            ident = f"{self._path.name}:missing"
        return f"llama-cpp:{ident}:ctx={c.n_ctx}:seed={c.seed}"

    def _load(self):
        if self._llm is not None:
            return self._llm
        if not self._path.is_file():
            raise ProviderError(f"LLM model file not found: {self._path}. Set llm.model_path in the config.")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ProviderError(
                "llama-cpp-python is not installed. Prebuilt CPU wheels: "
                "pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
            ) from exc
        c = self._cfg
        threads = c.n_threads or max(1, (os.cpu_count() or 2) // 2)
        size_gb = self._path.stat().st_size / 1e9
        _log.info("loading %s (%.1f GB) with n_ctx=%d, n_batch=%d, threads=%d", self._path.name, size_gb, c.n_ctx, c.n_batch, threads)
        try:
            self._llm = Llama(
                model_path=str(self._path), n_ctx=c.n_ctx, n_batch=c.n_batch, n_threads=threads,
                n_gpu_layers=c.n_gpu_layers, seed=c.seed, use_mmap=True, use_mlock=False, verbose=False,
            )
        except Exception as exc:
            raise ProviderError(f"could not load the LLM {self._path}: {exc}. Not enough free RAM is the usual cause.") from exc
        return self._llm

    def generate(self, messages: list[dict], *, schema: dict, max_tokens: int, temperature: float) -> str:
        llm = self._load()
        try:
            resp = llm.create_chat_completion(
                messages=messages,
                response_format={"type": "json_object", "schema": schema},
                temperature=temperature, max_tokens=max_tokens, seed=self._cfg.seed,
            )
        except ValueError as exc:
            if "context window" in str(exc):
                raise ProviderError(
                    f"prompt does not fit the model's context window ({exc}). "
                    "Raise llm.n_ctx, or lower analysis.argument_window_chunks / analysis.chunk_max_words so each prompt is shorter."
                ) from exc
            raise ProviderError(f"LLM generation failed: {exc}") from exc
        except Exception as exc:
            hint = ""
            if "access violation" in str(exc).lower():
                hint = (" (a crash like this right after 'error parsing grammar' means llama.cpp rejected the JSON grammar; "
                        "the schema is too complex. Please report it with the lines printed above this error)")
            raise ProviderError(f"LLM generation failed: {exc}{hint}") from exc
        choice = resp["choices"][0]
        if choice.get("finish_reason") == "length":
            _log.warning("reply hit max_tokens (%d) and was cut off", max_tokens)
        return choice["message"].get("content") or ""

    def close(self) -> None:
        self._llm = None
        gc.collect()
