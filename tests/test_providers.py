"""Adapters tested against fake vendor modules.

The kwargs each adapter passes are checked against the REAL signatures, which were read from the
installed/downloaded packages: faster-whisper 1.2.1, llama-cpp-python 0.3.35 (GitHub source), pocket-tts 3.1.0.
"""
from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from commentary.config import AppConfig, LLMConfig, TranscriptionConfig, TTSConfig
from commentary.errors import ProviderError
from commentary.providers.factory import _voice_arg
from commentary.providers.llama_provider import LlamaCppProvider
from commentary.providers.pocket_provider import PocketTTSProvider
from commentary.providers.whisper_provider import FasterWhisperProvider

WHISPER_INIT = {"model_size_or_path", "device", "device_index", "compute_type", "cpu_threads", "num_workers", "download_root", "local_files_only"}
LLAMA_INIT = {"model_path", "n_gpu_layers", "use_mmap", "use_mlock", "seed", "n_ctx", "n_batch", "n_threads", "verbose"}
LLAMA_CHAT = {"messages", "temperature", "seed", "response_format", "max_tokens"}


def install(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


# ---------------------------------------------------------------- faster-whisper
def test_whisper_adapter_maps_options_and_converts_words(monkeypatch):
    seen = {}

    class W:
        def __init__(self, start, end, word, probability):
            self.start, self.end, self.word, self.probability = start, end, word, probability

    class Seg:
        def __init__(self, start, end, text, words):
            self.start, self.end, self.text, self.words = start, end, text, words

    class Model:
        def __init__(self, name, **kw):
            seen["init"] = (name, kw)

        def transcribe(self, audio, **kw):
            seen["transcribe"] = (audio, kw)
            segs = iter([Seg(0.5, 2.0, " Hello there.", [W(0.5, 1.0, " Hello", 0.9), W(1.1, 2.0, " there.", 0.8)])])
            return segs, types.SimpleNamespace(language="en", duration=10.0)

    install(monkeypatch, "faster_whisper", WhisperModel=Model)
    p = FasterWhisperProvider(TranscriptionConfig(model="small", compute_type="int8", beam_size=1, cpu_threads=2, language="en"))
    tr = p.transcribe(Path("/x/a.wav"))
    name, kw = seen["init"]
    assert name == "small" and set(kw) <= WHISPER_INIT and kw["compute_type"] == "int8" and kw["cpu_threads"] == 2
    _, tkw = seen["transcribe"]
    assert tkw["word_timestamps"] is True and tkw["language"] == "en" and tkw["vad_filter"] is True
    assert tr.language == "en" and tr.duration == 10.0 and tr.segments[0].text == "Hello there."
    assert [w.word for w in tr.segments[0].words] == [" Hello", " there."] and tr.segments[0].words[1].end == 2.0


def test_whisper_missing_package_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ProviderError, match="pip install faster-whisper"):
        FasterWhisperProvider(TranscriptionConfig()).transcribe(Path("a.wav"))


def test_whisper_download_failure_is_explained(monkeypatch):
    class Boom:
        def __init__(self, *a, **k):
            raise OSError("network unreachable")
    install(monkeypatch, "faster_whisper", WhisperModel=Boom)
    with pytest.raises(ProviderError, match="Hugging Face"):
        FasterWhisperProvider(TranscriptionConfig()).transcribe(Path("a.wav"))


def test_whisper_real_signature_contract():
    fw = pytest.importorskip("faster_whisper")
    init = set(inspect.signature(fw.WhisperModel.__init__).parameters)
    tr = set(inspect.signature(fw.WhisperModel.transcribe).parameters)
    assert {"device", "compute_type", "cpu_threads"} <= init
    assert {"language", "beam_size", "word_timestamps", "vad_filter", "condition_on_previous_text"} <= tr


# ---------------------------------------------------------------- llama.cpp
def fake_llama(monkeypatch, reply=None, error=None):
    seen = {}

    class Llama:
        def __init__(self, **kw):
            seen["init"] = kw

        def create_chat_completion(self, **kw):
            seen["chat"] = kw
            if error:
                raise error
            return reply or {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]}

    install(monkeypatch, "llama_cpp", Llama=Llama)
    return seen


def model_file(tmp_path):
    f = tmp_path / "qwen.gguf"
    f.write_bytes(b"GGUF" + b"0" * 100)
    return f


def test_llama_adapter_uses_verified_arguments_and_a_schema(monkeypatch, tmp_path):
    seen = fake_llama(monkeypatch)
    p = LlamaCppProvider(LLMConfig(n_ctx=4096, n_batch=256, n_threads=3, seed=11), model_file(tmp_path))
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    out = p.generate([{"role": "user", "content": "hi"}], schema=schema, max_tokens=99, temperature=0.2)
    assert out == '{"ok": true}'
    assert set(seen["init"]) <= LLAMA_INIT and seen["init"]["n_ctx"] == 4096 and seen["init"]["n_gpu_layers"] == 0
    assert seen["init"]["n_threads"] == 3 and seen["init"]["use_mlock"] is False and seen["init"]["use_mmap"] is True
    assert set(seen["chat"]) <= LLAMA_CHAT
    assert seen["chat"]["response_format"] == {"type": "json_object", "schema": schema} and seen["chat"]["max_tokens"] == 99


def test_llama_context_overflow_points_at_the_fix(monkeypatch, tmp_path):
    fake_llama(monkeypatch, error=ValueError("Requested tokens (5000) exceed context window of 4096"))
    p = LlamaCppProvider(LLMConfig(), model_file(tmp_path))
    with pytest.raises(ProviderError, match="n_ctx"):
        p.generate([{"role": "user", "content": "x"}], schema={}, max_tokens=10, temperature=0)


def test_llama_missing_file_and_missing_package(monkeypatch, tmp_path):
    with pytest.raises(ProviderError, match="not found"):
        LlamaCppProvider(LLMConfig(), tmp_path / "nope.gguf").generate([], schema={}, max_tokens=1, temperature=0)
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(ProviderError, match="whl/cpu"):
        LlamaCppProvider(LLMConfig(), model_file(tmp_path)).generate([], schema={}, max_tokens=1, temperature=0)


def test_llama_fingerprint_changes_when_the_model_file_changes(tmp_path):
    f = model_file(tmp_path)
    p = LlamaCppProvider(LLMConfig(), f)
    before = p.fingerprint
    f.write_bytes(b"GGUF" + b"1" * 5000)
    assert p.fingerprint != before


def test_model_path_supports_relative_and_absolute(tmp_path):
    (tmp_path / "models").mkdir()
    f = tmp_path / "c.yaml"
    f.write_text("llm:\n  model_path: ./models/m.gguf\n", encoding="utf-8")
    from commentary.config import load_config
    assert load_config(f).llm_model_path() == (tmp_path / "models" / "m.gguf").resolve()
    absolute = AppConfig.model_validate({"llm": {"model_path": str(tmp_path / "x" / "abs.gguf")}})
    assert absolute.llm_model_path() == tmp_path / "x" / "abs.gguf"
    from commentary.errors import ConfigError
    with pytest.raises(ConfigError, match="llm.model_path"):
        AppConfig().llm_model_path()


# ---------------------------------------------------------------- pocket tts
class _Tensor:
    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def test_pocket_adapter_loads_once_reuses_the_voice_and_measures_the_audio(monkeypatch, tmp_path):
    calls = {"load": 0, "voice": [], "gen": []}

    class Model:
        sample_rate = 24000

        @classmethod
        def load_model(cls, language=None):
            calls["load"] += 1
            return cls()

        def get_state_for_audio_prompt(self, voice):
            calls["voice"].append(voice)
            return "STATE"

        def generate_audio(self, state, text):
            calls["gen"].append((state, text))
            return _Tensor(np.full((1, 36000), 0.1, dtype="float32"))     # 1.5 s at 24 kHz

    install(monkeypatch, "pocket_tts", TTSModel=Model)
    p = PocketTTSProvider(TTSConfig(), "alba")
    r1 = p.synthesize("Hello there.", tmp_path / "a.wav")
    r2 = p.synthesize("Second line.", tmp_path / "b.wav")
    assert calls["load"] == 1 and calls["voice"] == ["alba"] and [c[0] for c in calls["gen"]] == ["STATE", "STATE"]
    assert r1.duration == pytest.approx(1.5) and r1.sample_rate == 24000 and r1.path.is_file() and r2.path.is_file()
    from commentary.media.probe import probe_audio
    if __import__("shutil").which("ffprobe"):
        assert probe_audio(tmp_path / "a.wav").duration == pytest.approx(1.5, abs=0.01)
    assert not list(tmp_path.glob("*.partial*"))


def test_pocket_errors_are_wrapped_and_missing_package_explained(monkeypatch, tmp_path):
    class Model:
        sample_rate = 24000

        @classmethod
        def load_model(cls, language=None):
            return cls()

        def get_state_for_audio_prompt(self, voice):
            return "S"

        def generate_audio(self, state, text):
            raise ValueError("text_to_generate is empty")

    install(monkeypatch, "pocket_tts", TTSModel=Model)
    with pytest.raises(ProviderError, match="Pocket TTS failed"):
        PocketTTSProvider(TTSConfig(), "alba").synthesize("x", tmp_path / "a.wav")
    monkeypatch.setitem(sys.modules, "pocket_tts", None)
    with pytest.raises(ProviderError, match="pip install pocket-tts"):
        PocketTTSProvider(TTSConfig(), "alba").synthesize("x", tmp_path / "a.wav")


def test_voice_argument_is_a_name_url_or_an_absolute_path(tmp_path):
    def cfg(voice):
        c = AppConfig.model_validate({"tts": {"voice": voice}})
        c._base_dir = tmp_path
        return c
    assert _voice_arg(cfg("alba")) == "alba"
    assert _voice_arg(cfg("hf://kyutai/tts-voices/alba-mackenna/casual.wav")) == "hf://kyutai/tts-voices/alba-mackenna/casual.wav"
    assert _voice_arg(cfg("voices/me.wav")) == tmp_path / "voices" / "me.wav"


def test_a_native_crash_after_a_rejected_grammar_is_explained(monkeypatch, tmp_path):
    fake_llama(monkeypatch, error=OSError("exception: access violation reading 0x0000000000000000"))
    p = LlamaCppProvider(LLMConfig(), model_file(tmp_path))
    with pytest.raises(ProviderError, match="rejected the JSON grammar"):
        p.generate([{"role": "user", "content": "x"}], schema={}, max_tokens=10, temperature=0)
