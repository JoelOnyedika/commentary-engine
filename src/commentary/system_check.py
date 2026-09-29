"""`commentary doctor`: check the setup WITHOUT loading any model (so it is fast and safe on 8 GB)."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from commentary.config import AppConfig
from commentary.errors import ConfigError, ToolError
from commentary.media.tools import run_tool

Level = Literal["ok", "info", "warn", "fail"]
GB = 1e9


@dataclass(frozen=True)
class CheckResult:
    name: str
    level: Level
    detail: str


def memory_info() -> tuple[int | None, int | None]:
    """(total, available) physical RAM in bytes, where the OS lets us see it."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            vals = {}
            for line in meminfo.read_text().splitlines():
                key, _, rest = line.partition(":")
                vals[key] = int(rest.split()[0]) * 1024
            return vals.get("MemTotal"), vals.get("MemAvailable")
        if sys.platform == "darwin":
            return int(run_tool(["sysctl", "-n", "hw.memsize"]).stdout.strip()), None
    except Exception:
        pass
    return None, None


def config_overrides(config: AppConfig) -> list[str]:
    """Settings in `analysis:` and `commentary:` that differ from the built-in defaults. A config copied from an older example
    can silently make the commentator stricter than the code intends, so `doctor` shows them."""
    defaults = AppConfig()
    out: list[str] = []
    for section in ("analysis", "commentary"):
        mine, base = getattr(config, section), getattr(defaults, section)
        for name in type(mine).model_fields:
            if name in ("persona", "reaction_sounds"):
                continue
            if getattr(mine, name) != getattr(base, name):
                out.append(f"{section}.{name} = {getattr(mine, name)!r} (built-in default {getattr(base, name)!r})")
    return out


def run_checks(config: AppConfig) -> list[CheckResult]:
    out: list[CheckResult] = []
    add = lambda n, lvl, d: out.append(CheckResult(n, lvl, d))

    v = sys.version_info
    add("python", "ok" if v >= (3, 10) else "fail", f"{v.major}.{v.minor}.{v.micro}" + ("" if v >= (3, 10) else " (need 3.10+)"))

    for tool in (config.tools.ffmpeg, config.tools.ffprobe):
        try:
            first = run_tool([tool, "-version"]).stdout.splitlines()[0]
            add(tool, "ok", first)
        except ToolError as exc:
            add(tool, "fail", str(exc).splitlines()[0])
    try:
        enc = run_tool([config.tools.ffmpeg, "-hide_banner", "-encoders"]).stdout
        add("libx264", "ok" if "libx264" in enc else "fail", "H.264 encoder available" if "libx264" in enc else "this FFmpeg build has no libx264")
    except ToolError:
        pass

    for module, hint in (("faster_whisper", "pip install faster-whisper"),
                         ("llama_cpp", "pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"),
                         ("pocket_tts", "pip install pocket-tts")):
        found = importlib.util.find_spec(module) is not None
        add(module, "ok" if found else "fail", "installed" if found else f"missing: {hint}")

    total, avail = memory_info()
    if total:
        add("memory", "info", f"{total / GB:.1f} GB total" + (f", {avail / GB:.1f} GB free right now" if avail else ""))

    try:
        model = config.llm_model_path()
        if not model.is_file():
            add("llm model", "fail", f"file not found: {model}")
        else:
            size = model.stat().st_size
            add("llm model", "ok", f"{model.name}, {size / GB:.1f} GB")
            if total and size > 0.6 * total:
                add("llm memory", "warn", f"the model is {size / total:.0%} of your RAM; close other programs before running, "
                                          f"and keep llm.n_ctx at {config.llm.n_ctx} or lower")
            elif avail and size > 0.85 * avail:
                add("llm memory", "warn", f"only {avail / GB:.1f} GB is free right now; close other programs before running")
    except ConfigError as exc:
        add("llm model", "fail", str(exc))

    wm = Path(config.transcription.model).expanduser()
    if wm.exists():
        add("whisper model", "ok", f"local folder {wm}")
    else:
        add("whisper model", "info", f"'{config.transcription.model}' will be downloaded from Hugging Face on first use (needs internet)")

    voice = config.tts.voice
    if voice.lower().endswith((".wav", ".safetensors", ".flac", ".mp3")) or "/" in voice or "\\" in voice:
        if "://" not in voice:
            vp = config.resolve_path(voice)
            add("tts voice", "ok" if vp.is_file() else "fail", str(vp) if vp.is_file() else f"file not found: {vp}")
    else:
        add("tts voice", "info", f"built-in voice '{voice}' (downloaded on first use)")

    for intent, path in config.sound_effect_paths().items():
        if not path.is_file():
            add(f"sound '{intent.value}'", "warn", f"configured but missing: {path}")

    overrides = config_overrides(config)
    if overrides:
        add("config overrides", "info", f"{len(overrides)} setting(s) differ from the defaults; if you copied an old example they may make the "
                                       "commentator stricter than intended (delete a line to get the default back):")
        for line in overrides:
            add("  override", "info", line)
    if config.commentary.persona:
        add("persona", "info", "a custom persona replaces the built-in engineer co-host")
    return out
