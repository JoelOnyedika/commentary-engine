"""Test helpers: synthetic media and measurement (numpy/scipy)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 48000


def write_tone(path: Path, freq: float, seconds: float, amp: float = 0.4, sr: int = SR) -> Path:
    t = np.arange(int(sr * seconds)) / sr
    x = (amp * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    wavfile.write(str(path), sr, np.stack([x, x], axis=1))
    return path


def make_rgb_source(path: Path, *, fps: int = 30, seconds_each: int = 2, with_audio: bool = True, size: str = "640x360") -> Path:
    """red -> green -> blue, ``seconds_each`` seconds apiece, plus a 440 Hz tone (default amplitude 0.125)."""
    total = 3 * seconds_each
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for colour in ("red", "green", "blue"):
        cmd += ["-f", "lavfi", "-i", f"color=c={colour}:s={size}:r={fps}:d={seconds_each}"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={SR}:duration={total}"]
    graph = "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]"
    if with_audio:
        graph += ";[3:a]aformat=channel_layouts=stereo[a]"
    cmd += ["-filter_complex", graph, "-map", "[v]"]
    if with_audio:
        cmd += ["-map", "[a]", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def pixel_at_frame(video: Path, n: int) -> tuple[int, int, int]:
    """Centre pixel (RGB) of output frame number ``n`` (exact: decodes and counts frames)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
           "-vf", f"select=eq(n\\,{n}),crop=2:2:(iw-2)/2:(ih-2)/2,format=rgb24",
           "-frames:v", "1", "-f", "rawvideo", "-"]
    data = subprocess.run(cmd, check=True, capture_output=True).stdout
    assert len(data) >= 3, f"frame {n} not found"
    return data[0], data[1], data[2]


def dominant_colour(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    if max(rgb) < 60:
        return "black"
    return ("red", "green", "blue")[int(np.argmax(rgb))]


def read_audio(video: Path, tmp: Path) -> tuple[int, np.ndarray]:
    wav = tmp / "decoded.wav"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vn",
                    "-c:a", "pcm_s16le", str(wav)], check=True)
    sr, x = wavfile.read(str(wav))
    x = x.astype(np.float64) / 32768.0
    return sr, x.mean(axis=1) if x.ndim == 2 else x


def window(samples: np.ndarray, sr: int, a: float, b: float) -> np.ndarray:
    return samples[int(a * sr): int(b * sr)]


def rms(w: np.ndarray) -> float:
    return float(np.sqrt(np.mean(w ** 2)))


def dominant_freq(samples: np.ndarray, sr: int, a: float, b: float) -> float | None:
    """Dominant frequency in [a, b] seconds, or None if the window is (near) silent."""
    w = window(samples, sr, a, b)
    if rms(w) < 2e-3:
        return None
    spectrum = np.abs(np.fft.rfft(w * np.hanning(len(w))))
    return float(np.fft.rfftfreq(len(w), 1 / sr)[spectrum.argmax()])
