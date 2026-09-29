from pathlib import Path

from commentary.config import load_config
from commentary.domain.timeline import load_timeline

ROOT = Path(__file__).resolve().parent.parent


def test_shipped_examples_stay_valid():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.get_profile("shorts_720")[1].height == 1280
    assert cfg.sound_effect_paths()["impact"] == (ROOT / "assets" / "impact.wav").resolve()
    t = load_timeline(ROOT / "examples" / "timeline.example.json")
    assert len(t.pauses) == 2
