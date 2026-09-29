from pathlib import Path

import pytest

from commentary.config import AppConfig, load_config
from commentary.errors import ConfigError


def test_builtin_profiles_are_configurable_data_not_code():
    cfg = AppConfig()
    assert (cfg.get_profile("youtube_16_9")[1].width, cfg.get_profile("youtube_16_9")[1].height) == (1920, 1080)
    assert (cfg.get_profile("shorts_9_16")[1].width, cfg.get_profile("shorts_9_16")[1].height) == (1080, 1920)
    assert (cfg.get_profile("square_1_1")[1].width, cfg.get_profile("square_1_1")[1].height) == (1080, 1080)


def test_custom_profile_overrides_and_extends(tmp_path):
    cfg = AppConfig.model_validate({"profiles": {"square_1_1": {"width": 720, "height": 720}, "wide": {"width": 2560, "height": 1080}}})
    assert cfg.get_profile("square_1_1")[1].width == 720
    assert cfg.get_profile("wide")[1].height == 1080


def test_yaml_relative_paths_resolve_against_config_file(tmp_path):
    (tmp_path / "sub").mkdir()
    f = tmp_path / "sub" / "c.yaml"
    f.write_text("sound_effects:\n  assets:\n    impact: sfx/boom.wav\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg.sound_effect_paths()["impact"] == (tmp_path / "sub" / "sfx" / "boom.wav").resolve()


def test_unknown_key_is_rejected_with_its_name(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("render:\n  presset: fast\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="presset"):
        load_config(f)


@pytest.mark.parametrize("bad", [{"width": 641, "height": 360}, {"width": 640, "height": 360, "fps": 0}, {"width": 640, "height": 360, "fps": "abc"}])
def test_invalid_profile_rejected(bad):
    with pytest.raises(Exception):
        AppConfig.model_validate({"profiles": {"x": bad}})


def test_unknown_profile_lists_available():
    with pytest.raises(ConfigError, match="youtube_16_9"):
        AppConfig().get_profile("nope")


def test_invalid_yaml_and_missing_file(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(f)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_defaults_when_no_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COMMENTARY_CONFIG", raising=False)
    assert load_config(None).render.profile == "youtube_16_9"



def test_the_example_config_states_the_real_defaults():
    """A user copies config.example.yaml, so any value it pins silently overrides the code's defaults. They must never drift apart."""
    from pathlib import Path
    from commentary.config import load_config

    example, defaults = load_config(Path(__file__).parent.parent / "config.example.yaml"), AppConfig()
    for section in ("analysis", "commentary", "llm", "transcription", "tts", "render", "project", "tools"):
        mine, base = getattr(example, section), getattr(defaults, section)
        for name in type(mine).model_fields:
            if name in ("model_path", "reaction_sounds", "persona"):
                continue
            assert getattr(mine, name) == getattr(base, name), f"config.example.yaml sets {section}.{name}={getattr(mine, name)!r}, the default is {getattr(base, name)!r}"


def test_doctor_lists_settings_that_override_the_defaults():
    from commentary.system_check import config_overrides

    assert config_overrides(AppConfig()) == []
    cfg = AppConfig.model_validate({"commentary": {"min_rank_score": 5.0, "min_gap_seconds": 8}, "analysis": {"max_chunks": 8}})
    lines = config_overrides(cfg)
    assert any("commentary.min_rank_score = 5.0 (built-in default 3.0)" in line for line in lines)
    assert any("commentary.min_gap_seconds" in line for line in lines) and any("analysis.max_chunks = 8" in line for line in lines)
