"""A finished job must never crash just because printing the result failed (seen on Windows: 'Windows error: 6')."""
import logging
import re
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from commentary import cli as cli_module
from commentary.app import services

from conftest import make_config
from helpers import make_rgb_source


def broken_console(*args, **kwargs):
    raise OSError("Windows error: 6")


def test_say_falls_back_to_the_log_when_the_console_handle_is_dead(monkeypatch, caplog):
    monkeypatch.setattr(click, "echo", broken_console)
    with caplog.at_level(logging.INFO, logger="commentary"):
        cli_module._say("output: C:/videos/out.mp4")                 # must not raise
        cli_module._say("error: something", err=True)
    assert "output: C:/videos/out.mp4" in caplog.text and "error: something" in caplog.text


def test_every_cli_message_goes_through_the_safe_helper():
    source = Path(cli_module.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"click\.echo\(", source)) == 1            # only inside _say itself


@pytest.mark.media
def test_a_command_still_succeeds_when_printing_is_broken(tmp_path, monkeypatch):
    cfg = make_config(tmp_path)
    src = make_rgb_source(tmp_path / "s.mp4")
    ws = services.create_project(str(src), name="demo", config=cfg)
    cfgfile = tmp_path / "c.yaml"
    cfgfile.write_text(f"project: {{output_directory: {ws.root.parent}}}\n", encoding="utf-8")
    monkeypatch.setattr(click, "echo", broken_console)
    result = CliRunner().invoke(cli_module.cli, ["--config", str(cfgfile), "status", "demo"])
    assert result.exit_code == 0, result.output
