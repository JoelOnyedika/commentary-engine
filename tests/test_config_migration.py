import logging

from commentary.config import AppConfig


def grab():
    lines = []

    class Grab(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    return lines, Grab()


def test_the_removed_budget_and_cap_keys_are_ignored_with_a_warning_not_an_error():
    lines, handler = grab()
    logger = logging.getLogger("commentary")
    logger.addHandler(handler)
    try:
        cfg = AppConfig.model_validate({"commentary": {"min_value_threshold": 7, "max_ratio": 0.5, "shorts_ratio": 0.7,
                                                        "long_form_ratio": 0.2, "shorts_max_seconds": 180,
                                                        "short_form_floor": 2.0, "min_interruptions_short_form": 2,
                                                        "max_comments_per_argument": 3, "min_gap_seconds": 9}})
    finally:
        logger.removeHandler(handler)
    # nothing budget/cap-shaped survives; the one setting that IS still real (min_gap_seconds) does carry over
    assert cfg.commentary.min_rank_score == 3.0 and cfg.commentary.min_gap_seconds == 9.0
    assert not hasattr(cfg.commentary, "max_ratio") and not hasattr(cfg.commentary, "max_comments_per_argument")
    assert any("no longer exist" in line and "min_rank_score" in line for line in lines)


def test_new_defaults_have_no_ceiling_and_no_per_argument_cap():
    c = AppConfig()
    assert c.commentary.min_rank_score == 3.0 and c.commentary.min_gap_seconds == 3.0
    for removed in ("max_ratio", "shorts_ratio", "long_form_ratio", "shorts_max_seconds", "short_form_floor",
                    "min_interruptions_short_form", "max_comments_per_argument"):
        assert not hasattr(c.commentary, removed)
    assert c.commentary.accept_with_warnings and c.commentary.quality_check
    assert c.analysis.argument_window_chunks == 10 and c.analysis.chunk_target_words == 25
    assert c.analysis.max_understanding_words == 900 and c.analysis.max_tokens_understanding == 900


def test_removed_per_chunk_settings_from_an_older_config_are_ignored_with_a_warning():
    lines, handler = grab()
    logger = logging.getLogger("commentary")
    logger.addHandler(handler)
    try:
        cfg = AppConfig.model_validate({"analysis": {"understand_window": 5, "opportunity_window": 3, "max_chunks": 8}})
    finally:
        logger.removeHandler(handler)
    assert cfg.analysis.max_chunks == 8 and any("no longer exist" in line for line in lines)
