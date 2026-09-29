"""Selection with NO duration ceiling and NO per-argument cap: every thought that clears a single low floor is used,
unless it collides in time with a stronger one. Commentary count/length is an output of how many thoughts earned
their place, never a percentage-of-source input."""
import pytest

from commentary.config import CommentaryConfig
from commentary.domain.analysis import ArgumentCluster, Chunk, ClusterAngles, CommentaryAngle, ReactionType, StressTest
from commentary.domain.commentary import CommentaryItem
from commentary.intelligence.planner import ANGLE_REACTION, EXPECTED_SECONDS, pause_seconds, rank_score, select_candidates

ANGLE = "The comparison hides that one side has fixed rules while the other starts by deciding what to build"
WHY = "It shows where the analogy stops working"
ST = StressTest(premise="p", assumption="a", comparison="c", missing="m", consequence="q")


PASSAGE = "The comparison treats one side as having fixed rules while the other side decides what to build."


def chunk(i, snap):
    return Chunk(id=f"chunk_{i:04d}", start=max(0.0, snap - 3), end=snap - 0.1, text=PASSAGE, word_count=5, snap_at=snap)


def cluster(i, snap):
    return ArgumentCluster(id=f"arg_{i:04d}", chunk_ids=[f"chunk_{i:04d}"], start=max(0.0, snap - 3), end=snap - 0.1, snap_at=snap,
                           text=PASSAGE, kind="argument", claim=f"claim {i}")


def angle(value=8, novelty=None, type="analogy_check", confidence=8, text=ANGLE, why=WHY, after=""):
    return CommentaryAngle(angle=text, type=type, why_interesting=why, value=value, novelty=value if novelty is None else novelty,
                           confidence=confidence, after_chunk=after)


def at(i, *angles):
    return ClusterAngles(cluster_id=f"arg_{i:04d}", stress_test=ST, angles=list(angles))


def sel(found, points, cfg=None, dur=600.0):
    chunks = [chunk(i, s) for i, s in enumerate(points)]
    clusters = [cluster(i, s) for i, s in enumerate(points)]
    return select_candidates(clusters, found, chunks, cfg or CommentaryConfig(), dur)


def status_of(s, cluster_id):
    return [(d.status, d.rule, d.reason) for d in s.decisions if d.cluster_id == cluster_id]


# ------------------------------------------------------------------------------------------ ranking
def test_rank_is_mostly_value_with_some_novelty():
    assert rank_score(angle(9, 9)) == 9.0 and rank_score(angle(9, 3)) == 7.0 and rank_score(angle(3, 3)) == 3.0


def test_low_confidence_only_hurts_claims_about_the_world():
    assert rank_score(angle(8, type="correction", confidence=1)) == 6.0
    assert rank_score(angle(8, type="humor", confidence=1)) == 8.0
    assert rank_score(angle(8, type="analogy_check", confidence=1)) == 8.0
    assert rank_score(angle(8, type="skeptical_challenge", confidence=9)) == 8.0


def test_every_angle_type_has_a_reaction_and_a_length():
    from typing import get_args
    from commentary.domain.analysis import AngleType
    for t in get_args(AngleType):
        assert t in ANGLE_REACTION and t in EXPECTED_SECONDS


# ------------------------------------------------------------------------------------------ no ceiling, no cap
def test_there_is_no_percentage_ceiling_and_no_per_argument_cap_in_the_config():
    """Regression guard: these concepts must not come back."""
    fields = set(CommentaryConfig.model_fields)
    for banned in ("max_ratio", "shorts_ratio", "long_form_ratio", "shorts_max_seconds", "max_comments_per_argument",
                  "short_form_floor", "min_interruptions_short_form"):
        assert banned not in fields


def test_every_thought_above_the_floor_is_used_no_matter_how_many_there_are():
    """A video with many genuinely distinct, well-spaced thoughts gets many comments: count is not capped."""
    found = [at(i, angle(8)) for i in range(12)]
    s = sel(found, [10.0 + i * 20 for i in range(12)], dur=600)
    assert len(s.selected) == 12                                                    # not throttled by any budget or per-video cap
    assert all(d.status == "selected" for d in s.decisions)


def test_a_video_with_nothing_above_the_floor_gets_zero_and_says_exactly_why():
    s = sel([at(0, angle(1)), at(1, angle(2))], [40.0, 100.0], dur=600)
    assert not s.selected
    assert status_of(s, "arg_0000") == [("rejected", "floor.min_rank_score=3", "rank 1.0 is below the floor 3")]
    assert status_of(s, "arg_0001") == [("rejected", "floor.min_rank_score=3", "rank 2.0 is below the floor 3")]


def test_several_distinct_comments_can_come_from_the_very_same_argument():
    """Unit of selection is 'one thought worth expressing', not 'one comment per argument'."""
    chunks = [chunk(0, 10.0), chunk(1, 30.0), chunk(2, 50.0)]
    cl = ArgumentCluster(id="arg_0000", chunk_ids=[c.id for c in chunks], start=5.0, end=49.9, snap_at=50.0, text=PASSAGE, kind="argument")
    angles = at(0, angle(9, after="chunk_0000"), angle(8, after="chunk_0001"), angle(7, after="chunk_0002"))
    s = select_candidates([cl], [angles], chunks, CommentaryConfig(), 600)
    assert len(s.selected) == 3 and {c.chunk_id for c in s.selected} == {"chunk_0000", "chunk_0001", "chunk_0002"}


def test_short_and_long_videos_are_treated_identically_by_selection():
    """There is no shorts-vs-long-form branch any more: the same rule applies at any duration."""
    found = [at(0, angle(8))]
    assert len(sel(found, [40.0], dur=30.0).selected) == len(sel(found, [40.0], dur=3000.0).selected) == 1


# ------------------------------------------------------------------------------------------ the only real limit: spacing
def test_close_interruptions_are_not_stacked_and_the_stronger_one_wins_the_spot():
    s = sel([at(0, angle(7)), at(1, angle(9)), at(2, angle(8))], [30.0, 32.0, 60.0])
    assert [c.cluster_id for c in s.selected] == ["arg_0001", "arg_0002"]
    assert status_of(s, "arg_0000")[0][:2] == ("reserve", "spacing.min_gap_seconds=3")


def test_two_quick_reactions_to_consecutive_sentences_are_both_allowed():
    """The old 6s minimum demoted the second of two reactions to neighbouring sentences (about 4s apart) every time."""
    s = sel([at(0, angle(8)), at(1, angle(8))], [30.0, 34.0])
    assert [c.cluster_id for c in s.selected] == ["arg_0000", "arg_0001"]


def test_thoughts_far_enough_apart_are_never_limited_by_spacing():
    s = sel([at(0, angle(9)), at(1, angle(9))], [10.0, 10.0 + 6.001])
    assert len(s.selected) == 2


def test_a_reserved_thought_is_a_fallback_not_a_rejection():
    s = sel([at(0, angle(9)), at(1, angle(6))], [10.0, 12.0])
    assert s.reserve and s.reserve[0].cluster_id == "arg_0001" and s.reserve[0].rank_score == 6.0


# ------------------------------------------------------------------------------------------ structural rejections (not about scarcity)
def test_generic_vague_or_pointless_angles_are_rejected_before_anything_is_written():
    # model_construct bypasses CommentaryAngle's own pydantic-level word-count validators, so these two exercise the
    # PLANNER's structural rejections specifically (the angle validators are covered separately in test_structured.py).
    too_short = CommentaryAngle.model_construct(angle="Add context", type="missing_context", why_interesting=WHY, value=9,
                                                 novelty=9, confidence=8, after_chunk="")
    no_gain = CommentaryAngle.model_construct(angle=ANGLE, type="analogy_check", why_interesting="Interesting", value=9,
                                              novelty=9, confidence=8, after_chunk="")
    found = [at(0, angle(9, text="The claim is likely an overstatement and needs more evidence to be believed")),
             at(1, too_short),
             at(2, no_gain),
             at(3, angle(9))]
    s = sel(found, [20.0, 40.0, 60.0, 1.0])
    assert not s.selected
    assert "generic_phrase" in status_of(s, "arg_0000")[0][1] and "too_vague" in status_of(s, "arg_0001")[0][1]
    assert "no_stated_gain" in status_of(s, "arg_0002")[0][1] and "min_first_at_seconds" in status_of(s, "arg_0003")[0][1]


def test_every_angle_gets_a_recorded_decision_with_a_claim_score_rule_and_reason():
    found = [at(0, angle(9)), at(1, angle(1)), at(2, angle(9, after="chunk_9999"))]
    s = sel(found, [20.0, 40.0, 60.0])
    assert len(s.decisions) == 3
    for d in s.decisions:
        assert d.claim and d.rule and d.reason and d.status in {"selected", "reserve", "rejected"}


def test_the_selected_candidate_carries_everything_the_writer_needs():
    s = sel([at(0, angle(9))], [50.0])
    c = s.selected[0]
    assert c.reason == ANGLE and c.why_interesting == WHY and c.stress_test == ST and c.category == "analogy_check"
    assert c.reaction_type == ReactionType.CHALLENGE and c.cluster_id == "arg_0000" and c.expected_seconds == EXPECTED_SECONDS["analogy_check"]
    assert c.max_words > c.target_words >= 30


def test_the_interruption_lands_after_the_chosen_chunk_of_the_argument():
    chunks = [chunk(0, 10.0), chunk(1, 20.0), chunk(2, 30.0)]
    cl = ArgumentCluster(id="arg_0000", chunk_ids=[c.id for c in chunks], start=7.0, end=29.9, snap_at=30.0, text=PASSAGE, kind="argument")
    default = select_candidates([cl], [at(0, angle(9))], chunks, CommentaryConfig(), 600)
    early = select_candidates([cl], [at(0, angle(9, after="chunk_0001"))], chunks, CommentaryConfig(), 600)
    assert default.selected[0].source_timestamp == 30.0 and early.selected[0].source_timestamp == 20.0 and early.selected[0].chunk_id == "chunk_0001"


def test_stats_report_totals_with_no_ceiling_field():
    s = sel([at(0, angle(9, type="technical_explanation"))], [50.0])
    assert s.stats.source_duration == 600.0 and s.stats.planned_seconds == pytest.approx(pause_seconds(EXPECTED_SECONDS["technical_explanation"], CommentaryConfig()))
    assert not hasattr(s.stats, "ratio") and not hasattr(s.stats, "max_commentary_seconds")
