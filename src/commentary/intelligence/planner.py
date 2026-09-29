"""Deterministic planning: rank the thoughts the commentator had, then decide which are worth saying.

No LLM in here. The commentator brain (`angles.py`) proposes thoughts about arguments it has already understood;
this module ranks them and decides what to keep. There is deliberately no commentary-duration ceiling and no cap on
how many thoughts one argument may produce: commentary length is an OUTPUT of how much the commentator genuinely has
to say, never a percentage-of-source INPUT constraint. The only structural limits are spacing (two pauses cannot
occupy the same moment) and a single, low quality floor — "zero interruptions" is meant to be a high bar, reached
only when nothing cleared that floor, not the default outcome of an aggressive filter.
"""
from __future__ import annotations

from dataclasses import dataclass

from commentary.config import CommentaryConfig
from commentary.domain.analysis import MIN_THOUGHT_WORDS, ArgumentCluster, Chunk, ClusterAngles, CommentaryAngle, ReactionType
from commentary.domain.commentary import Candidate, CommentaryItem, CommentaryStats, Decision, SelectionFile, Skipped
from commentary.intelligence import anchoring, prompts
from commentary.intelligence.anchoring import Anchor
from commentary.intelligence.quality import generic_hits
from commentary.logging_setup import get_logger

_log = get_logger("SELECTION")

# The angle type decides the sound effect (through the reaction) and how long the thought needs.
ANGLE_REACTION: dict[str, ReactionType] = {
    "hidden_assumption": ReactionType.CHALLENGE, "alternative_interpretation": ReactionType.CONTEXTUALIZE,
    "counterargument": ReactionType.CHALLENGE, "contradiction": ReactionType.CHALLENGE, "distinction": ReactionType.CLARIFY,
    "missing_context": ReactionType.CONTEXTUALIZE, "consequence": ReactionType.EXPLAIN, "implication": ReactionType.CONNECT,
    "tradeoff": ReactionType.EXPLAIN, "counterexample": ReactionType.CHALLENGE, "real_world_example": ReactionType.CONNECT,
    "thought_experiment": ReactionType.CONNECT, "expert_insight": ReactionType.REVEAL, "technical_explanation": ReactionType.EXPLAIN,
    "correction": ReactionType.CORRECT, "analogy_check": ReactionType.CHALLENGE, "surprising_connection": ReactionType.CONNECT,
    "framing": ReactionType.REVEAL, "skeptical_challenge": ReactionType.CHALLENGE, "agreement_with_reason": ReactionType.AGREE,
    "humor": ReactionType.JOKE,
    # thoughts that are not about being right or wrong
    "question": ReactionType.QUESTION, "curiosity": ReactionType.QUESTION, "confusion": ReactionType.QUESTION,
    "surprise": ReactionType.REACT, "personal_take": ReactionType.REACT, "irony": ReactionType.JOKE,
    "logical_leap": ReactionType.CHALLENGE, "philosophical_tension": ReactionType.CONNECT, "speculation": ReactionType.CONNECT,
    "historical_context": ReactionType.CONTEXTUALIZE, "scientific_context": ReactionType.CONTEXTUALIZE,
    "interesting_detail": ReactionType.EMPHASIZE, "prediction": ReactionType.CONNECT, "practical_implication": ReactionType.EXPLAIN,
    "programmer_connection": ReactionType.CONNECT,
}
# Typical spoken length of a thought, in seconds: long enough to go somewhere, short enough that several fit close together.
EXPECTED_SECONDS: dict[str, float] = {
    "humor": 5.0, "agreement_with_reason": 8.0,
    "missing_context": 10.0, "framing": 10.0, "correction": 10.0, "skeptical_challenge": 10.0, "surprising_connection": 10.0,
    "hidden_assumption": 10.0, "alternative_interpretation": 10.0, "counterargument": 10.0, "contradiction": 10.0, "distinction": 10.0,
    "consequence": 10.0, "implication": 10.0, "tradeoff": 10.0, "counterexample": 10.0, "real_world_example": 10.0,
    "expert_insight": 11.0, "thought_experiment": 12.0, "technical_explanation": 12.0, "analogy_check": 12.0,
    "question": 4.0, "curiosity": 5.0, "confusion": 4.0, "surprise": 3.0, "irony": 5.0, "personal_take": 8.0, "logical_leap": 8.0,
    "philosophical_tension": 10.0, "speculation": 8.0, "historical_context": 9.0, "scientific_context": 9.0, "interesting_detail": 6.0,
    "prediction": 8.0, "practical_implication": 9.0, "programmer_connection": 9.0,
}
# How long a thought takes to SAY is decided by the thought, not by its category: (target words, hard max). A blurt is a few
# words, "short" a sentence or two, "developed" a real explanation. When the commentator did not say (older files), the
# category's typical length above is used as before.
DELIVERY_WORDS: dict[str, tuple[int, int]] = {"blurt": (6, 16), "short": (16, 34), "developed": (40, 85)}
# Types that assert something about the world: being wrong is worse than being quiet, so confidence matters.
FACTUAL_TYPES = {"skeptical_challenge", "correction", "counterexample", "contradiction", "counterargument"}
MIN_ANGLE_WORDS = MIN_THOUGHT_WORDS


def rank_score(a: CommentaryAngle) -> float:
    """0-10: mostly how much the thought improves the video, some how new it is; low confidence on a factual claim is penalized."""
    score = (2 * a.value + a.novelty) / 3
    if a.type in FACTUAL_TYPES and a.confidence < 5:
        score -= (5 - a.confidence) * 0.5
    return round(max(0.0, score), 2)


def pause_seconds(speech_seconds: float, cfg: CommentaryConfig) -> float:
    """What a thought costs in the edit: the source is frozen for lead-in + speech + tail."""
    return cfg.lead_in_seconds + speech_seconds + cfg.tail_seconds


@dataclass
class _R:
    cluster: ArgumentCluster
    chunk: Chunk               # the chunk that holds the moment the pause follows
    angle: CommentaryAngle
    rank: float
    anchor: Anchor | None = None

    @property
    def at(self) -> float:
        return self.anchor.at if self.anchor is not None else self.chunk.snap_at


def _sizes(angle: CommentaryAngle) -> tuple[float, int, int]:
    """(expected seconds, target words, max words) for a thought, from how it is delivered."""
    if angle.delivery in DELIVERY_WORDS:
        target, hard_max = DELIVERY_WORDS[angle.delivery]
        return round(target / 2.6, 2), target, hard_max
    expected = EXPECTED_SECONDS[angle.type]
    target = max(6, round(expected * 2.6))
    return expected, target, round(target * 1.5)


def _candidate(r: _R, stress) -> Candidate:
    expected, target, hard_max = _sizes(r.angle)
    a = r.anchor
    return Candidate(
        chunk_id=r.chunk.id, cluster_id=r.cluster.id, source_timestamp=round(r.at, 3), reaction_type=ANGLE_REACTION[r.angle.type],
        category=r.angle.type, reason=r.angle.angle, why_interesting=r.angle.why_interesting, stress_test=stress,
        commentary_value=r.angle.value, novelty=r.angle.novelty, rank_score=r.rank, expected_seconds=expected,
        max_words=hard_max, target_words=target, delivery=r.angle.delivery, trigger_quote=r.angle.trigger_quote,
        beat_index=a.beat_index if a else -1, anchor_text=a.text if a else "", anchor_method=a.method if a else "",
        programmer_connection=r.angle.programmer_connection,
    )


def select_candidates(clusters: list[ArgumentCluster], found: list[ClusterAngles], chunks: list[Chunk], cfg: CommentaryConfig,
                      source_duration: float) -> SelectionFile:
    by_chunk = {c.id: c for c in chunks}
    by_cluster = {c.id: c for c in clusters}
    order = {c.id: i for i, c in enumerate(clusters)}
    stress_of = {f.cluster_id: f.stress_test for f in found}
    decisions: list[Decision] = []

    def decide(r: _R, status: str, rule: str, reason: str) -> None:
        decisions.append(Decision(chunk_id=r.chunk.id, cluster_id=r.cluster.id, claim=r.cluster.claim, category=r.angle.type,
                                  reaction_type=ANGLE_REACTION[r.angle.type], rank_score=r.rank, status=status, rule=rule, reason=reason,
                                  angle=r.angle.angle[:300], delivery=r.angle.delivery, trigger_quote=r.angle.trigger_quote[:200],
                                  anchor=r.anchor.method if r.anchor else "", anchor_text=(r.anchor.text[:300] if r.anchor else ""),
                                  programmer_connection=r.angle.programmer_connection[:200]))

    ranked: list[_R] = []
    for f in found:
        cl = by_cluster.get(f.cluster_id)
        if cl is None:
            continue
        for ang in f.angles:
            anchor, _, _ = anchoring.locate(ang, cl, by_chunk)
            chunk = anchor.chunk if anchor is not None else by_chunk[cl.chunk_ids[-1]]
            ranked.append(_R(cl, chunk, ang, rank_score(ang), anchor))

    # Structural rejections: nothing here is about scarcity, only about whether the thought can be written at all.
    usable: list[_R] = []
    for r in ranked:
        hits = generic_hits(r.angle.angle)
        words = len(r.angle.angle.split())
        if words < MIN_ANGLE_WORDS:
            decide(r, "rejected", f"angle.too_vague(min {MIN_ANGLE_WORDS} words)", f"the thought is too vague to write from ({words} words)")
        elif hits:
            decide(r, "rejected", "angle.generic_phrase", "the thought itself is generic narration (" + ", ".join(hits) + "), not a specific idea")
        elif len(r.angle.why_interesting.split()) < 3:
            decide(r, "rejected", "angle.no_stated_gain", "the thought does not say what the viewer would gain")
        elif (echo := anchoring.prompt_echo(r.angle.angle, prompts.ECHO_TEXTS)) is not None:
            decide(r, "rejected", "anchor.prompt_echo", f"the thought is a copy of an example from the prompt (\"{echo[:80]}...\"), not a thought about this video")
        elif r.anchor is None:
            _, rule, why = anchoring.locate(r.angle, r.cluster, by_chunk)
            decide(r, "rejected", rule, why)
        elif r.at < cfg.min_first_at_seconds:
            decide(r, "rejected", f"timing.min_first_at_seconds={cfg.min_first_at_seconds:g}",
                   f"too early in the video ({r.at:.1f}s < {cfg.min_first_at_seconds:g}s)")
        elif r.rank < cfg.min_rank_score:
            decide(r, "rejected", f"floor.min_rank_score={cfg.min_rank_score:g}", f"rank {r.rank:.1f} is below the floor {cfg.min_rank_score:g}")
        else:
            usable.append(r)
    usable.sort(key=lambda r: (-r.rank, order[r.cluster.id]))

    # Every thought that clears the floor is tried, strongest first. The only reason one is not used is that it collides
    # in time with a thought that was already placed (two pauses cannot occupy the same moment). No count is capped and
    # no percentage of the source is enforced: as many thoughts as the video genuinely earns can be placed.
    chosen: list[_R] = []
    used = 0.0
    reserve: list[_R] = []
    for r in usable:
        rival = next((s for s in chosen if abs(s.at - r.at) < cfg.min_gap_seconds), None)
        if rival is not None:
            reserve.append(r)
            decide(r, "reserve", f"spacing.min_gap_seconds={cfg.min_gap_seconds:g}",
                   f"within {cfg.min_gap_seconds:g}s of a stronger thought ({rival.cluster.id} at {rival.at:.1f}s); kept as a fallback for that spot")
            continue
        chosen.append(r)
        used += pause_seconds(_sizes(r.angle)[0], cfg)
        decide(r, "selected", "selected.thought_earned_it", f"rank {r.rank:.1f} >= floor {cfg.min_rank_score:g}: {r.angle.why_interesting}")

    chosen.sort(key=lambda r: r.at)
    skipped = [Skipped(chunk_id=d.chunk_id, stage="selection", reason=d.reason) for d in decisions if d.status == "rejected"]
    return SelectionFile(
        stats=CommentaryStats(source_duration=source_duration, planned_seconds=round(used, 3)),
        selected=[_candidate(r, stress_of.get(r.cluster.id)) for r in chosen],
        reserve=[_candidate(r, stress_of.get(r.cluster.id)) for r in reserve], skipped=skipped, decisions=decisions,
    )


def log_selection(sel: SelectionFile, cfg: CommentaryConfig, n_angles: int, n_arguments: int) -> None:
    """One block that answers 'why was this thought used or held back?' for EVERY thought: claim, score, exact rule, reason."""
    _log.info("%d thought(s) from %d argument(s); no duration ceiling, floor rank >= %g, %gs apart (spacing is the only limit "
              "on how many are used)", n_angles, n_arguments, cfg.min_rank_score, cfg.min_gap_seconds)
    for d in sorted(sel.decisions, key=lambda d: (d.status != "selected", d.status != "reserve", -d.rank_score)):
        _log.info("  %-8s %s  %-26s score %4.1f  rule: %s", d.status.upper(), d.cluster_id, d.category, d.rank_score, d.rule)
        _log.info("           reason: %s", d.reason)
        if d.status != "selected":
            _log.info("           claim: \"%s\"", d.claim[:200] or "(none)")
        _log.info("           angle: \"%s\"", d.angle)
    _log.info("result: %d selected, %d in reserve, %d rejected", len(sel.selected), len(sel.reserve), len(sel.skipped))
    if not sel.selected:
        _log.warning("nothing was selected: %s", "the commentator found no thought worth having" if n_angles == 0 else
                     "every thought was rejected (see the rules above) — none reached the floor or all collided with a stronger one")
