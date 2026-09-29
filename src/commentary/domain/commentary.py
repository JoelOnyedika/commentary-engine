"""Commentary drafts, accepted commentary, and the budget they must fit in."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from commentary.domain.analysis import ReactionType, StressTest


class CommentaryDraft(BaseModel):
    """LLM output for one interruption."""
    skip: bool = False
    script: str = Field(default="", max_length=1200)
    value_added: str = Field(default="", max_length=400)


class Candidate(BaseModel):
    """An angle that survived selection, before any text exists."""
    model_config = ConfigDict(extra="forbid")
    chunk_id: str              # the chunk the interruption follows
    cluster_id: str = ""       # the argument it is about
    source_timestamp: float
    reaction_type: ReactionType
    category: str = ""         # the angle type
    reason: str                # the angle: the specific thought the commentary should develop
    why_interesting: str = ""
    stress_test: StressTest | None = None
    commentary_value: int
    novelty: int = 0
    rank_score: float = 0.0
    expected_seconds: float
    max_words: int
    target_words: int
    # Where the thought lands and why: the moment a person would say it, not merely the chunk that contains the claim.
    delivery: str = ""
    trigger_quote: str = ""    # what the speaker said that prompted it
    beat_index: int = -1       # which sentence inside the chunk the pause follows (-1 = the end of the chunk)
    anchor_text: str = ""      # the sentence the viewer has just heard at that pause
    anchor_method: str = ""    # quote | after_chunk | argument_end
    programmer_connection: str = ""


class Skipped(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    stage: str      # selection | generation | validation | budget
    reason: str


class CommentaryStats(BaseModel):
    """Reporting only: there is no ceiling to enforce, this just says how much was planned and, later, measured."""
    model_config = ConfigDict(extra="forbid")
    source_duration: float
    planned_seconds: float = 0.0
    final_seconds: float | None = None   # measured, after TTS


class Decision(BaseModel):
    """What happened to ONE angle, and why. Every angle gets one: the claim it is about, its score, the exact rule, the reason."""
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    cluster_id: str = ""
    claim: str = ""
    rule: str = ""
    category: str
    reaction_type: ReactionType
    rank_score: float
    status: str                # selected | reserve | rejected
    reason: str
    angle: str
    delivery: str = ""
    trigger_quote: str = ""
    anchor: str = ""           # how the moment was found: quote | after_chunk | argument_end (empty for old files)
    anchor_text: str = ""      # the sentence the pause would follow
    programmer_connection: str = ""


class SelectionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 3
    stats: CommentaryStats
    selected: list[Candidate]
    reserve: list[Candidate] = []          # fallbacks, best first; used only if a selected line cannot be written
    skipped: list[Skipped]
    decisions: list[Decision] = []


class CommentaryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    chunk_id: str
    source_timestamp: float
    reaction_type: ReactionType
    category: str = ""
    cluster_id: str = ""
    reason: str
    why_interesting: str = ""
    commentary_value: int
    rank_score: float = 0.0
    script: str
    value_added: str
    word_count: int
    duration_estimate: float
    delivery: str = ""
    trigger_quote: str = ""
    anchor_text: str = ""
    programmer_connection: str = ""
    audio: str | None = None            # project-relative path, set by TTS
    audio_duration: float | None = None  # MEASURED, set by TTS
    sample_rate: int | None = None
    voice: str | None = None


class RuleResult(BaseModel):
    """One rule that a draft broke. `hard` = never acceptable; `soft` = a weakness, acceptable if nothing better exists."""
    model_config = ConfigDict(extra="forbid")
    id: str
    detail: str
    severity: str        # hard | soft


class QualityCheck(BaseModel):
    """The ten questions, answered. Rules always run; a model judge runs when the rules have not already rejected the draft."""
    model_config = ConfigDict(extra="forbid")
    adds_new_value: bool
    conversational: bool
    source_specific: bool
    actual_thought: bool
    generic_narration: bool
    paraphrase: bool
    forced_expertise: bool = False     # drags in software/programming references the topic did not call for
    final_score: float
    confidence: float = 0.0            # final_score / 10
    verdict: str = "pass"              # pass | warn (soft weaknesses only) | reject (a hard rule failed)
    passed: bool
    reason: str
    checked_by: str = "rules"          # rules | rules+model
    generic_phrases: list[str] = []
    failures: list[RuleResult] = []    # every rule that fired: hard ones reject the draft, soft ones only warn

    @property
    def usable(self) -> bool:
        return self.verdict != "reject"


class JudgeOut(BaseModel):
    """LLM output: an editor's verdict on one draft."""
    adds_new_value: bool
    conversational: bool
    source_specific: bool
    actual_thought: bool
    generic_narration: bool
    paraphrase: bool
    forced_expertise: bool = False
    score: int = Field(ge=0, le=10)
    reason: str = Field(max_length=400)


class CommentaryAttempt(BaseModel):
    """One try at writing one angle: what was written and why it was kept or thrown away."""
    model_config = ConfigDict(extra="forbid")
    cluster_id: str
    chunk_id: str
    angle: str
    try_no: int
    kind: str = "selected"              # selected | reserve
    text: str = ""
    quality: QualityCheck | None = None
    outcome: str                        # accepted | accepted_with_warnings | rejected
    reason: str = ""


class CommentaryFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 3
    prompt_version: str
    stats: CommentaryStats
    items: list[CommentaryItem]
    skipped: list[Skipped]
    attempts: list[CommentaryAttempt] = []
