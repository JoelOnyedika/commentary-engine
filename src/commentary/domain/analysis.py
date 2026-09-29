"""What the source says (chunks, claims) and whether an intelligent commentator should interrupt."""
from __future__ import annotations

import re
from enum import Enum
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ReactionType(str, Enum):
    EXPLAIN = "explain"
    CLARIFY = "clarify"
    CORRECT = "correct"
    CHALLENGE = "challenge"
    CONTEXTUALIZE = "contextualize"
    REVEAL = "reveal"
    REACT = "react"
    EMPHASIZE = "emphasize"
    JOKE = "joke"
    AGREE = "agree"
    CONNECT = "connect"
    QUESTION = "question"


class Beat(BaseModel):
    """One sentence (or pause-delimited clause) inside a chunk, with its own natural interruption point.

    A chunk is a unit for the MODEL to read (about 25 words, often several short sentences). A beat is a unit for the
    VIEWER to hear: the finest place a person could naturally cut in. Thoughts anchor to beats, not to chunk ends."""
    model_config = ConfigDict(extra="forbid")
    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    snap_at: float = Field(ge=0)      # just past the last word, inside the silence before the next one


class Chunk(BaseModel):
    """A unit of speech with exact source timestamps. (Boundaries only; meaning is added by analysis.)"""
    model_config = ConfigDict(extra="forbid")
    id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    word_count: int
    segment_ids: list[int] = []
    # Source time at which an interruption *after* this chunk belongs: just past the last
    # word, inside the silence before the next one.
    snap_at: float = Field(ge=0)
    beats: list[Beat] = []      # empty in files written before beats existed: anchoring then falls back to the chunk end

    @model_validator(mode="after")
    def _sane(self) -> "Chunk":
        if self.end < self.start:
            raise ValueError(f"{self.id}: end before start")
        if self.snap_at + 1e-6 < self.end:
            raise ValueError(f"{self.id}: snap_at {self.snap_at} is before the end of the speech {self.end}")
        return self


class ChunksFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    chunker: str
    source_duration: float
    chunks: list[Chunk]


# ---- global video understanding: watched once, before any reaction is planned -----------------
class VideoUnderstanding(BaseModel):
    """What the whole video is doing, reasoned about once before any thought is generated.

    Every field is optional (an empty string / empty list is a valid, honest answer). Fields are lists of short
    plain-language notes, not essays: this is a mental model to react FROM, not a summary to show the viewer.
    """
    overall_topic: str = ""
    main_thesis: str = ""
    major_arguments: list[str] = Field(default=[], max_length=12)
    claims: list[str] = Field(default=[], max_length=12)
    assumptions: list[str] = Field(default=[], max_length=12)
    comparisons: list[str] = Field(default=[], max_length=8)
    contradictions: list[str] = Field(default=[], max_length=8)
    uncertainties: list[str] = Field(default=[], max_length=8)
    controversial_claims: list[str] = Field(default=[], max_length=8)
    potential_misconceptions: list[str] = Field(default=[], max_length=8)
    missing_context: list[str] = Field(default=[], max_length=8)
    interesting_implications: list[str] = Field(default=[], max_length=8)
    examples: list[str] = Field(default=[], max_length=8)
    speaker_position: str = ""
    argument_progression: str = ""
    conclusions: list[str] = Field(default=[], max_length=8)
    # Ideas that are interesting WITHOUT being wrong: the material for reacting to philosophy, paradox and ambiguity.
    tensions: list[str] = Field(default=[], max_length=8)           # two things that pull against each other, a paradox, a leap
    ambiguous_terms: list[str] = Field(default=[], max_length=8)    # words the argument leans on without pinning down
    open_questions: list[str] = Field(default=[], max_length=8)     # what a curious listener would want to ask


class UnderstandingFile(BaseModel):
    version: int = 1
    prompt_version: str
    understanding: VideoUnderstanding
    words_seen: int = 0
    truncated: bool = False   # honest flag: the transcript was longer than one call could see (see DEVELOPER_GUIDE, section 15)


# ---- arguments: what is being argued, across sentences ---------------------------------------
ArgumentKind = Literal["argument", "explanation", "story", "demonstration", "filler"]


class ArgumentDraft(BaseModel):
    """LLM output: one line of thought that spans consecutive chunks."""
    chunk_ids: list[str] = Field(min_length=1)
    kind: ArgumentKind
    claim: str = Field(max_length=500)      # what the speaker is really asserting, in one sentence
    analogy: str = Field(default="", max_length=500)     # a comparison the speaker draws ("X is like Y"), or empty
    structure: str = Field(default="", max_length=300)   # how it builds, e.g. "escalating numbers ending in a comparison"


class ArgumentWindowOut(BaseModel):
    arguments: list[ArgumentDraft]


class ArgumentCluster(BaseModel):
    """A repaired, persisted argument: a run of consecutive chunks that belong together."""
    model_config = ConfigDict(extra="forbid")
    id: str
    chunk_ids: list[str]
    start: float
    end: float
    snap_at: float                  # silence just after the last chunk: where the argument ends
    text: str
    kind: ArgumentKind
    claim: str = ""
    analogy: str = ""
    structure: str = ""


class ArgumentsFile(BaseModel):
    version: int = 1
    prompt_version: str
    clusters: list[ArgumentCluster]
    repairs: list[str] = []         # every time the code had to fix the model's grouping, and how
    failed_windows: int = 0


# ---- commentary angles: what could be said about an argument --------------------------------
AngleType = Literal["hidden_assumption", "alternative_interpretation", "counterargument", "contradiction", "distinction",
                    "missing_context", "consequence", "implication", "tradeoff", "counterexample", "real_world_example",
                    "thought_experiment", "expert_insight", "technical_explanation", "correction", "analogy_check",
                    "surprising_connection", "framing", "skeptical_challenge", "agreement_with_reason", "humor",
                    # thoughts that are not about being right or wrong:
                    "question", "curiosity", "surprise", "confusion", "irony", "personal_take", "logical_leap",
                    "philosophical_tension", "speculation", "historical_context", "scientific_context", "interesting_detail",
                    "prediction", "practical_implication", "programmer_connection"]
Delivery = Literal["blurt", "short", "developed"]   # how the thought comes out of a person's mouth


class StressTest(BaseModel):
    """The listener's quick notes on an argument, written BEFORE anything is proposed to say.

    The claim-testing lenses (premise ... expert_question) are ONE way of listening; `first_reaction`, `tension` and
    `personal_angle` are the others. Every field is optional ("nothing" is an honest answer), so a philosophical passage
    with no checkable claim is not forced through a fact-check form."""
    first_reaction: str = Field(default="nothing", max_length=500)   # the gut reaction, in plain words
    tension: str = Field(default="nothing", max_length=500)          # a paradox, leap, ambiguity or clash of ideas
    premise: str = Field(default="nothing", max_length=500)          # is the main premise true, and what supports it?
    assumption: str = Field(default="nothing", max_length=500)       # what is being taken for granted?
    alternative: str = Field(default="nothing", max_length=500)      # what other explanation or reading fits?
    comparison: str = Field(default="nothing", max_length=500)       # if something is compared to something else, does it hold?
    missing: str = Field(default="nothing", max_length=500)          # what context is missing or oversimplified?
    consequence: str = Field(default="nothing", max_length=500)      # what follows if it is true that the speaker did not say?
    expert_question: str = Field(default="nothing", max_length=500)  # what would a specialist in this field push back on?
    personal_angle: str = Field(default="nothing", max_length=500)   # does an engineer's experience give a real perspective here?


MIN_THOUGHT_WORDS = 4


class CommentaryAngle(BaseModel):
    # Field order is the model's order of thought: what KIND of thought it is, then the thought itself, then the words that
    # prompted it, then how it comes out, then why it matters. (With `angle` first, a 7B model copied the type name into it.)
    type: AngleType
    angle: str = Field(min_length=3, max_length=500)             # the specific thought, as a sentence, not a topic or a label
    trigger_quote: str = Field(default="", max_length=300)       # a few words the speaker SAID that prompted this thought (the anchor)
    delivery: Delivery | Literal[""] = ""                        # "" = not said (older files). blurt = a few words, short = a sentence or two, developed = a real explanation
    why_interesting: str = Field(max_length=400)                 # what the viewer gets that the speaker did not give
    value: int = Field(ge=0, le=10)                              # how much this improves the video
    novelty: int = Field(ge=0, le=10)                            # 10 = the speaker said nothing like it
    confidence: int = Field(ge=0, le=10)                         # how sure the model is that it is accurate
    after_chunk: str = ""                                        # fallback anchor when no quote is given; empty = found from trigger_quote
    programmer_connection: str = Field(default="", max_length=300)   # the engineering parallel, if this thought is one (what maps to what)

    # These raise inside the parser on purpose: structured generation feeds the message back to the model and asks again.
    @field_validator("angle")
    @classmethod
    def _is_a_thought(cls, v: str) -> str:
        if re.search(r"<[^>]*>", v):
            raise ValueError("angle contains text in angle brackets: write the actual thought about this passage, not a placeholder")
        if len(v.split()) < MIN_THOUGHT_WORDS or v.strip().lower().replace(" ", "_") in get_args(AngleType):
            raise ValueError(f"angle must be one sentence (at least {MIN_THOUGHT_WORDS} words) describing the thought you would say out loud, "
                             "not a category name like 'hidden_assumption'. Put the category in `type` and the specific thought in `angle`")
        return v

    @field_validator("why_interesting")
    @classmethod
    def _says_why(cls, v: str) -> str:
        if len(v.split()) < 3:
            raise ValueError("why_interesting must say in a sentence what the viewer gains that the speaker did not give")
        return v


class ClusterAngles(BaseModel):
    cluster_id: str
    stress_test: StressTest
    angles: list[CommentaryAngle] = []      # no cap: an argument earns as many thoughts as it earns (max_tokens bounds a runaway model)


class AnglesFile(BaseModel):
    version: int = 1
    prompt_version: str
    items: list[ClusterAngles]
    failed_clusters: list[str] = []
