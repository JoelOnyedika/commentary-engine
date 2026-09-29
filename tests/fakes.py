"""Stand-ins for the three AI providers, so the whole pipeline can be tested without any model."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from commentary.domain.transcript import Segment, Transcript, Word
from commentary.errors import ProviderError
from commentary.providers.base import Providers, TTSResult
from helpers import write_tone


def make_transcript(sentences: list[tuple[float, str]], *, duration: float, word_len: float = 0.4, language="en") -> Transcript:
    """[(start_time, "sentence text"), ...] -> transcript with word timestamps."""
    segs = []
    for i, (t0, text) in enumerate(sentences):
        words, t = [], t0
        for w in text.split():
            words.append(Word(word=" " + w, start=round(t, 3), end=round(t + word_len, 3), probability=0.9))
            t += word_len
        segs.append(Segment(id=i, text=text, start=words[0].start, end=words[-1].end, words=words))
    return Transcript(language=language, duration=duration, segments=segs)


class FakeTranscriber:
    def __init__(self, transcript: Transcript, fingerprint="fake-stt:v1"):
        self.transcript, self.fingerprint, self.calls, self.closed = transcript, fingerprint, 0, False

    def transcribe(self, audio_path: Path) -> Transcript:
        assert audio_path.is_file(), "the pipeline must extract audio before transcribing"
        self.calls += 1
        return self.transcript

    def close(self) -> None:
        self.closed = True


def ang(angle: str, *, type="skeptical_challenge", why="It shows the viewer something the speaker did not say", value=8, novelty=7,
        confidence=8, after_chunk="", quote="", delivery="", programmer="") -> dict:
    """One commentary angle as the model would return it. rank = (2*value + novelty) / 3.

    `quote` = words the speaker said that prompted the thought (its anchor); without one the thought must be lexically about the passage."""
    return {"angle": angle, "type": type, "why_interesting": why, "value": value, "novelty": novelty, "confidence": confidence,
            "after_chunk": after_chunk, "trigger_quote": quote, "delivery": delivery, "programmer_connection": programmer}


STRESS = {"first_reaction": "It sounds bigger than it is.", "tension": "nothing", "personal_angle": "nothing", "premise": "Plausible for writing code, less clear for the whole job.", "assumption": "That the job is mostly writing code.",
          "alternative": "The tools may change the job rather than remove it.",
          "comparison": "The comparison to a fixed-rules game may not carry over.", "missing": "Deciding what to build.",
          "consequence": "Code gets cheap, judgement gets expensive.", "expert_question": "A specialist would ask what better means."}
PASS = {"adds_new_value": True, "conversational": True, "source_specific": True, "actual_thought": True, "generic_narration": False,
        "paraphrase": False, "score": 8, "reason": "A real thought about the argument."}


class ScriptedLLM:
    """Reads the schema to know which stage is asking, and answers from a script."""

    def __init__(self, angles: dict[str, list[dict]] | None = None, scripts: dict[str, str] | None = None,
                 groups: list[list[str]] | None = None, claim: str = "The speaker makes one escalating argument.",
                 analogy: str = "", stress: dict | None = None, judge: dict | Callable[[list[dict]], dict] | None = None,
                 understanding: dict | None = None, fingerprint="fake-llm:v1", crash_on: tuple[str, int] | None = None,
                 garbage: Callable[[str, int], bool] | None = None, writer: Callable[[list[dict]], dict] | None = None):
        self.angles = angles or {}
        self.scripts = scripts or {}
        self.groups, self.claim, self.analogy = groups, claim, analogy
        self.stress = stress or STRESS
        self.judge = judge or PASS
        self.understanding = understanding if understanding is not None else (
            {"overall_topic": "the topic of the video", "main_thesis": claim, "major_arguments": [claim] if claim else [],
             "claims": [], "assumptions": [], "comparisons": [analogy] if analogy else [], "contradictions": [], "uncertainties": [],
             "controversial_claims": [], "potential_misconceptions": [], "missing_context": [], "interesting_implications": [],
             "examples": [], "speaker_position": "", "argument_progression": "", "conclusions": [], "tensions": [], "ambiguous_terms": [],
             "open_questions": []})
        self.fingerprint = fingerprint
        self.crash_on, self.garbage, self.writer = crash_on, garbage, writer
        self.calls: Counter = Counter()
        self.prompts: list[list[dict]] = []
        self.closed = False

    @staticmethod
    def _ids(prompt: str, marker: str) -> list[str]:
        section = prompt.split(marker, 1)[1]
        return re.findall(r"\[(chunk_\d{4}) \|", section)

    def generate(self, messages, *, schema, max_tokens, temperature):
        props = schema["properties"]
        kind = ("understanding" if "overall_topic" in props else "arguments" if "arguments" in props
                else "angles" if "stress_test" in props else "judge" if "paraphrase" in props else "write")
        self.calls[kind] += 1
        self.prompts.append(messages)
        if self.crash_on == (kind, self.calls[kind]):
            raise RuntimeError("simulated crash")
        if self.garbage and self.garbage(kind, self.calls[kind]):
            return "I think you should... {not json"
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user" and "Rejected" not in m["content"] and "invalid" not in m["content"][:30])
        if kind == "understanding":
            return json.dumps(self.understanding)
        if kind == "arguments":
            ids = self._ids(user, "Chunks to group:")
            groups = [[i for i in g if i in ids] for g in self.groups] if self.groups else [ids]
            return json.dumps({"arguments": [{"chunk_ids": g, "kind": "argument", "claim": self.claim, "analogy": self.analogy, "structure": "builds"}
                                             for g in groups if g]})
        if kind == "angles":
            cid = re.search(r"cluster (arg_\d{4})", user).group(1)
            return json.dumps({"cluster_id": cid, "stress_test": self.stress, "angles": self.angles.get(cid, [])})
        if kind == "judge":
            return json.dumps(self.judge(messages) if callable(self.judge) else self.judge)
        if self.writer:
            return json.dumps(self.writer(messages))
        heard = user.split("The argument so far (up to the pause):\n", 1)[1].split("\n\n", 1)[0]
        for keyword, script in self.scripts.items():
            if keyword in heard:
                return json.dumps({"skip": False, "script": script, "value_added": "It adds the missing point about what really matters."})
        return json.dumps({"skip": True, "script": "", "value_added": ""})

    def close(self) -> None:
        self.closed = True


class FakeTTS:
    def __init__(self, seconds_per_line: float | None = None, fail_on_call: int | None = None, fingerprint="fake-tts:v1"):
        self.fingerprint, self.spl, self.fail_on = fingerprint, seconds_per_line, fail_on_call
        self.texts: list[str] = []
        self.closed = False

    def synthesize(self, text: str, out_path: Path) -> TTSResult:
        if self.fail_on == len(self.texts) + 1:
            raise ProviderError("simulated TTS failure")
        dur = self.spl or max(0.8, len(text.split()) / 2.6)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_tone(out_path, 700, dur)
        self.texts.append(text)
        return TTSResult(out_path, dur, 48000)

    def close(self) -> None:
        self.closed = True


def providers(stt, llm, tts) -> Providers:
    return Providers(transcriber=lambda: stt, llm=lambda: llm, tts=lambda: tts)
