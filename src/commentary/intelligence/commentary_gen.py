"""Stage: write the commentary for the interruptions that were selected, and check it earns its place."""
from __future__ import annotations

import re
from pathlib import Path

from commentary.config import AppConfig
from commentary.domain.analysis import ArgumentCluster, Chunk
from commentary.domain.commentary import (Candidate, CommentaryAttempt, CommentaryDraft, CommentaryItem, JudgeOut, QualityCheck,
                                            RuleResult, SelectionFile, Skipped)
from commentary.intelligence import anchoring, prompts
from commentary.intelligence.cache import ItemCache, cache_key
from commentary.intelligence.context import text_after, text_before
from commentary.intelligence.planner import pause_seconds
from commentary.intelligence.quality import check_quality, merge_judgement
from commentary.intelligence.structured import generate_structured
from commentary.logging_setup import get_logger
from commentary.providers.base import LLMProvider

_log = get_logger("COMMENTARY")

_BAD_OPENER = re.compile(
    r"^\W*(in this (clip|video|segment|part)|the (speaker|video|narrator|host|presenter|creator)\b|"
    r"this (clip|video) (is|shows|discusses|talks))", re.IGNORECASE)
_PERSONA_TIC = re.compile(r"\bas (a|an) (programmer|developer|software engineer|coder)\b|\bas someone who (codes|programs)\b", re.IGNORECASE)
_URL = re.compile(r"https?://|www\.", re.IGNORECASE)
_EMOJI = re.compile("[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")
_TOKEN = re.compile(r"[a-z0-9']+")
MAX_TRIGRAM_OVERLAP = 0.4


_STAGE_WORDS = "laughs|chuckles|sighs|pauses|smiles|gasps|grins|shrugs|clears throat"


def sanitize_script(text: str) -> str:
    """Make model text speakable. Markdown emphasis is unwrapped (the words are kept); stage directions are dropped."""
    text = re.sub(rf"\*(?:{_STAGE_WORDS})[^*\n]{{0,20}}\*", " ", text, flags=re.IGNORECASE)   # *laughs*
    text = re.sub(r"\[[^\]]*\]", " ", text)                                                    # [pause]
    text = _EMOJI.sub("", text)
    text = re.sub(r"[*_#`~>|]", "", text)
    text = " ".join(text.split())
    return text.strip().strip("\"“”").strip()


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    toks = _TOKEN.findall(text.lower())
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def validate_script(script: str, value_added: str, *, source_text: str, max_words: int, prior_scripts: list[str],
                    delivery: str = "") -> list[str]:
    """Deterministic quality gate. Returns a list of problems (empty = acceptable)."""
    problems: list[str] = []
    words = script.split()
    if not script:
        return ["the script is empty"]
    if len(words) < (1 if delivery == "blurt" else 3):
        problems.append("the script is too short to be useful")
    if re.search(r"<[^>]*>", script):
        problems.append("it contains text in angle brackets, which is a placeholder and cannot be spoken; say the actual thing")
    echo = anchoring.prompt_echo(script, prompts.ECHO_TEXTS)
    if echo is not None:
        problems.append("it copies an example from the instructions instead of reacting to what was just said in this video")
    if len(words) > max_words:
        problems.append(f"the script has {len(words)} words; the limit is {max_words}. Make it shorter")
    if _BAD_OPENER.search(script):
        problems.append("it starts like a summary ('In this clip' / 'The speaker'); react directly instead")
    if _URL.search(script):
        problems.append("it contains a URL, which cannot be spoken")
    if len(value_added.split()) < 3:
        problems.append("value_added must say what the viewer learns that the source did not")
    mine = _trigrams(script)
    if len(mine) >= 4:
        overlap = len(mine & _trigrams(source_text)) / len(mine)
        if overlap > MAX_TRIGRAM_OVERLAP:
            problems.append(f"{overlap:.0%} of it repeats the source's own wording; add something new instead")
    if _PERSONA_TIC.search(script) and any(_PERSONA_TIC.search(p) for p in prior_scripts):
        problems.append("it leans on 'as a programmer' again; drop the credential and just make the point")
    return problems


def _with_hard_failures(q: QualityCheck, problems: list[str]) -> QualityCheck:
    extra = [RuleResult(id="structure", detail=p, severity="hard") for p in problems]
    failures = q.failures + extra
    score = max(0.0, round(q.final_score - 3 * len(extra), 1))
    return q.model_copy(update={"failures": failures, "verdict": "reject", "passed": False, "final_score": score, "confidence": round(score / 10, 2),
                                "reason": "; ".join(f.detail for f in failures)})


def generate_commentary(selection: SelectionFile, clusters: list[ArgumentCluster], chunks: list[Chunk], llm: LLMProvider,
                        config: AppConfig, *, cache: ItemCache, failure_dir: Path
                        ) -> tuple[list[CommentaryItem], list[Skipped], list[CommentaryAttempt]]:
    """Write each selected angle as a spoken thought.

    The quality check is a floor: a draft that breaks a HARD rule (pure narration, restating the source, explaining a reference,
    forcing software into an unrelated topic) is rewritten with the reasons shown to the model, and dropped if it still fails.
    A draft with only SOFT weaknesses is used, with the warnings recorded ('mediocre beats nothing'). If a selected thought's
    draft cannot be salvaged, the reserve thought held for that same spot in the video (it lost only because it was near a
    stronger pick, not because it was weak) is tried in its place, so a spot is not abandoned just because the first attempt failed.
    """
    persona = config.commentary.persona or prompts.DEFAULT_PERSONA
    cfg = config.commentary
    idx = {c.id: i for i, c in enumerate(chunks)}
    by_chunk = {c.id: c for c in chunks}
    by_cluster = {c.id: c for c in clusters}
    accepted: list[tuple[Candidate, str, str]] = []   # candidate, script, value_added
    skipped: list[Skipped] = []
    attempts: list[CommentaryAttempt] = []

    def judge(cl: ArgumentCluster, heard: str, cand: Candidate, script: str) -> JudgeOut | None:
        messages = prompts.judge_messages(source=heard, claim=cl.claim, angle=cand.reason, script=script, moment=cand.anchor_text)
        key = cache_key(prompts.JUDGE_VERSION, llm.fingerprint, config.llm.temperature, messages)
        cached = cache.get(key)
        if cached:
            return JudgeOut.model_validate(cached)
        out = generate_structured(llm, JudgeOut, messages, max_tokens=300, temperature=0.0, max_retries=config.llm.max_retries,
                                  failure_dir=failure_dir, tag=f"judge_{cand.cluster_id}")
        if out is not None:
            cache.put(key, out.model_dump(mode="json"))
        return out

    def attempt(cand: Candidate, kind: str, label: str) -> bool:
        cl = by_cluster[cand.cluster_id]
        first, upto = idx[cl.chunk_ids[0]], idx[cand.chunk_id]
        # What the viewer has heard AT THE PAUSE: up to the sentence that prompted the thought, not to the end of its chunk.
        heard, next_in_argument = anchoring.heard_and_next(cl, by_chunk, chunks[upto], cand.beat_index)
        seen_by_viewer = " ".join(x for x in (heard, cl.claim, cl.analogy) if x)
        prior = [s for _, s, _ in sorted(accepted, key=lambda t: t[0].source_timestamp)][-3:]
        after_words = " ".join(x for x in (next_in_argument, text_after(chunks, upto)) if x).split()
        following = " ".join(after_words[:60]) or None        # what is still to come, without spoiling more than a sentence or two
        messages = prompts.commentary_messages(
            persona=persona, angle_type=cand.category, angle=cand.reason, why_interesting=cand.why_interesting, stress=cand.stress_test,
            max_words=cand.max_words, target_words=cand.target_words, earlier=text_before(chunks, first), heard=heard,
            following=following,
            claim=cl.claim, analogy=cl.analogy, already_said=prior, delivery=cand.delivery, moment=cand.anchor_text,
            trigger_quote=cand.trigger_quote, programmer_connection=cand.programmer_connection)
        tag = f"{label} {cand.cluster_id}/{cand.category}"

        def record(tries: int, text: str, quality: QualityCheck | None, outcome: str, reason: str) -> None:
            attempts.append(CommentaryAttempt(cluster_id=cand.cluster_id, chunk_id=cand.chunk_id, angle=cand.reason, try_no=tries + 1, kind=kind,
                                              text=text, quality=quality, outcome=outcome, reason=reason))
            if outcome == "rejected":
                rules = "; ".join(f"{f.id} ({f.severity})" for f in quality.failures) if quality else "no draft"
                _log.info("%s try %d: REJECTED | failed rule(s): %s | score %s (confidence %s)", tag, tries + 1, rules,
                          f"{quality.final_score:g}" if quality else "-", f"{quality.confidence:.0%}" if quality else "-")
                _log.info("    draft: \"%s\"", text[:400] if text else "(nothing written)")
                _log.info("    why: %s", reason)
            else:
                _log.info("%s try %d: %s (score %s, %s)", tag, tries + 1, "ACCEPTED" if outcome == "accepted" else "ACCEPTED WITH WARNINGS",
                          f"{quality.final_score:g}" if quality else "-", quality.checked_by if quality else "-")
                if outcome != "accepted" and quality:
                    _log.info("    weaknesses: %s", "; ".join(f"{f.id}: {f.detail}" for f in quality.failures))

        last_reason, last_quality = "", None
        for tries in range(cfg.max_retries + 1):
            key = cache_key(prompts.COMMENTARY_VERSION, llm.fingerprint, config.llm.temperature, messages)
            cached = cache.get(key)
            draft = CommentaryDraft.model_validate(cached) if cached else None
            if draft is None:
                draft = generate_structured(llm, CommentaryDraft, messages, max_tokens=500, temperature=config.llm.temperature,
                                            max_retries=config.llm.max_retries, failure_dir=failure_dir, tag=f"commentary_{cand.cluster_id}_a{tries}")
                if draft is not None:
                    cache.put(key, draft.model_dump(mode="json"))
            if draft is None:
                record(tries, "", None, "rejected", "the model gave no valid reply")
                skipped.append(Skipped(chunk_id=cand.chunk_id, stage="generation", reason="the model gave no valid reply"))
                return False
            if draft.skip:
                record(tries, "", None, "rejected", "the model decided it had nothing to say")
                skipped.append(Skipped(chunk_id=cand.chunk_id, stage="generation", reason="the model decided it had nothing to say"))
                return False
            script = sanitize_script(draft.script)
            value_added = draft.value_added.strip()
            if len(value_added.split()) < 3:
                value_added = cand.why_interesting        # never reject a comment (least of all a blurt) for a missing or terse summary line
            structural = validate_script(script, value_added, source_text=seen_by_viewer, max_words=cand.max_words,
                                         prior_scripts=[s for _, s, _ in accepted], delivery=cand.delivery)
            quality = check_quality(script, source_text=seen_by_viewer, angle_type=cand.category, min_new_ratio=cfg.min_new_word_ratio,
                                    delivery=cand.delivery or None, programmer_connection=bool(cand.programmer_connection))
            if structural:
                quality = _with_hard_failures(quality, structural)
            elif quality.usable and cfg.quality_check:
                verdict = judge(cl, heard, cand, script)
                if verdict is None:
                    quality = quality.model_copy(update={"checked_by": "rules (the model judge gave no valid answer)"})
                else:
                    quality = merge_judgement(quality, verdict, cfg.min_quality_score, cfg.judge_reject_below)
            last_reason, last_quality = quality.reason, quality
            if quality.verdict == "pass" or (quality.verdict == "warn" and cfg.accept_with_warnings):
                record(tries, script, quality, "accepted" if quality.verdict == "pass" else "accepted_with_warnings", "")
                accepted.append((cand, script, value_added))
                return True
            record(tries, script, quality, "rejected", quality.reason)
            if tries < cfg.max_retries:
                messages = messages + [{"role": "assistant", "content": draft.model_dump_json()},
                                       {"role": "user", "content": prompts.rewrite_feedback([f.detail for f in quality.failures] or [quality.reason])}]
        skipped.append(Skipped(chunk_id=cand.chunk_id, stage="quality", reason=last_reason))
        return False

    selected_sorted = sorted(selection.selected, key=lambda c: c.source_timestamp)
    failed_spots: list[Candidate] = []
    for n, cand in enumerate(selected_sorted, 1):
        if not attempt(cand, "selected", f"write {n}/{len(selected_sorted)}"):
            failed_spots.append(cand)

    if failed_spots and selection.reserve:
        _log.info("%d selected thought(s) could not be written; trying the reserve thought held for each of those spots",
                  len(failed_spots))
        for cand in failed_spots:
            alt = next((r for r in selection.reserve if abs(r.source_timestamp - cand.source_timestamp) < cfg.min_gap_seconds
                       and not any(abs(a.source_timestamp - r.source_timestamp) < cfg.min_gap_seconds for a, _, _ in accepted)), None)
            if alt is not None:
                attempt(alt, "reserve", f"reserve for {cand.cluster_id}")

    accepted.sort(key=lambda t: t[0].source_timestamp)
    items = [
        CommentaryItem(
            id=f"commentary_{k:03d}", chunk_id=c.chunk_id, cluster_id=c.cluster_id, source_timestamp=c.source_timestamp,
            reaction_type=c.reaction_type, category=c.category, reason=c.reason, why_interesting=c.why_interesting,
            commentary_value=c.commentary_value, rank_score=c.rank_score, script=s, value_added=v, word_count=len(s.split()),
            duration_estimate=round(len(s.split()) / cfg.words_per_second, 3), delivery=c.delivery, trigger_quote=c.trigger_quote,
            anchor_text=c.anchor_text, programmer_connection=c.programmer_connection,
        )
        for k, (c, s, v) in enumerate(accepted, 1)
    ]
    return items, skipped, attempts
