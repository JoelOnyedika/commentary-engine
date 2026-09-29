"""Stage: stress-test each argument, then list what a smart listener could add. Ranking and the decision to interrupt happen later."""
from __future__ import annotations

from pathlib import Path

from commentary.config import AppConfig
from commentary.domain.analysis import ArgumentCluster, Chunk, ClusterAngles, VideoUnderstanding
from commentary.intelligence import prompts
from commentary.intelligence.cache import ItemCache, cache_key
from commentary.intelligence.context import text_after, text_before
from commentary.intelligence.planner import rank_score
from commentary.intelligence.structured import generate_structured
from commentary.logging_setup import get_logger
from commentary.providers.base import LLMProvider

_log = get_logger("ANGLES")


def run_angles(clusters: list[ArgumentCluster], chunks: list[Chunk], llm: LLMProvider, config: AppConfig, *,
               cache: ItemCache, failure_dir: Path, understanding: VideoUnderstanding | None = None) -> tuple[list[ClusterAngles], list[str]]:
    a = config.analysis
    persona = config.commentary.persona or prompts.DEFAULT_PERSONA
    index = {c.id: i for i, c in enumerate(chunks)}
    found: list[ClusterAngles] = []
    failed: list[str] = []
    todo = [c for c in clusters if c.kind != "filler"]
    for n, cl in enumerate(todo, 1):
        first, last = index[cl.chunk_ids[0]], index[cl.chunk_ids[-1]]
        # What the commentator already thought earlier in the video, so a thought is not repeated and can build on the last one.
        earlier = [f"{ang.type.replace('_', ' ')}: {ang.angle}" for f in found for ang in f.angles][-4:]
        messages = prompts.angles_messages(cl, chunks[first:last + 1], text_before(chunks, first), text_after(chunks, last), persona,
                                           understanding=understanding, earlier_thoughts=earlier or None)
        key = cache_key(prompts.ANGLES_VERSION, llm.fingerprint, config.llm.temperature, a.max_tokens_angles, messages)
        cached = cache.get(key)
        out = ClusterAngles.model_validate(cached) if cached else None
        if out is not None:
            _log.info("%s (%d/%d): cached", cl.id, n, len(todo))
        else:
            _log.info("%s (%d/%d): listening to the argument and collecting thoughts", cl.id, n, len(todo))
            out = generate_structured(llm, ClusterAngles, messages, max_tokens=a.max_tokens_angles, temperature=config.llm.temperature,
                                      max_retries=config.llm.max_retries, failure_dir=failure_dir, tag=f"angles_{cl.id}")
            if out is not None:
                cache.put(key, out.model_dump(mode="json"))
        if out is None:
            failed.append(cl.id)
            _log.warning("%s: no valid answer from the model", cl.id)
            continue
        angles, seen = [], set()
        for angle in out.angles:
            sig = " ".join(angle.angle.lower().split())
            if sig in seen:
                continue
            seen.add(sig)
            if angle.after_chunk and angle.after_chunk not in cl.chunk_ids:
                _log.info("%s: after_chunk %r is not in this argument; using its end", cl.id, angle.after_chunk)
                angle = angle.model_copy(update={"after_chunk": ""})
            angles.append(angle)
        out = out.model_copy(update={"cluster_id": cl.id, "angles": angles})
        found.append(out)
        st = out.stress_test
        _log.info("%s notes: first reaction: %s | tension: %s | premise: %s | assumption: %s | alternative: %s | comparison: %s | "
                  "missing: %s | consequence: %s | expert: %s | own perspective: %s", cl.id, st.first_reaction, st.tension, st.premise,
                  st.assumption, st.alternative, st.comparison, st.missing, st.consequence, st.expert_question, st.personal_angle)
        if not angles:
            _log.info("%s: the model found nothing worth adding", cl.id)
        for i, ang in enumerate(angles, 1):
            _log.info("    thought %d [%s/%s] rank %4.1f (value %d, novelty %d, confidence %d): %s", i, ang.type, ang.delivery or "?",
                      rank_score(ang), ang.value, ang.novelty, ang.confidence, ang.angle)
            _log.info("            trigger: \"%s\" | why interesting: %s", ang.trigger_quote, ang.why_interesting)
            if ang.programmer_connection:
                _log.info("            engineering parallel: %s", ang.programmer_connection)
    return found, failed
