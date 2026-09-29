"""`commentary debug <project>`: the whole story of one project, argument by argument.

For every argument it answers, in order: what was said, what does it claim, what did the model notice when it stress-tested it,
which angles did it find, which was selected and why, what was written, did it pass the quality check, and if not, why not.
That is what lets you tell WHICH step failed: understanding, finding an angle, choosing, writing, or validating.
Reads only files already on disk; never touches a model.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from commentary.domain.analysis import AnglesFile, ArgumentsFile, ChunksFile, UnderstandingFile
from commentary.domain.commentary import CommentaryFile, SelectionFile
from commentary.domain.transcript import Transcript
from commentary.intelligence.planner import rank_score


def _load(model, path: Path):
    return model.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None


def _yn(flag: bool) -> str:
    return "yes" if flag else "no"


def rejection_summary(sel: SelectionFile | None, written: CommentaryFile | None) -> list[str]:
    """Why content is being discarded, counted by the exact rule. The first thing to read when a video gets few comments."""
    lines: list[str] = []
    if sel is not None:
        held = Counter(d.rule for d in sel.decisions if d.status == "rejected")
        reserve = sum(1 for d in sel.decisions if d.status == "reserve")
        lines.append(f"angles: {len(sel.decisions)} considered, {len(sel.selected)} selected, {reserve} in reserve, {sum(held.values())} rejected")
        for rule, n in held.most_common():
            lines.append(f"  rejected {n} x {rule}")
    if written is not None:
        rejected = [a for a in written.attempts if a.outcome == "rejected"]
        by_rule = Counter(f"{f.id} ({f.severity})" for a in rejected if a.quality for f in a.quality.failures)
        warned = [a for a in written.attempts if a.outcome == "accepted_with_warnings"]
        lines.append(f"drafts: {len(written.attempts)} written, {sum(a.outcome == 'accepted' for a in written.attempts)} accepted, "
                     f"{len(warned)} accepted with warnings, {len(rejected)} rejected")
        for rule, n in by_rule.most_common():
            lines.append(f"  rejected drafts broke {n} x {rule}")
        weak = Counter(f.id for a in warned if a.quality for f in a.quality.failures)
        for rule, n in weak.most_common():
            lines.append(f"  accepted despite {n} x {rule}")
    return lines


def build_report(where, *, full: bool = False) -> list[str]:
    r = where if isinstance(where, Path) else Path(where.root)     # a project (Workspace) or a plain directory
    out: list[str] = []
    add = out.append

    tr = _load(Transcript, r / "transcript" / "transcript.json")
    add("=== 1. TRANSCRIPT ===")
    if tr is None:
        add("(not created yet: run `commentary analyze`)")
    else:
        words = [w for s in tr.segments for w in s.words]
        low = [w for w in words if w.probability is not None and w.probability < 0.5]
        add(f"{len(tr.segments)} segment(s), {tr.word_count} word(s), language={tr.language}, duration={tr.duration:.1f}s, "
            f"{len(low)} low-confidence word(s) (<50%)")
        for s in (tr.segments if full else tr.segments[:40]):
            add(f"  [{s.start:6.1f}s-{s.end:6.1f}s] {s.text}")
        if not full and len(tr.segments) > 40:
            add(f"  ... {len(tr.segments) - 40} more segment(s); use --full")
        if low:
            add("  doubtful words: " + ", ".join(f"{w.word.strip()!r}@{w.start:.1f}s ({w.probability:.0%})" for w in low[:15]))

    understanding = _load(UnderstandingFile, r / "analysis" / "understanding.json")
    add("")
    add("=== 2. GLOBAL UNDERSTANDING (watched once, before any thought is generated) ===")
    if understanding is None:
        add("(not created yet)")
    else:
        u = understanding.understanding
        add(f"({understanding.words_seen} word(s) seen" + (", TRUNCATED - this is a long video and only the start was understood in one pass"
                                                            if understanding.truncated else "") + ")")
        add(f"  - overall_topic: {u.overall_topic or '(none given)'}")
        add(f"  - main_thesis: {u.main_thesis or '(none given)'}")
        for label, items in (("major_arguments", u.major_arguments), ("claims", u.claims), ("assumptions", u.assumptions),
                             ("comparisons", u.comparisons), ("contradictions", u.contradictions), ("uncertainties", u.uncertainties),
                             ("controversial_claims", u.controversial_claims), ("potential_misconceptions", u.potential_misconceptions),
                             ("missing_context", u.missing_context), ("interesting_implications", u.interesting_implications),
                             ("examples", u.examples), ("conclusions", u.conclusions)):
            add(f"  - {label}: " + ("; ".join(items) if items else "(none identified)"))
        add(f"  - speaker_position: {u.speaker_position or '(none given)'}")
        add(f"  - argument_progression: {u.argument_progression or '(none given)'}")

    chunks = _load(ChunksFile, r / "analysis" / "chunks.json")
    add("")
    add("=== 3. CHUNKS (the units the argument grouping starts from) ===")
    if chunks is None:
        add("(not created yet)")
    else:
        for c in chunks.chunks:
            add(f"  {c.id}  {c.start:6.1f}s-{c.end:6.1f}s  snap_at {c.snap_at:6.2f}s  {c.word_count:3d} words  {c.text[:90]}")

    args = _load(ArgumentsFile, r / "analysis" / "arguments.json")
    angles = _load(AnglesFile, r / "analysis" / "angles.json")
    sel = _load(SelectionFile, r / "commentary" / "selection.json")
    written = _load(CommentaryFile, r / "commentary" / "commentary.json")
    voiced = _load(CommentaryFile, r / "commentary" / "voiced.json")

    add("")
    add("=== 4. ARGUMENTS ===")
    if args is None:
        add("(not created yet)")
        return out
    add(f"{len(args.clusters)} argument(s) from {len(chunks.chunks) if chunks else '?'} chunk(s)")
    for note in args.repairs:
        add(f"  repair: {note}")
    if args.failed_windows:
        add(f"  the model gave no valid grouping for {args.failed_windows} window(s); see logs/llm_failures/")

    angles_by = {a.cluster_id: a for a in (angles.items if angles else [])}
    decisions = [d for d in (sel.decisions if sel else [])]
    attempts = [a for a in (written.attempts if written else [])]
    final = {i.cluster_id for i in (voiced.items if voiced else (written.items if written else []))}

    for cl in args.clusters:
        add("")
        add("-" * 78)
        add(f"ARGUMENT/CONTEXT  ({cl.id})")
        add(f"  - source time: {cl.start:.1f}s-{cl.end:.1f}s (interruption point {cl.snap_at:.2f}s; chunks {cl.chunk_ids[0]}..{cl.chunk_ids[-1]})")
        add(f"  - transcript context: \"{cl.text}\"")
        add(f"  - underlying claim: {cl.claim or '(the model gave none)'}")
        add(f"  - argument cluster: {len(cl.chunk_ids)} chunk(s), kind={cl.kind}" + (f", builds as: {cl.structure}" if cl.structure else "")
            + (f", comparison drawn: {cl.analogy}" if cl.analogy else ""))
        if cl.kind == "filler":
            add("  (filler: nothing to comment on)")
            continue
        a = angles_by.get(cl.id)
        if a is None:
            add("  STRESS TEST / ANGLES: (none: the model gave no valid answer for this argument, or `analyze` has not run)")
            continue
        st = a.stress_test
        add("STRESS TEST")
        for label, text in (("first reaction", st.first_reaction), ("what struck it", st.tension), ("evidence/premise", st.premise), ("assumption", st.assumption), ("alternative readings", st.alternative),
                            ("comparison", st.comparison), ("what is missing", st.missing), ("what follows", st.consequence),
                            ("what an expert would question", st.expert_question), ("engineer's own perspective", st.personal_angle)):
            add(f"  - {label}: {text}")
        add("POSSIBLE COMMENTARY ANGLES")
        if not a.angles:
            add("  (none: the model decided it had nothing worth adding)")
        for i, ang in enumerate(a.angles, 1):
            add(f"  {i}. angle: {ang.angle}")
            add(f"     type: {ang.type}   delivery: {ang.delivery or 'unspecified'}")
            add(f"     triggered by: \"{ang.trigger_quote}\"" if ang.trigger_quote else "     triggered by: (no quote given)")
            if ang.programmer_connection:
                add(f"     engineering parallel: {ang.programmer_connection}")
            add(f"     why interesting: {ang.why_interesting}")
            add(f"     value: {ang.value}  novelty: {ang.novelty}  confidence: {ang.confidence}  -> rank {rank_score(ang):.1f}")

        mine = [d for d in decisions if d.cluster_id == cl.id]
        chosen = [d for d in mine if d.status == "selected"]
        add("SELECTED ANGLE(S)")  # an argument may earn none, one, or several distinct thoughts - there is no per-argument cap
        if sel is None:
            add("  (selection has not run yet: `commentary generate`)")
        elif chosen:
            for d in chosen:
                add(f"  - angle: {d.angle}")
                add(f"  - reasoning: {d.reason}   [rule: {d.rule}]")
                add(f"  - lands after: \"{d.anchor_text[:140]}\"  [{d.anchor or 'unknown'}]")
            add(f"  - interruption justified: yes ({len(chosen)} thought(s))")
        else:
            for d in mine:
                add(f"  - {d.status} (score {d.rank_score:.1f}, rule: {d.rule}): {d.reason}   [\"{d.angle[:110]}\"]")
            if not mine:
                add("  - reasoning: the model proposed no angle for this argument")
            add("  - interruption justified: no")

        mine_attempts = [t for t in attempts if t.cluster_id == cl.id]
        if mine_attempts:
            add("GENERATED COMMENTARY")
        for t in mine_attempts:
            add(f"  attempt {t.try_no}{' (reserve angle)' if t.kind == 'reserve' else ''}: {t.outcome.upper()}")
            add(f"  - text: {t.text or '(nothing written)'}")
            if t.quality:
                q = t.quality
                add(f"  QUALITY CHECK ({q.checked_by}) verdict: {q.verdict}")
                add(f"  - adds_new_value: {_yn(q.adds_new_value)}")
                add(f"  - conversational: {_yn(q.conversational)}")
                add(f"  - source_specific: {_yn(q.source_specific)}")
                add(f"  - actual_thought: {_yn(q.actual_thought)}")
                add(f"  - generic_narration: {_yn(q.generic_narration)}" + (f"  ({', '.join(q.generic_phrases)})" if q.generic_phrases else ""))
                add(f"  - paraphrase: {_yn(q.paraphrase)}")
                add(f"  - forced_expertise: {_yn(q.forced_expertise)}")
                add(f"  - final_score/reason: {q.final_score:g} (confidence {q.confidence:.0%}) / {q.reason}")
                if q.failures:
                    add("  - failed rules: " + "; ".join(f"{f.id} ({f.severity})" for f in q.failures))
            if t.outcome == "rejected":
                add(f"  REJECTION REASON: {t.reason}")
            elif t.outcome == "accepted_with_warnings":
                add("  USED WITH WARNINGS: only soft weaknesses, so it is kept (mediocre beats silence)")
        if chosen and not mine_attempts and written is not None:
            add("  (selected, but nothing was written: see the commentary stage log)")
        add(f"RESULT: {'a comment is in the final video' if cl.id in final else 'no comment for this argument'}")

    add("")
    add("=== 5. SUMMARY ===")
    if sel:
        st = sel.stats
        add(f"no duration ceiling and no per-argument cap; planned {st.planned_seconds:.1f}s of a {st.source_duration:.1f}s source"
            + (f", measured {st.final_seconds:.1f}s after voicing" if st.final_seconds is not None else ""))
    add(f"comments in the final video: {len(final)}")
    add("")
    add("=== 6. WHY CONTENT WAS DISCARDED ===")
    for line in rejection_summary(sel, written):
        add(line)
    return out
