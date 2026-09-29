"""Engineering diagnostics for the commentator's thinking. Structured facts only: never hidden chain-of-thought.

Two files, written next to selection.json/commentary.json after `commentary generate`:

  thought_mapping.json  - EVERY thought the commentator had (kept or not): its category, delivery, the words that triggered it,
                          whether/how it was anchored to the source, the sentence the pause follows, the exact source time,
                          its rank, the engineering parallel if any, and the rule that kept or rejected it, with the reason.
  quality_reviews.json  - every attempt to write a thought: the text, the verdict, every rule that fired (hard/soft) and the
                          editor's score, so "why did this line get through / get thrown away" always has an answer.

How these map to the pipeline's other artifacts (nothing is duplicated, only the two missing views are added):
  video_understanding -> analysis/understanding.json      argument_map      -> analysis/arguments.json
  commentator_brain   -> analysis/angles.json (notes + thoughts)
  thought_selection   -> commentary/selection.json        commentary_attempts -> commentary/commentary.json ("attempts")
"""
from __future__ import annotations

import json
from pathlib import Path

from commentary.domain.commentary import CommentaryFile, SelectionFile


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_thought_mapping(path: Path, sel: SelectionFile, written: CommentaryFile) -> None:
    said = {(i.cluster_id, i.chunk_id, i.source_timestamp): i for i in written.items}
    rows = []
    for d in sel.decisions:
        cand = next((c for c in sel.selected + sel.reserve if c.cluster_id == d.cluster_id and c.reason[:300] == d.angle), None)
        used = said.get((cand.cluster_id, cand.chunk_id, cand.source_timestamp)) if cand else None
        rows.append({
            "argument": d.cluster_id, "claim": d.claim, "category": d.category, "reaction_type": d.reaction_type.value,
            "thought": d.angle, "delivery": d.delivery or "unspecified", "trigger_quote": d.trigger_quote,
            "anchor_method": d.anchor or "none", "anchor_sentence": d.anchor_text,
            "source_timestamp": cand.source_timestamp if cand else None, "rank_score": d.rank_score,
            "programmer_connection": d.programmer_connection or None, "status": d.status, "rule": d.rule, "reason": d.reason,
            "spoken": used.script if used else None,
        })
    _write(path, {"version": 1, "thoughts": rows,
                  "summary": {"considered": len(rows), "selected": sum(r["status"] == "selected" for r in rows),
                              "reserve": sum(r["status"] == "reserve" for r in rows), "rejected": sum(r["status"] == "rejected" for r in rows),
                              "spoken": len(written.items)}})


def write_quality_reviews(path: Path, written: CommentaryFile) -> None:
    rows = []
    for t in written.attempts:
        q = t.quality
        rows.append({
            "argument": t.cluster_id, "chunk": t.chunk_id, "thought": t.angle, "try": t.try_no, "kind": t.kind, "outcome": t.outcome,
            "text": t.text, "reason": t.reason,
            "verdict": q.verdict if q else None, "score": q.final_score if q else None, "checked_by": q.checked_by if q else None,
            "hard_failures": [{"rule": f.id, "detail": f.detail} for f in (q.failures if q else []) if f.severity == "hard"],
            "warnings": [{"rule": f.id, "detail": f.detail} for f in (q.failures if q else []) if f.severity == "soft"],
        })
    _write(path, {"version": 1, "attempts": rows})
