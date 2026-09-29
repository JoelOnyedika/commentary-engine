"""Behavioral regression run for the three topics from the task: AI/humanity, Tesla/3-6-9, God/free-will.

IMPORTANT — what this is and is not:
This sandbox has no llama-cpp-python, no downloaded GGUF weights, and 1 CPU / ~4GB RAM — nowhere near enough to run the
project's actual target model (a local 7B GGUF). So this script does NOT execute the real model; it feeds the REAL
pipeline code (anchoring.py, planner.py, quality.py, commentary_gen.py, the new prompts) a hand-written ScriptedLLM whose
answers are written to look like what a genuinely thoughtful reaction would contain for each topic (mirroring the TYPE of
thinking asked for, in new wording — never the task's example sentences verbatim).

What this run DOES prove, with real code: that a passage like this CAN now produce multiple, differently-sized, correctly
anchored, non-fact-checker thoughts without hitting the mechanical walls that were blocking it before (the 6s spacing, the
18-word/"reasoning-word" floor, the lack of any relevance check, the type catalogue being all claim-testing). What it
CANNOT prove is whether the actual local model, unprompted, will choose to generate exactly these thoughts — that needs a
real `commentary eval` run on real hardware, which is out of reach here (see the closing note this script prints).
"""
from pathlib import Path

from commentary.app.debug_report import build_report
from commentary.app.diagnostics import write_quality_reviews, write_thought_mapping
from commentary.app.evaluate import evaluate_transcript, load_transcript
from commentary.config import AppConfig
from commentary.domain.commentary import CommentaryFile, SelectionFile

FIX = Path("tests/fixtures")
OUT = Path("/tmp/regression")


def ang(type, angle, trigger="", why="", value=7, novelty=7, confidence=7, after_chunk="", delivery="short", programmer=""):
    return {"type": type, "angle": angle, "trigger_quote": trigger, "why_interesting": why or "adds a point the speaker never made",
            "value": value, "novelty": novelty, "confidence": confidence, "after_chunk": after_chunk, "delivery": delivery,
            "programmer_connection": programmer}


def write_for(angle_text, delivery):
    """A stand-in writer: turns the angle text into something speakable at roughly the right length for its delivery -
    a stand-in for the writing step, not a claim about what the real model would write word for word."""
    words = angle_text.split()
    if delivery == "blurt":
        text = " ".join(words[:8]).rstrip(".,") + ("?" if angle_text.rstrip().endswith("?") or "wait" in angle_text.lower() else ".")
    else:
        text = angle_text
    return {"skip": False, "script": text, "value_added": "A reaction the speaker didn't already give the viewer."}


import sys
sys.path.insert(0, "tests")
from fakes import ScriptedLLM, providers  # noqa: E402


def run(name, transcript_file, angles, groups, echo_probe=None):
    def writer(messages):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        angle_line = next(l for l in system.splitlines() if l.startswith("What just occurred to you"))
        angle_text = angle_line.split(": ", 1)[1]
        delivery = "blurt" if "This one is a blurt" in system else "developed" if "This one deserves room" in system else "short"
        if echo_probe and echo_probe in angle_text:
            from commentary.intelligence.prompts import _EX_SHORT
            return {"skip": False, "script": _EX_SHORT, "value_added": "It adds a specific point the speaker never made."}
            # ^ simulates a small model lapsing into copying the prompt's own bakery example verbatim
        return write_for(angle_text, delivery)

    llm = ScriptedLLM(claim="", angles=angles, groups=groups, writer=writer)
    where = evaluate_transcript(load_transcript(FIX / transcript_file), AppConfig(), providers(None, llm, None), OUT / name)
    sel = SelectionFile.model_validate_json((where / "commentary" / "selection.json").read_text())
    written = CommentaryFile.model_validate_json((where / "commentary" / "commentary.json").read_text())
    print(f"\n{'=' * 90}\n{name.upper()}\n{'=' * 90}")
    print(f"thoughts proposed: {len(sel.selected) + len(sel.reserve) + sum(1 for d in sel.decisions if d.status == 'rejected')}"
          f"  selected: {len(sel.selected)}  spoken: {len(written.items)}")
    for it in written.items:
        print(f"  [{it.source_timestamp:5.1f}s | {it.category:<20} | {it.delivery or '?':<9} | {len(it.script.split()):2d}w] "
              f"{it.script}")
    rejected = [d for d in sel.decisions if d.status == "rejected"]
    if rejected:
        print("  rejected before writing:")
        for d in rejected:
            print(f"    [{d.rule}] {d.reason}")
    if written.skipped:
        print("  dropped after writing:")
        for sk in written.skipped:
            print(f"    [{sk.reason[:100]}]")
    return where


# ------------------------------------------------------------------------------------------------- A: AI will end humanity
a1 = ang("question", "Hold on, what does end humanity even mean if there's no war, no explosions, and nobody dies?",
         trigger="no explosions, no gunfire, and no death", delivery="blurt", value=8, novelty=6)
a2 = ang("distinction", "So this isn't extinction, it's humans becoming irrelevant to what happens next, and that's a much stranger claim to defend.",
         trigger="not in the way that you might think", delivery="short", value=8, novelty=7)
a3 = ang("hidden_assumption", "The Neanderthal comparison assumes we looked at them and decided to get rid of them, and that's not actually how that extinction is understood.",
         trigger="wiped out by your ancestors", delivery="developed", value=8, novelty=8, confidence=6)
a4 = ang("distinction", "Also, that comparison skips a big difference: we had a survival instinct pushing us to compete with them, and there's no reason an AI would have that same drive by default.",
         trigger="other intelligent species", delivery="short", value=7, novelty=8)
# an unrelated, lexically-disconnected thought (the "calculator" failure mode) to prove anchoring now catches it
a_unrelated = ang("analogy_check", "A vending machine only dispenses what's already stocked, so the real bottleneck was always the restocking schedule, not the machine.",
                  delivery="short", value=8, novelty=7)
run("A_ai_humanity", "ai_humanity.txt", {"arg_0000": [a1, a2, a3, a4, a_unrelated]},
    groups=[["chunk_0000"], ["chunk_0001"]])   # the chunks are grouped as two, but both are short and MERGE into one cluster
                                                # (this is the real merge-small behaviour the audit flagged, seen live here)

# ------------------------------------------------------------------------------------------------------------- B: Tesla
b1 = ang("skeptical_challenge", "Saying he 'knew a secret' is doing a lot of work with zero mechanism given for what three, six and nine actually do.",
         trigger="a terrifying secret about reality", delivery="short", value=8, novelty=6, confidence=8)
b2 = ang("logical_leap", "Matter mostly being empty space is real physics, but that's a long way from proving the universe is a hologram.",
         trigger="quantum physics has proven Tesla was absolutely right", delivery="short", value=8, novelty=7, confidence=8)
b3 = ang("programmer_connection", "This is the kind of leap I see in bad architecture docs too: one true fact about the internals gets used to justify a completely separate conclusion.",
         trigger="quantum physics has proven Tesla was absolutely right", delivery="short", value=7, novelty=8,
         programmer="one accurate low-level detail (empty space / an internal implementation fact) doesn't license an unrelated high-level conclusion (hologram / a design claim)")
# a deliberate attempt to speak a verbatim prompt example, to prove echo-detection catches it even after writing
run("B_tesla_369", "tesla_369.txt", {"arg_0000": [b1, b2, b3, ang(
    "analogy_check", "A vending machine only dispenses what's already stocked, so the bottleneck was always restocking, not the machine.",
    delivery="short", value=8, novelty=7)]},   # the same unrelated-thought probe as in fixture A, on a different passage
    groups=[["chunk_0000"], ["chunk_0001", "chunk_0002"]],
    echo_probe="empty space")   # b2 mentions "empty space"; when it does, the writer tries to speak a verbatim PROMPT EXAMPLE instead

# --------------------------------------------------------------------------------------------------------- C: free will
c1 = ang("philosophical_tension", "If God already knew what you'd choose before you were born, the interesting question isn't whether it happens, it's whether knowing something causes it.",
         trigger="God knew every choice you would ever make", delivery="developed", value=8, novelty=8)
c2 = ang("distinction", "Knowing what you'll do isn't the same as making you do it, so foreknowledge alone doesn't obviously kill free will.",
         trigger="it was going to happen", delivery="short", value=8, novelty=7)
c3 = ang("question", "Wait, what does free will even mean here, being unpredictable, or just that the choice is genuinely yours?",
         trigger="free will is just an illusion", delivery="blurt", value=7, novelty=6)
c4 = ang("personal_take", "Honestly, my choice still being mine doesn't depend on whether someone else could have predicted it.",
         trigger="it feels like your decision", delivery="short", value=6, novelty=6)
run("C_free_will", "free_will.txt", {"arg_0000": [c1, c2, c3, c4]},
    groups=[["chunk_0000"], ["chunk_0001"], ["chunk_0002"]])

print(f"\n{'=' * 90}\nFull artifacts (selection.json, commentary.json, thought_mapping.json, quality_reviews.json, debug.txt) under {OUT}/*/")
print("REMINDER: the reactions above were hand-written to exercise the pipeline; whether the real local 7B model produces")
print("this quality of thought on its own has NOT been verified here (no llama-cpp-python / no GGUF weights / no GPU in this")
print("sandbox) - that requires `commentary eval tests/fixtures/<file>.txt` on the target machine.")
