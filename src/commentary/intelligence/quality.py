"""Is this draft an actual thought, or generic narration? The ten questions, answered, as a FLOOR (not a gate).

Two layers:
  1. RULES (here, deterministic, free): measurable symptoms of narrator-style output. Always run.
  2. A JUDGE (an LLM call, unless the rules already rejected the draft): an editor answers the same questions in words.

Every rule has an id and a severity:
  * HARD  - never acceptable: pure narration, restating the source, explaining a reference, forcing software into a topic
            that did not call for it, or too short to be a thought.
  * SOFT  - a weakness (thin on new content, not very specific, essay-like...). A draft with only soft weaknesses gets a
            WARNING and is used if nothing better exists: a mediocre comment beats silence on a channel where the commentary
            is the product.
verdict: pass (nothing failed) | warn (soft only) | reject (any hard rule failed).
"""
from __future__ import annotations

import re

from commentary.domain.commentary import JudgeOut, QualityCheck, RuleResult

# Phrases that are common symptoms of narrator-style output. Not banned outright: they trigger scrutiny.
GENERIC_PATTERNS: list[tuple[str, str]] = [
    (r"\bbold claim\b", "'bold claim'"),
    (r"\b(that'?s|that is|this is|what) an? (really |very |truly )?(interesting|good|great|important|fascinating) (point|question|observation)\b", "'an interesting point'"),
    (r"\bthis is significant\b|\bsignificant because\b", "'this is significant because'"),
    (r"\bremains to be seen\b", "'it remains to be seen'"),
    (r"\bmore (evidence|data|proof)\b", "'we need more evidence'"),
    (r"\bhighlights? the importance\b", "'this highlights the importance of'"),
    (r"\bthe speaker\b|\b(he|she|they) (is|are) (essentially |basically )?(saying|suggesting|claiming)\b|\b(essentially|basically) saying\b", "'the speaker is essentially saying'"),
    (r"\b(major|significant|profound|far-reaching) implications\b", "'major implications'"),
    (r"\bit'?s important to (remember|note|understand)\b", "'it's important to remember'"),
    (r"\braises? (an )?important questions?\b", "'this raises an important question'"),
    (r"\bin other words\b", "'in other words'"),
    (r"^\W*ultimately\b|\bultimately,", "'ultimately'"),
    (r"\bthis (demonstrates|illustrates) that\b", "'this demonstrates that'"),
    (r"\bnot as significant\b|\bmight not be as\b", "'might not be as significant'"),
]
_GENERIC = [(re.compile(p, re.IGNORECASE), label) for p, label in GENERIC_PATTERNS]

NARRATOR_OPENER = re.compile(
    r"^\W*(in this (clip|video|segment|part)|the (speaker|video|narrator|host|presenter|creator)\b|"
    r"this (clip|video) (is|shows|discusses|talks))", re.IGNORECASE)
_DEFINITIONAL = re.compile(r"^\W*[A-Z][\w-]*(?: [A-Z][\w-]*)? is (?:already |actually |just |basically )?(?:a|an|the|one of the)\b")
_OPINION = re.compile(r"\b(i|i'm|i'd|i'll|i've|we|we're|we've|my|honestly|that's|which is why|the problem|the weird|the catch|the part|the thing)\b", re.IGNORECASE)
_CONTRAST = re.compile(r"\b(but|however|whereas|unlike|except|although|though|while|yet|instead|rather than)\b", re.IGNORECASE)
_REASONING = re.compile(
    r"\b(because|but|so|if|unless|which means|meaning|whereas|while|however|except|instead|than|although|though|until|"
    r"doesn'?t|isn'?t|aren'?t|can'?t|won'?t|wouldn'?t|not|only|even|actually|still|means|why|how|would|could|then)\b", re.IGNORECASE)
_ESSAY = re.compile(r"\b(furthermore|moreover|in conclusion|additionally|thus|hence|therefore|consequently|nevertheless|notwithstanding|it is worth noting)\b", re.IGNORECASE)
_MARKUP = re.compile(r"[*_#`]|\n\s*[-•]")

# Software vocabulary, for one purpose: noticing when a comment drags programming into a topic that did not call for it.
# STRONG = words that are (almost) always about software. BROAD adds words that show the SOURCE is itself technical, so the
# rule does not apply to a video that really is about software.
SOFTWARE_STRONG = frozenset("""python javascript typescript database databases software programming programmer programmers api apis
compiler compilers debugging codebase github docker kubernetes sql linux git backend frontend refactor refactoring devops""".split())
SOFTWARE_BROAD = SOFTWARE_STRONG | frozenset("""code coding coder server servers rust java react benchmark benchmarks runtime engineer engineers
engineering computer computers computing technology tech ai app apps hack hacked hacking hacker file files data algorithm algorithms
internet network networks cyber malware virus encryption password exploit vulnerability cpu gpu chip processor program programs
stockfish chess machine machines automation automated""".split())

_STOP = frozenset("""
a about above after again all also am an and any are aren't as at be because been before being below between both but by
can can't cannot could couldn't did didn't do does doesn't doing don't down during each even ever few for from further
get got had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself just let's like lot me more most much mustn't my myself
no nor not now of off on once one only or other ought our ours ourselves out over own really same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd
they'll they're they've this those through to too under until up us very was wasn't we we'd we'll we're we've were weren't
what what's when when's where where's which while who who's whom why why's will with won't would wouldn't yeah yes you you'd
you'll you're you've your yours yourself yourselves okay actually thing things way going gets get getting got make makes
made say says said saying see seen kind sort little big many well still sure right""".split())
_TOKEN = re.compile(r"[a-z0-9']+")


def content_words(text: str) -> set[str]:
    out = set()
    for t in _TOKEN.findall(text.lower()):
        t = t.strip("'")
        if len(t) < 3 or t in _STOP:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                      # engineers -> engineer
        out.add(t)
    return out


def generic_hits(text: str) -> list[str]:
    return [label for rx, label in _GENERIC if rx.search(text)]


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    toks = _TOKEN.findall(text.lower())
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def _words(text: str) -> set[str]:
    return {t.strip("'") for t in _TOKEN.findall(text.lower())}


# How short a spoken reaction may be, by how it is delivered. A blurt ("Wait, really?") is a real reaction; the old single
# 8-word floor made every blurt impossible. (None = legacy behaviour for callers that do not say how it is delivered.)
DELIVERY_MIN_WORDS = {"blurt": 1, "short": 4, "developed": 8}
DELIVERY_THOUGHT_WORDS = {"blurt": 1, "short": 6, "developed": 18}


def forced_software(script: str, source_text: str, declared: bool = False) -> str | None:
    """A reason if the comment drags software in where the topic did not: as its opening move, or repeatedly. None otherwise.

    `declared` = the commentator stated a specific engineering parallel for this thought (programmer_connection). A real
    parallel naturally uses a few software words, so the repetition limit rises from 2 to 3; opening with software stays
    a hard failure either way ("never as your opening move")."""
    if _words(source_text) & SOFTWARE_BROAD:
        return None                                      # the source is technical itself; software talk is on topic
    first = re.split(r"(?<=[.!?])\s+", script.strip(), maxsplit=1)[0]
    opener = sorted(_words(first) & SOFTWARE_STRONG)
    anywhere = sorted(_words(script) & SOFTWARE_STRONG)
    if opener:
        return "it opens with a software reference (" + ", ".join(opener) + ") on a topic that is not about software"
    if len(anywhere) >= (3 if declared else 2):
        return "it keeps reaching for software (" + ", ".join(anywhere) + ") on a topic that is not about software"
    return None


def check_quality(script: str, *, source_text: str, angle_type: str = "", min_new_ratio: float = 0.4,
                  delivery: str | None = None, programmer_connection: bool = False) -> QualityCheck:
    """Rules only. `source_text` is everything the viewer has heard about this argument (plus the speaker's claim)."""
    words = script.split()
    n = len(words)
    hits = generic_hits(script)
    mine, theirs = content_words(script), content_words(source_text)
    shared = mine & theirs
    overlap = len(shared) / max(1, len(mine))
    tri = _trigrams(script)
    tri_overlap = len(tri & _trigrams(source_text)) / len(tri) if len(tri) >= 4 else 0.0

    # Challenging a claim means quoting it ("nobody dies?"), and reasoning about an idea means using its vocabulary (a comment
    # about free will says "free" and "will"). Neither is restating. A restatement is a comment that ADDS almost nothing:
    # mostly the source's words and fewer than 3 words of its own; a question or quotation is only a copy if it is near-verbatim.
    quoting = "?" in script or '"' in script or "\u201c" in script
    new_words = len(mine - theirs)
    paraphrase = (overlap > 0.6 and new_words < 3) or tri_overlap > (0.75 if quoting else 0.4)
    adds_new_value = (1 - overlap) >= min_new_ratio and not paraphrase
    source_specific = len(shared) >= 2
    definitional = bool(_DEFINITIONAL.search(script)) and not _CONTRAST.search(script) and "?" not in script and not _OPINION.search(script)
    if delivery in DELIVERY_MIN_WORDS:
        hard_min, min_words = DELIVERY_MIN_WORDS[delivery], DELIVERY_THOUGHT_WORDS[delivery]
        reasons = bool(_REASONING.search(script)) or "?" in script or n >= 4 if delivery == "blurt" else bool(_REASONING.search(script))
    else:
        hard_min, min_words = 8, (10 if angle_type in ("agreement_with_reason", "humor") else 18)
        reasons = bool(_REASONING.search(script))
    actual_thought = n >= min_words and reasons and not definitional
    sentences = [s for s in re.split(r"[.!?]+", script) if s.strip()]
    avg_len = n / max(1, len(sentences))
    opener = bool(NARRATOR_OPENER.search(script))
    conversational = avg_len <= 30 and not opener and not _MARKUP.search(script) and not _ESSAY.search(script)
    hard_generic = len(hits) >= 2 or (len(hits) == 1 and (not actual_thought or n < 25))
    forced = forced_software(script, source_text, declared=programmer_connection)

    F: list[RuleResult] = []
    if n < hard_min:
        F.append(RuleResult(id="too_short", detail=f"only {n} words: too short to be a thought (minimum {hard_min})", severity="hard"))
    if opener:
        F.append(RuleResult(id="narrator_opener", detail="it opens like a narrator ('The speaker...', 'In this clip...')", severity="hard"))
    if hard_generic:
        F.append(RuleResult(id="generic_narration", detail="uses narrator phrases: " + ", ".join(hits), severity="hard"))
    elif hits:
        F.append(RuleResult(id="generic_phrase", detail="contains a narrator phrase: " + ", ".join(hits), severity="soft"))
    if definitional:
        F.append(RuleResult(id="explains_reference", detail="it explains what a named thing is instead of making a point about it", severity="hard"))
    if paraphrase:
        F.append(RuleResult(id="restates_source", detail=f"it mostly restates the source ({overlap:.0%} of its content words come from the source)", severity="hard"))
    elif not adds_new_value:
        F.append(RuleResult(id="low_new_content", detail=f"only {1 - overlap:.0%} of its content is new; at least {min_new_ratio:.0%} is wanted", severity="soft"))
    if forced:
        F.append(RuleResult(id="forced_expertise", detail=forced, severity="hard"))
    if not source_specific:
        F.append(RuleResult(id="not_source_specific", detail="it is not specific to this argument (shares fewer than 2 content words with it)", severity="soft"))
    if not actual_thought and not definitional:
        F.append(RuleResult(id="no_developed_thought", detail=f"it does not develop a thought (about {min_words}+ words with some reasoning in them are expected)", severity="soft"))
    if not conversational and not opener:
        F.append(RuleResult(id="essay_style", detail="it reads like an essay, not like someone speaking (long sentences, formal connectives or markup)", severity="soft"))

    hard = [f for f in F if f.severity == "hard"]
    soft = [f for f in F if f.severity == "soft"]
    score = max(0.0, round(10 - 3 * len(hard) - 1.5 * len(soft), 1))
    verdict = "reject" if hard else "warn" if soft else "pass"
    return QualityCheck(
        adds_new_value=adds_new_value, conversational=conversational, source_specific=source_specific, actual_thought=actual_thought,
        generic_narration=hard_generic or definitional or (not source_specific and not actual_thought), paraphrase=paraphrase,
        forced_expertise=forced is not None, final_score=score, confidence=round(score / 10, 2), verdict=verdict, passed=verdict == "pass",
        reason="; ".join(f.detail for f in F) if F else "passes the rule checks", checked_by="rules", generic_phrases=hits, failures=F,
    )


def merge_judgement(rules: QualityCheck, judge: JudgeOut, min_score: int, reject_below: int = 2) -> QualityCheck:
    """The editor's verdict on a draft the rules did not reject. Its objections are warnings, except a score below `reject_below`."""
    F = list(rules.failures)
    seen = {f.id for f in F}

    def add(rule_id: str, detail: str, severity: str = "soft") -> None:
        if rule_id not in seen:
            seen.add(rule_id)
            F.append(RuleResult(id=rule_id, detail=detail, severity=severity))

    if not judge.adds_new_value:
        add("judge.adds_new_value", "the editor says it adds nothing the speaker did not already give")
    if not judge.source_specific:
        add("judge.source_specific", "the editor says it is not specific to this argument")
    if not judge.actual_thought:
        add("judge.actual_thought", "the editor says it is not an actual thought")
    if judge.generic_narration:
        add("judge.generic_narration", "the editor says it sounds like generic AI commentary")
    if judge.paraphrase:
        add("judge.paraphrase", "the editor says it mostly restates the source")
    if judge.forced_expertise:
        add("judge.forced_expertise", "the editor says it drags in software references the topic did not call for")
    if judge.score < reject_below:
        add("judge.score_floor", f"the editor scored it {judge.score}/10, below the floor of {reject_below}", "hard")
    elif judge.score < min_score:
        add("judge.score", f"the editor scored it {judge.score}/10 (a score of {min_score} is wanted)")
    conversational = rules.conversational or judge.conversational
    hard = [f for f in F if f.severity == "hard"]
    soft = [f for f in F if f.severity == "soft"]
    verdict = "reject" if hard else "warn" if soft else "pass"
    return QualityCheck(
        adds_new_value=judge.adds_new_value, conversational=conversational, source_specific=judge.source_specific,
        actual_thought=judge.actual_thought, generic_narration=judge.generic_narration, paraphrase=judge.paraphrase,
        forced_expertise=judge.forced_expertise or rules.forced_expertise, final_score=float(judge.score),
        confidence=round(judge.score / 10, 2), verdict=verdict, passed=verdict == "pass",
        reason=("; ".join(f.detail for f in F) + f". Editor: {judge.reason}") if F else judge.reason,
        checked_by="rules+model", generic_phrases=rules.generic_phrases, failures=F,
    )
