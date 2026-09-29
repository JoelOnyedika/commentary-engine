"""The quality check: your bad examples must fail and your good examples must pass, for stated reasons."""
import pytest

from commentary.domain.commentary import JudgeOut
from commentary.intelligence.quality import check_quality, content_words, generic_hits, merge_judgement

# What the viewer has heard (the words Whisper produced for the test clip, plus what the argument stage recorded).
SOURCE = ("Software engineering, we already have a situation where AI is better than at least 90% of humans at writing software. "
          "90% of professional software engineers at writing software. And it really is getting to the point where it'll be better "
          "than 99% and then it'll get to the point where there's just no way to compete. It'll get to what I call stockfish level. "
          "So stockfish. So stockfish is the chess program. AI will beat almost every engineer, like a chess engine beats every human")

BAD = [
    "That's a bold claim.",
    "We need more evidence.",
    "Stockfish is a chess engine.",
    "This is an interesting point.",
    "This highlights the importance of AI.",
    "The speaker is suggesting that AI will become increasingly capable.",
    "This could have significant implications.",
    # the two things the system actually said before this fix
    "That's a bold claim. It might be true for specific tasks, but let's see more evidence before we can say 90% of all software engineers are outperformed.",
    "Stockfish is already one of the best chess engines out there, so reaching its level might not be as significant a milestone as suggested.",
]
GOOD = [
    "Okay, but this is where the Stockfish comparison gets really interesting, and where I think it starts to break down. Stockfish doesn't need "
    "to figure out what game it's supposed to play. The rules already exist. Software engineering doesn't really work like that. A huge part of "
    "the job is figuring out what should actually be built in the first place.",
    "Hold on. The Stockfish analogy sounds incredibly powerful, but there's a huge difference here. Stockfish is solving a completely defined game "
    "with fixed rules. Software engineering starts before the code, you have to figure out what problem you're even solving.",
    "People keep talking about AI replacing software engineers as if the job is just typing code. If writing code were the entire job, this "
    "argument would be a lot stronger.",
]


def hard(q):
    return {f.id for f in q.failures if f.severity == "hard"}


def soft(q):
    return {f.id for f in q.failures if f.severity == "soft"}


@pytest.mark.parametrize("text", BAD)
def test_narrator_style_output_is_rejected_by_a_named_hard_rule(text):
    q = check_quality(text, source_text=SOURCE)
    assert q.verdict == "reject" and not q.usable and hard(q)
    assert hard(q) & {"generic_narration", "explains_reference", "restates_source", "too_short", "narrator_opener"}


@pytest.mark.parametrize("text", GOOD)
def test_real_thoughts_about_the_argument_are_usable(text):
    q = check_quality(text, source_text=SOURCE, angle_type="analogy_check")
    assert q.usable and not hard(q), q.reason
    assert q.adds_new_value and q.actual_thought and q.conversational and not q.generic_narration and not q.paraphrase


def test_each_symptom_is_named_for_the_debug_report():
    assert "'bold claim'" in check_quality("That's a bold claim.", source_text=SOURCE).generic_phrases
    assert "explains_reference" in hard(check_quality("Stockfish is a chess engine.", source_text=SOURCE))
    assert "restates_source" in hard(check_quality("AI will beat almost every engineer, like a chess engine beats every human.", source_text=SOURCE))
    assert "narrator_opener" in hard(check_quality("The speaker is suggesting that AI will become increasingly capable.", source_text=SOURCE))
    assert "too_short" in hard(check_quality("Hmm, fair enough.", source_text=SOURCE))


def test_a_weak_but_honest_remark_is_a_warning_not_a_rejection():
    """A mediocre comment beats silence: soft weaknesses are used, with the warnings recorded."""
    q = check_quality("Honestly it depends on a lot of factors that nobody has really measured properly yet.", source_text=SOURCE)
    assert q.verdict == "warn" and q.usable and not hard(q) and {"not_source_specific", "no_developed_thought"} <= soft(q)
    assert 0 < q.final_score < 10 and q.confidence == q.final_score / 10


def test_an_essay_is_only_a_soft_problem_unless_it_is_also_narration():
    q = check_quality("Furthermore, the aforementioned claim demonstrates that engineering will ultimately be transformed considerably by systems.",
                      source_text=SOURCE)
    assert "essay_style" in soft(q) and not q.conversational


def test_agreement_and_jokes_may_be_shorter_but_still_need_a_reason():
    short = "Yeah, I agree, because writing code was never the slow part of engineering."
    assert check_quality(short, source_text=SOURCE, angle_type="agreement_with_reason").actual_thought
    assert not check_quality(short, source_text=SOURCE, angle_type="analogy_check").actual_thought


# ------------------------------------------------------------------------------------------ any topic, not only software
BIOLOGY = "The human body removes toxins all by itself. Your liver and kidneys work around the clock. So detox teas are doing the job your organs already do."
BRAIN = "The brain processes an enormous amount of information every second. It runs on about twenty watts."
HACK = "I sent him a file and instantly hacked his computer. It took me two seconds."


def test_dragging_software_into_an_unrelated_topic_is_rejected():
    opener = "Okay, so this is basically like a Python garbage collector, your liver just runs cleanup jobs all day without anyone asking it to."
    twice = "Your body is a marvel of chemistry, because every organ keeps its own records of what it needs. The whole thing is basically software that patches itself, like a database."
    for text, needle in ((opener, "opens with a software reference"), (twice, "keeps reaching for software")):
        q = check_quality(text, source_text=BIOLOGY)
        assert q.verdict == "reject" and q.forced_expertise and "forced_expertise" in hard(q) and needle in q.reason


def test_a_software_analogy_that_arrives_late_and_once_is_allowed():
    """Your own example: react to the topic first, and let the software comparison appear only where it earns its place."""
    q = check_quality("One of the interesting things here is that biological systems rarely solve problems by preventing every failure. "
                      "Instead they constantly detect, repair, and recover. Software systems often work the same way.", source_text=BIOLOGY)
    assert q.usable and not q.forced_expertise


def test_natural_reactions_on_other_topics_are_fine():
    bio = "Hold on, that's only half true. Your liver and kidneys do the heavy lifting, but a detox tea can't speed them up, because nothing limits them except how much you take in."
    brain = ("People often underestimate how efficient biological computation is. Modern computers are incredibly fast, but the brain is doing "
             "a very different kind of processing.")
    hack = ("Hold on. That's not how hacking works. Hacking isn't magic. Simply sending a file doesn't automatically compromise a machine. "
            "There has to be an actual vulnerability being exploited.")
    for text, source in ((bio, BIOLOGY), (brain, BRAIN), (hack, HACK)):
        q = check_quality(text, source_text=source)
        assert q.usable and not q.forced_expertise, (text, q.reason)


def test_software_talk_is_fine_when_the_topic_is_software():
    q = check_quality("Okay, but that only holds for writing code, because software engineering also means deciding what to build in the first place, and that part isn't a benchmark.",
                      source_text=SOURCE)
    assert q.usable and not q.forced_expertise


def test_content_words_ignore_filler_and_plurals():
    assert content_words("The engineers were getting really good at it") == {"engineer", "good"}
    assert content_words("Software engineers") == {"software", "engineer"}


def test_generic_phrases_are_detected_case_insensitively():
    assert generic_hits("IT REMAINS TO BE SEEN, and in other words, ultimately, it depends") == [
        "'it remains to be seen'", "'in other words'", "'ultimately'"]


def judge(**kw):
    base = dict(adds_new_value=True, conversational=True, source_specific=True, actual_thought=True, generic_narration=False,
                paraphrase=False, forced_expertise=False, score=8, reason="A real thought.")
    return JudgeOut(**{**base, **kw})


def test_the_editors_objections_are_warnings_unless_the_score_is_very_low():
    rules = check_quality(GOOD[1], source_text=SOURCE, angle_type="analogy_check")
    assert merge_judgement(rules, judge(), 4).verdict == "pass"
    for override, rule_id in ((dict(generic_narration=True), "judge.generic_narration"), (dict(paraphrase=True), "judge.paraphrase"),
                              (dict(actual_thought=False), "judge.actual_thought"), (dict(adds_new_value=False), "judge.adds_new_value"),
                              (dict(source_specific=False), "judge.source_specific"), (dict(forced_expertise=True), "judge.forced_expertise"),
                              (dict(score=3), "judge.score")):
        verdict = merge_judgement(rules, judge(**override), 4)
        assert verdict.verdict == "warn" and verdict.usable and rule_id in soft(verdict) and verdict.checked_by == "rules+model"
    floor = merge_judgement(rules, judge(score=1), 4, reject_below=2)
    assert floor.verdict == "reject" and "judge.score_floor" in hard(floor) and "scored it 1/10" in floor.reason


def test_a_judge_that_calls_it_unconversational_only_matters_if_the_rules_agree():
    rules = check_quality(GOOD[1], source_text=SOURCE, angle_type="analogy_check")       # rules say conversational
    assert merge_judgement(rules, judge(conversational=False), 4).verdict == "pass"
