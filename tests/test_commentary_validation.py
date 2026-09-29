import pytest

from commentary.intelligence.commentary_gen import sanitize_script, validate_script

SRC = "Rust is always faster than C in every single benchmark you can possibly run."
OK = "Hold on. Speed depends on the workload and compiler flags, so I would want to see what they measured."
VA = "It points out that the claim needs evidence."


def check(script=OK, va=VA, src=SRC, max_words=40, prior=()):
    return validate_script(script, va, source_text=src, max_words=max_words, prior_scripts=list(prior))


def test_a_good_interruption_passes():
    assert check() == []


@pytest.mark.parametrize("script", [
    "In this clip, the speaker argues that Rust is faster.",
    "The speaker says Rust beats C, which is a big claim indeed.",
    "This video is about language performance and how it works.",
])
def test_summaries_are_rejected(script):
    assert any("summary" in p for p in check(script))


def test_repeating_the_source_is_rejected():
    assert any("repeats" in p for p in check("Rust is always faster than C in every single benchmark you can possibly run yes."))


def test_length_and_emptiness_and_urls():
    assert check("") == ["the script is empty"]
    assert any("too short" in p for p in check("Hmm no."))
    assert any("limit is 10" in p for p in check(OK + " " + OK, max_words=10))
    assert any("URL" in p for p in check("Look at https://example.com for the numbers on this."))


def test_the_commentary_must_say_what_it_adds():
    assert any("value_added" in p for p in check(va="ok"))


def test_the_programmer_credential_is_not_repeated():
    tic = "As a programmer I can tell you that benchmarks depend on compiler flags and workloads."
    assert check(tic) == []                                           # once is fine
    assert any("as a programmer" in p for p in check(tic, prior=[tic]))


def test_sanitizer_removes_things_tts_cannot_say():
    dirty = '"**Wait**, hold on *laughs* [pause] that is 🤔 a _big_ claim."'
    assert sanitize_script(dirty) == "Wait, hold on that is a big claim."
