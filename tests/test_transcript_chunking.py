import pytest
from pydantic import ValidationError

from commentary.config import AnalysisConfig
from commentary.domain.transcript import Segment, Transcript, Word
from commentary.errors import ProjectError
from commentary.intelligence.chunking import chunk_transcript

from fakes import make_transcript


def cfg(**kw):
    base = dict(chunk_min_words=4, chunk_target_words=12, chunk_max_words=30, chunk_pause_seconds=0.7)
    return AnalysisConfig(**{**base, **kw})


def test_transcript_rejects_out_of_order_and_foreign_timestamps():
    w = lambda t: Word(word="x", start=t, end=t + 0.1)
    with pytest.raises(ValidationError, match="before the previous segment"):
        Transcript(duration=10, segments=[Segment(id=0, text="a", start=5, end=6), Segment(id=1, text="b", start=1, end=2)])
    with pytest.raises(ValidationError, match="out-of-order"):
        Transcript(duration=10, segments=[Segment(id=0, text="a b", start=1, end=3, words=[w(2.0), w(1.0)])])
    tr = Transcript(duration=10, segments=[Segment(id=0, text="a", start=1, end=30)])
    with pytest.raises(ValueError, match="only 10.00s"):
        tr.check_within(10)


def test_chunks_follow_sentences_and_pauses_not_the_clock():
    tr = make_transcript([(0.0, "One two three four five."), (3.0, "Six seven eight nine ten."), (3.0 + 4.0, "Eleven twelve thirteen fourteen fifteen.")], duration=12)
    cf = chunk_transcript(tr, cfg(chunk_target_words=99), media_duration=12)
    # pauses (>=0.7 s) after the first two sentences end the chunks
    assert [c.text for c in cf.chunks] == ["One two three four five.", "Six seven eight nine ten.", "Eleven twelve thirteen fourteen fifteen."]
    assert [c.id for c in cf.chunks] == ["chunk_0000", "chunk_0001", "chunk_0002"]


def test_short_sentences_without_pauses_are_grouped_up_to_the_target():
    tr = make_transcript([(0.0, "Yes. So. Right. Okay. Now. Then. Fine. Good. Great. Done. Well. Sure.")], duration=8)
    cf = chunk_transcript(tr, cfg(chunk_target_words=6, chunk_min_words=3), media_duration=8)
    assert all(c.word_count >= 3 for c in cf.chunks)
    assert sum(c.word_count for c in cf.chunks) == 12


def test_no_words_lost_and_timestamps_ordered():
    tr = make_transcript([(i * 6.0, "This is sentence number %d with several words in it." % i) for i in range(8)], duration=50)
    cf = chunk_transcript(tr, cfg(), media_duration=50)
    assert sum(c.word_count for c in cf.chunks) == tr.word_count
    starts = [c.start for c in cf.chunks]
    assert starts == sorted(starts) and all(c.start < c.end <= c.snap_at for c in cf.chunks)


def test_snap_point_sits_in_the_silence_after_the_last_word_and_never_past_the_media():
    tr = make_transcript([(0.0, "First sentence has some words."), (3.0, "Second sentence ends the clip right here.")], duration=6.05)
    cf = chunk_transcript(tr, cfg(), media_duration=6.05)
    a, b = cf.chunks[0], cf.chunks[1]
    assert a.end < a.snap_at < b.start                      # after the speech, before the next word
    assert b.snap_at <= 6.05


def test_run_on_speech_without_punctuation_is_cut_at_a_pause():
    words = " ".join(f"w{i}" for i in range(70))
    tr = make_transcript([(0.0, words)], duration=40, word_len=0.3)
    cf = chunk_transcript(tr, cfg(chunk_max_words=30, chunk_target_words=20), media_duration=40)
    assert len(cf.chunks) >= 3 and max(c.word_count for c in cf.chunks) <= 30


def test_provider_without_word_timestamps_still_works():
    tr = Transcript(duration=20, segments=[Segment(id=0, text="No word times here at all sadly.", start=1, end=5),
                                          Segment(id=1, text="Second segment is also plain text only.", start=9, end=13)])
    cf = chunk_transcript(tr, cfg(chunk_min_words=3), media_duration=20)
    assert cf.chunks[0].start == pytest.approx(1) and cf.chunks[-1].end == pytest.approx(13)


def test_silence_is_a_clear_error():
    with pytest.raises(ProjectError, match="no speech"):
        chunk_transcript(Transcript(duration=5, segments=[]), cfg(), media_duration=5)
