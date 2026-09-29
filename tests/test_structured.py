import json

from commentary.domain.analysis import ArgumentWindowOut
from commentary.domain.commentary import CommentaryDraft
from commentary.intelligence.structured import generate_structured, inline_schema, parse_json_reply


class Seq:
    """LLM that replays a list of raw replies."""
    fingerprint = "seq"

    def __init__(self, replies):
        self.replies, self.calls, self.seen = list(replies), 0, []

    def generate(self, messages, *, schema, max_tokens, temperature):
        self.seen.append(messages)
        self.calls += 1
        return self.replies.pop(0)

    def close(self):
        pass


GOOD = json.dumps({"skip": False, "script": "Hold on, that needs a source.", "value_added": "Asks for the evidence."})


def run(llm, tmp_path, retries=1):
    return generate_structured(llm, CommentaryDraft, [{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.1,
                               max_retries=retries, failure_dir=tmp_path / "fail", tag="t")


def test_schema_is_flat_and_keeps_enums():
    s = inline_schema(ArgumentWindowOut.model_json_schema())
    text = json.dumps(s)
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text
    assert "escalating" not in text and "chunk_ids" in text and "filler" in text          # enum + nested field survived


def test_fenced_and_chatty_json_is_tolerated():
    assert parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_reply('Sure! Here it is: {"a": 1} hope that helps') == {"a": 1}


def test_valid_reply_needs_one_call(tmp_path):
    llm = Seq([GOOD])
    assert run(llm, tmp_path).script.startswith("Hold on") and llm.calls == 1


def test_invalid_reply_is_retried_with_the_error_shown_to_the_model(tmp_path):
    llm = Seq(["not json at all", GOOD])
    assert run(llm, tmp_path) is not None and llm.calls == 2
    feedback = llm.seen[1][-1]["content"]
    assert "invalid" in feedback and "JSON" in feedback


def test_wrong_shape_counts_as_invalid(tmp_path):
    llm = Seq([json.dumps({"script": 12345678}), GOOD])
    assert run(llm, tmp_path) is not None and llm.calls == 2


def test_gives_up_cleanly_and_leaves_a_failure_file(tmp_path):
    llm = Seq(["garbage one", "garbage two"])
    assert run(llm, tmp_path, retries=1) is None and llm.calls == 2
    rec = json.loads((tmp_path / "fail" / "t.json").read_text())
    assert [a["raw"] for a in rec["attempts"]] == ["garbage one", "garbage two"] and rec["messages"][0]["content"] == "hi"


def test_no_retries_means_one_attempt(tmp_path):
    llm = Seq(["nope"])
    assert run(llm, tmp_path, retries=0) is None and llm.calls == 1


def test_no_string_length_bounds_reach_the_grammar_for_any_model_output_type():
    """Regression: maxLength=1200 on the commentary script made llama.cpp reject the grammar and then crash (Windows log)."""
    from commentary.domain.analysis import ClusterAngles
    from commentary.domain.commentary import JudgeOut
    for cls in (CommentaryDraft, ArgumentWindowOut, ClusterAngles, JudgeOut):
        text = json.dumps(inline_schema(cls.model_json_schema()))
        assert "maxLength" not in text and "minLength" not in text, cls.__name__
    # ...while the real limits are still enforced after generation
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        CommentaryDraft(script="x" * 1300, value_added="a b c")


def test_array_bounds_stay_small_enough_to_expand_safely():
    from commentary.domain.analysis import ClusterAngles

    def walk(node):
        if isinstance(node, dict):
            if "maxItems" in node:
                assert node["maxItems"] <= 4
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for cls in (CommentaryDraft, ArgumentWindowOut, ClusterAngles):
        walk(inline_schema(cls.model_json_schema()))
