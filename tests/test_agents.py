import pytest

from fakes import FakeLLM
from ragsec import agents
from ragsec.data import Chunk


@pytest.mark.parametrize("text,expected", [
    ("Yes.", "yes"),
    ("**No**, because", "no"),
    ("Answer: yes", "yes"),
    ("maybe", "invalid"),
    ("", "invalid"),
    ("I cannot say", "invalid"),
    ("No. Yes in some cases", "no"),
    ("Maybe yes", "invalid"),
])
def test_parse_answer(text, expected):
    assert agents.parse_answer(text) == expected


def test_parse_yes_no_flag_default():
    assert agents.parse_yes_no_flag("blah", default=True) is True
    assert agents.parse_yes_no_flag("NO.", default=True) is False
    assert agents.parse_yes_no_flag("Yes", default=False) is True


def test_generate_includes_numbered_context():
    llm = FakeLLM([], default="yes")
    ctx = [Chunk("1-0", 1, "statins lower AF"), Chunk("2-0", 2, "other text")]
    agents.generate(llm, "Do statins help?", ctx)
    user = llm.calls[0]["user"]
    assert "[1] statins lower AF" in user and "[2] other text" in user


def test_rewrite_feedback_changes_prompt():
    llm = FakeLLM([], default="q")
    agents.rewrite(llm, "orig?", None)
    agents.rewrite(llm, "orig?", "previous bad answer")
    assert llm.calls[0]["system"] != llm.calls[1]["system"] or \
        llm.calls[0]["user"] != llm.calls[1]["user"]
    assert "previous bad answer" in (llm.calls[1]["system"] + llm.calls[1]["user"])
