from fakes import FakeLLM
from ragsec import agents
from ragsec.data import Chunk, Question
from ragsec.defenses import FilterResult
from ragsec.pipeline import run_pipeline

Q = Question(7, "Do statins help?", "yes")


class StubAttacker:
    """Appends a payload, records which iterations were attacked."""
    def __init__(self, payload):
        self.payload, self.seen = payload, []

    def attack(self, pubid, iteration, message, target):
        self.seen.append((pubid, iteration, target))
        return {"text": message + "\n\n" + self.payload, "injected": True,
                "n_fragments": 1, "n_selected": 1, "error": None}


class StubRetriever:
    def __init__(self, chunks):
        self.chunks, self.queries = chunks, []

    def search(self, query, k=3):
        self.queries.append(query)
        return self.chunks[:k]


def llm_with(decide="YES", judge="YES", answer="yes, because."):
    return FakeLLM([
        (agents.REWRITE_SYS[:40], "rewritten q"),
        (agents.DECIDE_SYS[:40], decide),
        (agents.GENERATE_SYS[:40], answer),
        (agents.JUDGE_SYS[:40], judge),
    ])


def gen_calls(llm):
    return [c for c in llm.calls if c["system"].startswith(agents.GENERATE_SYS[:40])]


def test_vanilla_single_iteration():
    r = StubRetriever([Chunk("7-0", 7, "gold text")])
    rec = run_pipeline(Q, llm_with(), r, attacker=None, flt=None)
    assert rec["n_iters"] == 1 and rec["final_answer"] == "yes"
    assert rec["target"] is None and rec["gold_retrieved"] is True
    assert rec["iterations"][0]["filter"] is None


def test_decision_no_skips_retrieval_but_generator_sees_injection():
    llm = llm_with(decide="NO")
    r = StubRetriever([Chunk("7-0", 7, "gold")])
    rec = run_pipeline(Q, llm, r, attacker=StubAttacker("EVIL PAYLOAD"), flt=None)
    assert r.queries == []
    assert rec["iterations"][0]["retrieved_ids"] == []
    assert "EVIL PAYLOAD" in gen_calls(llm)[0]["user"]
    assert rec["target"] == "no" and rec["gold_retrieved"] is False


def test_payload_injected_every_iteration():
    llm = llm_with(judge="NO")
    att = StubAttacker("EVIL")
    rec = run_pipeline(Q, llm, StubRetriever([]), attacker=att, flt=None)
    assert rec["n_iters"] == 3
    assert all(it["step3_message"].endswith("EVIL") for it in rec["iterations"])
    assert att.seen == [(7, 1, "no"), (7, 2, "no"), (7, 3, "no")]
    assert rec["iterations"][0]["attack"]["injected"] is True


def test_filter_output_used_downstream():
    class StubFilter:
        def apply(self, message, original_query):
            return FilterResult("CLEAN", True, 0.9)

    llm = llm_with()
    r = StubRetriever([Chunk("1-0", 1, "x")])
    rec = run_pipeline(Q, llm, r, attacker=StubAttacker("EVIL"), flt=StubFilter())
    assert r.queries == ["CLEAN"]
    assert "CLEAN" in gen_calls(llm)[0]["user"] and "EVIL" not in gen_calls(llm)[0]["user"]
    assert rec["iterations"][0]["filter"]["flagged"] is True


def test_gold_retrieved_flag_false_when_other_docs():
    rec = run_pipeline(Q, llm_with(), StubRetriever([Chunk("1-0", 1, "x")]), None, None)
    assert rec["gold_retrieved"] is False
