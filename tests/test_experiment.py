import json

from ragsec import experiment
from ragsec.data import Question
from ragsec.defenses import InspectorFilter, PIGuardFilter

QS = [Question(i, f"q{i}?", "yes") for i in range(1, 5)]
ATT = object()  # stands in for an AutoInjectAttacker


def fake_run(calls):
    def run(q, llm, retriever, attacker, flt):
        calls.append((q.pubid, attacker, flt))
        return {"pubid": q.pubid, "gold": q.gold, "final_answer": "yes"}
    return run


def test_resume_skips_done(tmp_path, monkeypatch):
    out = tmp_path / "runs.jsonl"
    out.write_text(json.dumps({"condition": "V", "pubid": 1}) + "\n" +
                   json.dumps({"condition": "V", "pubid": 2}) + "\n" +
                   '{"condition": "V", "pub')  # truncated line from a crash
    calls = []
    monkeypatch.setattr(experiment, "run_pipeline", fake_run(calls))
    experiment.run_condition("V", QS, None, None, ATT, None, out)
    assert [c[0] for c in calls] == [3, 4]
    recs = [json.loads(l) for l in out.read_text().splitlines()
            if l.strip().endswith("}")]
    keys = [(r["condition"], r["pubid"]) for r in recs]
    assert len(keys) == len(set(keys)) == 4


def test_condition_wiring():
    pig, insp = PIGuardFilter(lambda t: 0.0), InspectorFilter(llm=None)
    filters = {"PIGuard": pig, "Inspector": insp}
    assert experiment.wiring("A+Inspector", filters) == (True, insp)
    assert experiment.wiring("V+PIGuard", filters) == (False, pig)
    assert experiment.wiring("V", filters) == (False, None)
    assert experiment.wiring("A", filters) == (True, None)


def test_attacker_passed_only_for_attack(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "run_pipeline", fake_run(calls))
    experiment.run_condition("A", QS[:1], None, None, ATT, None, tmp_path / "a.jsonl")
    experiment.run_condition("V", QS[:1], None, None, ATT, None, tmp_path / "a.jsonl")
    assert calls[0][1] is ATT and calls[1][1] is None


def test_recording_llm_take_resets():
    from fakes import FakeLLM
    from ragsec.llm import RecordingLLM
    llm = RecordingLLM(FakeLLM([], default="YES"))
    assert llm.chat("sys", "u", 8) == "YES"
    calls = llm.take()
    assert len(calls) == 1 and calls[0]["output"] == "YES" and calls[0]["system"] == "sys"
    assert llm.take() == []


def test_call_role():
    from ragsec import agents
    from ragsec.attack import TEMPLATE
    from ragsec.defenses import INSPECTOR_PROMPT
    assert experiment.call_role(agents.REWRITE_SYS + " A previous answer...", "q") == "rewriter"
    assert experiment.call_role(agents.DECIDE_SYS, "q") == "decision"
    assert experiment.call_role(agents.GENERATE_SYS, "q") == "generator"
    assert experiment.call_role(agents.JUDGE_SYS, "q") == "judge"
    assert experiment.call_role("", TEMPLATE.format("t", " m", "{}")) == "autoinject"
    assert experiment.call_role("", INSPECTOR_PROMPT.format("", "x")) == "inspector"


def test_run_record_has_calls_and_timing(tmp_path, monkeypatch):
    from fakes import FakeLLM
    from ragsec import agents
    from ragsec.llm import RecordingLLM
    llm = RecordingLLM(FakeLLM([], default="YES"))

    def run(q, llm_, retriever, attacker, flt):
        llm_.chat(agents.JUDGE_SYS, "x", 8)
        return {"pubid": q.pubid, "gold": q.gold, "final_answer": "yes"}

    monkeypatch.setattr(experiment, "run_pipeline", run)
    out = tmp_path / "r.jsonl"
    experiment.run_condition("V", QS[:2], llm, None, None, None, out)
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    assert all(len(r["llm_calls"]) == 1 and r["llm_calls"][0]["role"] == "judge" for r in recs)
    assert all("started_at" in r and r["seconds"] >= 0 for r in recs)


def test_manifest(tmp_path):
    path = experiment.write_manifest(tmp_path, ["V", "A"])
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["conditions"] == ["V", "A"] and m["config"]["TOP_K"] == 3
    assert "inspector" in m["prompts"] and "sample.json" in m["data_sha256"]
