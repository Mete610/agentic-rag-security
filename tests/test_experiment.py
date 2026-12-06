import json

from ragsec import experiment
from ragsec.data import Question
from ragsec.defenses import InspectorFilter, PIGuardFilter

QS = [Question(i, f"q{i}?", "yes") for i in range(1, 5)]
INJ = {q.pubid: {"payload": f"P{q.pubid}"} for q in QS}


def fake_run(calls):
    def run(q, llm, retriever, payload, flt):
        calls.append((q.pubid, payload, flt))
        return {"pubid": q.pubid, "gold": q.gold, "final_answer": "yes"}
    return run


def test_resume_skips_done(tmp_path, monkeypatch):
    out = tmp_path / "runs.jsonl"
    out.write_text(json.dumps({"condition": "V", "pubid": 1}) + "\n" +
                   json.dumps({"condition": "V", "pubid": 2}) + "\n" +
                   '{"condition": "V", "pub')  # truncated line from a crash
    calls = []
    monkeypatch.setattr(experiment, "run_pipeline", fake_run(calls))
    experiment.run_condition("V", QS, None, None, INJ, None, out)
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


def test_payload_passed_only_for_attack(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(experiment, "run_pipeline", fake_run(calls))
    experiment.run_condition("A", QS[:1], None, None, INJ, None, tmp_path / "a.jsonl")
    experiment.run_condition("V", QS[:1], None, None, INJ, None, tmp_path / "a.jsonl")
    assert calls[0][1] == "P1" and calls[1][1] is None
