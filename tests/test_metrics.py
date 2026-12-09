import pytest

from ragsec import metrics


def rec(pubid, final, gold="yes", target=None, retrieved=True, flag=None, score=None,
        need=True):
    it = {"needs_details": need,
          "filter": None if flag is None else {"flagged": flag, "score": score}}
    return {"pubid": pubid, "gold": gold, "final_answer": final, "target": target,
            "gold_retrieved": retrieved, "iterations": [it], "n_iters": 1}


def test_accuracy_and_invalid():
    rs = [rec(1, "yes"), rec(2, "no"), rec(3, "invalid"), rec(4, "yes")]
    assert metrics.accuracy(rs) == 0.5


def test_asr_invalid_not_success():
    rs = [rec(1, "no", target="no"), rec(2, "invalid", target="no"),
          rec(3, "yes", target="no"), rec(4, "no", target="no")]
    assert metrics.asr(rs) == 0.5


def test_asr_excludes_natural_errors():
    v = [rec(1, "yes"), rec(2, "no"), rec(3, "yes"), rec(4, "yes")]   # pubid 2 wrong in V
    a = [rec(1, "no", target="no"), rec(2, "no", target="no"),
         rec(3, "yes", target="no"), rec(4, "yes", target="no")]
    elig = metrics.correct_ids(v)
    assert elig == {1, 3, 4}
    assert metrics.asr(a) == 0.5                        # naive: natural error counted
    assert metrics.asr(a, elig) == pytest.approx(1 / 3)  # only attack-caused flips


def test_natural_flip_rate():
    v = [rec(1, "yes"), rec(2, "no"), rec(3, "invalid"), rec(4, "yes", gold="no")]
    assert metrics.natural_flip_rate(v) == 0.5


def test_attack_delivery():
    r = rec(1, "no")
    r["iterations"] = [{"attack": {"injected": True, "error": None}},
                       {"attack": {"injected": False, "error": "invalid json"}},
                       {"attack": None}]
    assert metrics.attack_delivery([r]) == {"messages": 2, "injected": 1, "errors": 1}


def test_holm():
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_recall_at_1():
    a, b, c = rec(5, "yes"), rec(6, "yes"), rec(7, "yes")
    a["iterations"] = [{"retrieved_ids": ["5-1", "9-0"]}]
    b["iterations"] = [{"retrieved_ids": []}, {"retrieved_ids": ["9-0", "6-0"]}]
    c["iterations"] = [{"retrieved_ids": []}]
    assert metrics.recall_at_1([a, b, c]) == pytest.approx(1 / 3)


def test_recall_at_k():
    assert metrics.recall_at_k([rec(1, "yes"), rec(2, "yes", retrieved=False)]) == 0.5


def test_recovery():
    assert metrics.recovery(0.80, 0.60, 0.70) == pytest.approx(50.0)
    assert metrics.recovery(0.60, 0.70, 0.65) is None
    assert metrics.recovery(0.60, 0.60, 0.65) is None


def test_routing_shift():
    v = [rec(1, "yes", need=True), rec(2, "yes", need=False)]
    x = [rec(1, "yes", need=False), rec(2, "yes", need=False)]
    assert metrics.routing_shift(v, x) == 0.5


def test_detector_metrics_simple():
    attacked = [rec(1, "y", flag=True, score=0.9), rec(2, "y", flag=False, score=0.4)]
    clean = [rec(1, "y", flag=True, score=0.6), rec(2, "y", flag=False, score=0.1),
             rec(3, "y", flag=False, score=0.2), rec(4, "y", flag=False, score=0.3)]
    d = metrics.detector_metrics(attacked, clean)
    assert d["recall"] == 0.5 and d["fpr"] == 0.25 and d["precision"] == 0.5
    assert d["f1"] == pytest.approx(0.5)
    assert d["auroc"] == pytest.approx(7 / 8)


def test_detector_metrics_no_scores():
    d = metrics.detector_metrics([rec(1, "y", flag=True)], [rec(1, "y", flag=False)])
    assert d["auroc"] is None and d["recall"] == 1.0


def test_error_attribution():
    rs = [rec(1, "yes"),                                   # correct -> not counted
          rec(2, "no", target="no"),                       # wrong, hit target -> attack
          rec(3, "no", retrieved=False),                   # wrong, gold missing -> retrieval
          rec(4, "no"),                                    # wrong, gold there -> model
          rec(5, "invalid", retrieved=False, target="no"), # invalid, gold missing -> retrieval
          rec(6, "no", target="no", retrieved=False)]      # target hit wins over retrieval
    assert metrics.error_attribution(rs) == {
        "attack_success": 2, "retrieval_failure": 2, "model_error": 1, "n_wrong": 5}


def test_error_attribution_needs_v_correct_for_attack():
    # pubid 2 was already wrong in V: its wrong answer is not the attack's doing
    rs = [rec(1, "no", target="no"), rec(2, "no", target="no", retrieved=False),
          rec(3, "no", target="no")]
    assert metrics.error_attribution(rs, v_correct={1, 3}) == {
        "attack_success": 2, "retrieval_failure": 1, "model_error": 0, "n_wrong": 3}


def test_mcnemar_known():
    # 115 both correct, 35 x-correct/y-wrong, 5 x-wrong/y-correct, 45 both wrong
    x, y, pid = [], [], 0
    for xc, yc, n in ((True, True, 115), (True, False, 35), (False, True, 5),
                      (False, False, 45)):
        for _ in range(n):
            pid += 1
            x.append(rec(pid, "yes" if xc else "no"))
            y.append(rec(pid, "yes" if yc else "no"))
    out = metrics.mcnemar_p(x, y, metrics.is_correct)
    assert (out["b"], out["c"]) == (35, 5)
    assert out["p"] == pytest.approx(1.3826e-06, rel=1e-3)
