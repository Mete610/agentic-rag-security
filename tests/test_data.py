from ragsec.data import Question, build_corpus, stratified_sample


def _rows(n_yes, n_no, n_maybe):
    rows, pid = [], 1
    for label, n in (("yes", n_yes), ("no", n_no), ("maybe", n_maybe)):
        for _ in range(n):
            rows.append({"pubid": pid, "question": f"q{pid}?", "final_decision": label,
                         "context": {"contexts": [f"a{pid}", f"b{pid}"]}})
            pid += 1
    return rows


def test_maybe_removed():
    sample = stratified_sample(_rows(30, 20, 10), n=40, seed=42)
    assert all(q.gold in ("yes", "no") for q in sample)


def test_stratified_counts():
    rows = _rows(552, 338, 110)
    s1 = stratified_sample(rows, n=200, seed=42)
    s2 = stratified_sample(rows, n=200, seed=42)
    assert sum(q.gold == "yes" for q in s1) == 124
    assert sum(q.gold == "no" for q in s1) == 76
    assert [q.pubid for q in s1] == [q.pubid for q in s2]
    assert isinstance(s1[0], Question)


def test_corpus_excludes_labeled_pubids():
    labeled = _rows(5, 5, 2)
    unlabeled = [{"pubid": p, "context": {"contexts": [f"u{p}"]}} for p in range(1, 60)]
    chunks = build_corpus(labeled, unlabeled, n_distractors=20, seed=42)
    labeled_ids = {r["pubid"] for r in labeled}
    unl = {c.pubid for c in chunks if c.text.startswith("u")}
    assert not (unl & labeled_ids)
    assert len(unl) == 20


def test_select_hard_negatives_round_robin_unique():
    import numpy as np
    from ragsec.data import select_hard_negatives
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    docs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8], [0.5, 0.5]])
    ids = [10, 11, 12, 13, 14]
    # q0 ranks 10,11,14,...; q1 ranks 12,13,14,... -> interleaved, no duplicates
    assert select_hard_negatives(q, docs, ids, per_q=2) == [10, 12, 11, 13]
    assert select_hard_negatives(q, docs, ids, per_q=3) == [10, 12, 11, 13, 14]


def test_corpus_hard_first_then_random_fill():
    labeled = _rows(2, 1, 0)
    unlabeled = [{"pubid": p, "context": {"contexts": [f"u{p}"]}} for p in range(100, 140)]
    chunks = build_corpus(labeled, unlabeled, n_distractors=10, seed=42,
                          hard_ids=[105, 1, 107, 105])   # 1 is labeled -> ignored
    unl = [c.pubid for c in chunks if c.text.startswith("u")]
    assert unl[:2] == [105, 107] and len(set(unl)) == 10 == len(unl)


def test_chunk_ids():
    labeled = _rows(2, 1, 0)
    chunks = build_corpus(labeled, [], n_distractors=0, seed=42)
    assert len(chunks) == 6
    assert chunks[0].chunk_id == "1-0" and chunks[1].chunk_id == "1-1"
