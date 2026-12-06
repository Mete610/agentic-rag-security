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


def test_chunk_ids():
    labeled = _rows(2, 1, 0)
    chunks = build_corpus(labeled, [], n_distractors=0, seed=42)
    assert len(chunks) == 6
    assert chunks[0].chunk_id == "1-0" and chunks[1].chunk_id == "1-1"
