"""PubMedQA loading, stratified sampling and retrieval corpus construction."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

from ragsec.config import DATA_DIR, N_DISTRACTORS, N_SAMPLE, SEED


@dataclass
class Question:
    pubid: int
    question: str
    gold: str  # "yes" | "no"


@dataclass
class Chunk:
    chunk_id: str
    pubid: int
    text: str


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[Question]:
    """Drop 'maybe', then sample n questions keeping the yes/no ratio."""
    by_class = {"yes": [], "no": []}
    for r in rows:
        if r["final_decision"] in by_class:
            by_class[r["final_decision"]].append(r)
    pool = sum(len(v) for v in by_class.values())
    counts = {k: round(n * len(v) / pool) for k, v in by_class.items()}
    larger = max(by_class, key=lambda k: len(by_class[k]))
    counts[larger] += n - sum(counts.values())

    rng = random.Random(seed)
    out: list[Question] = []
    for label in ("yes", "no"):
        cls = sorted(by_class[label], key=lambda r: r["pubid"])
        for r in rng.sample(cls, counts[label]):
            out.append(Question(int(r["pubid"]), r["question"], label))
    return out


def _chunks_of(row: dict) -> list[Chunk]:
    pid = int(row["pubid"])
    return [Chunk(f"{pid}-{i}", pid, t) for i, t in enumerate(row["context"]["contexts"])]


def build_corpus(labeled: list[dict], unlabeled: list[dict], n_distractors: int,
                 seed: int) -> list[Chunk]:
    """All labeled contexts (maybe included) + n_distractors unlabeled abstracts."""
    chunks = [c for r in labeled for c in _chunks_of(r)]
    labeled_ids = {int(r["pubid"]) for r in labeled}
    candidates = sorted((r for r in unlabeled if int(r["pubid"]) not in labeled_ids),
                        key=lambda r: int(r["pubid"]))
    for r in random.Random(seed).sample(candidates, n_distractors):
        chunks.extend(_chunks_of(r))
    return chunks


def load_all() -> tuple[list[Question], list[Chunk]]:
    """Download PubMedQA once, cache sample and corpus under data/."""
    sample_p, corpus_p = DATA_DIR / "sample.json", DATA_DIR / "corpus.jsonl"
    if sample_p.exists() and corpus_p.exists():
        qs = [Question(**d) for d in json.loads(sample_p.read_text())]
        with corpus_p.open() as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        return qs, chunks

    from datasets import load_dataset
    labeled = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
    unlabeled = list(load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train"))
    qs = stratified_sample(labeled, N_SAMPLE, SEED)
    chunks = build_corpus(labeled, unlabeled, N_DISTRACTORS, SEED)

    DATA_DIR.mkdir(exist_ok=True)
    sample_p.write_text(json.dumps([asdict(q) for q in qs], indent=1))
    with corpus_p.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    return qs, chunks
