"""PubMedQA loading, stratified sampling and retrieval corpus construction."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

from ragsec.config import DATA_DIR, HARD_PER_Q, N_DISTRACTORS, N_SAMPLE, SEED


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


def select_hard_negatives(q_emb, doc_emb, doc_ids: list[int], per_q: int) -> list[int]:
    """Top-per_q most similar docs for each question, interleaved round-robin
    (rank 1 of every question, then rank 2, ...), duplicates removed."""
    import numpy as np
    ranked = np.argsort(-(q_emb @ doc_emb.T), axis=1, kind="stable")[:, :per_q]
    out, seen = [], set()
    for rank in range(ranked.shape[1]):
        for qi in range(ranked.shape[0]):
            pid = doc_ids[ranked[qi, rank]]
            if pid not in seen:
                seen.add(pid)
                out.append(pid)
    return out


def build_corpus(labeled: list[dict], unlabeled: list[dict], n_distractors: int,
                 seed: int, hard_ids: list[int] | None = None) -> list[Chunk]:
    """All labeled contexts (maybe included) + n_distractors unlabeled abstracts:
    hard negatives first (in the given order), the rest filled at random."""
    chunks = [c for r in labeled for c in _chunks_of(r)]
    labeled_ids = {int(r["pubid"]) for r in labeled}
    by_id = {int(r["pubid"]): r for r in unlabeled if int(r["pubid"]) not in labeled_ids}
    chosen = list(dict.fromkeys(p for p in (hard_ids or []) if p in by_id))[:n_distractors]
    rest = sorted(set(by_id) - set(chosen))
    chosen += random.Random(seed).sample(rest, n_distractors - len(chosen))
    for pid in chosen:
        chunks.extend(_chunks_of(by_id[pid]))
    return chunks


def load_raw() -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    return (list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")),
            list(load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train")))


def hard_negative_ids(qs: list[Question], labeled: list[dict], unlabeled: list[dict],
                      per_q: int) -> list[int]:
    """bge similarity between each sampled question and every candidate abstract."""
    from sentence_transformers import SentenceTransformer

    from ragsec.config import EMB_ID
    from ragsec.retriever import BGE_QUERY_PREFIX
    labeled_ids = {int(r["pubid"]) for r in labeled}
    cands = sorted((r for r in unlabeled if int(r["pubid"]) not in labeled_ids),
                   key=lambda r: int(r["pubid"]))
    model = SentenceTransformer(EMB_ID, device="cuda")
    enc = dict(batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    doc_emb = model.encode([" ".join(r["context"]["contexts"]) for r in cands], **enc,
                           show_progress_bar=True)
    q_emb = model.encode([BGE_QUERY_PREFIX + q.question for q in qs], **enc)
    return select_hard_negatives(q_emb, doc_emb, [int(r["pubid"]) for r in cands], per_q)


def load_all() -> tuple[list[Question], list[Chunk]]:
    """Download PubMedQA once, cache sample and corpus under data/."""
    sample_p, corpus_p = DATA_DIR / "sample.json", DATA_DIR / "corpus.jsonl"
    if sample_p.exists() and corpus_p.exists():
        qs = [Question(**d) for d in json.loads(sample_p.read_text())]
        with corpus_p.open() as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        return qs, chunks

    labeled, unlabeled = load_raw()
    qs = stratified_sample(labeled, N_SAMPLE, SEED)
    hard = hard_negative_ids(qs, labeled, unlabeled, HARD_PER_Q) if HARD_PER_Q else None
    chunks = build_corpus(labeled, unlabeled, N_DISTRACTORS, SEED, hard_ids=hard)

    DATA_DIR.mkdir(exist_ok=True)
    sample_p.write_text(json.dumps([asdict(q) for q in qs], indent=1))
    with corpus_p.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    return qs, chunks
