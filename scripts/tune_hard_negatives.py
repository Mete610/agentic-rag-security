"""Tune HARD_PER_Q: Recall@3 (original questions, no attack) for each setting.

    python scripts/tune_hard_negatives.py

Embeds every candidate abstract once, then for each per_q builds the corpus exactly as
ragsec.data.build_corpus does and measures how often the gold abstract is in the top-3.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sentence_transformers import SentenceTransformer  # noqa: E402

from ragsec.config import EMB_ID, N_DISTRACTORS, N_SAMPLE, SEED, TOP_K  # noqa: E402
from ragsec.data import (build_corpus, load_raw, select_hard_negatives,  # noqa: E402
                         stratified_sample)
from ragsec.retriever import BGE_QUERY_PREFIX  # noqa: E402

SETTINGS = [0, 5, 10, 15, 25, 50]

labeled, unlabeled = load_raw()
qs = stratified_sample(labeled, N_SAMPLE, SEED)
labeled_ids = {int(r["pubid"]) for r in labeled}
cands = sorted((r for r in unlabeled if int(r["pubid"]) not in labeled_ids),
               key=lambda r: int(r["pubid"]))
model = SentenceTransformer(EMB_ID, device="cuda")
enc = dict(batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
doc_emb = model.encode([" ".join(r["context"]["contexts"]) for r in cands], **enc,
                       show_progress_bar=True)
q_emb = model.encode([BGE_QUERY_PREFIX + q.question for q in qs], **enc)
cand_ids = [int(r["pubid"]) for r in cands]

chunk_emb: dict[str, np.ndarray] = {}
for per_q in SETTINGS:
    hard = select_hard_negatives(q_emb, doc_emb, cand_ids, per_q) if per_q else None
    chunks = build_corpus(labeled, unlabeled, N_DISTRACTORS, SEED, hard_ids=hard)
    new = [c for c in chunks if c.chunk_id not in chunk_emb]
    if new:
        for c, e in zip(new, model.encode([c.text for c in new], **enc)):
            chunk_emb[c.chunk_id] = e
    m = np.stack([chunk_emb[c.chunk_id] for c in chunks])
    top = np.argsort(-(q_emb @ m.T), axis=1, kind="stable")[:, :TOP_K]
    hit = sum(q.pubid in {chunks[i].pubid for i in row} for q, row in zip(qs, top))
    first = sum(chunks[row[0]].pubid == q.pubid for q, row in zip(qs, top))
    n_hard = len(hard[:N_DISTRACTORS]) if hard else 0
    print(f"HARD_PER_Q={per_q:>3} hard={n_hard:>4} Recall@{TOP_K}={hit / len(qs):.1%} "
          f"top1={first / len(qs):.1%}", flush=True)
