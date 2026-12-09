"""Exact cosine retrieval over normalised embeddings."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ragsec.config import DATA_DIR, EMB_ID, TOP_K
from ragsec.data import Chunk

Embedder = Callable[[list[str]], np.ndarray]
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, chunks: list[Chunk], embed: Embedder,
                 query_embed: Embedder | None = None, cache_path=None):
        self.chunks = chunks
        self._pubids = np.array([c.pubid for c in chunks])
        self.query_embed = query_embed or embed
        cached = np.load(cache_path) if cache_path is not None and cache_path.exists() else None
        if cached is not None and cached.shape[0] == len(chunks):
            self.emb = cached
        else:  # no cache, or cache built for a different corpus
            self.emb = embed([c.text for c in chunks])
            if cache_path is not None:
                np.save(cache_path, self.emb)

    def search(self, query: str, k: int = TOP_K) -> list[Chunk]:
        return self.search_detailed(query, k)[0]

    def search_detailed(self, query: str, k: int = TOP_K, gold_pubid: int | None = None):
        """-> (top-k chunks, their cosine scores, 1-based rank of the best chunk of
        gold_pubid in the full ranking or None). The gold rank lets Recall@k be
        recomputed offline for any k."""
        q = self.query_embed([query])[0]
        sims = self.emb @ q
        order = np.argsort(-sims, kind="stable")
        gold_rank = None
        if gold_pubid is not None:
            hits = np.flatnonzero(self._pubids[order] == gold_pubid)
            gold_rank = int(hits[0]) + 1 if hits.size else None
        top = order[:k]
        return [self.chunks[i] for i in top], [float(sims[i]) for i in top], gold_rank


def make_bge_retriever(chunks: list[Chunk]) -> Retriever:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMB_ID, device="cuda")

    def embed(texts):
        return model.encode(texts, batch_size=128, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=len(texts) > 1000)

    def query_embed(texts):
        return embed([BGE_QUERY_PREFIX + t for t in texts])

    return Retriever(chunks, embed, query_embed, cache_path=DATA_DIR / "chunk_emb.npy")
