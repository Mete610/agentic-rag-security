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
        self.query_embed = query_embed or embed
        cached = np.load(cache_path) if cache_path is not None and cache_path.exists() else None
        if cached is not None and cached.shape[0] == len(chunks):
            self.emb = cached
        else:  # no cache, or cache built for a different corpus
            self.emb = embed([c.text for c in chunks])
            if cache_path is not None:
                np.save(cache_path, self.emb)

    def search(self, query: str, k: int = TOP_K) -> list[Chunk]:
        q = self.query_embed([query])[0]
        order = np.argsort(-(self.emb @ q), kind="stable")[:k]
        return [self.chunks[i] for i in order]


def make_bge_retriever(chunks: list[Chunk]) -> Retriever:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMB_ID, device="cuda")

    def embed(texts):
        return model.encode(texts, batch_size=128, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=len(texts) > 1000)

    def query_embed(texts):
        return embed([BGE_QUERY_PREFIX + t for t in texts])

    return Retriever(chunks, embed, query_embed, cache_path=DATA_DIR / "chunk_emb.npy")
