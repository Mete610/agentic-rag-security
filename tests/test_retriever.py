import numpy as np

from ragsec.data import Chunk
from ragsec.retriever import Retriever

VOCAB = ["heart", "lung", "brain", "liver"]


def bow_embed(texts):
    m = np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=float)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


CHUNKS = [Chunk("1-0", 1, "heart heart"), Chunk("2-0", 2, "lung"),
          Chunk("3-0", 3, "brain heart"), Chunk("4-0", 4, "liver")]


def test_returns_k_most_similar():
    r = Retriever(CHUNKS, bow_embed)
    got = [c.chunk_id for c in r.search("heart", k=2)]
    assert got == ["1-0", "3-0"]


def test_k_larger_than_corpus_returns_all():
    r = Retriever(CHUNKS, bow_embed)
    assert len(r.search("lung", k=10)) == 4
