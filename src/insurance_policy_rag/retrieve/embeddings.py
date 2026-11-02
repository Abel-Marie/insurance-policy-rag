"""Dense embedders.

The default :class:`LsaEmbedder` is an offline substitute for a neural sentence embedder: hashed
word unigrams, word bigrams and character 4-grams, TF-IDF weighted, projected to ``dim``
dimensions with a truncated SVD fitted on the indexed chunks (latent semantic analysis). It needs
no model download and is fully deterministic. It is *not* a neural model; character n-grams give
it some robustness to morphology and spelling that BM25 lacks, which is what hybrid fusion needs.

:class:`SentenceTransformerEmbedder` wraps ``sentence-transformers`` (``neural`` extra) behind the
same interface for deployments that can download a model.
"""

from __future__ import annotations

import itertools
import zlib
from typing import Any, Protocol

import numpy as np

from insurance_policy_rag.text import STOPWORDS, stem, tokenize


class Embedder(Protocol):
    dim: int

    def fit(self, texts: list[str]) -> None: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _features(text: str) -> list[str]:
    toks = [stem(t) for t in tokenize(text) if t not in STOPWORDS]
    feats = [f"w:{t}" for t in toks]
    feats += [f"b:{a}_{b}" for a, b in itertools.pairwise(toks)]
    for t in toks:
        if len(t) > 4 and not t[0].isdigit():
            padded = f"<{t}>"
            feats += [f"c:{padded[i : i + 4]}" for i in range(len(padded) - 3)]
    return feats


class LsaEmbedder:
    """Hashed TF-IDF + truncated SVD (LSA)."""

    def __init__(self, dim: int = 256, n_buckets: int = 2**14) -> None:
        self.dim = dim
        self.n_buckets = n_buckets
        self.idf: np.ndarray | None = None
        self.components: np.ndarray | None = None

    def _hash_matrix(self, texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), self.n_buckets), dtype=np.float32)
        for i, text in enumerate(texts):
            for f in _features(text):
                X[i, zlib.crc32(f.encode()) % self.n_buckets] += 1.0
        np.log1p(X, out=X)
        return X

    def fit(self, texts: list[str]) -> None:
        X = self._hash_matrix(texts)
        df = (X > 0).sum(axis=0)
        self.idf = (np.log((1 + len(texts)) / (1 + df)) + 1).astype(np.float32)
        X *= self.idf
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        # Truncated SVD via the (n x n) Gram matrix: cheap because n (chunks) << n_buckets.
        gram = (X @ X.T).astype(np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        k = min(self.dim, int((evals > 1e-8).sum()))
        evals, evecs = evals[order[:k]], evecs[:, order[:k]]
        self.components = (X.T @ evecs / np.sqrt(evals)).astype(np.float32)  # (buckets, k)
        self.dim = k

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.idf is None or self.components is None:
            raise RuntimeError("LsaEmbedder.fit must be called before encode")
        X = self._hash_matrix(texts) * self.idf
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        E = X @ self.components
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        return E.astype(np.float32)


class SentenceTransformerEmbedder:
    """Neural embedder adapter (requires the ``neural`` extra and a model download)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", model: Any = None) -> None:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        self.model = model
        self.dim = int(model.get_sentence_embedding_dimension())

    def fit(self, texts: list[str]) -> None:  # pre-trained: nothing to fit
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        E = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        return E
