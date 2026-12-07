"""Vectorized Okapi BM25 lexical retrieval index over medical abstracts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25Index:
    """Fast scipy-sparse Okapi BM25 index (sub-10ms over 25K+ documents)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vectorizer = CountVectorizer(
            lowercase=True,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-]{1,}\b",
            max_features=50000,
            min_df=2,
        )
        self.bm25_matrix: sparse.csr_matrix | None = None
        self.doc_ids: list[str] = []

    def fit(self, doc_ids: Sequence[str], texts: Sequence[str]) -> "BM25Index":
        """Build sparse BM25 document-term weight matrix."""
        self.doc_ids = list(doc_ids)
        tf = self.vectorizer.fit_transform(texts).astype(np.float32)
        n_docs, n_terms = tf.shape

        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(dl.mean()) if n_docs > 0 else 1.0

        # Document frequency per term
        df = np.asarray((tf > 0).sum(axis=0)).ravel().astype(np.float64)
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # Compute Okapi BM25 weights directly on CSR nonzeros
        coo = tf.tocoo()
        row_dl = dl[coo.row]
        norm = self.k1 * (1.0 - self.b + self.b * (row_dl / max(avgdl, 1e-6)))
        weights = idf[coo.col] * (coo.data * (self.k1 + 1.0)) / (coo.data + norm)

        self.bm25_matrix = sparse.csr_matrix(
            (weights.astype(np.float32), (coo.row, coo.col)),
            shape=(n_docs, n_terms),
        )
        return self

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25 score against every document in the index."""
        if self.bm25_matrix is None:
            raise RuntimeError("BM25Index must be fitted or loaded before scoring.")
        q_vec = self.vectorizer.transform([query])
        if q_vec.nnz == 0:
            return np.zeros(len(self.doc_ids), dtype=np.float32)
        # Binary query presence weighted by query term counts
        scores = self.bm25_matrix.dot(q_vec.T).toarray().ravel()
        return scores.astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top-k `(doc_id, bm25_score)` pairs sorted descending."""
        scores = self.score_all(query)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in top_idx]

    def save(self, directory: Path) -> None:
        if self.bm25_matrix is None:
            raise RuntimeError("Cannot save an unfitted BM25Index.")
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_matrix.npz", self.bm25_matrix)
        joblib.dump(
            {
                "k1": self.k1,
                "b": self.b,
                "vectorizer": self.vectorizer,
                "doc_ids": self.doc_ids,
            },
            directory / "bm25_meta.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        meta = joblib.load(directory / "bm25_meta.joblib")
        inst = cls(k1=meta["k1"], b=meta["b"])
        inst.vectorizer = meta["vectorizer"]
        inst.doc_ids = meta["doc_ids"]
        inst.bm25_matrix = sparse.load_npz(directory / "bm25_matrix.npz")
        return inst
