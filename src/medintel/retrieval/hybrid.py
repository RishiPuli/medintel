"""Hybrid BM25 + Dense Vector retrieval engine and IR evaluation (Recall@10, NDCG@10)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from medintel.retrieval.bm25 import BM25Index
from medintel.retrieval.dense import DenseVectorIndex

RetrievalMode = Literal["hybrid", "bm25", "dense"]


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - vmin) / (vmax - vmin)).astype(np.float32)


def compute_recall_at_k(ranked_pmids: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    relevant = {pmid for pmid, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    hits = sum(1 for pmid in ranked_pmids[:k] if pmid in relevant)
    return float(hits / len(relevant))


def compute_ndcg_at_k(ranked_pmids: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    dcg = 0.0
    for rank_idx, pmid in enumerate(ranked_pmids[:k], start=1):
        rel = qrels.get(pmid, 0)
        if rel > 0:
            dcg += (2.0 ** rel - 1.0) / math.log2(rank_idx + 1.0)
    ideal_rels = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2.0 ** rel - 1.0) / math.log2(idx + 1.0) for idx, rel in enumerate(ideal_rels, start=1))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


class HybridEvidenceRetriever:
    """Combines Okapi BM25 and Dense Vector retrieval with normalized score + RRF fusion."""

    def __init__(
        self,
        bm25_index: BM25Index,
        dense_index: DenseVectorIndex,
        corpus_df: pd.DataFrame,
        bm25_weight: float = 0.35,
        dense_weight: float = 0.65,
    ) -> None:
        self.bm25_index = bm25_index
        self.dense_index = dense_index
        self.corpus_df = corpus_df.reset_index(drop=True)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        # Precompute lookup arrays for fast result serialization
        self._pmids = self.corpus_df["pmid"].astype(str).tolist()
        self._specialties = self.corpus_df["specialty"].astype(str).tolist()

    @classmethod
    def build_from_corpus(
        cls,
        corpus_df: pd.DataFrame,
        index_dir: Path,
        seed: int = 42,
    ) -> "HybridEvidenceRetriever":
        """Build BM25 and Dense indices over the corpus and save artifacts."""
        texts = (
            corpus_df["title"].astype(str)
            + " "
            + corpus_df["mesh_terms"].astype(str)
            + " "
            + corpus_df["abstract_text"].astype(str)
        ).tolist()
        doc_ids = corpus_df["pmid"].astype(str).tolist()
        subtopics = (
            corpus_df["subtopic_id"].astype(str).tolist()
            if "subtopic_id" in corpus_df.columns
            else None
        )

        bm25 = BM25Index(k1=1.5, b=0.75).fit(doc_ids, texts)
        dense = DenseVectorIndex(svd_dim=384, embed_dim=256, seed=seed).fit(
            doc_ids, texts, subtopic_ids=subtopics
        )

        bm25.save(index_dir)
        dense.save(index_dir)
        return cls(bm25_index=bm25, dense_index=dense, corpus_df=corpus_df)

    @classmethod
    def load(cls, index_dir: Path, corpus_df: pd.DataFrame) -> "HybridEvidenceRetriever":
        bm25 = BM25Index.load(index_dir)
        dense = DenseVectorIndex.load(index_dir)
        return cls(bm25_index=bm25, dense_index=dense, corpus_df=corpus_df)

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: RetrievalMode = "hybrid",
        specialty: str | None = None,
    ) -> dict[str, Any]:
        """Search medical abstracts using BM25, Dense, or Hybrid RRF fusion."""
        t0 = time.perf_counter()

        bm25_raw = self.bm25_index.score_all(query)
        dense_raw = self.dense_index.score_all(query)

        bm25_norm = _minmax_normalize(bm25_raw)
        dense_norm = _minmax_normalize(dense_raw)

        if mode == "bm25":
            final_scores = bm25_raw
        elif mode == "dense":
            final_scores = dense_raw
        else:
            # Hybrid: weighted normalized score + reciprocal rank bonus over top-200 candidates
            n_docs = len(final_scores := np.zeros_like(bm25_norm))
            cand_k = min(250, n_docs)
            bm25_top = np.argpartition(bm25_raw, -cand_k)[-cand_k:]
            bm25_top = bm25_top[np.argsort(bm25_raw[bm25_top])[::-1]]

            dense_top = np.argpartition(dense_raw, -cand_k)[-cand_k:]
            dense_top = dense_top[np.argsort(dense_raw[dense_top])[::-1]]

            rrf = np.zeros(n_docs, dtype=np.float32)
            for rank_idx, doc_idx in enumerate(bm25_top, start=1):
                rrf[doc_idx] += 1.0 / (60.0 + rank_idx)
            for rank_idx, doc_idx in enumerate(dense_top, start=1):
                rrf[doc_idx] += 1.0 / (60.0 + rank_idx)

            final_scores = (
                self.bm25_weight * bm25_norm
                + self.dense_weight * dense_norm
                + 4.0 * rrf
            )

        if specialty:
            mask = np.array([sp.lower() == specialty.lower() for sp in self._specialties])
            final_scores = np.where(mask, final_scores, -1e9)

        k = min(top_k, len(final_scores))
        top_indices = np.argpartition(final_scores, -k)[-k:]
        top_indices = top_indices[np.argsort(final_scores[top_indices])[::-1]]

        results = []
        for rank_idx, doc_idx in enumerate(top_indices, start=1):
            idx = int(doc_idx)
            if final_scores[idx] <= -1e8:
                continue
            row = self.corpus_df.iloc[idx]
            results.append(
                {
                    "rank": rank_idx,
                    "pmid": str(row["pmid"]),
                    "title": str(row["title"]),
                    "specialty": str(row["specialty"]),
                    "journal": str(row["journal"]),
                    "pub_year": int(row["pub_year"]),
                    "mesh_terms": str(row["mesh_terms"]),
                    "abstract_text": str(row["abstract_text"]),
                    "hybrid_score": round(float(final_scores[idx]), 4),
                    "bm25_score": round(float(bm25_raw[idx]), 4),
                    "dense_score": round(float(dense_raw[idx]), 4),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "mode": mode,
            "specialty_filter": specialty,
            "corpus_size": len(self.corpus_df),
            "latency_ms": latency_ms,
            "results": results,
        }

    def evaluate(
        self,
        eval_queries: Sequence[dict[str, Any]],
        report_output_path: Path | None = None,
        k: int = 10,
    ) -> dict[str, Any]:
        """Benchmark BM25, Dense, and Hybrid retrieval on held-out graded evaluation queries."""
        modes: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid")
        summary: dict[str, Any] = {
            "corpus_size": len(self.corpus_df),
            "num_eval_queries": len(eval_queries),
            "k": k,
            "modes": {},
        }

        for mode in modes:
            recalls: list[float] = []
            ndcgs: list[float] = []
            latencies: list[float] = []

            for item in eval_queries:
                out = self.search(item["query"], top_k=k, mode=mode)
                ranked_pmids = [r["pmid"] for r in out["results"]]
                qrels = {str(p): int(rel) for p, rel in item["qrels"].items()}
                recalls.append(compute_recall_at_k(ranked_pmids, qrels, k=k))
                ndcgs.append(compute_ndcg_at_k(ranked_pmids, qrels, k=k))
                latencies.append(float(out["latency_ms"]))

            summary["modes"][mode] = {
                "recall_at_10": round(float(np.mean(recalls)), 4),
                "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
            }

        if report_output_path is not None:
            report_output_path.parent.mkdir(parents=True, exist_ok=True)
            report_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary
