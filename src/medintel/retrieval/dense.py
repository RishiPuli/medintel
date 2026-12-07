"""Dense semantic vector retrieval using TF-IDF + SVD + NumPy SupCon Bi-Encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.pipeline import FeatureUnion

from medintel.retrieval.corpus_generator import COHORT_CONTEXTS, TOPIC_SPECS


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.maximum(exp_x.sum(axis=1, keepdims=True), 1e-12)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return (x / norms).astype(np.float32)


class ResidualMLPHead:
    """Fast 2-layer residual MLP projection head in pure NumPy."""

    def __init__(self, in_dim: int = 384, out_dim: int = 256, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "W1": (rng.normal(0.0, np.sqrt(2.0 / in_dim) * 0.5, size=(in_dim, out_dim))).astype(np.float32),
            "b1": np.zeros(out_dim, dtype=np.float32),
            "W2": (rng.normal(0.0, 0.05, size=(out_dim, out_dim))).astype(np.float32),
            "b2": np.zeros(out_dim, dtype=np.float32),
            "W_res": np.eye(in_dim, out_dim, dtype=np.float32),
        }

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        h1 = x @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, h1)
        z = a1 @ self.params["W2"] + self.params["b2"] + x @ self.params["W_res"]
        norm = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
        emb = (z / norm).astype(np.float32)
        return emb, {"x": x, "h1": h1, "a1": a1, "norm": norm, "emb": emb}

    def encode(self, x: np.ndarray) -> np.ndarray:
        emb, _ = self.forward(x)
        return emb

    def backward(self, d_emb: np.ndarray, cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        emb, norm, a1, h1, x = cache["emb"], cache["norm"], cache["a1"], cache["h1"], cache["x"]
        d_z = (d_emb - emb * np.sum(d_emb * emb, axis=1, keepdims=True)) / norm
        d_W2 = a1.T @ d_z
        d_b2 = d_z.sum(axis=0)
        d_W_res = x.T @ d_z
        d_h1 = (d_z @ self.params["W2"].T) * (h1 > 0.0)
        d_W1 = x.T @ d_h1
        d_b1 = d_h1.sum(axis=0)
        return {
            "W1": d_W1.astype(np.float32),
            "b1": d_b1.astype(np.float32),
            "W2": d_W2.astype(np.float32),
            "b2": d_b2.astype(np.float32),
            "W_res": d_W_res.astype(np.float32),
        }


class DenseVectorIndex:
    """OOV-free Hashing+SVD + SupCon Contrastive Bi-Encoder for medical abstracts."""

    def __init__(self, svd_dim: int = 384, embed_dim: int = 256, seed: int = 42) -> None:
        self.svd_dim = svd_dim
        self.embed_dim = embed_dim
        self.seed = seed
        self.hasher = FeatureUnion(
            [
                (
                    "word",
                    HashingVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        n_features=8192,
                        alternate_sign=False,
                    ),
                ),
                (
                    "char",
                    HashingVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        n_features=8192,
                        alternate_sign=False,
                    ),
                ),
            ]
        )
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
        self.query_head: ResidualMLPHead | None = None
        self.doc_head: ResidualMLPHead | None = None
        self.doc_embeddings: np.ndarray | None = None
        self.doc_ids: list[str] = []

    def _domain_lexicon_sentences(self) -> list[str]:
        """Clinical terminology pairs so SVD basis spans both formal and synonym subspaces."""
        lex_docs: list[str] = []
        for spec in TOPIC_SPECS:
            for t, s in zip(spec.condition_terms, spec.condition_synonyms):
                lex_docs.append(f"{t} {s}")
            for t, s in zip(spec.intervention_terms, spec.intervention_synonyms):
                lex_docs.append(f"{t} {s}")
            for t, s in zip(spec.biomarker_terms, spec.biomarker_synonyms):
                lex_docs.append(f"{t} {s}")
        for formal_c, syn_c in COHORT_CONTEXTS:
            lex_docs.append(f"{formal_c} {syn_c}")
        return lex_docs

    def _svd_features(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        if fit:
            lex = self._domain_lexicon_sentences()
            # Fit SVD on corpus + lexicon sentences, then transform only corpus
            combined = list(texts) + lex * 5
            mat_all = self.hasher.transform(combined)
            self.svd.fit(mat_all)
            reduced = self.svd.transform(mat_all[: len(texts)])
        else:
            mat = self.hasher.transform(texts)
            reduced = self.svd.transform(mat)
        return _l2_normalize(reduced)

    def _build_contrastive_pairs(
        self,
        texts: Sequence[str],
        subtopic_ids: Sequence[str],
        doc_svd_vecs: np.ndarray,
        pairs_per_topic: int = 600,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build `(query_svd, doc_svd, scenario_sig)` pairs for SupCon training."""
        rng = np.random.default_rng(self.seed + 99)
        topic_map = {t.subtopic_id: t for t in TOPIC_SPECS}

        subtopic_to_indices: dict[str, list[int]] = {}
        for idx, st in enumerate(subtopic_ids):
            subtopic_to_indices.setdefault(st, []).append(idx)

        q_texts: list[str] = []
        pos_indices: list[int] = []
        scenario_sigs: list[str] = []

        for st_id, spec in topic_map.items():
            doc_indices = subtopic_to_indices.get(st_id, [])
            if not doc_indices:
                continue
            chosen = rng.choice(
                doc_indices, size=min(pairs_per_topic, len(doc_indices)), replace=True
            )
            for d_idx in chosen:
                doc_text = texts[int(d_idx)]
                parts: list[str] = []
                sig_parts: list[str] = [st_id]
                for idx_i, (term, syn) in enumerate(
                    zip(spec.intervention_terms, spec.intervention_synonyms)
                ):
                    if term in doc_text:
                        parts.append(syn if rng.random() < 0.75 else term)
                        sig_parts.append(f"i{idx_i}")
                        break
                for idx_c, (term, syn) in enumerate(
                    zip(spec.condition_terms, spec.condition_synonyms)
                ):
                    if term in doc_text:
                        parts.append(syn if rng.random() < 0.75 else term)
                        sig_parts.append(f"c{idx_c}")
                        break
                for idx_b, (term, syn) in enumerate(
                    zip(spec.biomarker_terms, spec.biomarker_synonyms)
                ):
                    if term in doc_text:
                        parts.append(syn)
                        sig_parts.append(f"b{idx_b}")
                        break
                for idx_x, (formal_ctx, syn_ctx) in enumerate(COHORT_CONTEXTS):
                    if formal_ctx in doc_text:
                        parts.append(syn_ctx)
                        sig_parts.append(f"x{idx_x}")
                        break
                if parts:
                    q_texts.append(" ".join(parts))
                    pos_indices.append(int(d_idx))
                    scenario_sigs.append("|".join(sig_parts))

        q_svd = self._svd_features(q_texts, fit=False)
        d_svd = doc_svd_vecs[pos_indices]
        sig_arr = np.array(scenario_sigs)
        return q_svd, d_svd, sig_arr

    def fit(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        subtopic_ids: Sequence[str] | None = None,
        epochs: int = 35,
        batch_size: int = 256,
    ) -> "DenseVectorIndex":
        """Fit Hashing+SVD backbone and train symmetric SupCon Dual-Encoder."""
        self.doc_ids = list(doc_ids)
        doc_svd = self._svd_features(texts, fit=True)
        actual_dim = doc_svd.shape[1]

        self.query_head = ResidualMLPHead(
            in_dim=actual_dim, out_dim=self.embed_dim, seed=self.seed + 1
        )
        self.doc_head = ResidualMLPHead(
            in_dim=actual_dim, out_dim=self.embed_dim, seed=self.seed + 2
        )

        if subtopic_ids is not None and len(subtopic_ids) == len(doc_ids):
            q_svd, d_pos_svd, sig_arr = self._build_contrastive_pairs(
                texts, subtopic_ids, doc_svd
            )
            n_pairs = len(q_svd)
            if n_pairs >= 8:
                rng = np.random.default_rng(self.seed + 7)
                lr = 3.5e-3
                wd = 1e-4
                temperature = 0.08
                beta1, beta2, eps = 0.9, 0.999, 1e-8

                m_q = {k: np.zeros_like(v) for k, v in self.query_head.params.items()}
                v_q = {k: np.zeros_like(v) for k, v in self.query_head.params.items()}
                m_d = {k: np.zeros_like(v) for k, v in self.doc_head.params.items()}
                v_d = {k: np.zeros_like(v) for k, v in self.doc_head.params.items()}
                step = 0

                for _ in range(epochs):
                    perm = rng.permutation(n_pairs)
                    for start in range(0, n_pairs, batch_size):
                        idx = perm[start : start + batch_size]
                        if len(idx) < 4:
                            continue
                        step += 1
                        qb = q_svd[idx]
                        db = d_pos_svd[idx]
                        sb = sig_arr[idx]

                        q_emb, q_cache = self.query_head.forward(qb)
                        d_emb, d_cache = self.doc_head.forward(db)

                        # Multi-positive mask for identical scenario signatures in batch
                        pos_mask = (sb[:, None] == sb[None, :]).astype(np.float32)
                        row_target = pos_mask / np.maximum(pos_mask.sum(axis=1, keepdims=True), 1.0)
                        col_target = pos_mask / np.maximum(pos_mask.sum(axis=0, keepdims=True), 1.0)

                        logits = (q_emb @ d_emb.T) / temperature
                        p_row = _softmax(logits)
                        p_col = _softmax(logits.T)

                        d_logits = 0.5 * ((p_row - row_target) + (p_col - col_target.T).T) / (
                            len(idx) * temperature
                        )
                        d_q_emb = d_logits @ d_emb
                        d_d_emb = d_logits.T @ q_emb

                        grads_q = self.query_head.backward(d_q_emb, q_cache)
                        grads_d = self.doc_head.backward(d_d_emb, d_cache)

                        for k in self.query_head.params:
                            gq = grads_q[k] + wd * self.query_head.params[k]
                            m_q[k] = beta1 * m_q[k] + (1.0 - beta1) * gq
                            v_q[k] = beta2 * v_q[k] + (1.0 - beta2) * (gq * gq)
                            self.query_head.params[k] -= (
                                lr
                                * (m_q[k] / (1.0 - beta1 ** step))
                                / (np.sqrt(v_q[k] / (1.0 - beta2 ** step)) + eps)
                            )

                            gd = grads_d[k] + wd * self.doc_head.params[k]
                            m_d[k] = beta1 * m_d[k] + (1.0 - beta1) * gd
                            v_d[k] = beta2 * v_d[k] + (1.0 - beta2) * (gd * gd)
                            self.doc_head.params[k] -= (
                                lr
                                * (m_d[k] / (1.0 - beta1 ** step))
                                / (np.sqrt(v_d[k] / (1.0 - beta2 ** step)) + eps)
                            )

        all_emb = []
        for start in range(0, len(doc_svd), 4096):
            all_emb.append(self.doc_head.encode(doc_svd[start : start + 4096]))
        self.doc_embeddings = np.vstack(all_emb).astype(np.float32)
        return self

    def encode_query(self, query: str) -> np.ndarray:
        if self.query_head is None:
            raise RuntimeError("DenseVectorIndex must be fitted or loaded before encoding.")
        q_svd = self._svd_features([query], fit=False)
        return self.query_head.encode(q_svd)[0]

    def score_all(self, query: str) -> np.ndarray:
        if self.doc_embeddings is None:
            raise RuntimeError("DenseVectorIndex has no indexed embeddings.")
        q_emb = self.encode_query(query)
        return (self.doc_embeddings @ q_emb).astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        scores = self.score_all(query)
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in top_idx]

    def save(self, directory: Path) -> None:
        if self.query_head is None or self.doc_head is None or self.doc_embeddings is None:
            raise RuntimeError("Cannot save an unfitted DenseVectorIndex.")
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "dense_embeddings.npy", self.doc_embeddings)
        np.savez(
            directory / "dense_encoder.npz",
            **{f"q_{k}": v for k, v in self.query_head.params.items()},
            **{f"d_{k}": v for k, v in self.doc_head.params.items()},
        )
        joblib.dump(
            {
                "svd_dim": self.svd_dim,
                "embed_dim": self.embed_dim,
                "seed": self.seed,
                "actual_dim": int(self.svd.n_components),
                "hasher": self.hasher,
                "svd": self.svd,
                "doc_ids": self.doc_ids,
            },
            directory / "dense_meta.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "DenseVectorIndex":
        meta = joblib.load(directory / "dense_meta.joblib")
        inst = cls(svd_dim=meta["svd_dim"], embed_dim=meta["embed_dim"], seed=meta["seed"])
        inst.hasher = meta["hasher"]
        inst.svd = meta["svd"]
        inst.doc_ids = meta["doc_ids"]
        inst.doc_embeddings = np.load(directory / "dense_embeddings.npy")
        inst.query_head = ResidualMLPHead(
            in_dim=meta["actual_dim"], out_dim=meta["embed_dim"], seed=meta["seed"] + 1
        )
        inst.doc_head = ResidualMLPHead(
            in_dim=meta["actual_dim"], out_dim=meta["embed_dim"], seed=meta["seed"] + 2
        )
        with np.load(directory / "dense_encoder.npz") as weights:
            for k in inst.query_head.params:
                inst.query_head.params[k] = weights[f"q_{k}"]
                inst.doc_head.params[k] = weights[f"d_{k}"]
        return inst
