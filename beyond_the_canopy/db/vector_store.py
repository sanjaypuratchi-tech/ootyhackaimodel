"""Persistent local vector store with FAISS acceleration and SQLite durability.

Uses FAISS (IndexFlatIP on L2-normalized float32 embeddings) for fast cosine
similarity search when faiss-cpu is installed, falling back transparently to
batched NumPy cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.db.models import EmbeddingVector

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False


@dataclass
class SimilarityMatch:
    embedding_id: str
    observation_id: str
    modality: str
    model_name: str
    similarity: float
    distance: float
    metadata: dict[str, Any]


class PersistentVectorStore:
    """SQLite-backed float32 vector store with FAISS-accelerated cosine similarity search."""

    def __init__(self, batch_size: int = 1024) -> None:
        self.batch_size = batch_size

    @property
    def backend_name(self) -> str:
        return "faiss_flat_ip" if HAS_FAISS else "numpy_batched_cosine"

    def add_embedding(
        self,
        session: Session,
        observation_id: str,
        modality: str,
        model_name: str,
        model_version: str,
        vector: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> EmbeddingVector:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            norm = 1e-12
        record = EmbeddingVector(
            observation_id=observation_id,
            modality=modality,
            model_name=model_name,
            model_version=model_version,
            dim=int(arr.shape[0]),
            vector_bytes=arr.tobytes(),
            norm=norm,
            metadata_json=metadata or {},
        )
        session.add(record)
        session.flush()
        return record

    def search_similar(
        self,
        session: Session,
        query_vector: np.ndarray,
        modality: str | None = None,
        model_name: str | None = None,
        top_k: int = 10,
        exclude_observation_id: str | None = None,
    ) -> list[SimilarityMatch]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0 or q.size == 0:
            return []
        q_unit = (q / q_norm).astype(np.float32)

        stmt = select(EmbeddingVector).where(EmbeddingVector.dim == int(q.shape[0]))
        if modality:
            stmt = stmt.where(EmbeddingVector.modality == modality)
        if model_name:
            stmt = stmt.where(EmbeddingVector.model_name == model_name)
        if exclude_observation_id:
            stmt = stmt.where(EmbeddingVector.observation_id != exclude_observation_id)

        records = session.execute(stmt.limit(10000)).scalars().all()
        if not records:
            return []

        mat = np.vstack([np.frombuffer(r.vector_bytes, dtype=np.float32) for r in records])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        unit_mat = (mat / norms).astype(np.float32)

        k = min(top_k, len(records))
        if HAS_FAISS and faiss is not None:
            index = faiss.IndexFlatIP(int(q_unit.shape[0]))
            index.add(unit_mat)
            scores, indices = index.search(q_unit.reshape(1, -1), k)
            pairs = [(int(idx), float(sc)) for idx, sc in zip(indices[0], scores[0]) if idx >= 0]
        else:
            sims = unit_mat @ q_unit
            order = np.argsort(-sims)[:k]
            pairs = [(int(idx), float(sims[idx])) for idx in order]

        matches: list[SimilarityMatch] = []
        for idx, sim in pairs:
            rec = records[idx]
            sim_clamped = max(-1.0, min(1.0, sim))
            matches.append(
                SimilarityMatch(
                    embedding_id=rec.id,
                    observation_id=rec.observation_id,
                    modality=rec.modality,
                    model_name=rec.model_name,
                    similarity=round(sim_clamped, 6),
                    distance=round(1.0 - sim_clamped, 6),
                    metadata=rec.metadata_json or {},
                )
            )
        return matches

    def load_vectors(
        self,
        session: Session,
        modality: str,
        model_name: str | None = None,
        limit: int = 5000,
    ) -> tuple[list[EmbeddingVector], np.ndarray]:
        stmt = select(EmbeddingVector).where(EmbeddingVector.modality == modality)
        if model_name:
            stmt = stmt.where(EmbeddingVector.model_name == model_name)
        records = session.execute(stmt.limit(limit)).scalars().all()
        if not records:
            return [], np.empty((0, 0), dtype=np.float32)

        # Prefer highest-dimensional deep embeddings when mixed dimensions exist
        target_dim = max(r.dim for r in records)
        filtered = [r for r in records if r.dim == target_dim]
        matrix = np.vstack([np.frombuffer(r.vector_bytes, dtype=np.float32) for r in filtered])
        return filtered, matrix
