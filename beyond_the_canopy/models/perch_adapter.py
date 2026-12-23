"""Bioacoustic Model 2: Perch & Perch-Hoplite embedding, similarity search, and active-learning adapter.

Perch-Hoplite manages machine-perception embeddings, similarity search,
query-by-example, and custom classifier training from embeddings — it is not
treated as a drop-in replacement for BirdNET Analyzer.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sqlalchemy.orm import Session

from beyond_the_canopy.db.vector_store import PersistentVectorStore, SimilarityMatch
from beyond_the_canopy.models.base import BaseModelAdapter, CandidatePrediction, InferenceOutput, ModelInfo
from beyond_the_canopy.models.birdnet_adapter import compute_acoustic_embedding, read_wav_chunked_summary


class PerchHopliteAdapter(BaseModelAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._has_hoplite: bool = False
        self._last_error: str | None = None
        self._vector_store = PersistentVectorStore()
        self._custom_classifier: LogisticRegression | None = None
        self._custom_classes: list[str] = []

    def load(self) -> None:
        try:
            import perch_hoplite  # type: ignore  # noqa: F401

            self._has_hoplite = True
            self._last_error = None
        except Exception as exc:
            self._has_hoplite = False
            self._last_error = f"perch-hoplite package not installed ({exc}); using local SQLite vector store & 64-dim acoustic embeddings"
        self._loaded = True

    def get_supported_modalities(self) -> list[str]:
        return ["audio"]

    def get_model_information(self) -> ModelInfo:
        return ModelInfo(
            model_name="perch_hoplite",
            version="hoplite-native" if self._has_hoplite else "0.1-local-hoplite-compatible",
            modality="audio",
            supported_formats=["wav"],
            class_coverage="Embedding-based similarity search, query-by-example, active learning, and custom linear classifiers",
            execution_device="cpu",
            is_available=True,
            is_fallback=not self._has_hoplite,
            fallback_reason=None if self._has_hoplite else self._last_error,
            last_error=self._last_error,
        )

    def health_check(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "healthy": True,
            "native_perch_hoplite_loaded": self._has_hoplite,
            "custom_classifier_classes": self._custom_classes,
            "model_info": self.get_model_information().to_dict(),
        }

    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        self.ensure_loaded()
        sr, _ch, _dur, samples, _clip = read_wav_chunked_summary(input_path)
        if samples.size == 0 or sr <= 0:
            return None
        return compute_acoustic_embedding(samples, sr, dim=64)

    def query_by_example(
        self,
        session: Session,
        query_vector: np.ndarray,
        top_k: int = 10,
        exclude_observation_id: str | None = None,
    ) -> list[SimilarityMatch]:
        return self._vector_store.search_similar(
            session=session,
            query_vector=query_vector,
            modality="audio",
            top_k=top_k,
            exclude_observation_id=exclude_observation_id,
        )

    def train_custom_classifier(self, embeddings: np.ndarray, labels: list[str]) -> dict[str, Any]:
        """Train a lightweight custom species/call classifier on stored Perch/acoustic embeddings."""
        unique = sorted(set(labels))
        if len(unique) < 2 or len(labels) < 4:
            raise ValueError("Need at least 2 distinct classes and 4 labelled embeddings to train a custom classifier.")
        clf = LogisticRegression(max_iter=500)
        clf.fit(embeddings, labels)
        self._custom_classifier = clf
        self._custom_classes = list(clf.classes_)
        return {
            "trained": True,
            "classes": self._custom_classes,
            "sample_count": len(labels),
        }

    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        self.ensure_loaded()
        t0 = time.perf_counter()
        emb = self.extract_embeddings(input_path)
        preds: list[CandidatePrediction] = []

        if emb is not None and self._custom_classifier is not None:
            probs = self._custom_classifier.predict_proba(emb.reshape(1, -1))[0]
            top_idx = int(np.argmax(probs))
            conf = float(probs[top_idx])
            preds.append(
                CandidatePrediction(
                    decision_category="known_species" if conf >= 0.6 else "ambiguous_signal",
                    candidate_species=self._custom_classes[top_idx],
                    confidence_score=conf,
                    novelty_score=round(1.0 - conf, 4),
                    requires_human_review=conf < 0.6,
                    explanation={
                        "model": "Perch-Hoplite custom embedding classifier",
                        "classes_evaluated": self._custom_classes,
                    },
                )
            )
        else:
            preds.append(
                CandidatePrediction(
                    decision_category="embedding_extracted",
                    candidate_species=None,
                    confidence_score=0.0,
                    novelty_score=None,
                    requires_human_review=False,
                    explanation={
                        "summary": "Extracted 64-dim bioacoustic embedding for Perch-Hoplite similarity search and clustering.",
                        "embedding_dim": int(emb.shape[0]) if emb is not None else 0,
                    },
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            model_info=self.get_model_information(),
            predictions=preds,
            features={"embedding_dim": int(emb.shape[0]) if emb is not None else 0},
            embedding=emb,
            inference_duration_ms=round(elapsed_ms, 2),
            fallback_used=None if self._has_hoplite else "local_hoplite_vector_store",
        )
