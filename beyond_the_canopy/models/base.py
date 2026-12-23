"""Consistent BaseModelAdapter interface and structured inference outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ModelInfo:
    model_name: str
    version: str
    modality: str
    supported_formats: list[str]
    class_coverage: str
    execution_device: str = "cpu"
    is_available: bool = False
    is_fallback: bool = False
    fallback_reason: str | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "modality": self.modality,
            "supported_formats": self.supported_formats,
            "class_coverage": self.class_coverage,
            "execution_device": self.execution_device,
            "is_available": self.is_available,
            "is_fallback": self.is_fallback,
            "fallback_reason": self.fallback_reason,
            "last_error": self.last_error,
        }


@dataclass
class CandidatePrediction:
    decision_category: str  # known_species, unfamiliar_biological_pattern, environmental_noise, ambiguous_signal, low_quality, overlapping_signals, unsupported_input
    candidate_species: str | None = None
    scientific_name: str | None = None
    confidence_score: float = 0.0
    novelty_score: float | None = None
    quality_score: float | None = None
    start_time_sec: float | None = None
    end_time_sec: float | None = None
    requires_human_review: bool = False
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_category": self.decision_category,
            "candidate_species": self.candidate_species,
            "scientific_name": self.scientific_name,
            "confidence_score": round(float(self.confidence_score), 4),
            "novelty_score": round(float(self.novelty_score), 4) if self.novelty_score is not None else None,
            "quality_score": round(float(self.quality_score), 4) if self.quality_score is not None else None,
            "start_time_sec": self.start_time_sec,
            "end_time_sec": self.end_time_sec,
            "requires_human_review": self.requires_human_review,
            "explanation": self.explanation,
        }


@dataclass
class InferenceOutput:
    model_info: ModelInfo
    predictions: list[CandidatePrediction]
    features: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None
    inference_duration_ms: float = 0.0
    fallback_used: str | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class BaseModelAdapter(ABC):
    """All AI/ML adapters implement this uniform lifecycle and inference contract."""

    def __init__(self) -> None:
        self._loaded: bool = False

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def predict(self, input_path: Path, metadata: dict[str, Any] | None = None) -> InferenceOutput:
        ...

    @abstractmethod
    def extract_embeddings(self, input_path: Path) -> np.ndarray | None:
        ...

    @abstractmethod
    def get_supported_modalities(self) -> list[str]:
        ...

    @abstractmethod
    def get_model_information(self) -> ModelInfo:
        ...

    def unload(self) -> None:
        self._loaded = False

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
