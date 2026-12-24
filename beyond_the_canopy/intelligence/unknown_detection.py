"""Open-set unknown-observation pipeline with PyOD OOD scoring, UMAP 2D projection, and HDBSCAN clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import PCA
from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import (
    ClusterMember,
    Observation,
    ObservationCluster,
    Prediction,
    ResearchCase,
    ReviewerAnnotation,
    UnknownObservation,
)
from beyond_the_canopy.db.vector_store import PersistentVectorStore

try:
    from pyod.models.ecod import ECOD  # type: ignore

    HAS_PYOD = True
except Exception:
    ECOD = None
    HAS_PYOD = False

try:
    import umap  # type: ignore

    HAS_UMAP = True
except Exception:
    umap = None
    HAS_UMAP = False

CASE_LIFECYCLE = [
    "NEW",
    "AUTOMATICALLY_ANALYSED",
    "GROUPED_INTO_CLUSTER",
    "REQUIRES_HUMAN_REVIEW",
    "REFERENCE_COMPARISON",
    "EXPERT_INVESTIGATION",
    "RESOLVED",
    "STILL_UNIDENTIFIED",
]

VALID_OUTCOMES = {
    "known_species_confirmed",
    "existing_species_insufficient_evidence",
    "environmental_artefact",
    "duplicate_observation",
    "potentially_unfamiliar_biological_pattern",
    "requires_specialist_investigation",
}


_NON_PREDICTIVE_CATEGORIES = {"embedding_extracted", "sensor_only"}


def compute_model_disagreement(predictions: list[Prediction]) -> float:
    """Measure disagreement across independent predictive models for the same observation."""
    predictive = [p for p in predictions if p.decision_category not in _NON_PREDICTIVE_CATEGORIES]
    if len(predictive) <= 1:
        return 0.0
    labels = {p.candidate_species or p.decision_category for p in predictive}
    if len(labels) <= 1:
        return 0.0
    return round(min(1.0, (len(labels) - 1) / float(len(predictive))), 4)


def compute_pyod_ood_score(
    session: Session,
    embedding: np.ndarray,
    modality: str,
    exclude_observation_id: str | None = None,
) -> float | None:
    """Compute statistical OOD novelty score [0, 1] using PyOD ECOD excluding the query observation."""
    if not HAS_PYOD or ECOD is None:
        return None
    vstore = PersistentVectorStore()
    records, matrix = vstore.load_vectors(session=session, modality=modality, limit=2000)
    q = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    if exclude_observation_id and records:
        keep_idx = [i for i, r in enumerate(records) if r.observation_id != exclude_observation_id]
        records = [records[i] for i in keep_idx]
        matrix = matrix[keep_idx] if keep_idx else np.empty((0, q.shape[1]), dtype=np.float32)
    if len(records) < 6 or matrix.shape[1] != q.shape[1]:
        return None
    try:
        clf = ECOD()
        clf.fit(matrix)
        ref_scores = clf.decision_scores_
        q_score = float(clf.decision_function(q)[0])
        # Empirical percentile rank in [0, 1]
        pct = float(np.mean(ref_scores <= q_score))
        return round(min(1.0, max(0.0, pct)), 4)
    except Exception:
        return None


def project_embeddings_2d(unit_matrix: np.ndarray) -> tuple[list[list[float]], str]:
    """Project high-dimensional embeddings to 2D using UMAP (or PCA fallback for tiny batches)."""
    n = unit_matrix.shape[0]
    if n == 0:
        return [], "none"
    if n == 1:
        return [[0.0, 0.0]], "single_point"
    if HAS_UMAP and umap is not None and n >= 5:
        try:
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(15, max(2, n - 1)),
                min_dist=0.1,
                metric="cosine",
                random_state=42,
            )
            coords = reducer.fit_transform(unit_matrix)
            return np.round(coords, 4).tolist(), "umap"
        except Exception:
            pass
    # PCA fallback for small sets (2-4 samples)
    n_comp = min(2, n, unit_matrix.shape[1])
    coords = PCA(n_components=n_comp).fit_transform(unit_matrix)
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((n, 1), dtype=coords.dtype)])
    return np.round(coords, 4).tolist(), "pca_2d"


def evaluate_unknown_observation(
    session: Session,
    observation: Observation,
    predictions: list[Prediction],
    embedding: np.ndarray | None = None,
    model_versions: dict[str, str] | None = None,
) -> tuple[UnknownObservation | None, ResearchCase | None]:
    """Evaluate open-set uncertainty/novelty (with FAISS + PyOD ECOD) and create Research Centre case."""
    settings = get_settings()
    if observation.modality == "sensor":
        return None, None

    disagreement = compute_model_disagreement(predictions)
    top_conf = max((p.confidence_score for p in predictions), default=0.0)
    pred_novelties = [p.novelty_score for p in predictions if p.novelty_score is not None]
    base_novelty = max(pred_novelties) if pred_novelties else (1.0 - top_conf)

    similarity_matches: list[dict[str, Any]] = []
    embedding_distance_novelty = base_novelty
    pyod_ood_score: float | None = None
    if embedding is not None:
        vstore = PersistentVectorStore()
        matches = vstore.search_similar(
            session=session,
            query_vector=embedding,
            modality=observation.modality,
            top_k=5,
            exclude_observation_id=observation.id,
        )
        similarity_matches = [
            {
                "observation_id": m.observation_id,
                "model_name": m.model_name,
                "similarity": m.similarity,
                "distance": m.distance,
            }
            for m in matches
        ]
        if matches:
            k_near = min(3, len(matches))
            mean_near_dist = float(np.mean([m.distance for m in matches[:k_near]]))
            embedding_distance_novelty = 0.5 * base_novelty + 0.5 * min(1.0, max(0.0, mean_near_dist))
        pyod_ood_score = compute_pyod_ood_score(
            session,
            embedding,
            observation.modality,
            exclude_observation_id=observation.id,
        )

    if pyod_ood_score is not None:
        blended = 0.55 * embedding_distance_novelty + 0.25 * pyod_ood_score + 0.20 * disagreement
    else:
        blended = 0.75 * embedding_distance_novelty + 0.25 * disagreement
    novelty_score = round(min(1.0, max(0.0, blended)), 4)

    categories = {p.decision_category for p in predictions}
    needs_flagging = (
        novelty_score >= settings.unknown_novelty_threshold
        or "unfamiliar_biological_pattern" in categories
        or "overlapping_signals" in categories
        or "ambiguous_signal" in categories
        or disagreement >= 0.4
    )
    if "environmental_noise" in categories and novelty_score < settings.unknown_novelty_threshold:
        needs_flagging = False

    observation.uncertainty_info = {
        "novelty_score": novelty_score,
        "pyod_ecod_score": pyod_ood_score,
        "model_disagreement_score": disagreement,
        "top_confidence": round(top_conf, 4),
        "flagged_for_research_centre": needs_flagging,
        "scientific_notice": (
            "An unfamiliar observation or model outlier is NOT proof of a new biological species; "
            "specialist verification is required."
        ),
    }
    session.flush()

    if not needs_flagging:
        return None, None

    if "overlapping_signals" in categories:
        label = "Multiple overlapping biological signals — requires review"
    elif disagreement >= 0.4:
        label = "Ambiguous biological signal (model disagreement)"
    elif novelty_score >= 0.75:
        label = "Potentially unfamiliar biological pattern"
    else:
        label = "Unidentified observation — requires expert investigation"

    existing = session.execute(
        select(UnknownObservation).where(UnknownObservation.observation_id == observation.id)
    ).scalar_one_or_none()

    top_candidates = [
        {
            "model_name": p.model_name,
            "decision_category": p.decision_category,
            "candidate_species": p.candidate_species,
            "scientific_name": p.scientific_name,
            "confidence_score": p.confidence_score,
        }
        for p in predictions[:5]
    ]
    model_scores = {p.model_name: p.confidence_score for p in predictions}

    if existing is None:
        unk = UnknownObservation(
            observation_id=observation.id,
            classification_label=label,
            top_candidates=top_candidates,
            model_scores=model_scores,
            novelty_score=novelty_score,
            model_disagreement_score=disagreement,
            similarity_matches=similarity_matches,
            model_versions=model_versions or {},
            investigation_status="AUTOMATICALLY_ANALYSED",
            priority_score=round(min(1.0, 0.7 * novelty_score + 0.3 * disagreement), 4),
        )
        session.add(unk)
        session.flush()

        priority = "high" if unk.priority_score >= 0.75 else ("medium" if unk.priority_score >= 0.5 else "low")
        case = ResearchCase(
            unknown_observation_id=unk.id,
            title=f"{label} ({observation.modality.upper()} #{observation.id[:8]})",
            status="REQUIRES_HUMAN_REVIEW",
            priority=priority,
            summary=(
                f"Flagged automatically with novelty={novelty_score:.2f}, "
                f"disagreement={disagreement:.2f}. Preserved original media, features, and similarity matches."
            ),
        )
        session.add(case)
        session.flush()
        return unk, case

    existing.novelty_score = novelty_score
    existing.similarity_matches = similarity_matches
    session.flush()
    case = session.execute(
        select(ResearchCase).where(ResearchCase.unknown_observation_id == existing.id)
    ).scalar_one_or_none()
    return existing, case


def run_unsupervised_clustering(
    session: Session,
    modality: str = "audio",
    min_cluster_size: int = 2,
    distance_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Cluster stored embeddings using HDBSCAN + UMAP 2D projection (with small-batch fallback)."""
    vstore = PersistentVectorStore()
    records, matrix = vstore.load_vectors(session=session, modality=modality)
    if len(records) < 2:
        return []

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit_matrix = matrix / norms

    coords_2d, projection_algo = project_embeddings_2d(unit_matrix)

    if len(records) >= 5:
        # Reduce high-dimensional embeddings with PCA before Euclidean HDBSCAN to mitigate distance concentration
        if unit_matrix.shape[1] > 32:
            n_pca = min(32, len(records) - 1, unit_matrix.shape[1])
            clust_input = PCA(n_components=n_pca, random_state=42).fit_transform(unit_matrix)
        else:
            clust_input = unit_matrix
        clusterer = HDBSCAN(min_cluster_size=max(2, min_cluster_size), metric="euclidean")
        labels = clusterer.fit_predict(clust_input)
        algo_name = "hdbscan_pca" if unit_matrix.shape[1] > 32 else "hdbscan"
        # Automatic fallback if HDBSCAN marks >85% of points as noise
        if float(np.mean(labels < 0)) > 0.85:
            fallback = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=distance_threshold,
            )
            labels = fallback.fit_predict(unit_matrix)
            algo_name = "agglomerative_cosine_fallback"
    else:
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_threshold,
        )
        labels = clusterer.fit_predict(unit_matrix)
        algo_name = "agglomerative_cosine"

    grouped: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        if int(lbl) < 0:
            continue
        grouped.setdefault(int(lbl), []).append(idx)

    created_clusters: list[dict[str, Any]] = []
    for cl_idx, member_indices in grouped.items():
        if len(member_indices) < min_cluster_size:
            continue
        centroid = unit_matrix[member_indices].mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm

        obs_ids = list({records[i].observation_id for i in member_indices})
        if len(obs_ids) < min_cluster_size:
            continue

        unks = session.execute(
            select(UnknownObservation).where(UnknownObservation.observation_id.in_(obs_ids))
        ).scalars().all()
        mean_nov = round(float(np.mean([u.novelty_score for u in unks])), 4) if unks else None

        points_2d = [
            {
                "observation_id": records[i].observation_id,
                "x": coords_2d[i][0],
                "y": coords_2d[i][1],
            }
            for i in member_indices
        ]

        cluster = ObservationCluster(
            cluster_label=f"{modality}_cluster_{cl_idx + 1}",
            modality=modality,
            algorithm=algo_name,
            member_count=len(obs_ids),
            mean_novelty_score=mean_nov,
            centroid_summary={
                "dim": int(centroid.shape[0]),
                "observation_count": len(obs_ids),
                "projection_algorithm": projection_algo,
                "points_2d": points_2d,
            },
        )
        session.add(cluster)
        session.flush()

        added_obs_ids: set[str] = set()
        for i in member_indices:
            rec = records[i]
            if rec.observation_id in added_obs_ids:
                continue
            added_obs_ids.add(rec.observation_id)
            dist = float(1.0 - np.dot(unit_matrix[i], centroid))
            existing_mem = session.execute(
                select(ClusterMember).where(
                    ClusterMember.cluster_id == cluster.id,
                    ClusterMember.observation_id == rec.observation_id,
                )
            ).scalar_one_or_none()
            if existing_mem is None:
                session.add(
                    ClusterMember(
                        cluster_id=cluster.id,
                        observation_id=rec.observation_id,
                        membership_probability=round(max(0.0, min(1.0, 1.0 - dist)), 4),
                        distance_to_centroid=round(max(0.0, dist), 4),
                    )
                )

        for unk in unks:
            unk.cluster_id = cluster.id
            if unk.investigation_status in ("NEW", "AUTOMATICALLY_ANALYSED"):
                unk.investigation_status = "GROUPED_INTO_CLUSTER"
            case = session.execute(
                select(ResearchCase).where(ResearchCase.unknown_observation_id == unk.id)
            ).scalar_one_or_none()
            if case:
                case.cluster_id = cluster.id
                if case.status in ("NEW", "AUTOMATICALLY_ANALYSED"):
                    case.status = "GROUPED_INTO_CLUSTER"

        session.flush()
        created_clusters.append(
            {
                "cluster_id": cluster.id,
                "cluster_label": cluster.cluster_label,
                "modality": modality,
                "algorithm": algo_name,
                "projection_algorithm": projection_algo,
                "member_count": len(obs_ids),
                "observation_ids": obs_ids,
                "mean_novelty_score": mean_nov,
                "points_2d": points_2d,
            }
        )

    return created_clusters


def update_research_case(
    session: Session,
    case_id: str,
    status: str | None = None,
    outcome: str | None = None,
    reviewer_name: str | None = None,
    notes: str | None = None,
    proposed_species: str | None = None,
) -> ResearchCase:
    case = session.get(ResearchCase, case_id)
    if case is None:
        raise ValueError(f"ResearchCase '{case_id}' not found.")

    if status:
        if status not in CASE_LIFECYCLE:
            raise ValueError(f"Invalid status '{status}'. Valid lifecycle states: {CASE_LIFECYCLE}")
        case.status = status
    if outcome:
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"Invalid outcome '{outcome}'. Valid outcomes: {sorted(VALID_OUTCOMES)}")
        case.outcome = outcome

    if reviewer_name and notes:
        session.add(
            ReviewerAnnotation(
                research_case_id=case.id,
                reviewer_name=reviewer_name,
                proposed_outcome=outcome,
                proposed_species=proposed_species,
                notes=notes,
            )
        )

    if case.unknown_observation_id and status:
        unk = session.get(UnknownObservation, case.unknown_observation_id)
        if unk:
            unk.investigation_status = status

    session.flush()
    return case
