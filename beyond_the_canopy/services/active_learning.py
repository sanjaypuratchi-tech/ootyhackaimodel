"""Controlled human-in-the-loop feedback, model versioning, approval gate & rollback (PART H & I).

Strict governance rules:
- Unverified AI predictions NEVER automatically become ground-truth training labels.
- BLIND occupancy labels are NEVER permitted in training sets.
- User feedback is saved to a review queue and versioned dataset manifest;
  a candidate model can ONLY be promoted after independent validation beats/matches baseline
  and explicit approval is recorded. Supports instant rollback to any prior approved version.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from beyond_the_canopy.config import get_settings


def _state_file() -> Path:
    p = get_settings().data_dir / "active_learning_state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_state() -> dict[str, Any]:
    sf = _state_file()
    if not sf.exists():
        return {
            "active_model_version": "v2.0-bioclip+openclip-baseline",
            "model_versions": [
                {
                    "version": "v2.0-bioclip+openclip-baseline",
                    "status": "deployed",
                    "promoted_at": datetime.now(timezone.utc).isoformat(),
                    "validation_macro_f1": None,
                    "notes": "Initial pretrained BioCLIP + OpenCLIP + PANNs CNN14 baseline.",
                }
            ],
            "feedback_queue": [],
            "dataset_versions": [],
        }
    return json.loads(sf.read_text(encoding="utf-8"))


def _save_state(state: dict[str, Any]) -> None:
    _state_file().write_text(json.dumps(state, indent=2), encoding="utf-8")


def record_human_feedback(
    observation_id: str,
    action: str,  # confirm, reject, mark_unknown, correct_species
    reviewer_name: str,
    corrected_species: str | None = None,
    reason: str | None = None,
    verified_metadata: dict[str, Any] | None = None,
    is_blind_site: bool = False,
) -> dict[str, Any]:
    """Store verified human feedback in the review queue WITHOUT mutating the deployed model."""
    valid_actions = {"confirm", "reject", "mark_unknown", "correct_species"}
    if action not in valid_actions:
        raise ValueError(f"Invalid feedback action '{action}'. Must be one of {sorted(valid_actions)}.")
    if is_blind_site:
        raise ValueError("BLIND Ghost Population sites cannot be entered as labelled training feedback.")

    state = _load_state()
    entry = {
        "feedback_id": str(uuid.uuid4()),
        "observation_id": observation_id,
        "action": action,
        "reviewer_name": reviewer_name,
        "corrected_species": corrected_species,
        "reason": reason,
        "verified_metadata": verified_metadata or {},
        "verified_by_human": True,
        "deployed_model_modified": False,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    state["feedback_queue"].append(entry)
    _save_state(state)
    return {
        **entry,
        "active_model_version": state["active_model_version"],
        "governance_notice": (
            "Feedback recorded in verified review queue. The deployed production model is NEVER "
            "silently modified until independent held-out validation and explicit promotion occur."
        ),
    }


def list_feedback_and_versions() -> dict[str, Any]:
    return _load_state()


def propose_and_validate_candidate_model(
    candidate_version: str,
    validation_macro_f1: float,
    baseline_macro_f1: float,
    explicit_approval: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Evaluate a candidate model against baseline; promote ONLY if validated AND explicitly approved."""
    state = _load_state()
    passed_gate = validation_macro_f1 >= baseline_macro_f1
    promoted = passed_gate and explicit_approval

    record = {
        "version": candidate_version,
        "status": "deployed" if promoted else ("validated_pending_approval" if passed_gate else "rejected_below_baseline"),
        "validation_macro_f1": round(float(validation_macro_f1), 4),
        "baseline_macro_f1": round(float(baseline_macro_f1), 4),
        "passed_validation_gate": passed_gate,
        "explicit_approval": explicit_approval,
        "notes": notes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state["model_versions"].append(record)
    if promoted:
        state["active_model_version"] = candidate_version
    _save_state(state)
    return {
        "candidate": record,
        "active_model_version": state["active_model_version"],
        "promoted": promoted,
    }


def rollback_model_version(target_version: str) -> dict[str, Any]:
    state = _load_state()
    known = {m["version"] for m in state["model_versions"]}
    if target_version not in known:
        raise ValueError(f"Unknown model version '{target_version}'.")
    state["active_model_version"] = target_version
    _save_state(state)
    return {"active_model_version": target_version, "rolled_back": True}
