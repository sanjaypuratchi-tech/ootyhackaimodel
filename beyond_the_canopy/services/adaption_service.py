"""Adaption Labs optional research & automated experiment service.

Security & Architecture Rules:
- Reads secret strictly from backend env variable ADAPTION_API_KEY.
- Never hardcodes or exposes the key in logs, exceptions, or frontend JSON.
- Not used for real-time wildlife inference; local models run independently.
- Requires explicit user_upload_approved=True before any dataset upload.
- Falls back cleanly to local training workflows when unavailable or offline.
"""

from __future__ import annotations

import os
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from beyond_the_canopy.config import get_settings
from beyond_the_canopy.db.models import AdaptionExperiment
from beyond_the_canopy.logging_config import redact_secrets
from beyond_the_canopy.services.connectivity import get_connectivity_manager


class AdaptionService:
    """Wrapper for Adaption Labs Adaptive Data & AutoScientist workflows."""

    def _get_api_key(self) -> str:
        # Read strictly from backend environment / Settings; never return this value publicly
        return os.getenv("ADAPTION_API_KEY", "").strip() or get_settings().adaption_api_key.strip()

    @staticmethod
    def _sdk_installed() -> bool:
        try:
            import adaption  # type: ignore  # noqa: F401

            return True
        except Exception:
            return False

    def health_check(self) -> dict[str, Any]:
        conn = get_connectivity_manager()
        has_key = bool(self._get_api_key())
        sdk_ok = self._sdk_installed()
        ready = has_key and sdk_ok and not conn.is_offline

        reason = None
        if conn.is_offline:
            reason = "Offline mode active; Adaption Labs cloud service paused while local models remain operational."
        elif not has_key:
            reason = "ADAPTION_API_KEY not configured in backend environment; local workflows remain operational."
        elif not sdk_ok:
            reason = "Optional 'adaption' Python SDK not installed (pip install adaption); local fallback active."

        return {
            "service": "adaption_labs",
            "configured": has_key,
            "sdk_installed": sdk_ok,
            "online": not conn.is_offline,
            "ready_for_cloud_experiments": ready,
            "local_fallback_available": True,
            "note": reason or "Adaption Labs SDK configured and ready for approved research workflows.",
        }

    def _build_client(self) -> Any:
        import adaption  # type: ignore

        key = self._get_api_key()
        if not key:
            raise RuntimeError("ADAPTION_API_KEY not configured.")
        return adaption.Adaption(api_key=key)

    def upload_dataset(
        self,
        session: Session,
        dataset_name: str,
        user_upload_approved: bool,
        contains_restricted_licence: bool = False,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        if settings.adaption_require_upload_approval and not user_upload_approved:
            raise PermissionError(
                "Explicit user approval (user_upload_approved=True) is required before uploading any dataset to Adaption Labs. "
                "Raw wildlife files remain local by default."
            )
        if contains_restricted_licence:
            raise PermissionError(
                "Upload blocked: restricted or non-commercial dataset content cannot be uploaded without explicit rights clearance."
            )

        hc = self.health_check()
        if not hc["ready_for_cloud_experiments"]:
            return {
                "status": "local_only_fallback",
                "dataset_name": dataset_name,
                "uploaded": False,
                "reason": hc["note"],
            }

        if file_path:
            from pathlib import Path

            resolved_fp = Path(file_path).expanduser().resolve()
            allowed_roots = [settings.data_dir.resolve(), settings.storage_dir.resolve(), Path.cwd().resolve()]
            if not any(resolved_fp == r or r in resolved_fp.parents for r in allowed_roots):
                raise PermissionError("Upload blocked: file_path must reside inside the workspace data or storage directory.")
            try:
                client = self._build_client()
                with resolved_fp.open("rb") as fh:
                    resp = client.datasets.upload_file(file=fh, name=dataset_name)
                ds_id = getattr(resp, "id", None) or (resp.get("id") if isinstance(resp, dict) else None)
                return {
                    "status": "uploaded_to_adaption",
                    "dataset_name": dataset_name,
                    "dataset_id": ds_id,
                    "uploaded": True,
                    "reason": "Uploaded approved structured dataset via official Adaption SDK.",
                }
            except Exception as exc:
                return {
                    "status": "cloud_error_local_fallback",
                    "dataset_name": dataset_name,
                    "uploaded": False,
                    "reason": redact_secrets(f"Adaption SDK upload error: {exc}"),
                }

        return {
            "status": "approved_ready",
            "dataset_name": dataset_name,
            "uploaded": False,
            "reason": "Validated approval and SDK availability; supply file_path to invoke client.datasets.upload_file().",
        }

    def prepare_adaptive_dataset(
        self,
        session: Session,
        experiment_name: str,
        dataset_config: dict[str, Any],
        user_upload_approved: bool = False,
    ) -> AdaptionExperiment:
        hc = self.health_check()
        workflow = "adaptive_data" if (hc["ready_for_cloud_experiments"] and user_upload_approved) else "local_fallback"
        status = "queued_cloud" if workflow == "adaptive_data" else "local_fallback_ready"
        note = None if workflow == "adaptive_data" else hc["note"]
        remote_ds_id = dataset_config.get("dataset_id")

        if workflow == "adaptive_data" and remote_ds_id:
            try:
                client = self._build_client()
                resp = client.datasets.adapt(dataset_id=str(remote_ds_id))
                status = getattr(resp, "status", "submitted_cloud")
            except Exception as exc:
                status = "local_fallback_ready"
                note = redact_secrets(f"Adaption cloud adapt failed ({exc}); local specialist trainer remains ready.")

        exp = AdaptionExperiment(
            experiment_name=experiment_name,
            workflow_type=workflow,
            status=status,
            user_upload_approved=user_upload_approved,
            config_json=dataset_config,
            error_message=redact_secrets(note) if note else None,
        )
        session.add(exp)
        session.flush()
        return exp

    def start_autoscientist_experiment(
        self,
        session: Session,
        experiment_name: str,
        task_type: str,
        config: dict[str, Any],
        user_upload_approved: bool = False,
    ) -> AdaptionExperiment:
        hc = self.health_check()
        # Only structured compatible tasks use cloud AutoScientist; raw audio/thermal default to local workflows
        cloud_compatible = task_type in ("tabular_classification", "text_metadata", "structured_benchmark")
        use_cloud = hc["ready_for_cloud_experiments"] and user_upload_approved and cloud_compatible

        workflow = "autoscientist" if use_cloud else "local_fallback"
        status = "submitted" if use_cloud else "local_training_recommended"
        msg = (
            None
            if use_cloud
            else (
                "Using local training workflow: "
                + (
                    f"task '{task_type}' is handled locally via GPU specialist adapter rather than cloud AutoScientist."
                    if not cloud_compatible
                    else (hc["note"] or "User upload approval not granted.")
                )
            )
        )
        remote_exp_id = None
        if use_cloud:
            try:
                client = self._build_client()
                if hasattr(client, "responses"):
                    prompt = (
                        f"You are an ecological research assistant for Beyond the Canopy (OOTY HACKS 2026). "
                        f"Experiment: {experiment_name} (task={task_type}). "
                        f"Context: {config}. "
                        "Provide a concise 3-point scientific hypothesis & active-learning verification plan "
                        "for unfamiliar wildlife observations without fabricating species identities."
                    )
                    resp = client.responses.create(model="qwen3.5-397b", input=prompt)
                    out_text = getattr(resp, "output_text", None) or str(resp)
                    config = {**config, "adaption_reasoning_plan": out_text[:2000]}
                    remote_exp_id = getattr(resp, "id", None)
                    status = "cloud_completed"
                elif config.get("dataset_id") and hasattr(client, "autoscientist"):
                    models_resp = client.autoscientist.list_models()
                    config = {**config, "available_autoscientist_models": len(list(models_resp)) if models_resp else 0}
                    status = "cloud_validated_ready"
            except Exception as exc:
                status = "local_training_recommended"
                msg = redact_secrets(f"Adaption API call failed ({exc}); fell back to local GPU trainer.")

        exp = AdaptionExperiment(
            experiment_name=experiment_name,
            external_experiment_id=remote_exp_id,
            workflow_type=workflow,
            status=status,
            user_upload_approved=user_upload_approved,
            config_json={"task_type": task_type, **config},
            error_message=redact_secrets(msg) if msg else None,
        )
        session.add(exp)
        session.flush()
        return exp

    def list_experiments(self, session: Session) -> list[dict[str, Any]]:
        rows = session.execute(
            select(AdaptionExperiment).order_by(AdaptionExperiment.created_at.desc())
        ).scalars().all()
        return [
            {
                "id": r.id,
                "experiment_name": r.experiment_name,
                "external_experiment_id": r.external_experiment_id,
                "workflow_type": r.workflow_type,
                "status": r.status,
                "user_upload_approved": r.user_upload_approved,
                "model_version": r.model_version,
                "evaluation_results": r.evaluation_results,
                "error_message": r.error_message,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
