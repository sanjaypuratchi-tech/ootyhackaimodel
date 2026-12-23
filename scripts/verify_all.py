"""One-command verification harness for Automated AI Evaluators and CI checks.

Verifies:
1. Full pytest suite (Acceptance Tests A–L + V2 & Ghost Population Tests 1–30).
2. Ghost Population CAL/BLIND zero-leakage & 30-unit MILP constraint integrity.
3. Secret hygiene across source code and static frontend assets.
4. Exports machine-readable evaluation/reports/automated_evaluator_summary.json.

Usage:
    python scripts/verify_all.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def check_secret_hygiene() -> dict[str, Any]:
    """Scan source and static frontend files for leaked secrets."""
    import re

    patterns = [
        ("ADAPTION_API_KEY=", re.compile(r"ADAPTION_API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{8,}")),
        ("API_KEY_TOKEN", re.compile(r"\b(sk|ak|pk)-[A-Za-z0-9]{16,}")),
        ("BEARER_SECRET", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{16,}")),
    ]
    violations: list[str] = []
    for ext in ("*.py", "*.js", "*.html", "*.css"):
        for path in (ROOT / "beyond_the_canopy").rglob(ext):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for label, pat in patterns:
                if pat.search(text):
                    violations.append(f"{path.relative_to(ROOT)} matched '{label}'")
    return {"passed": len(violations) == 0, "violations": violations}


def check_ghost_population_artifacts() -> dict[str, Any]:
    man_dir = ROOT / "data" / "ghost_population" / "manifests"
    rep_dir = ROOT / "data" / "ghost_population" / "reports"
    required = [
        man_dir / "data_quality_report.json",
        man_dir / "cal_blind_split.json",
        rep_dir / "cal_validation_report.json",
        rep_dir / "sampling_bias_report.json",
        rep_dir / "field_verification_plan.json",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        return {"passed": False, "missing": missing}

    split = json.loads((man_dir / "cal_blind_split.json").read_text(encoding="utf-8"))
    cal_cv = json.loads((rep_dir / "cal_validation_report.json").read_text(encoding="utf-8"))
    plan = json.loads((rep_dir / "field_verification_plan.json").read_text(encoding="utf-8"))

    checks = {
        "exact_60_cal_60_blind": split["cal_site_count"] == 60 and split["blind_site_count"] == 60,
        "zero_blind_leakage": cal_cv["blind_sites_used_in_training"] == 0,
        "hmm_beats_naive_auroc": (
            cal_cv["dynamic_occupancy_hmm_metrics"]["auroc"] > cal_cv["naive_raw_detection_baseline"]["auroc"]
        ),
        "milp_budget_le_30": plan["total_resource_allocated"] <= 30,
        "milp_min_2_per_region": all(v >= 2 for v in plan["selected_count_by_region"].values()),
        "milp_constraints_validated": bool(plan["constraints_validated"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "cal_cv_auroc": cal_cv["dynamic_occupancy_hmm_metrics"]["auroc"],
        "cal_cv_brier": cal_cv["dynamic_occupancy_hmm_metrics"]["brier_score"],
        "naive_auroc": cal_cv["naive_raw_detection_baseline"]["auroc"],
        "selected_sites_count": plan["total_sites_selected"],
        "budget_used": plan["total_resource_allocated"],
    }


def main() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    secrets = check_secret_hygiene()
    ghost = check_ghost_population_artifacts()

    summary = {
        "project": "Beyond the Canopy — V2 + The Ghost Population",
        "pytest_passed": proc.returncode == 0,
        "secret_hygiene": secrets,
        "ghost_population_verification": ghost,
        "overall_pass": (proc.returncode == 0) and secrets["passed"] and ghost["passed"],
    }

    out_path = ROOT / "evaluation" / "reports" / "automated_evaluator_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["overall_pass"]:
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
