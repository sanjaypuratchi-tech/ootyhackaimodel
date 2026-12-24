"""Deterministic 30-unit Field-Verification Site Selection MILP Optimiser (SciPy MILP).

Constraints strictly enforced:
1. Total audit_cost of selected sites <= budget (default 30 resource units).
2. At least min_per_region (default 2) sites selected in EACH region (NORTH, CENTRAL, SOUTH).
3. Binary site selection x_i in {0, 1}.
4. Deterministic optimal solution maximising expected scientific information gain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def optimize_field_verification_sites(
    predictions_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    budget: float = 30.0,
    min_per_region: int = 2,
    prefer_blind_weight: float = 1.25,
    reports_dir: str | Path = Path("data/ghost_population/reports"),
) -> dict[str, Any]:
    """Solve deterministic Integer Linear Program (MILP) for optimal field-verification sites."""
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)

    df = predictions_df.copy()
    w0 = df[df["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = df[df["wave"] == "W3"].set_index(["site_id", "species_id"])
    # Peak local-loss risk across all transition waves (W1..W3) so earlier losses aren't missed
    max_loss_all = (
        df[df["wave"] != "W0"]
        .groupby(["site_id", "species_id"])["local_loss_prob"]
        .max()
        .reindex(w3.index)
        .fillna(w3["local_loss_prob"])
    )

    # Per (site, species) expected value of verification
    sp_val = pd.DataFrame(
        {
            "conservation_weight": w3["conservation_weight"],
            "occ_entropy": w3["occupancy_entropy"],
            "ci_width": w3["ci_width"],
            "loss_uncertainty": max_loss_all * (1.0 - max_loss_all) * 4.0,
            "local_loss_risk": max_loss_all,
            "bias_discrepancy": (
                (w3["occupancy_prob"] - w0["occupancy_prob"])
                - (w3["raw_detection_rate"].fillna(0.0) - w0["raw_detection_rate"].fillna(0.0))
            ).abs(),
            "missingness": w3["missing_surveys"] / np.maximum(1.0, w3["observed_surveys"] + w3["missing_surveys"]),
            "habitat_shift": (
                (w3["canopy_fraction"] - w0["canopy_fraction"]).abs()
                + (w3["disturbance_index"] - w0["disturbance_index"]).abs()
                + (w3["fragmentation"] - w0["fragmentation"]).abs()
            ),
        }
    ).reset_index()

    # Composite scientific information gain score weighted by conservation importance
    sp_val["info_value"] = sp_val["conservation_weight"] * (
        0.26 * sp_val["occ_entropy"]
        + 0.18 * sp_val["ci_width"]
        + 0.18 * sp_val["local_loss_risk"]
        + 0.10 * sp_val["loss_uncertainty"]
        + 0.13 * sp_val["bias_discrepancy"]
        + 0.10 * sp_val["habitat_shift"]
        + 0.05 * sp_val["missingness"]
    )

    site_scores = (
        sp_val.groupby("site_id", as_index=False)
        .agg(
            expected_info_value=("info_value", "sum"),
            mean_entropy=("occ_entropy", "mean"),
            max_local_loss=("local_loss_risk", "max"),
            mean_bias_discrepancy=("bias_discrepancy", "mean"),
            mean_habitat_shift=("habitat_shift", "mean"),
        )
    )

    # Top priority species per site
    top_sp_by_site = (
        sp_val.sort_values(["site_id", "info_value"], ascending=[True, False])
        .groupby("site_id")["species_id"]
        .apply(lambda s: list(s.head(3)))
        .to_dict()
    )

    # Deterministic site ordering by site_id
    sites = (
        sites_df[["site_id", "region", "split", "audit_cost", "elevation_m"]]
        .drop_duplicates(subset=["site_id"])
        .merge(site_scores, on="site_id", how="left")
        .sort_values("site_id")
        .reset_index(drop=True)
    )
    sites["expected_info_value"] = sites["expected_info_value"].fillna(0.0)
    # Give higher operational priority to BLIND sites whose occupancy is unverified
    sites["objective_value"] = np.where(
        sites["split"] == "BLIND",
        sites["expected_info_value"] * prefer_blind_weight,
        sites["expected_info_value"],
    )

    n = len(sites)
    costs = sites["audit_cost"].to_numpy(dtype=np.float64)
    obj = -sites["objective_value"].to_numpy(dtype=np.float64)  # scipy milp minimizes
    regions = sorted(sites["region"].dropna().unique().tolist())

    # Constraints:
    # Row 0: sum(cost_i * x_i) <= budget
    # Rows 1..R: sum_{i in r} x_i >= min_per_region
    A_rows = [costs]
    lb = [-np.inf]
    ub = [float(budget)]

    for reg in regions:
        mask = (sites["region"] == reg).to_numpy(dtype=np.float64)
        A_rows.append(mask)
        lb.append(float(min_per_region))
        ub.append(np.inf)

    A = np.vstack(A_rows)
    res = milp(
        c=obj,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, lb, ub),
    )

    if not res.success or res.x is None:
        return {
            "feasible": False,
            "status": res.message,
            "budget": budget,
            "min_per_region": min_per_region,
            "selected_sites": [],
        }

    chosen_idx = np.where(np.round(res.x) >= 1)[0]
    selected_rows: list[dict[str, Any]] = []
    region_counts: dict[str, int] = {r: 0 for r in regions}
    total_cost = 0.0
    total_value = 0.0

    for idx in chosen_idx:
        row = sites.iloc[int(idx)]
        sid = str(row["site_id"])
        reg = str(row["region"])
        cost = float(row["audit_cost"])
        val = float(row["objective_value"])
        region_counts[reg] = region_counts.get(reg, 0) + 1
        total_cost += cost
        total_value += val

        reasons = []
        if row["split"] == "BLIND":
            reasons.append("Unverified BLIND site")
        if row["max_local_loss"] >= 0.30:
            reasons.append(f"elevated local-loss probability ({row['max_local_loss']:.2f})")
        if row["mean_bias_discrepancy"] >= 0.15:
            reasons.append(f"strong naive-vs-adjusted bias discrepancy ({row['mean_bias_discrepancy']:.2f})")
        if row["mean_entropy"] >= 0.45:
            reasons.append(f"high occupancy uncertainty (H={row['mean_entropy']:.2f})")
        if row["mean_habitat_shift"] >= 0.25:
            reasons.append("notable W0->W3 habitat change")
        if not reasons:
            reasons.append("high information gain per audit resource unit")

        selected_rows.append(
            {
                "site_id": sid,
                "region": reg,
                "split": str(row["split"]),
                "audit_cost": int(cost),
                "expected_information_value": round(val, 4),
                "value_per_cost": round(val / max(1.0, cost), 4),
                "priority_species": top_sp_by_site.get(sid, []),
                "selection_reason": "; ".join(reasons),
            }
        )

    selected_rows.sort(key=lambda r: (r["region"], -r["expected_information_value"]))

    constraints_ok = (total_cost <= budget + 1e-6) and all(v >= min_per_region for v in region_counts.values())
    output = {
        "feasible": True,
        "solver": "scipy.optimize.milp (HiGHS deterministic integer linear program)",
        "constraints_validated": constraints_ok,
        "budget_limit": budget,
        "total_resource_allocated": int(round(total_cost)),
        "remaining_budget": int(round(budget - total_cost)),
        "min_sites_per_region_required": min_per_region,
        "selected_count_by_region": region_counts,
        "total_sites_selected": len(selected_rows),
        "total_expected_information_value": round(total_value, 4),
        "selected_sites": selected_rows,
    }

    (rep_path / "field_verification_plan.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output
