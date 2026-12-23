"""Ghost Population discovery: comparing naive raw detections vs bias-corrected occupancy trends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def analyze_ghost_population_trends(
    predictions_df: pd.DataFrame,
    reports_dir: str | Path = Path("data/ghost_population/reports"),
) -> dict[str, Any]:
    """Compare W0->W3 naive detection trends against HMM-adjusted occupancy trends by species, region & site."""
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)

    df = predictions_df.copy()
    w0 = df[df["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = df[df["wave"] == "W3"].set_index(["site_id", "species_id"])

    # Compute cumulative local-loss probability across W1..W3 per (site, species)
    loss_max = df.groupby(["site_id", "species_id"])["local_loss_prob"].max()
    col_max = df.groupby(["site_id", "species_id"])["colonisation_prob"].max()
    mean_unc = df.groupby(["site_id", "species_id"])["occupancy_entropy"].mean()
    mean_f2 = df[df["wave"].isin(["W2", "W3"])].groupby(["site_id", "species_id"])["f2_fraction"].mean()

    pair = pd.DataFrame(
        {
            "region": w0["region"],
            "split": w0["split"],
            "guild": w0["guild"],
            "conservation_weight": w0["conservation_weight"],
            "occ_w0": w0["occupancy_prob"],
            "occ_w3": w3["occupancy_prob"],
            "occ_delta": (w3["occupancy_prob"] - w0["occupancy_prob"]).round(4),
            "naive_det_w0": w0["raw_detection_rate"].fillna(0.0),
            "naive_det_w3": w3["raw_detection_rate"].fillna(0.0),
            "naive_delta": (w3["raw_detection_rate"].fillna(0.0) - w0["raw_detection_rate"].fillna(0.0)).round(4),
            "max_local_loss_prob": loss_max.round(4),
            "max_colonisation_prob": col_max.round(4),
            "mean_entropy": mean_unc.round(4),
            "w23_f2_fraction": mean_f2.round(4),
            "d_canopy": (w3["canopy_fraction"] - w0["canopy_fraction"]).round(4),
            "d_disturbance": (w3["disturbance_index"] - w0["disturbance_index"]).round(4),
        }
    ).reset_index()

    # Classify each site-species trajectory scientifically (never calling a species extinct from non-detection alone)
    def _classify_row(r: pd.Series) -> str:
        if r["mean_entropy"] >= 0.72 and abs(r["occ_delta"]) < 0.20:
            return "uncertain_trend"
        if r["occ_w0"] >= 0.55 and r["occ_w3"] <= 0.35 and r["max_local_loss_prob"] >= 0.35:
            return "local_extinction_candidate"
        if r["occ_delta"] <= -0.15:
            if r["naive_delta"] >= 0.02:
                return "masked_decline_false_increase_illusion"
            return "genuine_occupancy_decline"
        if r["occ_delta"] >= 0.15 and r["max_colonisation_prob"] >= 0.25:
            return "colonisation_candidate"
        if r["naive_delta"] <= -0.05 and abs(r["occ_delta"]) < 0.10:
            return "detection_decline_illusion"
        if r["naive_delta"] >= 0.05 and abs(r["occ_delta"]) < 0.10:
            return "firmware_false_increase_illusion"
        return "stable_occupancy"

    pair["trend_classification"] = pair.apply(_classify_row, axis=1)

    # Aggregate by species x region (highlighting where naive detections disagree with adjusted occupancy!)
    sp_reg = (
        pair.groupby(["species_id", "guild", "region"], as_index=False)
        .agg(
            sites_count=("site_id", "count"),
            occ_w0_mean=("occ_w0", "mean"),
            occ_w3_mean=("occ_w3", "mean"),
            occ_delta_mean=("occ_delta", "mean"),
            naive_det_w0_mean=("naive_det_w0", "mean"),
            naive_det_w3_mean=("naive_det_w3", "mean"),
            naive_delta_mean=("naive_delta", "mean"),
            local_loss_candidates=("trend_classification", lambda s: int((s == "local_extinction_candidate").sum())),
            masked_declines=("trend_classification", lambda s: int((s == "masked_decline_false_increase_illusion").sum())),
            detection_illusions=("trend_classification", lambda s: int((s == "detection_decline_illusion").sum())),
            mean_entropy=("mean_entropy", "mean"),
        )
    )
    for col in ("occ_w0_mean", "occ_w3_mean", "occ_delta_mean", "naive_det_w0_mean", "naive_det_w3_mean", "naive_delta_mean", "mean_entropy"):
        sp_reg[col] = sp_reg[col].round(4)

    # Disagreement flag: naive direction opposes true occupancy direction
    sp_reg["naive_vs_adjusted_disagreement"] = (
        ((sp_reg["naive_delta_mean"] > 0.015) & (sp_reg["occ_delta_mean"] < -0.04))
        | ((sp_reg["naive_delta_mean"] < -0.015) & (sp_reg["occ_delta_mean"] > 0.04))
        | ((sp_reg["naive_delta_mean"].abs() > 0.03) & (sp_reg["occ_delta_mean"].abs() < 0.015))
    )

    # Species-level wave trajectory (W0..W3)
    wave_summary = (
        df.groupby(["species_id", "wave"], as_index=False)
        .agg(
            adjusted_occupancy=("occupancy_prob", "mean"),
            raw_detection_rate=("raw_detection_rate", "mean"),
            mean_p11=("detection_prob_p11", "mean"),
            mean_p10=("false_positive_p10", "mean"),
        )
        .round(4)
    )

    # Top local extinction candidates (BLIND + CAL clearly tagged)
    top_losses = (
        pair[pair["trend_classification"].isin(["local_extinction_candidate", "masked_decline_false_increase_illusion"])]
        .sort_values(["max_local_loss_prob", "conservation_weight"], ascending=[False, False])
        .head(30)
        .to_dict(orient="records")
    )

    # Regional summary
    regional_summary = (
        pair.groupby("region", as_index=False)
        .agg(
            occ_w0=("occ_w0", "mean"),
            occ_w3=("occ_w3", "mean"),
            occ_delta=("occ_delta", "mean"),
            naive_det_w0=("naive_det_w0", "mean"),
            naive_det_w3=("naive_det_w3", "mean"),
            naive_delta=("naive_delta", "mean"),
            local_extinction_candidates=("trend_classification", lambda s: int((s == "local_extinction_candidate").sum())),
            masked_declines=("trend_classification", lambda s: int((s == "masked_decline_false_increase_illusion").sum())),
            mean_entropy=("mean_entropy", "mean"),
        )
        .round(4)
        .to_dict(orient="records")
    )

    trend_counts = pair["trend_classification"].value_counts().to_dict()

    report = {
        "summary_counts": {k: int(v) for k, v in trend_counts.items()},
        "disagreement_species_regions": int(sp_reg["naive_vs_adjusted_disagreement"].sum()),
        "regional_summary": regional_summary,
        "species_region_comparison": sp_reg.to_dict(orient="records"),
        "species_wave_trajectories": wave_summary.to_dict(orient="records"),
        "top_local_loss_candidates": top_losses,
        "scientific_policy": (
            "Non-detection in a survey is never treated as proof of extinction. Local extinction "
            "candidates represent high posterior probability of transition z(t-1)=1 -> z(t)=0 "
            "after adjusting for firmware F1/F2 false-positive/sensitivity shifts, uptime, rain, noise, and obstruction."
        ),
    }

    pair.to_csv(rep_path / "site_species_trends.csv", index=False)
    (rep_path / "sampling_bias_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
