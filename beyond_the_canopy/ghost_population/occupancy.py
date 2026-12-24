"""Multi-season dynamic occupancy & observation-process HMM (MacKenzie / Royle-Link extension).

Explicitly separates:
1. Observation process:
   - True-positive detection probability p11(x) = P(y=1 | z=1, x)
   - False-positive detection probability p10(x) = P(y=1 | z=0, x)
   - Continuous model_score likelihood P(score | z, firmware, modality, suitability)
   accounting for modality, active_minutes/scheduled_minutes, noise, rain, obstruction,
   time_of_day, firmware (F1 vs F2), and species audio/camera suitability.
   Missing detections (NaN) contribute neutral likelihood 1.0 (never treated as 0).
2. Latent dynamic occupancy HMM across W0 -> W1 -> W2 -> W3:
   - Initial occupancy psi_0(site, species)
   - Dynamic colonisation gamma_t(site, species, habitat_t)
   - Dynamic local extinction epsilon_t(site, species, habitat_t)
3. Strict CAL / BLIND separation:
   - All parameters are trained and cross-validated (5-fold site-grouped CV) strictly on CAL sites.
   - BLIND sites are evaluated purely via forward-backward posterior inference with zero ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from beyond_the_canopy.ghost_population.cleaning import CleanedGhostDatasets
from beyond_the_canopy.intelligence.evaluation import expected_calibration_error

WAVES = ["W0", "W1", "W2", "W3"]


def _clip_prob(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def _safe_zscore_matrix(df: pd.DataFrame, cols: list[str], medians: dict[str, float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
    out = df[cols].copy()
    meds = dict(medians) if medians is not None else {}
    for c in cols:
        if c not in meds:
            val = float(out[c].median()) if out[c].notna().any() else 0.0
            meds[c] = val
        out[c] = out[c].fillna(meds[c])
    return out.to_numpy(dtype=np.float64), meds


def _build_survey_feature_frame(ds: CleanedGhostDatasets) -> pd.DataFrame:
    """Join detector_outputs + surveys + species + sites with clean numeric & indicator features."""
    m = (
        ds.detector_outputs.merge(ds.surveys, on="survey_id", how="left")
        .merge(ds.species, on="species_id", how="left")
        .merge(ds.sites[["site_id", "region", "split", "elevation_m"]], on="site_id", how="left")
    )
    # Valid active_ratio (invalid active_minutes preserved as NaN -> imputed with missing indicator)
    m["active_ratio"] = (m["active_minutes_valid"] / m["scheduled_minutes"].replace(0, np.nan)).clip(0.0, 1.0)
    m["active_missing_ind"] = m["active_ratio"].isna().astype(float)
    m["is_audio"] = (m["modality"] == "audio").astype(float)
    m["is_f2"] = (m["firmware"] == "F2").astype(float)
    m["is_dawn"] = (m["time_of_day"] == "dawn").astype(float)
    m["is_night"] = (m["time_of_day"] == "night").astype(float)
    m["suitability"] = np.where(m["modality"] == "audio", m["audio_suitability"], m["camera_suitability"])
    m["suit_x_active"] = m["suitability"] * m["active_ratio"].fillna(0.8)
    m["f2_x_audio"] = m["is_f2"] * m["is_audio"]

    # Clean environmental indices inside [0, 1] for model covariates while keeping flags
    for col in ("noise_index", "obstruction_index", "rain_index"):
        m[f"{col}_clean"] = m[col].where((m[col] >= 0.0) & (m[col] <= 1.0))

    # Valid model score strictly inside [0, 1] (out-of-range flagged values excluded from score likelihood)
    m["model_score_valid"] = m["model_score"].where((m["model_score"] >= 0.0) & (m["model_score"] <= 1.0))
    if "event_count_valid" in m.columns:
        m["log_event_count"] = np.log1p(m["event_count_valid"].clip(lower=0.0))
    elif "event_count" in m.columns:
        m["log_event_count"] = np.log1p(m["event_count"].where(m["event_count"] >= 0.0))
    else:
        m["log_event_count"] = 0.0
    return m


def _build_site_species_wave_frame(ds: CleanedGhostDatasets) -> pd.DataFrame:
    """Create full 120 sites x 10 species x 4 waves covariate table with habitat dynamics."""
    hab = ds.habitat_by_wave.copy()
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab[col] = hab[col].where((hab[col] >= 0.0) & (hab[col] <= 1.0))

    # Build cartesian grid
    grid = (
        ds.sites[["site_id", "region", "split", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"]]
        .assign(_k=1)
        .merge(ds.species.assign(_k=1), on="_k")
        .merge(pd.DataFrame({"wave": WAVES, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    grid = grid.merge(hab, on=["site_id", "wave"], how="left")
    grid["wave_idx"] = grid["wave"].map({w: i for i, w in enumerate(WAVES)})
    grid = grid.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)

    # Fill isolated missing habitat values per site via forward/backward fill, then global median
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        grid[col] = grid.groupby(["site_id", "species_id"])[col].transform(lambda s: s.ffill().bfill())
        grid[col] = grid[col].fillna(float(grid[col].median()))

    # Wave-to-wave habitat deltas (critical for colonisation & local extinction transitions!)
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        grid[f"d_{col}"] = grid.groupby(["site_id", "species_id"])[col].diff().fillna(0.0)

    # Region & guild one-hot indicators
    for reg in ("NORTH", "CENTRAL", "SOUTH"):
        grid[f"reg_{reg}"] = (grid["region"] == reg).astype(float)
    for sp_id in sorted(ds.species["species_id"].unique()):
        grid[f"sp_{sp_id}"] = (grid["species_id"] == sp_id).astype(float)

    return grid


DET_FEATURES = [
    "is_audio",
    "is_f2",
    "f2_x_audio",
    "active_ratio",
    "active_missing_ind",
    "noise_index_clean",
    "obstruction_index_clean",
    "rain_index_clean",
    "is_dawn",
    "is_night",
    "suitability",
    "suit_x_active",
    "log_event_count",
]


class DynamicOccupancyHMM:
    """Statistical Multi-Season Dynamic Occupancy + Dual-State Detection HMM."""

    def __init__(self, score_weight: float = 0.55) -> None:
        self.score_weight = score_weight
        self._det_scaler = StandardScaler()
        self._det_meds: dict[str, float] = {}
        self._p11_model = LogisticRegression(max_iter=600, C=1.0)
        self._p10_model = LogisticRegression(max_iter=600, C=1.0)
        self._score_params: dict[tuple[int, int], tuple[float, float]] = {}  # (occ, is_f2) -> (mean, std)
        self._score_params_mod: dict[tuple[int, int, int], tuple[float, float]] = {}  # (occ, is_f2, is_audio) -> (mean, std)

        self._occ0_scaler = StandardScaler()
        self._occ0_model = LogisticRegression(max_iter=600, C=0.8)
        self._col_scaler = StandardScaler()
        self._col_model = LogisticRegression(max_iter=600, C=0.8)
        self._ext_scaler = StandardScaler()
        self._ext_model = LogisticRegression(max_iter=600, C=0.8)

        self._occ_cols: list[str] = []
        self._trans_cols: list[str] = []
        self.firmware_summary_: dict[str, Any] = {}
        self.parameter_estimates_: dict[str, Any] = {}

    def fit(self, surv_cal: pd.DataFrame, grid_cal: pd.DataFrame) -> "DynamicOccupancyHMM":
        """Fit observation models (p11, p10, score likelihood) and HMM transitions STRICTLY on CAL sites."""
        # 1. Fit p11 (true detection | z=1) and p10 (false detection | z=0) on observed (non-NaN) detections
        obs_mask = surv_cal["reported_detection"].notna()
        obs_df = surv_cal.loc[obs_mask].copy()
        X_all, self._det_meds = _safe_zscore_matrix(obs_df, DET_FEATURES)
        X_scaled = self._det_scaler.fit_transform(X_all)

        occ_mask = obs_df["occupied"] == 1
        unocc_mask = obs_df["occupied"] == 0

        self._p11_model.fit(X_scaled[occ_mask], obs_df.loc[occ_mask, "reported_detection"].astype(int))
        self._p10_model.fit(X_scaled[unocc_mask], obs_df.loc[unocc_mask, "reported_detection"].astype(int))

        # Fit continuous model_score Gaussian likelihood per (occupied, firmware) and per (occupied, firmware, modality)
        valid_scores = surv_cal[surv_cal["model_score_valid"].notna()]
        for occ in (0, 1):
            for f2 in (0, 1):
                sub = valid_scores[(valid_scores["occupied"] == occ) & (valid_scores["is_f2"] == f2)]["model_score_valid"]
                mu = float(sub.mean()) if len(sub) > 5 else (0.35 if occ == 1 else 0.18)
                sd = float(max(0.08, sub.std())) if len(sub) > 5 else 0.20
                self._score_params[(occ, f2)] = (mu, sd)
                for is_aud in (0, 1):
                    sub_m = valid_scores[
                        (valid_scores["occupied"] == occ)
                        & (valid_scores["is_f2"] == f2)
                        & (valid_scores["is_audio"] == is_aud)
                    ]["model_score_valid"]
                    if len(sub_m) > 5:
                        self._score_params_mod[(occ, f2, is_aud)] = (float(sub_m.mean()), float(max(0.08, sub_m.std())))
                    else:
                        self._score_params_mod[(occ, f2, is_aud)] = (mu, sd)

        # Record explicit firmware F1 vs F2 calibration effect
        f1_idx = DET_FEATURES.index("is_f2")
        self.firmware_summary_ = {
            "p11_firmware_f2_log_odds_effect": round(float(self._p11_model.coef_[0][f1_idx]), 4),
            "p10_firmware_f2_log_odds_effect": round(float(self._p10_model.coef_[0][f1_idx]), 4),
            "cal_true_detection_rate_f1": round(float(obs_df[(obs_df["occupied"] == 1) & (obs_df["is_f2"] == 0)]["reported_detection"].mean()), 4),
            "cal_true_detection_rate_f2": round(float(obs_df[(obs_df["occupied"] == 1) & (obs_df["is_f2"] == 1)]["reported_detection"].mean()), 4),
            "cal_false_positive_rate_f1": round(float(obs_df[(obs_df["occupied"] == 0) & (obs_df["is_f2"] == 0)]["reported_detection"].mean()), 4),
            "cal_false_positive_rate_f2": round(float(obs_df[(obs_df["occupied"] == 0) & (obs_df["is_f2"] == 1)]["reported_detection"].mean()), 4),
            "score_mean_by_state_firmware": {
                f"occ{o}_F{f+1}": {"mean": round(v[0], 4), "std": round(v[1], 4)}
                for (o, f), v in self._score_params.items()
            },
        }
        self.parameter_estimates_ = {
            "p11_coefficients": {f: round(float(c), 4) for f, c in zip(DET_FEATURES, self._p11_model.coef_[0])},
            "p10_coefficients": {f: round(float(c), 4) for f, c in zip(DET_FEATURES, self._p10_model.coef_[0])},
        }

        # 2. Fit Initial Occupancy (W0), Colonisation (z_{t-1}=0 -> z_t=1), Local Extinction (z_{t-1}=1 -> z_t=0)
        sp_cols = [c for c in grid_cal.columns if c.startswith("sp_")]
        self._occ_cols = [
            "elevation_m", "initial_canopy", "initial_isolation",
            "canopy_fraction", "fragmentation", "disturbance_index", "water_availability",
            "reg_NORTH", "reg_CENTRAL", "reg_SOUTH",
        ] + sp_cols
        self._trans_cols = self._occ_cols + [
            "d_canopy_fraction", "d_fragmentation", "d_disturbance_index", "d_water_availability", "wave_idx"
        ]

        g_sorted = grid_cal.sort_values(["site_id", "species_id", "wave_idx"]).copy()
        g_sorted["prev_occupied"] = g_sorted.groupby(["site_id", "species_id"])["occupied"].shift(1)

        w0_df = g_sorted[g_sorted["wave_idx"] == 0]
        X0 = self._occ0_scaler.fit_transform(w0_df[self._occ_cols].to_numpy(dtype=np.float64))
        self._occ0_model.fit(X0, w0_df["occupied"].astype(int))

        trans_df = g_sorted[g_sorted["wave_idx"] > 0].dropna(subset=["prev_occupied", "occupied"])
        col_df = trans_df[trans_df["prev_occupied"] == 0]
        ext_df = trans_df[trans_df["prev_occupied"] == 1]

        X_col = self._col_scaler.fit_transform(col_df[self._trans_cols].to_numpy(dtype=np.float64))
        self._col_model.fit(X_col, col_df["occupied"].astype(int))

        X_ext = self._ext_scaler.fit_transform(ext_df[self._trans_cols].to_numpy(dtype=np.float64))
        # Target for extinction: 1 if disappeared (occupied == 0), 0 if persisted (occupied == 1)
        self._ext_model.fit(X_ext, (1 - ext_df["occupied"].astype(int)))

        return self

    def predict_posteriors(self, surv_all: pd.DataFrame, grid_all: pd.DataFrame) -> pd.DataFrame:
        """Compute exact Forward-Backward HMM posterior occupancy, transitions, and 95% CIs."""
        # 1. Compute per-survey log-likelihoods L1 = log P(y_k, s_k | z=1) and L0 = log P(y_k, s_k | z=0)
        X_det, _ = _safe_zscore_matrix(surv_all, DET_FEATURES, medians=self._det_meds)
        X_det_s = self._det_scaler.transform(X_det)
        p11 = _clip_prob(self._p11_model.predict_proba(X_det_s)[:, 1])
        p10 = _clip_prob(self._p10_model.predict_proba(X_det_s)[:, 1])

        y = surv_all["reported_detection"].to_numpy(dtype=np.float64)
        obs_y = ~np.isnan(y)
        ll1 = np.zeros(len(surv_all), dtype=np.float64)
        ll0 = np.zeros(len(surv_all), dtype=np.float64)
        ll1[obs_y] = y[obs_y] * np.log(p11[obs_y]) + (1.0 - y[obs_y]) * np.log(1.0 - p11[obs_y])
        ll0[obs_y] = y[obs_y] * np.log(p10[obs_y]) + (1.0 - y[obs_y]) * np.log(1.0 - p10[obs_y])

        # Add continuous model_score Gaussian log-likelihood stratified by (occ, firmware, modality)
        sc = surv_all["model_score_valid"].to_numpy(dtype=np.float64)
        is_f2 = surv_all["is_f2"].to_numpy(dtype=int)
        is_aud_arr = surv_all["is_audio"].to_numpy(dtype=int)
        obs_sc = ~np.isnan(sc)
        for occ, arr in ((1, ll1), (0, ll0)):
            for f2_val in (0, 1):
                for aud_val in (0, 1):
                    mask = obs_sc & (is_f2 == f2_val) & (is_aud_arr == aud_val)
                    if np.any(mask):
                        mu, sd = self._score_params_mod.get((occ, f2_val, aud_val), self._score_params[(occ, f2_val)])
                        arr[mask] += self.score_weight * (-0.5 * ((sc[mask] - mu) / sd) ** 2 - np.log(sd))

        tmp = pd.DataFrame(
            {
                "site_id": surv_all["site_id"].values,
                "species_id": surv_all["species_id"].values,
                "wave": surv_all["wave"].values,
                "ll1": ll1,
                "ll0": ll0,
                "p11": p11,
                "p10": p10,
                "reported_detection": y,
                "is_audio": surv_all["is_audio"].values,
                "is_f2": is_f2,
                "active_ratio": surv_all["active_ratio"].values,
            }
        )

        # Aggregate survey-level log-likelihoods & diagnostics per (site, species, wave)
        agg = (
            tmp.groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(
                sum_ll1=("ll1", "sum"),
                sum_ll0=("ll0", "sum"),
                mean_p11=("p11", "mean"),
                mean_p10=("p10", "mean"),
                raw_detection_rate=("reported_detection", "mean"),
                observed_surveys=("reported_detection", lambda s: int(s.notna().sum())),
                missing_surveys=("reported_detection", lambda s: int(s.isna().sum())),
                f2_fraction=("is_f2", "mean"),
                mean_active_ratio=("active_ratio", "mean"),
            )
        )
        # Modality contribution (audio vs camera log-likelihood ratio)
        tmp["llr"] = tmp["ll1"] - tmp["ll0"]
        mod_llr = (
            tmp.groupby(["site_id", "species_id", "wave", "is_audio"])["llr"]
            .sum()
            .unstack(fill_value=0.0)
            .reset_index()
            .rename(columns={0.0: "camera_llr", 1.0: "audio_llr"})
        )
        agg = agg.merge(mod_llr, on=["site_id", "species_id", "wave"], how="left")

        g = grid_all.merge(agg, on=["site_id", "species_id", "wave"], how="left")
        g = g.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)

        # Predict prior psi_0, colonisation gamma_t, extinction epsilon_t
        X0 = self._occ0_scaler.transform(g[self._occ_cols].to_numpy(dtype=np.float64))
        psi0_all = _clip_prob(self._occ0_model.predict_proba(X0)[:, 1], 0.02)

        Xt = self._col_scaler.transform(g[self._trans_cols].to_numpy(dtype=np.float64))
        gamma_all = _clip_prob(self._col_model.predict_proba(Xt)[:, 1], 0.01)

        Xe = self._ext_scaler.transform(g[self._trans_cols].to_numpy(dtype=np.float64))
        eps_all = _clip_prob(self._ext_model.predict_proba(Xe)[:, 1], 0.01)

        n_rows = len(g)
        post_occ = np.zeros(n_rows, dtype=np.float64)
        ci_low = np.zeros(n_rows, dtype=np.float64)
        ci_high = np.zeros(n_rows, dtype=np.float64)
        prob_local_loss = np.zeros(n_rows, dtype=np.float64)
        prob_colonisation = np.zeros(n_rows, dtype=np.float64)

        sum_ll1 = g["sum_ll1"].fillna(0.0).to_numpy(dtype=np.float64)
        sum_ll0 = g["sum_ll0"].fillna(0.0).to_numpy(dtype=np.float64)
        obs_cnt = g["observed_surveys"].fillna(0).to_numpy(dtype=np.float64)

        # Exact Forward-Backward HMM per (site, species) 4-wave sequence
        for start in range(0, n_rows, 4):
            end = start + 4
            if end > n_rows:
                break
            # Shift log-likelihoods per wave for numerical stability
            em = np.zeros((4, 2), dtype=np.float64)
            for t in range(4):
                m_ll = max(sum_ll0[start + t], sum_ll1[start + t])
                em[t, 0] = np.exp(max(-40.0, sum_ll0[start + t] - m_ll))
                em[t, 1] = np.exp(max(-40.0, sum_ll1[start + t] - m_ll))

            # Transition matrices A[t]: from t-1 to t, shape (2, 2)
            A = np.zeros((4, 2, 2), dtype=np.float64)
            for t in range(1, 4):
                gam = gamma_all[start + t]
                eps = eps_all[start + t]
                A[t, 0, 0] = 1.0 - gam
                A[t, 0, 1] = gam
                A[t, 1, 0] = eps
                A[t, 1, 1] = 1.0 - eps

            # Forward pass
            alpha = np.zeros((4, 2), dtype=np.float64)
            pi0 = psi0_all[start]
            alpha[0, 0] = (1.0 - pi0) * em[0, 0]
            alpha[0, 1] = pi0 * em[0, 1]
            alpha[0] /= max(alpha[0].sum(), 1e-15)
            for t in range(1, 4):
                alpha[t] = (alpha[t - 1] @ A[t]) * em[t]
                alpha[t] /= max(alpha[t].sum(), 1e-15)

            # Backward pass
            beta = np.ones((4, 2), dtype=np.float64)
            for t in range(2, -1, -1):
                beta[t] = A[t + 1] @ (em[t + 1] * beta[t + 1])
                beta[t] /= max(beta[t].sum(), 1e-15)

            # Smoothed marginals P(z_t = 1 | Y_{0:3})
            gamma_post = alpha * beta
            gamma_post /= np.maximum(gamma_post.sum(axis=1, keepdims=True), 1e-15)
            p_occ = gamma_post[:, 1]
            post_occ[start:end] = p_occ

            # Effective sample-size Wilson/Jeffreys uncertainty interval scaled by missingness
            eff_n = np.maximum(2.0, obs_cnt[start:end] + 2.0)
            se = np.sqrt(np.maximum(1e-6, p_occ * (1.0 - p_occ)) / eff_n)
            ci_low[start:end] = np.clip(p_occ - 1.96 * se, 0.0, 1.0)
            ci_high[start:end] = np.clip(p_occ + 1.96 * se, 0.0, 1.0)

            # Exact two-slice transition posteriors: P(z_{t-1}=1, z_t=0 | Y) & P(z_{t-1}=0, z_t=1 | Y)
            for t in range(1, 4):
                xi = np.outer(alpha[t - 1], em[t] * beta[t]) * A[t]
                xi_sum = max(xi.sum(), 1e-15)
                xi /= xi_sum
                prob_local_loss[start + t] = xi[1, 0]
                prob_colonisation[start + t] = xi[0, 1]

        g["occupancy_prob"] = np.round(post_occ, 4)
        g["ci_low"] = np.round(ci_low, 4)
        g["ci_high"] = np.round(ci_high, 4)
        g["ci_width"] = np.round(ci_high - ci_low, 4)
        g["occupancy_entropy"] = np.round(
            -(_clip_prob(post_occ) * np.log2(_clip_prob(post_occ)) + _clip_prob(1 - post_occ) * np.log2(_clip_prob(1 - post_occ))),
            4,
        )
        g["local_loss_prob"] = np.round(prob_local_loss, 4)
        g["colonisation_prob"] = np.round(prob_colonisation, 4)
        g["prior_psi0"] = np.round(psi0_all, 4)
        g["transition_gamma"] = np.round(gamma_all, 4)
        g["transition_epsilon"] = np.round(eps_all, 4)
        g["detection_prob_p11"] = np.round(g["mean_p11"].fillna(0.0), 4)
        g["false_positive_p10"] = np.round(g["mean_p10"].fillna(0.0), 4)
        return g


@dataclass
class GhostOccupancyResult:
    predictions: pd.DataFrame
    cal_cv_report: dict[str, Any]
    firmware_summary: dict[str, Any]
    parameter_estimates: dict[str, Any]


def run_multi_season_occupancy_pipeline(
    ds: CleanedGhostDatasets,
    reports_dir: str | Path = Path("data/ghost_population/reports"),
) -> GhostOccupancyResult:
    """Run site-grouped 5-fold CV strictly on CAL sites, then fit on CAL and infer on CAL + BLIND."""
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)

    surv_all = _build_survey_feature_frame(ds)
    grid_all = _build_site_species_wave_frame(ds)

    # STRICT CAL ISOLATION: join reference_occupancy ONLY to CAL rows
    cal_set = set(ds.cal_site_ids)
    assert set(ds.blind_site_ids).isdisjoint(set(ds.reference_occupancy["site_id"].unique())), (
        "Data leakage violation: BLIND site found in reference_occupancy!"
    )

    surv_cal = surv_all[surv_all["site_id"].isin(cal_set)].merge(
        ds.reference_occupancy, on=["site_id", "species_id", "wave"], how="inner"
    )
    grid_cal = grid_all[grid_all["site_id"].isin(cal_set)].merge(
        ds.reference_occupancy, on=["site_id", "species_id", "wave"], how="inner"
    )

    # --- 5-Fold Site-Grouped Cross-Validation strictly on CAL sites ---
    cal_sites_arr = np.array(sorted(cal_set))
    gkf = GroupKFold(n_splits=5)
    oof_frames: list[pd.DataFrame] = []

    for train_idx, val_idx in gkf.split(cal_sites_arr, groups=cal_sites_arr):
        tr_sites = set(cal_sites_arr[train_idx])
        va_sites = set(cal_sites_arr[val_idx])
        fold_model = DynamicOccupancyHMM()
        fold_model.fit(
            surv_cal[surv_cal["site_id"].isin(tr_sites)],
            grid_cal[grid_cal["site_id"].isin(tr_sites)],
        )
        va_preds = fold_model.predict_posteriors(
            surv_all[surv_all["site_id"].isin(va_sites)],
            grid_all[grid_all["site_id"].isin(va_sites)],
        ).merge(ds.reference_occupancy, on=["site_id", "species_id", "wave"], how="inner")
        oof_frames.append(va_preds)

    oof = pd.concat(oof_frames, ignore_index=True)
    y_true = oof["occupied"].astype(int).to_numpy()
    y_prob = oof["occupancy_prob"].to_numpy(dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(int)

    # Naive baseline: predict occupied if ANY raw detection > 0 in that wave
    naive_prob = oof["raw_detection_rate"].fillna(0.0).to_numpy(dtype=np.float64)
    naive_pred = (naive_prob > 0.0).astype(int)

    cal_cv_report: dict[str, Any] = {
        "validation_protocol": "5-fold site-grouped cross-validation strictly on the 60 CAL sites (0 BLIND sites used).",
        "cal_observations_evaluated": int(len(oof)),
        "blind_sites_used_in_training": 0,
        "dynamic_occupancy_hmm_metrics": {
            "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
            "log_loss": round(float(log_loss(y_true, _clip_prob(y_prob))), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "calibration_ece": expected_calibration_error(y_true.astype(np.float32), y_prob.astype(np.float32)),
        },
        "naive_raw_detection_baseline": {
            "auroc": round(float(roc_auc_score(y_true, naive_prob)), 4),
            "brier_score": round(float(brier_score_loss(y_true, naive_prob)), 4),
            "accuracy": round(float(accuracy_score(y_true, naive_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, naive_pred, average="macro")), 4),
        },
        "improvement_over_naive": {
            "auroc_gain": round(float(roc_auc_score(y_true, y_prob) - roc_auc_score(y_true, naive_prob)), 4),
            "brier_reduction": round(float(brier_score_loss(y_true, naive_prob) - brier_score_loss(y_true, y_prob)), 4),
            "macro_f1_gain": round(float(f1_score(y_true, y_pred, average="macro") - f1_score(y_true, naive_pred, average="macro")), 4),
        },
    }

    # --- Final Fit strictly on all 60 CAL sites, Posterior Inference on all 120 sites (60 CAL + 60 BLIND) ---
    final_model = DynamicOccupancyHMM()
    final_model.fit(surv_cal, grid_cal)
    preds_all = final_model.predict_posteriors(surv_all, grid_all)

    # Save separate CAL & BLIND outputs (NEVER attach fabricated ground truth to BLIND!)
    keep_cols = [
        "site_id", "region", "split", "species_id", "guild", "conservation_weight", "audit_cost",
        "wave", "occupancy_prob", "ci_low", "ci_high", "ci_width", "occupancy_entropy",
        "local_loss_prob", "colonisation_prob", "detection_prob_p11", "false_positive_p10",
        "raw_detection_rate", "observed_surveys", "missing_surveys", "f2_fraction",
        "mean_active_ratio", "audio_llr", "camera_llr",
        "canopy_fraction", "fragmentation", "disturbance_index", "water_availability",
    ]
    preds_export = preds_all[keep_cols].copy()
    preds_export.to_csv(rep_path / "occupancy_predictions_all.csv", index=False)
    preds_export[preds_export["split"] == "BLIND"].to_csv(rep_path / "blind_occupancy_predictions.csv", index=False)

    cal_cv_report["firmware_calibration"] = final_model.firmware_summary_
    cal_cv_report["parameter_estimates"] = final_model.parameter_estimates_
    (rep_path / "cal_validation_report.json").write_text(json.dumps(cal_cv_report, indent=2), encoding="utf-8")

    return GhostOccupancyResult(
        predictions=preds_export,
        cal_cv_report=cal_cv_report,
        firmware_summary=final_model.firmware_summary_,
        parameter_estimates=final_model.parameter_estimates_,
    )
