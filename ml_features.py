"""Leakage-free multimodal feature engineering and ML benchmark module.

Adds pre-treatment baseline feature blocks strictly aligned to the fixed 272-patient cohort:
  - Block 0 (xray_f4):   F1-4 signed 3-axis translations + Gaussian baseline + early volatility/outlier summaries
  - Block 1 (clinical):  Age, height, weight, BMI, SBP, DBP, diabetes, gout (from frozen clinical summary)
  - Block 2 (body_fat):  QC-passed PlanCT body LR/AP chords, lateral soft-tissue thickness, target & lateral fat %
  - Block 3 (bone):      QC-passed bilateral femoral-head center distance, AP/SI signed diffs, mean & diff radius

Implements:
  1. Primary endpoint (F4 persistent offset -> F5-12 detrended proxy):
     Residual-shrunk Huber and 2-layer MLP models with nested 4-fold inner selection of
     regularization strength and residual shrinkage gate eta in {0, 0.25, 0.5, 1.0}, plus
     distribution-free out-of-fold conformal 95% prediction intervals for the observable proxy.
  2. Secondary endpoint (individualized 3-axis inter-fraction random fluctuation SD -> F5-12 SD):
     Log-SD Ridge and 2-layer MLP models comparing pure X-ray features vs full multimodal
     (clinical + body/fat + bone) features strictly on identical held-out patients.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neural_network import MLPRegressor

from models import (
    AXES,
    DIMENSION,
    TRAIN_LENGTH,
    VSOMPredictor,
    detrend_window_mean,
    detrend_window_sd,
    early_discrepancy_diagnostics,
    fit_gaussian_reml,
)

CLINICAL_CONTINUOUS_COLS: tuple[str, ...] = (
    "age_yr",
    "height_cm",
    "weight_kg",
    "bmi_kg_m2",
    "sbp_mmhg",
    "dbp_mmhg",
)
CLINICAL_BINARY_COLS: tuple[str, ...] = (
    "diabetes_bin",
    "gout_bin",
)
BODY_FAT_COLS: tuple[str, ...] = (
    "body_lr_mm",
    "body_ap_mm",
    "lateral_soft_tissue_thickness_mm",
    "target_level_fat_percent",
    "lateral_soft_tissue_fat_percent",
)
BONE_COLS: tuple[str, ...] = (
    "head_center_distance_mm",
    "head_L_minus_R_ap_mm",
    "head_L_minus_R_si_mm",
    "hip_mean_radius_mm",
    "hip_radius_diff_mm",
)

FEATURE_BLOCK_TIERS: dict[str, tuple[str, ...]] = {
    "xray_only": (),
    "clin": (*CLINICAL_CONTINUOUS_COLS, *CLINICAL_BINARY_COLS),
    "clin_body_fat": (*CLINICAL_CONTINUOUS_COLS, *CLINICAL_BINARY_COLS, *BODY_FAT_COLS, "body_fat_available"),
    "all_bone": (
        *CLINICAL_CONTINUOUS_COLS,
        *CLINICAL_BINARY_COLS,
        *BODY_FAT_COLS,
        "body_fat_available",
        *BONE_COLS,
        "bone_available",
    ),
}

ML_PRIMARY_METHODS: tuple[str, ...] = (
    "ML_Huber_XrayOnly",
    "ML_Huber_Clin",
    "ML_Huber_Clin_BodyFat",
    "ML_Huber_All_Bone",
    "ML_MLP_All_Bone",
)

ML_SD_METHODS: tuple[str, ...] = (
    "ML_SD_Ridge_XrayOnly",
    "ML_SD_Ridge_All_Bone",
    "ML_SD_MLP_XrayOnly",
    "ML_SD_MLP_All_Bone",
)


def build_xray_f4_feature_matrix(
    history_f4: np.ndarray,
    gaussian_model: dict[str, Any],
    ref_slope: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Build deterministic F1-4 X-ray summary features using ONLY training-fold parameters."""
    hist = np.asarray(history_f4, dtype=float)
    n_patients = len(hist)
    days = np.arange(1, 5, dtype=float) - 4.0
    detr = hist - days[None, :, None] * np.asarray(ref_slope, dtype=float)[None, None, :]  # (N, 4, 3)

    g_pred_obj = VSOMPredictor(gaussian_model, mode="gaussian", reference_slope=ref_slope)
    g_out = g_pred_obj.predict(hist, intervals=False)
    g_persist = g_out["persistent_mean_mm"]  # (N, 3)
    diag = early_discrepancy_diagnostics(g_pred_obj, hist, alpha=0.01)

    mean4 = detr.mean(axis=1)  # (N, 3)
    sd4 = detr.std(axis=1, ddof=1)  # (N, 3)
    rng4 = detr.max(axis=1) - detr.min(axis=1)  # (N, 3)
    day1_dev = detr[:, 0, :] - np.median(detr[:, 1:, :], axis=1)  # (N, 3)
    log_d2 = np.column_stack(
        [
            np.log1p(np.maximum(diag["max_joint_d2"], 0.0)),
            np.log1p(np.maximum(diag["max_lat_d2"], 0.0)),
            np.log1p(np.maximum(diag["max_lv_d2"], 0.0)),
        ]
    )  # (N, 3)

    mat = np.hstack(
        [
            detr.reshape(n_patients, 12),
            g_persist,
            mean4,
            sd4,
            rng4,
            day1_dev,
            log_d2,
        ]
    )
    names = (
        [f"f{t}_{ax}" for t in range(1, 5) for ax in AXES]
        + [f"gauss_s_{ax}" for ax in AXES]
        + [f"mean4_{ax}" for ax in AXES]
        + [f"sd4_{ax}" for ax in AXES]
        + [f"range4_{ax}" for ax in AXES]
        + [f"day1dev_{ax}" for ax in AXES]
        + ["log_d2_joint", "log_d2_lat", "log_d2_lv"]
    )
    return mat, names


def build_xray_sd_feature_matrix(
    history_f4: np.ndarray,
    gaussian_model: dict[str, Any],
    ref_slope: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Build F1-4 volatility-focused feature matrix for individualized SD prediction."""
    hist = np.asarray(history_f4, dtype=float)
    days = np.arange(1, 5, dtype=float) - 4.0
    detr = hist - days[None, :, None] * np.asarray(ref_slope, dtype=float)[None, None, :]  # (N, 4, 3)

    g_pred_obj = VSOMPredictor(gaussian_model, mode="gaussian", reference_slope=ref_slope)
    diag = early_discrepancy_diagnostics(g_pred_obj, hist, alpha=0.01)

    sd4 = detr.std(axis=1, ddof=1)  # (N, 3)
    log_sd4 = np.log(np.maximum(sd4, 0.05))  # (N, 3)
    rng4 = detr.max(axis=1) - detr.min(axis=1)  # (N, 3)
    iqr_like = np.abs(detr - np.median(detr, axis=1, keepdims=True)).mean(axis=1)  # (N, 3)
    step_abs = np.abs(np.diff(detr, axis=1)).mean(axis=1)  # (N, 3)
    abs_mean = np.abs(detr.mean(axis=1))  # (N, 3)
    log_d2 = np.column_stack(
        [
            np.log1p(np.maximum(diag["max_joint_d2"], 0.0)),
            np.log1p(np.maximum(diag["max_lat_d2"], 0.0)),
            np.log1p(np.maximum(diag["max_lv_d2"], 0.0)),
        ]
    )
    mat = np.hstack([sd4, log_sd4, rng4, iqr_like, step_abs, abs_mean, log_d2])
    names = (
        [f"sd4_{ax}" for ax in AXES]
        + [f"log_sd4_{ax}" for ax in AXES]
        + [f"range4_{ax}" for ax in AXES]
        + [f"mad4_{ax}" for ax in AXES]
        + [f"step4_{ax}" for ax in AXES]
        + [f"absmean4_{ax}" for ax in AXES]
        + ["log_d2_joint", "log_d2_lat", "log_d2_lv"]
    )
    return mat, names


class FoldFeaturePreprocessor:
    """Strictly training-fold-only median imputation and z-score standardization."""

    def __init__(self, binary_indices: tuple[int, ...] = ()):
        self.binary_indices = set(binary_indices)
        self.medians: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.scales: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FoldFeaturePreprocessor":
        arr = np.asarray(x, dtype=float)
        n_cols = arr.shape[1]
        medians = np.zeros(n_cols, dtype=float)
        means = np.zeros(n_cols, dtype=float)
        scales = np.ones(n_cols, dtype=float)
        for j in range(n_cols):
            col = arr[:, j]
            finite = col[np.isfinite(col)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            medians[j] = med
            filled = np.where(np.isfinite(col), col, med)
            if j in self.binary_indices:
                means[j] = 0.0
                scales[j] = 1.0
            else:
                means[j] = float(np.mean(filled))
                sd = float(np.std(filled, ddof=0))
                scales[j] = sd if sd > 1e-8 else 1.0
        self.medians = medians
        self.means = means
        self.scales = scales
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.medians is None or self.means is None or self.scales is None:
            raise RuntimeError("FoldFeaturePreprocessor must be fitted before transform()")
        arr = np.asarray(x, dtype=float)
        filled = np.where(np.isfinite(arr), arr, self.medians[None, :])
        return (filled - self.means[None, :]) / self.scales[None, :]


def extract_baseline_matrix(
    baseline_df: pd.DataFrame,
    keys: list[str],
    columns: tuple[str, ...],
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Extract ordered (N, P) baseline feature matrix and identify binary indicator columns."""
    if not columns:
        return np.empty((len(keys), 0), dtype=float), ()
    sub = baseline_df.reindex(keys)[list(columns)]
    arr = sub.to_numpy(dtype=float)
    binary_set = set(CLINICAL_BINARY_COLS) | {"body_fat_available", "bone_available"}
    bin_idx = tuple(i for i, col in enumerate(columns) if col in binary_set)
    return arr, bin_idx


def _fit_single_axis_regressor(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    estimator_kind: str,
    alpha: float,
    seed: int,
) -> Any:
    if estimator_kind == "huber":
        model = HuberRegressor(alpha=float(alpha), epsilon=1.35, max_iter=500)
        model.fit(x_tr, y_tr)
        return model
    if estimator_kind == "ridge":
        model = Ridge(alpha=float(alpha))
        model.fit(x_tr, y_tr)
        return model
    if estimator_kind == "mlp":
        # 3-seed ensemble of smooth L2-regularized 2-layer (16, 8) MLP (tanh + L-BFGS converges cleanly)
        models = []
        for k in range(3):
            m = MLPRegressor(
                hidden_layer_sizes=(16, 8),
                activation="tanh",
                solver="lbfgs",
                alpha=float(alpha),
                tol=1e-3,
                max_iter=1000,
                random_state=seed + k * 31,
            )
            m.fit(x_tr, y_tr)
            models.append(m)
        return models
    raise ValueError(f"Unsupported estimator_kind: {estimator_kind}")


def _predict_single_axis_regressor(model: Any, x_te: np.ndarray) -> np.ndarray:
    if isinstance(model, list):
        preds = np.column_stack([m.predict(x_te) for m in model])
        return preds.mean(axis=1)
    return np.asarray(model.predict(x_te), dtype=float)


def _conformal_quantile(abs_residuals: np.ndarray, alpha: float = 0.05) -> float:
    """Finite-sample conformal quantile at level ceil((1 - alpha) * (n + 1)) / n."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    n = len(r)
    if n == 0:
        return float("nan")
    rank = int(np.ceil((1.0 - alpha) * (n + 1)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(r[idx])


def fit_predict_multimodal_primary_fold(
    train_keys: list[str],
    test_keys: list[str],
    train_y: np.ndarray,
    test_y: np.ndarray,
    baseline_df: pd.DataFrame,
    outer_gauss_model: dict[str, Any],
    outer_ref_slope: np.ndarray,
    seed: int,
    n_inner_splits: int = 4,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Train and predict all tiered multimodal ML models strictly inside one outer fold.

    Uses inner 4-fold out-of-fold Gaussian baseline predictions inside outer training so that
    residual learning, hyperparameter tuning (alpha), residual shrinkage gate eta in {0, 0.25, 0.5, 1.0},
    and conformal 95% intervals are 100% free of in-sample or outer-test leakage.
    """
    n_train = len(train_keys)
    n_test = len(test_keys)
    rng = np.random.default_rng(seed + 701)
    order = rng.permutation(n_train)
    folds = np.array_split(order, n_inner_splits)

    # Step 1: Build leakage-free inner-OOF baseline predictions and inner-fold X-ray features on outer train
    oof_gauss_persist = np.full((n_train, DIMENSION), np.nan, dtype=float)
    oof_proxy_target = np.full((n_train, DIMENSION), np.nan, dtype=float)
    oof_xray_feats = None

    for val_idx in folds:
        tr_mask = np.ones(n_train, dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = np.flatnonzero(tr_mask)
        inner_g = fit_gaussian_reml(train_y[tr_idx, :TRAIN_LENGTH], include_nugget=False)
        inner_slope = np.asarray(inner_g["beta"], dtype=float)[DIMENSION:]
        inner_pred = VSOMPredictor(inner_g, mode="gaussian", reference_slope=inner_slope).predict(
            train_y[val_idx, :4], intervals=False
        )
        oof_gauss_persist[val_idx] = inner_pred["persistent_mean_mm"]
        oof_proxy_target[val_idx] = detrend_window_mean(train_y[val_idx], inner_slope, 5, 12)
        xf_val, _ = build_xray_f4_feature_matrix(train_y[val_idx, :4], inner_g, inner_slope)
        if oof_xray_feats is None:
            oof_xray_feats = np.full((n_train, xf_val.shape[1]), np.nan, dtype=float)
        oof_xray_feats[val_idx] = xf_val

    if oof_xray_feats is None or not np.isfinite(oof_gauss_persist).all() or not np.isfinite(oof_xray_feats).all():
        raise RuntimeError("Incomplete inner-OOF features for multimodal ML")

    # Outer-train residual target (evaluated against out-of-fold Gaussian baseline!)
    train_residual_target = oof_proxy_target - oof_gauss_persist  # (N_train, 3)

    # Outer-test features & Gaussian baseline (strictly using outer-train Gaussian model)
    outer_g_pred_test = VSOMPredictor(
        outer_gauss_model, mode="gaussian", reference_slope=outer_ref_slope
    ).predict(test_y[:, :4], intervals=False)["persistent_mean_mm"]
    test_xray_feats, _ = build_xray_f4_feature_matrix(test_y[:, :4], outer_gauss_model, outer_ref_slope)

    # Compact 12-dim X-ray summary indices inside oof_xray_feats (gauss_s, sd4, day1dev, log_d2) for nonlinear MLP interaction
    compact_xray_idx = list(range(12, 15)) + list(range(18, 21)) + list(range(24, 30))

    # For linear residual Huber blocks (Clin / Clin_BodyFat / All_Bone), feed ONLY the baseline block
    # on top of Gaussian_RI_AR1 (eliminates 30-dim collinearity with F1-4 and acts as robust prior shrinkage).
    # For ML_MLP_All_Bone, feed compact X-ray summaries + all baseline features to allow X-ray x anatomy interactions.
    method_specs = (
        ("ML_Huber_XrayOnly", "xray_only", "full_xray", "huber", (1.0, 10.0, 50.0, 200.0)),
        ("ML_Huber_Clin", "clin", "none", "huber", (1.0, 10.0, 50.0, 200.0)),
        ("ML_Huber_Clin_BodyFat", "clin_body_fat", "none", "huber", (1.0, 10.0, 50.0, 200.0)),
        ("ML_Huber_All_Bone", "all_bone", "none", "huber", (1.0, 10.0, 50.0, 200.0)),
        ("ML_MLP_All_Bone", "all_bone", "compact_xray", "mlp", (8.0, 32.0, 128.0)),
    )
    eta_grid = (0.0, 0.25, 0.5, 1.0)

    predictions: dict[str, dict[str, np.ndarray]] = {}
    diagnostics: dict[str, Any] = {}

    for m_idx, (method_name, tier_name, xray_mode, est_kind, alpha_grid) in enumerate(method_specs):
        cols = FEATURE_BLOCK_TIERS[tier_name]
        tr_base, bin_rel = extract_baseline_matrix(baseline_df, train_keys, cols)
        te_base, _ = extract_baseline_matrix(baseline_df, test_keys, cols)
        if xray_mode == "full_xray":
            x_tr_x, x_te_x = oof_xray_feats, test_xray_feats
        elif xray_mode == "compact_xray":
            x_tr_x, x_te_x = oof_xray_feats[:, compact_xray_idx], test_xray_feats[:, compact_xray_idx]
        else:
            x_tr_x = np.empty((n_train, 0), dtype=float)
            x_te_x = np.empty((n_test, 0), dtype=float)

        n_x_cur = x_tr_x.shape[1]
        x_tr_full = np.hstack([x_tr_x, tr_base]) if tr_base.shape[1] else x_tr_x
        x_te_full = np.hstack([x_te_x, te_base]) if te_base.shape[1] else x_te_x
        bin_indices = tuple(n_x_cur + b for b in bin_rel)

        # Nested inner 4-fold selection per axis for (alpha, eta) + OOF conformal residuals
        chosen_alphas = []
        chosen_etas = []
        conformal_q95 = np.empty(DIMENSION, dtype=float)
        test_point = np.empty((n_test, DIMENSION), dtype=float)
        inner_mae_gain = []

        for a in range(DIMENSION):
            # Evaluate raw OOF residual predictions for each alpha
            oof_res_by_alpha: dict[float, np.ndarray] = {}
            for alpha in alpha_grid:
                oof_pred_a = np.full(n_train, np.nan, dtype=float)
                for f_i, val_idx in enumerate(folds):
                    tr_mask = np.ones(n_train, dtype=bool)
                    tr_mask[val_idx] = False
                    tr_idx = np.flatnonzero(tr_mask)
                    prep = FoldFeaturePreprocessor(binary_indices=bin_indices).fit(x_tr_full[tr_idx])
                    reg = _fit_single_axis_regressor(
                        prep.transform(x_tr_full[tr_idx]),
                        train_residual_target[tr_idx, a],
                        estimator_kind=est_kind,
                        alpha=alpha,
                        seed=seed + m_idx * 97 + a * 13 + f_i,
                    )
                    oof_pred_a[val_idx] = _predict_single_axis_regressor(reg, prep.transform(x_tr_full[val_idx]))
                oof_res_by_alpha[alpha] = oof_pred_a

            # Choose (alpha, eta) minimizing inner-OOF MAE on proxy target; tie-break toward smaller eta (0 = Gaussian)
            base_mae_a = float(np.mean(np.abs(oof_gauss_persist[:, a] - oof_proxy_target[:, a])))
            best_mae = base_mae_a
            best_alpha = float(alpha_grid[-1])
            best_eta = 0.0
            best_oof_err = np.abs(oof_gauss_persist[:, a] - oof_proxy_target[:, a])

            for alpha in alpha_grid:
                raw_res = oof_res_by_alpha[alpha]
                for eta in eta_grid:
                    cand_pred = oof_gauss_persist[:, a] + eta * raw_res
                    err = np.abs(cand_pred - oof_proxy_target[:, a])
                    mae_val = float(err.mean())
                    if mae_val < best_mae - 1e-6:
                        best_mae = mae_val
                        best_alpha = float(alpha)
                        best_eta = float(eta)
                        best_oof_err = err

            chosen_alphas.append(best_alpha)
            chosen_etas.append(best_eta)
            inner_mae_gain.append(best_mae - base_mae_a)
            conformal_q95[a] = _conformal_quantile(best_oof_err, alpha=0.05)

            if best_eta == 0.0:
                test_point[:, a] = outer_g_pred_test[:, a]
            else:
                prep_full = FoldFeaturePreprocessor(binary_indices=bin_indices).fit(x_tr_full)
                reg_full = _fit_single_axis_regressor(
                    prep_full.transform(x_tr_full),
                    train_residual_target[:, a],
                    estimator_kind=est_kind,
                    alpha=best_alpha,
                    seed=seed + m_idx * 97 + a * 13 + 99,
                )
                delta_test = _predict_single_axis_regressor(reg_full, prep_full.transform(x_te_full))
                test_point[:, a] = outer_g_pred_test[:, a] + best_eta * delta_test

        predictions[method_name] = {
            "persistent_mean_mm": test_point,
            "proxy_mean_mm": test_point.copy(),
            "proxy_lower95_mm": test_point - conformal_q95[None, :],
            "proxy_upper95_mm": test_point + conformal_q95[None, :],
        }
        diagnostics[method_name] = {
            "feature_tier": tier_name,
            "n_features": int(x_tr_full.shape[1]),
            "chosen_alpha_per_axis": chosen_alphas,
            "chosen_eta_per_axis": chosen_etas,
            "inner_mae_delta_vs_gauss_per_axis": [float(v) for v in inner_mae_gain],
            "conformal_halfwidth95_mm": [float(v) for v in conformal_q95],
        }

    return predictions, diagnostics


def fit_predict_multimodal_sd_fold(
    train_keys: list[str],
    test_keys: list[str],
    train_y: np.ndarray,
    test_y: np.ndarray,
    baseline_df: pd.DataFrame,
    outer_gauss_model: dict[str, Any],
    outer_ref_slope: np.ndarray,
    seed: int,
    n_inner_splits: int = 4,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train and predict pure-X-ray vs multimodal ML models for F5-12 random fluctuation SD.

    Models log(F5-12 observed SD) with nested 4-fold inner selection of L2 regularization alpha,
    then maps back to SD scale with training-fold median ratio calibration so predictions are
    strictly positive and directly comparable against Pooled_Train_SD and EB_Shrunk_SD.
    """
    n_train = len(train_keys)
    n_test = len(test_keys)
    rng = np.random.default_rng(seed + 809)
    order = rng.permutation(n_train)
    folds = np.array_split(order, n_inner_splits)

    x_tr_xray, _ = build_xray_sd_feature_matrix(train_y[:, :4], outer_gauss_model, outer_ref_slope)
    x_te_xray, _ = build_xray_sd_feature_matrix(test_y[:, :4], outer_gauss_model, outer_ref_slope)
    n_xray = x_tr_xray.shape[1]

    y_tr_sd = detrend_window_sd(train_y, outer_ref_slope, start_record=5, end_record=12)  # (N_train, 3)
    y_tr_log_sd = np.log(np.maximum(y_tr_sd, 0.05))

    specs = (
        ("ML_SD_Ridge_XrayOnly", "xray_only", "ridge", (1.0, 10.0, 50.0, 200.0, 1000.0)),
        ("ML_SD_Ridge_All_Bone", "all_bone", "ridge", (1.0, 10.0, 50.0, 200.0, 1000.0)),
        ("ML_SD_MLP_XrayOnly", "xray_only", "mlp", (8.0, 32.0, 128.0)),
        ("ML_SD_MLP_All_Bone", "all_bone", "mlp", (8.0, 32.0, 128.0)),
    )

    sd_preds: dict[str, np.ndarray] = {}
    sd_diag: dict[str, Any] = {}

    for m_idx, (method_name, tier_name, est_kind, alpha_grid) in enumerate(specs):
        cols = FEATURE_BLOCK_TIERS[tier_name]
        tr_base, bin_rel = extract_baseline_matrix(baseline_df, train_keys, cols)
        te_base, _ = extract_baseline_matrix(baseline_df, test_keys, cols)
        x_tr_full = np.hstack([x_tr_xray, tr_base]) if tr_base.shape[1] else x_tr_xray
        x_te_full = np.hstack([x_te_xray, te_base]) if te_base.shape[1] else x_te_xray
        bin_indices = tuple(n_xray + b for b in bin_rel)

        pred_te = np.empty((n_test, DIMENSION), dtype=float)
        chosen_alphas = []
        cal_scales = []

        for a in range(DIMENSION):
            best_mae = float("inf")
            best_alpha = float(alpha_grid[-1])
            best_scale = 1.0

            for alpha in alpha_grid:
                oof_sd = np.full(n_train, np.nan, dtype=float)
                for f_i, val_idx in enumerate(folds):
                    tr_mask = np.ones(n_train, dtype=bool)
                    tr_mask[val_idx] = False
                    tr_idx = np.flatnonzero(tr_mask)
                    prep = FoldFeaturePreprocessor(binary_indices=bin_indices).fit(x_tr_full[tr_idx])
                    reg = _fit_single_axis_regressor(
                        prep.transform(x_tr_full[tr_idx]),
                        y_tr_log_sd[tr_idx, a],
                        estimator_kind=est_kind,
                        alpha=alpha,
                        seed=seed + 500 + m_idx * 43 + a * 11 + f_i,
                    )
                    log_hat_tr = np.clip(_predict_single_axis_regressor(reg, prep.transform(x_tr_full[tr_idx])), -3.0, 4.0)
                    log_hat_val = np.clip(_predict_single_axis_regressor(reg, prep.transform(x_tr_full[val_idx])), -3.0, 4.0)
                    raw_tr = np.exp(log_hat_tr)
                    # Smearing ratio on training fold aligns exp(log-SD) mean scale
                    scale_f = float(np.mean(y_tr_sd[tr_idx, a]) / np.maximum(np.mean(raw_tr), 1e-6))
                    oof_sd[val_idx] = np.exp(log_hat_val) * scale_f
                mae_a = float(np.mean(np.abs(oof_sd - y_tr_sd[:, a])))
                if mae_a < best_mae - 1e-9:
                    best_mae = mae_a
                    best_alpha = float(alpha)

            prep_full = FoldFeaturePreprocessor(binary_indices=bin_indices).fit(x_tr_full)
            reg_full = _fit_single_axis_regressor(
                prep_full.transform(x_tr_full),
                y_tr_log_sd[:, a],
                estimator_kind=est_kind,
                alpha=best_alpha,
                seed=seed + 500 + m_idx * 43 + a * 11 + 99,
            )
            raw_tr_full = np.exp(np.clip(_predict_single_axis_regressor(reg_full, prep_full.transform(x_tr_full)), -3.0, 4.0))
            best_scale = float(np.mean(y_tr_sd[:, a]) / np.maximum(np.mean(raw_tr_full), 1e-6))
            raw_te = np.exp(np.clip(_predict_single_axis_regressor(reg_full, prep_full.transform(x_te_full)), -3.0, 4.0))
            pred_te[:, a] = raw_te * best_scale
            chosen_alphas.append(best_alpha)
            cal_scales.append(best_scale)

        sd_preds[method_name] = pred_te
        sd_diag[method_name] = {
            "feature_tier": tier_name,
            "n_features": int(x_tr_full.shape[1]),
            "chosen_alpha_per_axis": chosen_alphas,
            "smearing_scale_per_axis": cal_scales,
        }

    return sd_preds, sd_diag
