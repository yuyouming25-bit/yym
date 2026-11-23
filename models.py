"""Three-axis longitudinal mixed-effects models for F4 prostate CIRT setup offsets.

Independent, self-contained statistical core supporting:
1. Joint 3-axis Gaussian REML with pure AR(1) (current primary baseline) and
   Nugget + AR(1) (Mechanism B isolation: correlation structure change without
   outlier downweighting).
2. Exact Gaussian-mixture Variance-Shift Outlier Models (VSOM, inspired by
   Gumedze et al. 2010) with:
   - plane-decoupled ordinary-day anchored shocks (`plane_anchor`: primary challenger),
   - shared 3-axis ordinary-day anchored shocks (`shared_anchor`: ablation),
   - legacy marginal-variance-rescaled shocks (`old_scaled_shared`: forensic replay),
   plus exact marginal-covariance-matched Gaussian (`OldRobustCorrOnlyGaussian`).
3. Nested patient-level cross-fitting selecting VSOM hyperparameters strictly by
   a proper scoring rule (future-proxy predictive negative log-likelihood).
4. Secondary endpoint: AR(1)-debiased Empirical Bayes inverse-gamma variance
   shrinkage (Smyth 2004) for individualized 3-axis inter-fraction random SD.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, logsumexp, ndtr, polygamma, psi
from scipy.stats import binom, chi2, norm

AXES: tuple[str, str, str] = ("Lat", "Long", "Vert")
DIMENSION: int = 3
REFERENCE_RECORD: int = 4
TRAIN_LENGTH: int = 12
LOWER = np.tril_indices(DIMENSION)
DIAGONAL = LOWER[0] == LOWER[1]
NORMAL_95: float = float(norm.ppf(0.975))
LOG_2PI: float = float(np.log(2.0 * np.pi))

DEFAULT_VSOM_GRID: tuple[tuple[float, float], ...] = (
    (0.0, 4.0),
    (0.02, 4.0),
    (0.05, 4.0),
    (0.10, 4.0),
    (0.02, 9.0),
    (0.05, 9.0),
    (0.10, 9.0),
)


def symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def design_matrix(records: int, reference_record: int = REFERENCE_RECORD) -> np.ndarray:
    """Block design matrix [1, t - reference_record] kron I_3 for t = 1..records."""
    days = np.arange(1, records + 1, dtype=float) - float(reference_record)
    return np.kron(np.column_stack([np.ones(records), days]), np.eye(DIMENSION))


def temporal_correlation(records: int, rho: float, lam: float = 1.0) -> np.ndarray:
    """Within-patient temporal correlation: lam * rho^|t-s| + (1 - lam) * I."""
    idx = np.arange(records)
    lag = np.abs(idx[:, None] - idx)
    ar = np.power(float(rho), lag)
    return float(lam) * ar + (1.0 - float(lam)) * np.eye(records)


def total_covariance(
    records: int,
    between: np.ndarray,
    within: np.ndarray,
    rho: float,
    lam: float = 1.0,
) -> np.ndarray:
    """Patient-level 3T x 3T covariance matrix."""
    ones = np.ones((records, records), dtype=float)
    corr = temporal_correlation(records, rho=rho, lam=lam)
    return np.kron(ones, between) + np.kron(corr, within)


def pack_covariance(matrix: np.ndarray) -> np.ndarray:
    """Log-Cholesky unconstrained parameterization of a 3x3 SPD matrix."""
    values = np.linalg.cholesky(symmetrize(np.asarray(matrix, dtype=float)))[LOWER].copy()
    values[DIAGONAL] = np.log(values[DIAGONAL])
    return values


def unpack_covariance(values: np.ndarray) -> np.ndarray:
    """Inverse of pack_covariance."""
    arr = np.array(values, dtype=float, copy=True)
    arr[DIAGONAL] = np.exp(arr[DIAGONAL])
    lower = np.zeros((DIMENSION, DIMENSION), dtype=float)
    lower[LOWER] = arr
    return symmetrize(lower @ lower.T)


def logdet_cholesky(factor: tuple[np.ndarray, bool]) -> float:
    return float(2.0 * np.log(np.diag(factor[0])).sum())


def detrend_window_mean(
    observations: np.ndarray,
    slope: np.ndarray,
    start_record: int,
    end_record: int,
    reference_record: int = REFERENCE_RECORD,
) -> np.ndarray:
    """Mean of detrended signed corrections over 1-based inclusive [start_record, end_record]."""
    obs = np.asarray(observations, dtype=float)
    slope_arr = np.asarray(slope, dtype=float).reshape(DIMENSION)
    days = np.arange(start_record, end_record + 1, dtype=float) - float(reference_record)
    sl = slice(start_record - 1, end_record)
    if obs.ndim == 2:
        return (obs[sl] - days[:, None] * slope_arr[None, :]).mean(axis=0)
    if obs.ndim == 3:
        return (obs[:, sl, :] - days[None, :, None] * slope_arr[None, None, :]).mean(axis=1)
    raise ValueError("Expected 2D or 3D observation array")


def detrend_window_sd(
    observations: np.ndarray,
    slope: np.ndarray,
    start_record: int,
    end_record: int,
    reference_record: int = REFERENCE_RECORD,
) -> np.ndarray:
    """Unbiased sample SD (ddof=1) of detrended signed corrections over [start_record, end_record]."""
    obs = np.asarray(observations, dtype=float)
    slope_arr = np.asarray(slope, dtype=float).reshape(DIMENSION)
    days = np.arange(start_record, end_record + 1, dtype=float) - float(reference_record)
    sl = slice(start_record - 1, end_record)
    if obs.ndim == 2:
        return (obs[sl] - days[:, None] * slope_arr[None, :]).std(axis=0, ddof=1)
    if obs.ndim == 3:
        return (obs[:, sl, :] - days[None, :, None] * slope_arr[None, None, :]).std(axis=1, ddof=1)
    raise ValueError("Expected 2D or 3D observation array")


def interval_score(lower: np.ndarray, upper: np.ndarray, actual: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Gneiting-Raftery strictly proper interval score (lower is better)."""
    penalty = 2.0 / alpha
    return (
        (upper - lower)
        + penalty * np.maximum(lower - actual, 0.0)
        + penalty * np.maximum(actual - upper, 0.0)
    )


class JointGaussianREML:
    """Three-axis joint REML for RI + linear trend + AR(1) or Nugget+AR(1)."""

    def __init__(self, observations: np.ndarray, include_nugget: bool = False):
        obs = np.asarray(observations, dtype=float)
        if obs.ndim != 3 or obs.shape[2] != DIMENSION:
            raise ValueError("Expected array of shape (patients, records, 3)")
        self.patients, self.records, _ = obs.shape
        if self.patients < 4 or self.records < 5 or not np.isfinite(obs).all():
            raise ValueError("REML training requires finite complete sequences from >= 4 patients")
        self.include_nugget = bool(include_nugget)
        flat = obs.reshape(self.patients, -1)
        self.mean = flat.mean(axis=0)
        centered = flat - self.mean
        self.scatter = centered.T @ centered
        self.x = design_matrix(self.records)
        self.contrasts = null_space(self.x.T)
        self.mean_contrast = np.sqrt(self.patients) * (self.contrasts.T @ self.mean)

        separated = obs - obs.mean(axis=0)
        residual = (separated - separated.mean(axis=1, keepdims=True)).reshape(-1, DIMENSION)
        self.within_start = np.cov(residual, rowvar=False) + 0.05 * np.eye(DIMENSION)
        between = np.cov(separated.mean(axis=1), rowvar=False) - self.within_start / self.records
        eigvals, eigvecs = np.linalg.eigh(symmetrize(between))
        self.between_start = symmetrize((eigvecs * np.maximum(eigvals, 0.05)) @ eigvecs.T)

    def objective(self, theta: np.ndarray) -> float:
        between = unpack_covariance(theta[:6])
        within = unpack_covariance(theta[6:12])
        rho = float(theta[12])
        lam = float(theta[13]) if self.include_nugget else 1.0
        v = total_covariance(self.records, between, within, rho=rho, lam=lam)
        try:
            v_factor = cho_factor(v, lower=True, check_finite=False)
            mean_cov = symmetrize(self.contrasts.T @ v @ self.contrasts)
            c_factor = cho_factor(mean_cov, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e18
        quad = float(np.trace(cho_solve(v_factor, self.scatter, check_finite=False)))
        mean_quad = float(self.mean_contrast @ cho_solve(c_factor, self.mean_contrast, check_finite=False))
        value = (self.patients - 1) * logdet_cholesky(v_factor) + quad + logdet_cholesky(c_factor) + mean_quad
        return 0.5 * value

    def fit(self, warm_start: dict[str, Any] | None = None) -> dict[str, Any]:
        start_cov = np.r_[pack_covariance(self.between_start), pack_covariance(self.within_start)]
        cov_bounds = [(-6.0, 5.0) if is_diag else (-100.0, 100.0) for is_diag in DIAGONAL]
        if self.include_nugget:
            bounds = cov_bounds * 2 + [(-0.95, 0.95), (0.0, 1.0)]
            if warm_start is not None:
                ws_cov = np.r_[
                    pack_covariance(np.asarray(warm_start["B_mm2"], dtype=float)),
                    pack_covariance(np.asarray(warm_start["W_mm2"], dtype=float)),
                ]
                ws_rho = float(warm_start["rho"])
                starts = [
                    np.r_[ws_cov, ws_rho, 0.98],
                    np.r_[ws_cov, min(0.90, max(-0.90, ws_rho * 1.5)), 0.65],
                    np.r_[start_cov, 0.45, 0.35],
                ]
            else:
                starts = [
                    np.r_[start_cov, 0.20, 0.85],
                    np.r_[start_cov, 0.45, 0.50],
                    np.r_[start_cov, 0.05, 0.95],
                ]
        else:
            bounds = cov_bounds * 2 + [(-0.95, 0.95)]
            starts = [
                np.r_[start_cov, 0.0],
                np.r_[start_cov, 0.45],
            ]

        attempts = [
            minimize(
                lambda p: self.objective(p) / self.patients,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 500},
            )
            for x0 in starts
        ]
        valid = [a for a in attempts if a.success and np.isfinite(a.fun)]
        if not valid:
            # Fallback to best finite attempt if strict gradient tolerance missed slightly
            finite = [a for a in attempts if np.isfinite(a.fun)]
            if not finite:
                raise RuntimeError("Three-axis REML failed to produce any finite optimum")
            chosen = min(finite, key=lambda a: a.fun)
        else:
            chosen = min(valid, key=lambda a: a.fun)

        theta = chosen.x
        between = unpack_covariance(theta[:6])
        within = unpack_covariance(theta[6:12])
        rho = float(theta[12])
        lam = float(theta[13]) if self.include_nugget else 1.0
        reml_obj = float(self.objective(theta))

        # Guarantee nested Nugget+AR(1) never has worse REML objective than warm-start pure AR(1)
        if self.include_nugget and warm_start is not None:
            ws_theta = np.r_[
                pack_covariance(np.asarray(warm_start["B_mm2"], dtype=float)),
                pack_covariance(np.asarray(warm_start["W_mm2"], dtype=float)),
                float(warm_start["rho"]),
                1.0,
            ]
            ws_obj = float(self.objective(ws_theta))
            if ws_obj < reml_obj:
                theta = ws_theta
                between = unpack_covariance(theta[:6])
                within = unpack_covariance(theta[6:12])
                rho = float(theta[12])
                lam = 1.0
                reml_obj = ws_obj

        v = total_covariance(self.records, between, within, rho=rho, lam=lam)
        v_factor = cho_factor(v, lower=True)
        weighted_x = cho_solve(v_factor, self.x)
        information = self.patients * (self.x.T @ weighted_x)
        beta_cov = symmetrize(np.linalg.solve(information, np.eye(information.shape[0])))
        beta = beta_cov @ (self.patients * (weighted_x.T @ self.mean))

        # Separate structural boundary check for cov/rho vs lambda boundary
        cov_rho_near_boundary = any(
            min(val - lo, hi - val) < 0.002 for val, (lo, hi) in zip(theta[:13], bounds[:13])
        )
        lam_boundary = bool(self.include_nugget and (lam < 0.002 or lam > 0.998))

        return {
            "model_family": "Gaussian_Nugget_AR1" if self.include_nugget else "Gaussian_RI_AR1",
            "axis_order": list(AXES),
            "units": "mm",
            "training_patients": int(self.patients),
            "training_records_per_patient": int(self.records),
            "reference_record": REFERENCE_RECORD,
            "B_mm2": between.tolist(),
            "W_mm2": within.tolist(),
            "rho": rho,
            "lambda_ar": lam,
            "beta": beta.tolist(),
            "beta_cov": beta_cov.tolist(),
            "reml_objective": reml_obj,
            "near_boundary": bool(cov_rho_near_boundary),
            "lambda_at_boundary": lam_boundary,
            "optimization": [
                {
                    "success": bool(a.success),
                    "objective": float(a.fun * self.patients),
                    "iterations": int(a.nit),
                    "max_abs_gradient_per_patient": float(np.max(np.abs(a.jac))) if a.jac is not None else float("nan"),
                }
                for a in attempts
            ],
        }


def fit_gaussian_reml(
    observations: np.ndarray,
    include_nugget: bool = False,
    warm_start: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return JointGaussianREML(observations, include_nugget=include_nugget).fit(warm_start=warm_start)


def mixture_equal_tailed_intervals(
    means: np.ndarray,
    sds: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.05,
    n_iter: int = 44,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-wise equal-tailed (1 - alpha) quantiles of a Gaussian mixture.

    Shapes:
      means:   (N, K, D)
      sds:     (N, K, D) or (1, K, D) or (K, D)
      weights: (N, K) or (N, K, D)
    Returns (lower, upper) each of shape (N, D).
    """
    means = np.asarray(means, dtype=float)
    sds = np.asarray(sds, dtype=float)
    if sds.ndim == 2:
        sds = sds[None, :, :]
    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 2:
        weights = weights[:, :, None]

    bounds = []
    for q in (0.5 * alpha, 1.0 - 0.5 * alpha):
        low = np.min(means - 10.0 * sds, axis=1)
        high = np.max(means + 10.0 * sds, axis=1)
        for _ in range(n_iter):
            mid = 0.5 * (low + high)
            cdf = np.sum(weights * ndtr((mid[:, None, :] - means) / sds), axis=1)
            low = np.where(cdf < q, mid, low)
            high = np.where(cdf >= q, mid, high)
        bounds.append(0.5 * (low + high))
    return bounds[0], bounds[1]


def mixture_axis_nll(
    actual: np.ndarray,
    means: np.ndarray,
    sds: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact axis-wise negative log predictive density of a Gaussian mixture.

    Shapes:
      actual:  (N, D)
      means:   (N, K, D)
      sds:     (K, D) or (1, K, D) or (N, K, D)
      weights: (N, K) or (N, K, D)
    Returns array of shape (N, D).
    """
    actual = np.asarray(actual, dtype=float)
    means = np.asarray(means, dtype=float)
    sds = np.asarray(sds, dtype=float)
    if sds.ndim == 2:
        sds = sds[None, :, :]
    weights = np.asarray(weights, dtype=float)
    if weights.ndim == 2:
        weights = weights[:, :, None]
    log_w = np.log(np.maximum(weights, 1e-300))
    log_pdf = -0.5 * LOG_2PI - np.log(sds) - 0.5 * np.square((actual[:, None, :] - means) / sds)
    return -logsumexp(log_w + log_pdf, axis=1)


def _plane_increment_matrices(within: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Positive semi-definite lateral and sagittal (Long-Vert) variance increments."""
    scale = float(gamma) - 1.0
    inc_lat = np.zeros((DIMENSION, DIMENSION), dtype=float)
    inc_lat[0, 0] = scale * float(within[0, 0])
    inc_lv = np.zeros((DIMENSION, DIMENSION), dtype=float)
    inc_lv[1:, 1:] = scale * within[1:, 1:]
    return inc_lat, inc_lv


class VSOMPredictor:
    """Exact conditional predictor for Gaussian and Variance-Shift Outlier Models.

    Supported modes:
      - "gaussian":           p = 0 pure Gaussian conditional inference (works for AR(1) or Nugget+AR(1)).
      - "plane_anchor":       k = 1 ordinary-day anchor; independent binary shocks on Lateral (Lat)
                              and Sagittal (Long-Vert) planes. Exact 2^(2H) states.
      - "shared_anchor":      k = 1 ordinary-day anchor; shared 3-axis binary shock per fraction.
                              Exact 2^H states.
      - "old_scaled_shared":  Legacy robust.py parameterization with k = 1 / (1 + (gamma - 1) * p)
                              and shared 3-axis binary shock per fraction.
      - "old_corr_only":      Pure Gaussian model matching the exact marginal covariance of
                              old_scaled_shared (V_marg = 11^T kron B + (k R(rho) + (1-k)I) kron W)
                              with ZERO outlier downweighting.
    """

    def __init__(
        self,
        model: dict[str, Any],
        mode: str = "gaussian",
        shock_prob: float = 0.0,
        gamma: float = 4.0,
        history_records: int = 4,
        target_start: int = 5,
        target_end: int = 12,
        reference_slope: np.ndarray | None = None,
    ):
        if mode not in ("gaussian", "plane_anchor", "shared_anchor", "old_scaled_shared", "old_corr_only"):
            raise ValueError(f"Unsupported mode: {mode}")
        if not (0.0 <= shock_prob < 1.0):
            raise ValueError("shock_prob must lie in [0, 1)")
        if gamma <= 1.0:
            raise ValueError("gamma must be > 1.0")
        if not (1 <= history_records < target_start <= target_end):
            raise ValueError("Invalid history / target window indices")

        self.mode = mode
        self.shock_prob = float(shock_prob) if mode not in ("gaussian",) else 0.0
        self.gamma = float(gamma)
        self.history_records = int(history_records)
        self.target_start = int(target_start)
        self.target_end = int(target_end)
        self.future_len = self.target_end - self.target_start + 1

        between = np.asarray(model["B_mm2"], dtype=float)
        within = np.asarray(model["W_mm2"], dtype=float)
        rho = float(model["rho"])
        lam = float(model.get("lambda_ar", 1.0))
        beta = np.asarray(model["beta"], dtype=float)
        beta_cov = np.asarray(model["beta_cov"], dtype=float)
        ref_slope = beta[DIMENSION:] if reference_slope is None else np.asarray(reference_slope, dtype=float)

        total_len = self.target_end
        x = design_matrix(total_len)
        end_h = self.history_records * DIMENSION
        fut_start_idx = (self.target_start - 1) * DIMENSION
        fut_end_idx = self.target_end * DIMENSION

        if mode == "old_scaled_shared":
            k_scale = 1.0 / (1.0 + (self.gamma - 1.0) * self.shock_prob)
            within_ord = within * k_scale
            lam_eff = lam
            v_full = total_covariance(total_len, between, within_ord, rho=rho, lam=lam_eff) + x @ beta_cov @ x.T
            v_hh_base = symmetrize(v_full[:end_h, :end_h])
            v_fh = v_full[fut_start_idx:fut_end_idx, :end_h]
            v_ff = v_full[fut_start_idx:fut_end_idx, fut_start_idx:fut_end_idx]
            within_fut_inc = (self.gamma - 1.0) * within_ord
        elif mode == "old_corr_only":
            k_scale = 1.0 / (1.0 + (self.gamma - 1.0) * self.shock_prob)
            within_ord = within
            lam_eff = lam * k_scale
            v_full = total_covariance(total_len, between, within_ord, rho=rho, lam=lam_eff) + x @ beta_cov @ x.T
            v_hh_base = symmetrize(v_full[:end_h, :end_h])
            v_fh = v_full[fut_start_idx:fut_end_idx, :end_h]
            v_ff = v_full[fut_start_idx:fut_end_idx, fut_start_idx:fut_end_idx]
            within_fut_inc = np.zeros_like(within)
        elif mode in ("plane_anchor", "shared_anchor") and self.shock_prob > 0.0:
            # History ordinary days stay strictly anchored to W_G (k=1 -> zero under-shrinkage for normal patients),
            # while future F5-12 marginal variance is decomposed without double-counting:
            # E_m[k*W_G + m*(gamma-1)*k*W_G/M] == W_G, and joint block covariance is strictly SPD.
            k_fut = 1.0 / (1.0 + (self.gamma - 1.0) * self.shock_prob)
            k_scale = 1.0
            within_ord = within
            v_full_hist = total_covariance(total_len, between, within, rho=rho, lam=lam) + x @ beta_cov @ x.T
            v_full_fut = total_covariance(total_len, between, within * k_fut, rho=rho, lam=lam) + x @ beta_cov @ x.T
            v_hh_base = symmetrize(v_full_hist[:end_h, :end_h])
            v_fh = v_full_fut[fut_start_idx:fut_end_idx, :end_h]
            v_ff = v_full_fut[fut_start_idx:fut_end_idx, fut_start_idx:fut_end_idx]
            within_fut_inc = (self.gamma - 1.0) * (within * k_fut)
        else:
            k_scale = 1.0
            within_ord = within
            v_full = total_covariance(total_len, between, within_ord, rho=rho, lam=lam) + x @ beta_cov @ x.T
            v_hh_base = symmetrize(v_full[:end_h, :end_h])
            v_fh = v_full[fut_start_idx:fut_end_idx, :end_h]
            v_ff = v_full[fut_start_idx:fut_end_idx, fut_start_idx:fut_end_idx]
            within_fut_inc = np.zeros_like(within)

        self.k_scale = float(k_scale)

        avg = np.tile(np.eye(DIMENSION), (1, self.future_len)) / float(self.future_len)

        # Targets: [0:3] = latent persistent offset at F4 (alpha + b_i);
        #          [3:6] = future detrended proxy mean over [target_start, target_end]
        cross_persist = np.tile(between, (1, self.history_records)) + beta_cov[:DIMENSION] @ x[:end_h].T
        cross_proxy = avg @ v_fh
        cross = np.vstack([cross_persist, cross_proxy])  # (6, 3H)

        marg_var_persist = np.diag(between + beta_cov[:DIMENSION, :DIMENSION])
        marg_var_proxy = np.diag(avg @ v_ff @ avg.T)
        marginal_var = np.r_[marg_var_persist, marg_var_proxy]  # (6,)

        mean_future_days = float(np.mean(np.arange(self.target_start, self.target_end + 1) - REFERENCE_RECORD))
        proxy_prior_mean = beta[:DIMENSION] + mean_future_days * (beta[DIMENSION:] - ref_slope)

        self.mean_history = x[:end_h] @ beta
        self.mean_target = np.r_[beta[:DIMENSION], proxy_prior_mean]  # (6,)
        self.cross = cross

        # Build discrete shock states
        use_mixture = self.shock_prob > 0.0 and mode in ("plane_anchor", "shared_anchor", "old_scaled_shared")
        if not use_mixture:
            self.masks_lat = np.zeros((1, self.history_records), dtype=float)
            self.masks_lv = np.zeros((1, self.history_records), dtype=float)
            vh_stack = v_hh_base[None, :, :]
            log_prior = np.array([0.0], dtype=float)
            self.future_counts = np.array([0], dtype=int)
            self.future_count_weights = np.array([1.0], dtype=float)
            self.future_extra_var = np.zeros((1, DIMENSION), dtype=float)
        elif mode in ("shared_anchor", "old_scaled_shared"):
            masks = np.array(list(product((0, 1), repeat=self.history_records)), dtype=float)
            self.masks_lat = masks
            self.masks_lv = masks
            inc = (self.gamma - 1.0) * within_ord
            vh_stack = np.empty((len(masks), end_h, end_h), dtype=float)
            for idx, m in enumerate(masks):
                vh_stack[idx] = v_hh_base + np.kron(np.diag(m), inc)
            counts = masks.sum(axis=1)
            log_prior = counts * np.log(self.shock_prob) + (self.history_records - counts) * np.log1p(-self.shock_prob)
            self.future_counts = np.arange(self.future_len + 1, dtype=int)
            self.future_count_weights = binom.pmf(self.future_counts, self.future_len, self.shock_prob)
            self.future_extra_var = (
                self.future_counts[:, None] * np.diag(within_fut_inc)[None, :] / float(self.future_len ** 2)
            )
        else:  # plane_anchor
            single_plane = np.array(list(product((0, 1), repeat=self.history_records)), dtype=float)
            n_single = len(single_plane)
            inc_lat, inc_lv = _plane_increment_matrices(within_ord, self.gamma)
            # Precompute single-plane additions of shape (2^H, 3H, 3H)
            lat_blocks = np.zeros((n_single, end_h, end_h), dtype=float)
            lv_blocks = np.zeros((n_single, end_h, end_h), dtype=float)
            for t in range(self.history_records):
                sl = slice(t * DIMENSION, (t + 1) * DIMENSION)
                lat_blocks[:, sl, sl] = single_plane[:, t, None, None] * inc_lat[None, :, :]
                lv_blocks[:, sl, sl] = single_plane[:, t, None, None] * inc_lv[None, :, :]
            # Cartesian product (2^H * 2^H, 3H, 3H)
            vh_stack = (
                v_hh_base[None, None, :, :] + lat_blocks[:, None, :, :] + lv_blocks[None, :, :, :]
            ).reshape(n_single * n_single, end_h, end_h)
            self.masks_lat = np.repeat(single_plane, n_single, axis=0)
            self.masks_lv = np.tile(single_plane, (n_single, 1))
            total_shocks = self.masks_lat.sum(axis=1) + self.masks_lv.sum(axis=1)
            log_prior = (
                total_shocks * np.log(self.shock_prob)
                + (2 * self.history_records - total_shocks) * np.log1p(-self.shock_prob)
            )
            self.future_counts = np.arange(self.future_len + 1, dtype=int)
            self.future_count_weights = binom.pmf(self.future_counts, self.future_len, self.shock_prob)
            # Axis-wise extra variance: Lat depends on m_Lat, Long/Vert depend on m_LV (no double-counting)
            self.future_extra_var = (
                self.future_counts[:, None] * np.diag(within_fut_inc)[None, :] / float(self.future_len ** 2)
            )

        # Batched Cholesky factorization and linear solves (fast vectorized BLAS/LAPACK)
        chol = np.linalg.cholesky(vh_stack)  # (K, 3H, 3H)
        logdet = 2.0 * np.sum(np.log(np.diagonal(chol, axis1=1, axis2=2)), axis=1)  # (K,)
        eye_h = np.broadcast_to(np.eye(end_h, dtype=float), vh_stack.shape)
        chol_inv = np.linalg.solve(chol, eye_h)  # (K, 3H, 3H)
        precision = np.matmul(chol_inv.swapaxes(-1, -2), chol_inv)  # (K, 3H, 3H)
        gain = np.matmul(cross[None, :, :], precision)  # (K, 6, 3H)
        cond_var = marginal_var[None, :] - np.einsum("kal,al->ka", gain, cross)  # (K, 6)
        if not np.isfinite(cond_var).all() or (cond_var <= 0.0).any():
            raise ValueError("Nonpositive conditional variance in VSOMPredictor")

        self.lognorm = log_prior - 0.5 * logdet  # (K,)
        self.chol_inv = chol_inv
        self.precision = precision
        self.gain = gain
        self.variance = cond_var  # (K, 6)
        self.base_precision = precision[0]

    def predict(
        self,
        history: np.ndarray,
        intervals: bool = True,
        actual_proxy: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Predict latent persistent offset and future detrended proxy for a batch of histories."""
        hist = np.asarray(history, dtype=float)
        if hist.ndim != 3 or hist.shape[1:] != (self.history_records, DIMENSION) or not np.isfinite(hist).all():
            raise ValueError(f"Expected history of shape (N, {self.history_records}, {DIMENSION})")
        n_patients = len(hist)
        discrepancy = hist.reshape(n_patients, self.history_records * DIMENSION) - self.mean_history  # (N, 3H)
        # Fast exact Mahalanobis quadratic form via L^{-1} d: (K, 3H, N) -> (N, K)
        whitened = np.matmul(self.chol_inv, discrepancy.T)  # (K, 3H, N)
        quad = np.sum(np.square(whitened), axis=1).T  # (N, K)
        log_post = self.lognorm[None, :] - 0.5 * quad
        log_post = log_post - logsumexp(log_post, axis=1, keepdims=True)
        weights = np.exp(log_post)  # (N, K)

        # (K, 6, 3H) @ (3H, N) -> (K, 6, N) -> (N, K, 6)
        cond_mean = self.mean_target[None, None, :] + np.matmul(self.gain, discrepancy.T).transpose(2, 0, 1)
        post_mean = np.einsum("nk,nka->na", weights, cond_mean)  # (N, 6)

        result: dict[str, np.ndarray] = {
            "persistent_mean_mm": post_mean[:, :DIMENSION],
            "proxy_mean_mm": post_mean[:, DIMENSION:],
            "shock_prob_lat": weights @ self.masks_lat,  # (N, H)
            "shock_prob_lv": weights @ self.masks_lv,    # (N, H)
        }

        if intervals or actual_proxy is not None:
            # Drop negligible states (global max weight across batch < 1e-11) for huge speedup at H=5,6
            active_mask = np.max(weights, axis=0) >= 1e-11
            if not active_mask.any():
                active_mask[0] = True
            w_act = weights[:, active_mask]
            w_act = w_act / np.sum(w_act, axis=1, keepdims=True)
            cm_act = cond_mean[:, active_mask, :]
            var_act = self.variance[active_mask, :]

            n_counts = len(self.future_counts)
            fut_means = np.repeat(cm_act[:, :, DIMENSION:], n_counts, axis=1)
            fut_sds = np.sqrt(
                var_act[:, None, DIMENSION:] + self.future_extra_var[None, :, :]
            ).reshape(-1, DIMENSION)
            fut_weights = (w_act[:, :, None] * self.future_count_weights[None, None, :]).reshape(
                n_patients, -1
            )

            if actual_proxy is not None:
                result["proxy_nll"] = mixture_axis_nll(actual_proxy, fut_means, fut_sds, fut_weights)

            if intervals:
                lat_lo, lat_hi = mixture_equal_tailed_intervals(
                    cm_act[:, :, :DIMENSION],
                    np.sqrt(var_act[:, :DIMENSION]),
                    w_act,
                )
                fut_lo, fut_hi = mixture_equal_tailed_intervals(fut_means, fut_sds, fut_weights)
                result["persistent_lower95_mm"] = lat_lo
                result["persistent_upper95_mm"] = lat_hi
                result["proxy_lower95_mm"] = fut_lo
                result["proxy_upper95_mm"] = fut_hi

        return result


def early_discrepancy_diagnostics(
    gaussian_predictor: VSOMPredictor,
    history: np.ndarray,
    alpha: float = 0.01,
) -> dict[str, np.ndarray]:
    """Leave-one-day-out conditional residual diagnostics using ONLY F1..H history.

    Computes:
      - joint_flag:    max_t d^2_{joint,t} >= chi2_3(1 - alpha) (exact match to prior audit)
      - lat_flag:      max_t d^2_{lat,t}   >= chi2_1(1 - alpha)
      - lv_flag:       max_t d^2_{lv,t}    >= chi2_2(1 - alpha)
    """
    hist = np.asarray(history, dtype=float)
    n_patients, n_hist, _ = hist.shape
    prec = gaussian_predictor.base_precision
    discrepancy = hist.reshape(n_patients, n_hist * DIMENSION) - gaussian_predictor.mean_history
    eta = discrepancy @ prec  # (N, 3H)

    joint_scores = np.empty((n_patients, n_hist), dtype=float)
    lat_scores = np.empty((n_patients, n_hist), dtype=float)
    lv_scores = np.empty((n_patients, n_hist), dtype=float)

    for day in range(n_hist):
        blk = slice(day * DIMENSION, (day + 1) * DIMENSION)
        q_tt = prec[blk, blk]
        part = eta[:, blk]
        # Conditional residual r_tilde = Q_tt^{-1} eta_t, cov = Q_tt^{-1}
        r_tilde = np.linalg.solve(q_tt, part.T).T  # (N, 3)
        cov_tilde = np.linalg.inv(q_tt)            # (3, 3)
        joint_scores[:, day] = np.sum(part * r_tilde, axis=1)
        lat_scores[:, day] = np.square(r_tilde[:, 0]) / cov_tilde[0, 0]
        lv_r = r_tilde[:, 1:]
        lv_scores[:, day] = np.sum(lv_r * np.linalg.solve(cov_tilde[1:, 1:], lv_r.T).T, axis=1)

    max_joint = np.max(joint_scores, axis=1)
    max_lat = np.max(lat_scores, axis=1)
    max_lv = np.max(lv_scores, axis=1)
    return {
        "max_joint_d2": max_joint,
        "max_lat_d2": max_lat,
        "max_lv_d2": max_lv,
        "joint_flag": max_joint >= float(chi2.ppf(1.0 - alpha, DIMENSION)),
        "lat_flag": max_lat >= float(chi2.ppf(1.0 - alpha, 1)),
        "lv_flag": max_lv >= float(chi2.ppf(1.0 - alpha, 2)),
    }


def select_vsom_hyperparams_multi(
    train_sequences: np.ndarray,
    modes: tuple[str, ...] = ("plane_anchor", "shared_anchor"),
    grid: tuple[tuple[float, float], ...] = DEFAULT_VSOM_GRID,
    n_inner_splits: int = 4,
    seed: int = 20261122,
    history_records: int = 4,
    target_start: int = 5,
    target_end: int = 12,
) -> dict[str, dict[str, Any]]:
    """Select VSOM (shock_prob, gamma) for one or more modes sharing identical inner REML fits.

    Strictly uses patient-level inner cross-fitting (Varma & Simon 2006) and evaluates
    the strictly proper future-proxy predictive NLL (Gneiting & Raftery 2007).
    """
    y = np.asarray(train_sequences, dtype=float)
    n_patients = len(y)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_patients)
    folds = np.array_split(order, n_inner_splits)

    nll_by_mode = {m: np.full((n_patients, len(grid)), np.nan, dtype=float) for m in modes}
    mae_by_mode = {m: np.full((n_patients, len(grid)), np.nan, dtype=float) for m in modes}
    boundary_count = 0

    for valid_idx in folds:
        mask = np.ones(n_patients, dtype=bool)
        mask[valid_idx] = False
        train_idx = np.flatnonzero(mask)
        if np.intersect1d(train_idx, valid_idx).size > 0:
            raise RuntimeError("Inner patient split leakage detected")
        inner_model = fit_gaussian_reml(y[train_idx, :TRAIN_LENGTH], include_nugget=False)
        boundary_count += int(inner_model["near_boundary"])
        inner_slope = np.asarray(inner_model["beta"], dtype=float)[DIMENSION:]
        proxy = detrend_window_mean(y[valid_idx], inner_slope, target_start, target_end)
        history = y[valid_idx, :history_records]

        # Cache p == 0 Gaussian evaluation once across all modes
        gauss_cache = None
        for m in modes:
            for g_idx, (prob, gamma) in enumerate(grid):
                if prob == 0.0:
                    if gauss_cache is None:
                        pred_g = VSOMPredictor(
                            inner_model,
                            mode="gaussian",
                            shock_prob=0.0,
                            gamma=gamma,
                            history_records=history_records,
                            target_start=target_start,
                            target_end=target_end,
                            reference_slope=inner_slope,
                        )
                        gauss_cache = pred_g.predict(history, intervals=False, actual_proxy=proxy)
                    out = gauss_cache
                else:
                    predictor = VSOMPredictor(
                        inner_model,
                        mode=m,
                        shock_prob=prob,
                        gamma=gamma,
                        history_records=history_records,
                        target_start=target_start,
                        target_end=target_end,
                        reference_slope=inner_slope,
                    )
                    out = predictor.predict(history, intervals=False, actual_proxy=proxy)
                nll_by_mode[m][valid_idx, g_idx] = out["proxy_nll"].mean(axis=1)
                mae_by_mode[m][valid_idx, g_idx] = np.abs(out["persistent_mean_mm"] - proxy).mean(axis=1)

    results: dict[str, dict[str, Any]] = {}
    for m in modes:
        nll_matrix = nll_by_mode[m]
        mae_matrix = mae_by_mode[m]
        if not np.isfinite(nll_matrix).all():
            raise RuntimeError(f"Incomplete inner cross-fitting NLL matrix for {m}")
        mean_nll = nll_matrix.mean(axis=0)
        mean_mae = mae_matrix.mean(axis=0)
        best_nll = float(np.min(mean_nll))
        candidates = [i for i, val in enumerate(mean_nll) if val <= best_nll + 1e-9]
        best_idx = min(candidates, key=lambda i: (grid[i][0], grid[i][1]))
        chosen_prob, chosen_gamma = grid[best_idx]
        results[m] = {
            "mode": m,
            "selected_shock_prob": float(chosen_prob),
            "selected_gamma": float(chosen_gamma),
            "selection_criterion": "inner_4fold_future_proxy_predictive_NLL",
            "inner_boundary_count": int(boundary_count),
            "grid_scores": [
                {
                    "shock_prob": float(p),
                    "gamma": float(g),
                    "inner_mean_nll": float(nll_val),
                    "inner_mean_mae_mm": float(mae_val),
                }
                for (p, g), nll_val, mae_val in zip(grid, mean_nll, mean_mae)
            ],
        }
    return results


def select_vsom_hyperparams(
    train_sequences: np.ndarray,
    mode: str = "plane_anchor",
    grid: tuple[tuple[float, float], ...] = DEFAULT_VSOM_GRID,
    n_inner_splits: int = 4,
    seed: int = 20261122,
    history_records: int = 4,
    target_start: int = 5,
    target_end: int = 12,
) -> dict[str, Any]:
    """Single-mode wrapper around select_vsom_hyperparams_multi."""
    return select_vsom_hyperparams_multi(
        train_sequences=train_sequences,
        modes=(mode,),
        grid=grid,
        n_inner_splits=n_inner_splits,
        seed=seed,
        history_records=history_records,
        target_start=target_start,
        target_end=target_end,
    )[mode]


def sample_variance_ar1_moments(n_records: int, rho: float, lam: float = 1.0) -> tuple[float, float]:
    """Exact bias factor c_n and Satterthwaite effective df for sample variance under AR(1).

    For e ~ N(0, sigma^2 R_n), s^2 = e^T M e / (n - 1) has:
      E[s^2] = c_n * sigma^2
      d_eff  = 2 * (E[s^2])^2 / Var(s^2) = tr(M R)^2 / tr((M R)^2)
    """
    r_mat = temporal_correlation(n_records, rho=rho, lam=lam)
    m_mat = np.eye(n_records) - np.ones((n_records, n_records)) / float(n_records)
    mr = m_mat @ r_mat
    tr1 = float(np.trace(mr))
    tr2 = float(np.trace(mr @ mr))
    bias_factor = tr1 / float(n_records - 1)
    d_eff = (tr1 * tr1) / tr2
    return bias_factor, d_eff


def chi_sd_expectation_factor(df: float) -> float:
    """E[sqrt(chi2_df / df)] = sqrt(2/df) * Gamma((df+1)/2) / Gamma(df/2)."""
    return float(np.sqrt(2.0 / df) * np.exp(gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)))


class IndividualizedSDModel:
    """Secondary endpoint: Smyth (2004) Empirical Bayes inverse-gamma SD shrinkage.

    Strictly separates patient-level inter-fraction random fluctuation SD from
    persistent-offset estimation uncertainty. Fits prior hyperparameters (d0, s0^2)
    exclusively on training patients' F1..12 detrended variances, and shrinks a new
    patient's noisy F1..H (df ~= 3) variance toward the population prior.
    """

    def __init__(
        self,
        rho: float,
        slope: np.ndarray,
        train_records: int = TRAIN_LENGTH,
        history_records: int = 4,
        target_start: int = 5,
        target_end: int = 12,
    ):
        self.rho = float(rho)
        self.slope = np.asarray(slope, dtype=float).reshape(DIMENSION)
        self.train_records = int(train_records)
        self.history_records = int(history_records)
        self.target_start = int(target_start)
        self.target_end = int(target_end)
        self.future_len = self.target_end - self.target_start + 1

        self.c_train, self.d_train = sample_variance_ar1_moments(self.train_records, self.rho)
        self.c_hist, self.d_hist = sample_variance_ar1_moments(self.history_records, self.rho)
        self.c_fut, self.d_fut = sample_variance_ar1_moments(self.future_len, self.rho)
        self.fut_sd_scale = float(np.sqrt(self.c_fut) * chi_sd_expectation_factor(self.d_fut))

        self.d0: np.ndarray = np.full(DIMENSION, np.inf)
        self.s02: np.ndarray = np.ones(DIMENSION)
        self.pooled_future_sd: np.ndarray = np.ones(DIMENSION)
        self.f4_weight: np.ndarray = np.zeros(DIMENSION)
        self.fitted: bool = False

    def fit(self, train_sequences: np.ndarray) -> dict[str, Any]:
        y = np.asarray(train_sequences, dtype=float)
        train_sd = detrend_window_sd(y, self.slope, 1, self.train_records)
        train_var_adj = np.maximum(np.square(train_sd) / self.c_train, 1e-8)
        fut_sd = detrend_window_sd(y, self.slope, self.target_start, self.target_end)
        self.pooled_future_sd = fut_sd.mean(axis=0)

        trigamma_train = float(polygamma(1, 0.5 * self.d_train))
        digamma_train = float(psi(0.5 * self.d_train))
        log_half_d = float(np.log(0.5 * self.d_train))

        for a in range(DIMENSION):
            log_v = np.log(train_var_adj[:, a])
            var_log_v = float(np.var(log_v, ddof=1))
            excess = var_log_v - trigamma_train
            if excess <= 1e-8 or excess <= float(polygamma(1, 250.0)):
                # No detectable between-patient heterogeneity above chi-square noise
                self.d0[a] = np.inf
                self.s02[a] = float(np.mean(train_var_adj[:, a]))
                self.f4_weight[a] = 0.0
            else:
                if excess >= float(polygamma(1, 0.25)):
                    d0_hat = 0.5
                else:
                    d0_hat = float(brentq(lambda d0: float(polygamma(1, 0.5 * d0)) - excess, 0.5, 500.0))
                self.d0[a] = d0_hat
                log_s02 = float(
                    np.mean(log_v)
                    - digamma_train
                    + log_half_d
                    + float(psi(0.5 * d0_hat))
                    - np.log(0.5 * d0_hat)
                )
                self.s02[a] = float(np.exp(log_s02))
                self.f4_weight[a] = float(self.d_hist / (d0_hat + self.d_hist))

        self.fitted = True
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis_order": list(AXES),
            "rho": self.rho,
            "c_train": self.c_train,
            "d_train_eff": self.d_train,
            "c_history": self.c_hist,
            "d_history_eff": self.d_hist,
            "c_future": self.c_fut,
            "d_future_eff": self.d_fut,
            "future_sd_scale": self.fut_sd_scale,
            "d0_prior_df": [None if not np.isfinite(v) else float(v) for v in self.d0],
            "s0_prior_sd_mm": [float(np.sqrt(v)) for v in self.s02],
            "f4_shrinkage_weight": [float(v) for v in self.f4_weight],
            "pooled_train_future_sd_mm": [float(v) for v in self.pooled_future_sd],
        }

    def predict(self, history: np.ndarray) -> dict[str, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("IndividualizedSDModel must be fitted before predict()")
        hist = np.asarray(history, dtype=float)
        raw_sd = detrend_window_sd(hist, self.slope, 1, self.history_records)  # (N, 3)
        raw_var_adj = np.square(raw_sd) / self.c_hist

        n_patients = len(hist)
        eb_var = np.empty((n_patients, DIMENSION), dtype=float)
        eb_lo = np.empty((n_patients, DIMENSION), dtype=float)
        eb_hi = np.empty((n_patients, DIMENSION), dtype=float)

        for a in range(DIMENSION):
            if not np.isfinite(self.d0[a]):
                eb_var[:, a] = self.s02[a]
                eb_lo[:, a] = np.sqrt(self.s02[a])
                eb_hi[:, a] = np.sqrt(self.s02[a])
            else:
                d_post = self.d0[a] + self.d_hist
                eb_var[:, a] = (self.d0[a] * self.s02[a] + self.d_hist * raw_var_adj[:, a]) / d_post
                # Exact 95% credible interval of latent sigma_i under Scaled-Inv-Chi2(d_post, eb_var)
                eb_lo[:, a] = np.sqrt(eb_var[:, a] * d_post / float(chi2.ppf(0.975, d_post)))
                eb_hi[:, a] = np.sqrt(eb_var[:, a] * d_post / float(chi2.ppf(0.025, d_post)))

        eb_latent_sd = np.sqrt(eb_var)
        eb_pred_future_sd = eb_latent_sd * self.fut_sd_scale
        pooled_pred = np.broadcast_to(self.pooled_future_sd[None, :], (n_patients, DIMENSION)).copy()
        return {
            "raw_f4_sd_mm": raw_sd,
            "pooled_future_sd_mm": pooled_pred,
            "eb_latent_process_sd_mm": eb_latent_sd,
            "eb_latent_sd_lower95_mm": eb_lo,
            "eb_latent_sd_upper95_mm": eb_hi,
            "eb_pred_future_sd_mm": eb_pred_future_sd,
        }
