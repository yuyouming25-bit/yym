"""Comprehensive unit, mathematical, and synthetic end-to-end tests.

Strictly uses synthetic data only; never reads or fits on the real 272-patient cohort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, null_space
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_features import (  # noqa: E402
    FoldFeaturePreprocessor,
    fit_predict_multimodal_primary_fold,
    fit_predict_multimodal_sd_fold,
)
from models import (  # noqa: E402
    AXES,
    DIMENSION,
    IndividualizedSDModel,
    JointGaussianREML,
    VSOMPredictor,
    design_matrix,
    detrend_window_mean,
    detrend_window_sd,
    early_discrepancy_diagnostics,
    fit_gaussian_reml,
    interval_score,
    mixture_axis_nll,
    mixture_equal_tailed_intervals,
    pack_covariance,
    sample_variance_ar1_moments,
    select_vsom_hyperparams,
    total_covariance,
)
from run_evaluation import (  # noqa: E402
    generate_synthetic_cohort,
    run_pipeline,
)

B_TEST = np.array([[22.0, 1.2, 3.8], [1.2, 7.0, 4.5], [3.8, 4.5, 19.0]], dtype=float)
W_TEST = np.array([[30.0, 0.4, 1.0], [0.4, 7.2, 4.0], [1.0, 4.0, 12.5]], dtype=float)
MODEL_TEST = {
    "axis_order": list(AXES),
    "units": "mm",
    "B_mm2": B_TEST.tolist(),
    "W_mm2": W_TEST.tolist(),
    "rho": 0.20,
    "lambda_ar": 1.0,
    "beta": [-1.2, -0.5, 0.2, -0.01, 0.03, -0.02],
    "beta_cov": np.diag([0.12, 0.04, 0.09, 0.001, 0.0004, 0.001]).tolist(),
}


def test_reml_matches_dense_contrast_for_ar1_and_nugget():
    rng = np.random.default_rng(7)
    y = rng.normal(size=(5, 7, DIMENSION))
    x_all = np.tile(design_matrix(7), (len(y), 1))
    k_mat = null_space(x_all.T)
    r_vec = k_mat.T @ y.ravel()

    # Pure AR(1)
    reml_ar1 = JointGaussianREML(y, include_nugget=False)
    theta_ar1 = np.r_[pack_covariance(B_TEST), pack_covariance(W_TEST), 0.28]
    v_ar1 = total_covariance(7, B_TEST, W_TEST, rho=0.28, lam=1.0)
    c_ar1 = k_mat.T @ block_diag(*[v_ar1] * len(y)) @ k_mat
    expected_ar1 = 0.5 * (np.linalg.slogdet(c_ar1)[1] + r_vec @ np.linalg.solve(c_ar1, r_vec))
    assert_allclose(reml_ar1.objective(theta_ar1), expected_ar1, atol=1e-10)

    # Nugget + AR(1)
    reml_nug = JointGaussianREML(y, include_nugget=True)
    theta_nug = np.r_[pack_covariance(B_TEST), pack_covariance(W_TEST), 0.40, 0.65]
    v_nug = total_covariance(7, B_TEST, W_TEST, rho=0.40, lam=0.65)
    c_nug = k_mat.T @ block_diag(*[v_nug] * len(y)) @ k_mat
    expected_nug = 0.5 * (np.linalg.slogdet(c_nug)[1] + r_vec @ np.linalg.solve(c_nug, r_vec))
    assert_allclose(reml_nug.objective(theta_nug), expected_nug, atol=1e-10)


def test_nugget_reml_nested_objective_never_worse_than_ar1():
    cohort = generate_synthetic_cohort(n_patients=60, shock_prob=0.0, seed=42, nugget_lambda=0.55)
    y = np.stack([cohort["sequences"][k][:12] for k in cohort["keys"]])
    m_ar1 = fit_gaussian_reml(y, include_nugget=False)
    m_nug = fit_gaussian_reml(y, include_nugget=True, warm_start=m_ar1)
    assert m_nug["reml_objective"] <= m_ar1["reml_objective"] + 1e-8
    assert 0.0 <= m_nug["lambda_ar"] <= 1.0


def test_vsom_reduces_exactly_to_gaussian_at_p_zero():
    rng = np.random.default_rng(11)
    hist = rng.normal(size=(6, 4, DIMENSION)) * 5.0
    proxy = rng.normal(size=(6, DIMENSION)) * 4.0

    gauss = VSOMPredictor(MODEL_TEST, mode="gaussian").predict(hist, intervals=True, actual_proxy=proxy)
    for mode in ("plane_anchor", "shared_anchor", "old_scaled_shared", "old_corr_only"):
        out = VSOMPredictor(MODEL_TEST, mode=mode, shock_prob=0.0, gamma=9.0).predict(
            hist, intervals=True, actual_proxy=proxy
        )
        for field in (
            "persistent_mean_mm",
            "persistent_lower95_mm",
            "persistent_upper95_mm",
            "proxy_mean_mm",
            "proxy_lower95_mm",
            "proxy_upper95_mm",
            "proxy_nll",
        ):
            assert_allclose(out[field], gauss[field], atol=1e-9, rtol=0.0)


def test_mixture_intervals_and_nll_exact_identities():
    means = np.array([[[-2.0, 1.0, 0.0], [3.5, -1.5, 4.0]]])
    sds = np.array([[1.0, 0.8, 1.5], [2.2, 1.7, 0.9]])
    weights = np.array([[0.3, 0.7]])
    lo, hi = mixture_equal_tailed_intervals(means, sds, weights, alpha=0.05)
    for a in range(DIMENSION):
        cdf_lo = float(np.sum(weights[0] * norm.cdf((lo[0, a] - means[0, :, a]) / sds[:, a])))
        cdf_hi = float(np.sum(weights[0] * norm.cdf((hi[0, a] - means[0, :, a]) / sds[:, a])))
        assert cdf_lo == pytest.approx(0.025, abs=1e-9)
        assert cdf_hi == pytest.approx(0.975, abs=1e-9)

    # Numerical normalization of mixture predictive density
    grid = np.linspace(-25.0, 25.0, 5001)
    y_grid = np.broadcast_to(grid[:, None], (len(grid), DIMENSION))
    nll = mixture_axis_nll(
        y_grid,
        np.broadcast_to(means, (len(grid), 2, DIMENSION)),
        sds,
        np.broadcast_to(weights, (len(grid), 2)),
    )
    integrals = np.trapezoid(np.exp(-nll), grid, axis=0)
    assert_allclose(integrals, np.ones(DIMENSION), atol=1e-5)


def test_plane_anchor_decouples_vert_shock_from_lat_and_preserves_normal_patients():
    mean_f4 = (design_matrix(4) @ np.asarray(MODEL_TEST["beta"])).reshape(4, DIMENSION)

    # Case 0: Normal consistent patient (+5 mm persistent shift on all 4 days)
    consistent = mean_f4.copy()
    consistent[:, 0] += 5.0
    consistent[:, 2] -= 4.0

    # Case 1: Isolated huge Vert shock (+30 mm on day 1 ONLY), clean Lat on all 4 days
    vert_shock = mean_f4.copy()
    vert_shock[:, 0] += 6.0  # true clean Lat shift
    vert_shock[0, 2] += 30.0  # isolated Vert shock on day 1

    batch = np.stack([consistent, vert_shock])
    gauss = VSOMPredictor(MODEL_TEST, mode="gaussian").predict(batch)
    plane = VSOMPredictor(MODEL_TEST, mode="plane_anchor", shock_prob=0.05, gamma=9.0).predict(batch)
    shared = VSOMPredictor(MODEL_TEST, mode="shared_anchor", shock_prob=0.05, gamma=9.0).predict(batch)
    old_scaled = VSOMPredictor(MODEL_TEST, mode="old_scaled_shared", shock_prob=0.20, gamma=4.0).predict(batch)

    # 1. On consistent patient: plane_anchor preserves normal-day latent interval & stays close to Gaussian
    #    on future proxy width (without double-counting), whereas old_scaled_shared artificially narrows both!
    gauss_lat_w = gauss["persistent_upper95_mm"][0] - gauss["persistent_lower95_mm"][0]
    plane_lat_w = plane["persistent_upper95_mm"][0] - plane["persistent_lower95_mm"][0]
    old_lat_w = old_scaled["persistent_upper95_mm"][0] - old_scaled["persistent_lower95_mm"][0]
    gauss_width = gauss["proxy_upper95_mm"][0] - gauss["proxy_lower95_mm"][0]
    plane_width = plane["proxy_upper95_mm"][0] - plane["proxy_lower95_mm"][0]
    old_width = old_scaled["proxy_upper95_mm"][0] - old_scaled["proxy_lower95_mm"][0]
    assert np.all(plane_lat_w >= gauss_lat_w - 1e-6)
    assert np.all(old_lat_w < gauss_lat_w - 0.3)
    assert np.all(np.abs(plane_width - gauss_width) < 0.35)
    assert np.all(old_width < gauss_width - 0.3)
    assert np.max(plane["shock_prob_lat"][0]) < 0.15
    assert np.max(plane["shock_prob_lv"][0]) < 0.15

    # 2. On isolated Vert shock: plane_anchor flags LV day 1 (>0.95) while keeping Lat day 1 low (<0.15)
    assert plane["shock_prob_lv"][1, 0] > 0.95
    assert plane["shock_prob_lat"][1, 0] < 0.15
    # Plane_anchor strongly protects Vert relative to Gaussian
    assert abs(plane["persistent_mean_mm"][1, 2] - MODEL_TEST["beta"][2]) < abs(
        gauss["persistent_mean_mm"][1, 2] - MODEL_TEST["beta"][2]
    )
    # Plane_anchor perturbs clean Lat much less than shared_anchor does
    lat_diff_plane = abs(plane["persistent_mean_mm"][1, 0] - gauss["persistent_mean_mm"][1, 0])
    lat_diff_shared = abs(shared["persistent_mean_mm"][1, 0] - gauss["persistent_mean_mm"][1, 0])
    assert lat_diff_plane < lat_diff_shared


def test_old_corr_only_matches_marginal_covariance_and_is_linear():
    p = 0.10
    gamma = 4.0
    k = 1.0 / (1.0 + (gamma - 1.0) * p)
    pred = VSOMPredictor(MODEL_TEST, mode="old_corr_only", shock_prob=p, gamma=gamma)
    assert pred.k_scale == pytest.approx(k, abs=1e-12)
    # Must have exactly 1 state (purely linear Gaussian, zero nonlinear downweighting)
    assert pred.precision.shape[0] == 1
    h1 = np.zeros((1, 4, DIMENSION))
    h2 = np.ones((1, 4, DIMENSION)) * 3.0
    h_sum = h1 + h2
    m0 = pred.predict(h1, intervals=False)["persistent_mean_mm"]
    m1 = pred.predict(h2, intervals=False)["persistent_mean_mm"]
    m2 = pred.predict(h_sum, intervals=False)["persistent_mean_mm"]
    # Affine linearity check: f(0) + f(x) - f(0) == f(x) and f(2x) - f(0) == 2*(f(x) - f(0))
    m_double = pred.predict(2.0 * h2, intervals=False)["persistent_mean_mm"]
    assert_allclose(m_double - m0, 2.0 * (m1 - m0), atol=1e-10)
    assert_allclose(m2, m1, atol=1e-10)


def test_smyth_eb_sd_moments_and_shrinkage_behavior():
    # Verify exact AR(1) sample-variance bias factor & Satterthwaite df via Monte Carlo
    rho = 0.30
    c4, d4 = sample_variance_ar1_moments(4, rho)
    rng = np.random.default_rng(123)
    idx = np.arange(4)
    r_mat = np.power(rho, np.abs(idx[:, None] - idx))
    e = rng.multivariate_normal(np.zeros(4), r_mat, size=40000)
    s2 = e.var(axis=1, ddof=1)
    assert s2.mean() == pytest.approx(c4, rel=0.02)
    emp_df = 2.0 * (s2.mean() ** 2) / s2.var(ddof=1)
    assert emp_df == pytest.approx(d4, rel=0.04)

    # Homogeneous variance cohort -> EB shrinks strongly (large/inf d0) and beats Raw_F4_SD
    hom = generate_synthetic_cohort(n_patients=100, shock_prob=0.0, heterogeneous_sd=False, seed=101)
    y_hom = np.stack([hom["sequences"][k][:12] for k in hom["keys"]])
    slope = np.zeros(DIMENSION)
    sd_hom = IndividualizedSDModel(rho=0.18, slope=slope)
    params_hom = sd_hom.fit(y_hom[:70])
    # Under homogeneous true variance, F4 weight must be small (< 0.25)
    assert max(params_hom["f4_shrinkage_weight"]) < 0.25
    pred_hom = sd_hom.predict(y_hom[70:, :4])
    obs_hom = detrend_window_sd(y_hom[70:], slope, 5, 12)
    mae_raw = np.abs(pred_hom["raw_f4_sd_mm"] - obs_hom).mean()
    mae_eb = np.abs(pred_hom["eb_pred_future_sd_mm"] - obs_hom).mean()
    assert mae_eb < mae_raw

    # Strongly heterogeneous variance cohort -> finite d0, positive F4 weight, EB beats Raw_F4_SD and Pooled
    het = generate_synthetic_cohort(n_patients=160, shock_prob=0.0, heterogeneous_sd=True, seed=202)
    y_het = np.stack([het["sequences"][k][:12] for k in het["keys"]])
    sd_het = IndividualizedSDModel(rho=0.18, slope=slope)
    params_het = sd_het.fit(y_het[:100])
    assert all(w > 0.15 for w in params_het["f4_shrinkage_weight"])
    pred_het = sd_het.predict(y_het[100:, :4])
    obs_het = detrend_window_sd(y_het[100:], slope, 5, 12)
    mae_raw_h = np.abs(pred_het["raw_f4_sd_mm"] - obs_het).mean()
    mae_pool_h = np.abs(pred_het["pooled_future_sd_mm"] - obs_het).mean()
    mae_eb_h = np.abs(pred_het["eb_pred_future_sd_mm"] - obs_het).mean()
    assert mae_eb_h < mae_raw_h
    assert mae_eb_h < mae_pool_h


def test_inner_nll_selection_prefers_gaussian_under_pure_gaussian_dgp():
    cohort = generate_synthetic_cohort(n_patients=80, shock_prob=0.0, heterogeneous_sd=False, seed=303)
    y = np.stack([cohort["sequences"][k][:12] for k in cohort["keys"]])
    sel = select_vsom_hyperparams(
        y,
        mode="plane_anchor",
        grid=((0.0, 4.0), (0.05, 4.0), (0.10, 9.0)),
        n_inner_splits=4,
        seed=303,
    )
    # Under pure Gaussian DGP, NLL selection should pick p=0 (or at most tiny p=0.05, never aggressive 0.10/9.0)
    assert sel["selected_shock_prob"] <= 0.05


def test_end_to_end_synthetic_pipeline_gaussian_and_heavy_tail(tmp_path: Path):
    # Scenario A: Pure Gaussian DGP -> replacement rule should retain Gaussian_RI_AR1
    gauss_cohort = generate_synthetic_cohort(
        n_patients=75, shock_prob=0.0, heterogeneous_sd=False, seed=404
    )
    out_a = tmp_path / "run_gaussian"
    out_a.mkdir()
    res_a = run_pipeline(
        cohort=gauss_cohort,
        out_dir=out_a,
        seed=404,
        n_boot=400,
        n_inner_splits=4,
        vsom_grid=((0.0, 4.0), (0.03, 4.0), (0.08, 9.0)),
        explore_windows=False,
        include_multimodal_ml=False,
    )
    assert res_a["decision"]["replace_primary_model"] is False
    assert (out_a / "manifest.json").is_file()
    assert (out_a / "结果说明.md").is_file()
    assert (out_a / "机制拆解对比汇总.csv").is_file()

    # Scenario B: Plane-decoupled heavy-tailed shocks -> VSOM_Anchor_Plane should improve 5-fold MAE
    # without collapsing coverage or degrading interval score, and emit exploratory window + multimodal ML tables.
    shock_cohort = generate_synthetic_cohort(
        n_patients=100, shock_prob=0.08, shock_gamma=12.0, plane_decoupled=True, heterogeneous_sd=False, seed=505
    )
    out_b = tmp_path / "run_shock"
    out_b.mkdir()
    res_b = run_pipeline(
        cohort=shock_cohort,
        out_dir=out_b,
        seed=505,
        n_boot=400,
        n_inner_splits=4,
        vsom_grid=((0.0, 4.0), (0.04, 4.0), (0.08, 9.0)),
        explore_windows=True,
        include_multimodal_ml=True,
    )
    assert (out_b / "探索性_F4_F5_F6窗口更新与等待代价.csv").is_file()
    assert (out_b / "多模态ML主终点性能汇总.csv").is_file()
    assert (out_b / "多模态ML配对增量汇总.csv").is_file()
    assert (out_b / "restricted" / "逐患者多模态ML持续偏移估计.csv").is_file()
    paired_b = res_b["paired"]
    row_5f = paired_b[
        paired_b["验证"].eq("患者五折")
        & paired_b["组别"].eq("全部")
        & paired_b["模型"].eq("VSOM_Anchor_Plane")
        & paired_b["指标"].eq("代理MAE差_mm")
        & paired_b["方向"].eq("三轴平均")
    ].iloc[0]
    row_is_5f = paired_b[
        paired_b["验证"].eq("患者五折")
        & paired_b["组别"].eq("全部")
        & paired_b["模型"].eq("VSOM_Anchor_Plane")
        & paired_b["指标"].eq("后续均值95区间评分差_mm")
        & paired_b["方向"].eq("三轴平均")
    ].iloc[0]
    row_cov_5f = paired_b[
        paired_b["验证"].eq("患者五折")
        & paired_b["组别"].eq("全部")
        & paired_b["模型"].eq("VSOM_Anchor_Plane")
        & paired_b["指标"].eq("后续均值95覆盖率差")
        & paired_b["方向"].eq("三轴平均")
    ].iloc[0]
    assert row_5f["配对差值"] < -0.05
    assert row_cov_5f["配对差值"] >= -0.01
    assert row_is_5f["区间下限95"] <= 0.0

    # Verify provenance & manifest JSON structure
    prov = json.loads((out_b / "数据来源与完整性追溯.json").read_text(encoding="utf-8"))
    assert prov["status"] == "COMPLETE"
    assert prov["is_synthetic"] is True
    assert prov["latent_interval_clinical_coverage_verified"] is False
    manifest = json.loads((out_b / "manifest.json").read_text(encoding="utf-8"))
    assert "restricted/逐患者F4三轴持续偏移估计.csv" in manifest
    assert "restricted/逐患者随机波动SD估计.csv" in manifest
    assert "训练折参数与选参汇总.csv" in manifest


def test_input_validation_and_early_diagnostics():
    with pytest.raises(ValueError):
        VSOMPredictor(MODEL_TEST, mode="bad_mode")
    with pytest.raises(ValueError):
        VSOMPredictor(MODEL_TEST, mode="plane_anchor", shock_prob=-0.01)
    with pytest.raises(ValueError):
        VSOMPredictor(MODEL_TEST, mode="plane_anchor", shock_prob=0.05, gamma=1.0)
    pred = VSOMPredictor(MODEL_TEST, mode="gaussian")
    with pytest.raises(ValueError):
        pred.predict(np.zeros((2, 5, 3)))

    # Early discrepancy flags should flag a huge single-day Vert shock as LV-discrepant, not Lat-discrepant
    mean_f4 = (design_matrix(4) @ np.asarray(MODEL_TEST["beta"])).reshape(4, DIMENSION)
    h_ok = mean_f4.copy()
    h_vert = mean_f4.copy()
    h_vert[2, 2] += 35.0
    diag = early_discrepancy_diagnostics(pred, np.stack([h_ok, h_vert]), alpha=0.01)
    assert not diag["joint_flag"][0]
    assert diag["joint_flag"][1]
    assert diag["lv_flag"][1]
    assert not diag["lat_flag"][1]
    assert interval_score(np.array([0.0]), np.array([2.0]), np.array([1.0]))[0] == pytest.approx(2.0)
    assert interval_score(np.array([0.0]), np.array([2.0]), np.array([3.0]))[0] == pytest.approx(42.0)
    assert_allclose(detrend_window_mean(np.ones((2, 12, 3)), np.zeros(3), 5, 12), np.ones((2, 3)))


def test_multimodal_preprocessor_and_signal_recovery():
    # 1. Verify FoldFeaturePreprocessor imputes NaN strictly with training median and leaves binary cols intact
    x_tr = np.array([[10.0, 0.0], [20.0, 1.0], [30.0, 1.0], [np.nan, 0.0]])
    x_te = np.array([[np.nan, 1.0], [40.0, 0.0]])
    prep = FoldFeaturePreprocessor(binary_indices=(1,)).fit(x_tr)
    z_tr = prep.transform(x_tr)
    z_te = prep.transform(x_te)
    assert np.isfinite(z_tr).all() and np.isfinite(z_te).all()
    assert prep.medians[0] == pytest.approx(20.0)
    assert z_te[0, 0] == pytest.approx(0.0)  # missing test value maps to training median (mean=20)
    assert_allclose(z_te[:, 1], np.array([1.0, 0.0]))

    # 2. Verify multimodal ML recovers strong synthetic clinical/bone signal on BOTH persistent offset and SD
    sig_cohort = generate_synthetic_cohort(
        n_patients=120,
        shock_prob=0.0,
        heterogeneous_sd=False,
        feature_signal_strength=2.0,
        seed=707,
    )
    keys = sig_cohort["keys"]
    tr_keys, te_keys = keys[:80], keys[80:]
    tr_y = np.stack([sig_cohort["sequences"][k][:12] for k in tr_keys])
    te_y = np.stack([sig_cohort["sequences"][k][:12] for k in te_keys])
    g_model = fit_gaussian_reml(tr_y, include_nugget=False)
    slope = np.asarray(g_model["beta"], dtype=float)[DIMENSION:]
    proxy = detrend_window_mean(te_y, slope, 5, 12)
    obs_sd = detrend_window_sd(te_y, slope, 5, 12)

    ml_prim, diag_prim = fit_predict_multimodal_primary_fold(
        train_keys=tr_keys,
        test_keys=te_keys,
        train_y=tr_y,
        test_y=te_y,
        baseline_df=sig_cohort["baseline_features"],
        outer_gauss_model=g_model,
        outer_ref_slope=slope,
        seed=707,
        n_inner_splits=4,
    )
    ml_sd, _ = fit_predict_multimodal_sd_fold(
        train_keys=tr_keys,
        test_keys=te_keys,
        train_y=tr_y,
        test_y=te_y,
        baseline_df=sig_cohort["baseline_features"],
        outer_gauss_model=g_model,
        outer_ref_slope=slope,
        seed=707,
        n_inner_splits=4,
    )
    g_out = VSOMPredictor(g_model, mode="gaussian", reference_slope=slope).predict(te_y[:, :4], intervals=False)
    mae_gauss = np.abs(g_out["persistent_mean_mm"] - proxy).mean()
    mae_all = np.abs(ml_prim["ML_Huber_All_Bone"]["persistent_mean_mm"] - proxy).mean()
    assert mae_all < mae_gauss
    assert np.all(ml_prim["ML_Huber_All_Bone"]["proxy_upper95_mm"] > ml_prim["ML_Huber_All_Bone"]["proxy_lower95_mm"])
    assert diag_prim["ML_Huber_All_Bone"]["n_features"] == 20
    assert diag_prim["ML_MLP_All_Bone"]["n_features"] == 32

    # Multimodal SD must strictly beat X-ray-only SD when BMI strongly drives random fluctuation SD
    sd_mae_xray = np.abs(ml_sd["ML_SD_Ridge_XrayOnly"] - obs_sd).mean()
    sd_mae_all = np.abs(ml_sd["ML_SD_Ridge_All_Bone"] - obs_sd).mean()
    assert sd_mae_all < sd_mae_xray
    assert np.all(ml_sd["ML_SD_Ridge_All_Bone"] > 0.0)
    assert np.all(ml_sd["ML_SD_MLP_All_Bone"] > 0.0)
