"""Independent audited pipeline for F4 prostate CIRT persistent setup offset modeling.

Supports two execution modes:
  1. Formal 272-patient frozen cohort evaluation (default, ONLY run after protocol approval).
  2. Synthetic data end-to-end verification (`--synthetic-smoke`), which never reads
     real patient data and validates the entire modeling, disentanglement, secondary SD,
     exploratory window update, reporting, and provenance pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ml_features import (
    ML_PRIMARY_METHODS,
    ML_SD_METHODS,
    fit_predict_multimodal_primary_fold,
    fit_predict_multimodal_sd_fold,
)
from models import (
    AXES,
    DEFAULT_VSOM_GRID,
    DIMENSION,
    REFERENCE_RECORD,
    TRAIN_LENGTH,
    IndividualizedSDModel,
    VSOMPredictor,
    detrend_window_mean,
    detrend_window_sd,
    early_discrepancy_diagnostics,
    fit_gaussian_reml,
    interval_score,
    select_vsom_hyperparams_multi,
)

DEFAULT_SEED: int = 20261122
DEFAULT_BOOTSTRAP: int = 5000
DEFAULT_WORKSPACE = Path(r"F:\90例数据")
DEFAULT_OUTPUT_NAME: str = "固定272例F4独立审查重写_20261122_v1"

COHORT_SHA = "8c3cf737f5056e86923a00c550f6c761b61f87091b19eef77a7e04bbab9f4e33"
PRIOR_MANIFEST_SHA = "e35576ed015b90536dbf5df9a5e9e8c9ad5d25813fd0231fd34091ecad1ef4a5"
EXCLUSIONS_SHA = "d5c82fb4a0bdf8518fe160c9b2a138b0f07364e83498839cf73d3dad79658cc1"
BONE_BODY_SHA = "7b1041c51304324c54f681ca40d23e7326920cbd98ec113f54a8481c5c64e1d0"
FAT_HIST_SHA = "aba8afba42bd5a3bcf3c4d65eea05f4b9d96d4e18c43bd19d8dbc260afa897d8"
STRICT_NORMAL_LABEL = "候选日期均有NORMAL正碳离子记录"
CALENDAR_CUTOFF = "2023-11-15"
AXIS_COLS = [f"{ax}_mm" for ax in AXES]
RAW_AXIS_COLS = [f"{ax}_raw_mm" for ax in AXES]

PRIMARY_METHODS: tuple[str, ...] = (
    "Mean4_Detrended",
    "Gaussian_RI_AR1",
    "Gaussian_Nugget_AR1",
    "VSOM_Anchor_Plane",
)
ALL_METHODS: tuple[str, ...] = (
    "Mean4_Detrended",
    "Gaussian_RI_AR1",
    "Gaussian_Nugget_AR1",
    "VSOM_Anchor_Plane",
    "VSOM_Anchor_Shared",
    "Diag_OldRobust_p010",
    "Diag_OldRobust_CorrOnly_p010",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def spot_check_raw_dicom(daily_df: pd.DataFrame, n_checks: int) -> list[dict[str, Any]]:
    """Verify raw SREG DICOM files against CSV sha256, sop_uid, signs, and units (mm)."""
    if n_checks <= 0:
        return []
    import pydicom  # imported lazily so synthetic tests do not require pydicom

    indices = np.unique(np.linspace(0, len(daily_df) - 1, min(n_checks, len(daily_df)), dtype=int))
    logs = []
    for idx in indices:
        row = daily_df.iloc[int(idx)]
        dcm_path = Path(str(row["path"]))
        require(dcm_path.is_file(), f"Missing raw SREG DICOM: {dcm_path}")
        file_sha = sha256_file(dcm_path)
        require(file_sha == str(row["sha256"]), f"DICOM sha256 mismatch at row {idx}")
        ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
        require(str(ds.SOPInstanceUID) == str(row["sop_uid"]), f"DICOM SOPInstanceUID mismatch at row {idx}")

        six_elems = [e for e in ds.iterall() if e.tag == (0x300B, 0x10B3)]
        xml_elems = [e for e in ds.iterall() if e.tag == (0x300B, 0x10F3)]
        require(len(six_elems) == 1 and len(xml_elems) == 1, f"Unexpected private tags in {dcm_path}")
        six_vals = [float(v) for v in six_elems[0].value]
        xml_root = ET.fromstring(str(xml_elems[0].value))
        corr_node = xml_root.find(".//CorrectionMatrix")
        require(corr_node is not None and corr_node.text is not None, f"Missing CorrectionMatrix in {dcm_path}")
        mat = [float(v) for v in corr_node.text.split("\\")]
        csv_xyz = np.array([float(row["Lat_mm"]), float(row["Long_mm"]), float(row["Vert_mm"])], dtype=float)
        tag_xyz = np.array(six_vals[:3], dtype=float)
        xml_neg_xyz = np.array([-mat[3], -mat[7], -mat[11]], dtype=float)
        max_tag_diff = float(np.max(np.abs(csv_xyz - tag_xyz)))
        max_xml_diff = float(np.max(np.abs(csv_xyz - xml_neg_xyz)))
        require(max_tag_diff < 1e-6 and max_xml_diff < 1e-6, f"Sign/unit mismatch in {dcm_path}")
        logs.append(
            {
                "row_index": int(idx),
                "research_key": str(row["research_key"]),
                "candidate_fraction": int(row["candidate_fraction"]),
                "sop_uid": str(row["sop_uid"]),
                "path": str(dcm_path),
                "sha256_verified": True,
                "max_tag300b10b3_diff_mm": max_tag_diff,
                "max_neg_correction_matrix_diff_mm": max_xml_diff,
            }
        )
    return logs


def load_frozen_272_cohort(workspace: Path, dicom_spot_checks: int = 5) -> dict[str, Any]:
    """Load and cryptographically verify the frozen 272-patient cohort and splits."""
    outputs = workspace / "outputs"
    clinical_dir = outputs / "固定272例临床汇总名单_20261117_v1" / "restricted"
    prior_dir = outputs / "固定272例持续偏移模型_20261118_v1"
    exclusion_path = outputs / "大队列剔除剂量20例_20261112_v1" / "cohort_inputs.json"

    frozen_list_path = clinical_dir / "固定272例患者名单.csv"
    clinical_summary_path = clinical_dir / "固定272例临床资料汇总.csv"
    manifest_path = prior_dir / "manifest.json"

    input_hashes: dict[Path, str] = {}
    for path, expected in (
        (frozen_list_path, COHORT_SHA),
        (manifest_path, PRIOR_MANIFEST_SHA),
        (exclusion_path, EXCLUSIONS_SHA),
    ):
        digest = sha256_file(path)
        require(digest == expected, f"Frozen source SHA-256 mismatch: {path}")
        input_hashes[path] = digest

    manifest_map = {Path(row["path"]): row["sha256"] for row in read_json(manifest_path)["files"]}
    source_paths = {
        "daily": prior_dir / "restricted" / "固定272例完整候选逐日记录.csv",
        "qc": prior_dir / "restricted" / "固定272例模型输入_含临床核查.csv",
        "calendar": prior_dir / "restricted" / "日历前推患者划分.csv",
        "folds": prior_dir / "restricted" / "五折患者划分.csv",
    }
    for path in source_paths.values():
        expected = manifest_map[path.relative_to(prior_dir)]
        digest = sha256_file(path)
        require(digest == expected, f"Manifest SHA-256 mismatch: {path.name}")
        input_hashes[path] = digest
    input_hashes[clinical_summary_path] = sha256_file(clinical_summary_path)

    cohort = pd.read_csv(frozen_list_path, encoding="utf-8-sig", dtype={"PatientID": str, "研究编号": str})
    clinical = pd.read_csv(clinical_summary_path, encoding="utf-8-sig", dtype={"PatientID": str, "研究编号": str})
    excluded = read_json(exclusion_path)

    keys = cohort["研究编号"].tolist()
    counts = dict(zip(keys, cohort["SREG候选日期数"].astype(int)))
    require(len(keys) == len(set(keys)) == cohort["PatientID"].nunique() == 272, "Cohort size/ID check failed")
    require(set(clinical["研究编号"]) == set(keys), "Clinical summary keys disagree with frozen list")
    require(not (set(cohort["PatientID"]) & set(excluded["excluded_patient_ids"])), "Dose-20 overlap by PatientID")
    require(not (set(keys) & set(excluded["excluded_research_keys"])), "Dose-20 overlap by research_key")
    require(list(counts.values()).count(12) == 30 and list(counts.values()).count(16) == 242, "Unexpected 12/16 counts")

    daily = pd.read_csv(
        source_paths["daily"],
        encoding="utf-8-sig",
        dtype={"research_key": str, "date": str, "sop_uid": str, "sha256": str, "path": str},
    )
    require(len(daily) == 4232 and set(daily["research_key"]) == set(keys), "Unexpected daily record count/keys")
    require(not daily.duplicated(["research_key", "date"]).any(), "Duplicate patient-date entries found")
    require(set(daily["selection_rule"].unique()) == {"latest"}, "Unexpected same-day selection rule")
    for col, raw_col in zip(AXIS_COLS, RAW_AXIS_COLS):
        max_diff = float(np.max(np.abs(daily[col].to_numpy(float) - daily[raw_col].to_numpy(float))))
        require(max_diff == 0.0, f"{col} differs from {raw_col} by {max_diff}")

    dicom_checks = spot_check_raw_dicom(daily, dicom_spot_checks)

    sequences: dict[str, np.ndarray] = {}
    dates_map: dict[str, list[str]] = {}
    for key, part in daily.groupby("research_key", sort=False):
        part = part.sort_values("candidate_fraction")
        require(part["candidate_fraction"].tolist() == list(range(1, counts[key] + 1)), f"Nonconsecutive fraction: {key}")
        dt = pd.to_datetime(part["date"], format="%Y%m%d")
        require(dt.is_monotonic_increasing, f"Dates not monotonic for {key}")
        arr = part[AXIS_COLS].to_numpy(dtype=float)
        require(np.isfinite(arr).all(), f"Nonfinite axis values for {key}")
        sequences[key] = arr
        dates_map[key] = dt.dt.strftime("%Y-%m-%d").tolist()

    calendar = pd.read_csv(source_paths["calendar"], encoding="utf-8-sig", dtype={"research_key": str}).set_index(
        "research_key", verify_integrity=True
    )
    folds = pd.read_csv(source_paths["folds"], encoding="utf-8-sig", dtype={"research_key": str}).set_index(
        "research_key", verify_integrity=True
    )
    require(set(calendar.index) == set(folds.index) == set(keys), "Split keys disagree with 272 cohort")
    require(set(calendar["cutoff"]) == {CALENDAR_CUTOFF}, "Unexpected calendar cutoff")
    for key, dlist in dates_map.items():
        first, last = dlist[0], dlist[-1]
        expected_role = "train" if last < CALENDAR_CUTOFF else "test" if first > CALENDAR_CUTOFF else "purged"
        row = calendar.loc[key]
        require((row["first_date"], row["last_date"], row["role"]) == (first, last, expected_role), f"Calendar mismatch: {key}")

    cal_train = [k for k in keys if calendar.loc[k, "role"] == "train"]
    cal_test = [k for k in keys if calendar.loc[k, "role"] == "test"]
    cal_purged = [k for k in keys if calendar.loc[k, "role"] == "purged"]
    require((len(cal_train), len(cal_test), len(cal_purged)) == (214, 54, 4), "Unexpected calendar 214/54/4 counts")
    require(set(folds["fold"]) == {1, 2, 3, 4, 5}, "Expected 5 patient folds")

    splits: dict[str, tuple[list[str], list[str]]] = {"calendar_forward": (cal_train, cal_test)}
    for f in range(1, 6):
        splits[f"patient_fold{f}"] = (
            [k for k in keys if int(folds.loc[k, "fold"]) != f],
            [k for k in keys if int(folds.loc[k, "fold"]) == f],
        )
    require(all(set(tr).isdisjoint(te) for tr, te in splits.values()), "Outer split leakage")

    qc = pd.read_csv(source_paths["qc"], encoding="utf-8-sig", dtype={"研究编号": str}, usecols=["研究编号", "fixed_unique_reference"])
    qc_series = qc.set_index("研究编号", verify_integrity=True)["fixed_unique_reference"]
    require(set(qc_series.index) == set(keys) and not qc_series.isna().any(), "QC reference CT flag incomplete")
    require(int(qc_series.sum()) == 235, "Expected 235 fixed unique reference CT patients")

    strict_normal = cohort.set_index("研究编号")["治疗记录核查状态"].eq(STRICT_NORMAL_LABEL).to_dict()
    require(sum(strict_normal.values()) == 245, "Expected 245 strict NORMAL patients")

    # Load and cryptographically verify pre-treatment clinical, PlanCT body/fat, and bilateral bone features
    bone_body_path = (
        outputs / "固定272例体廓骨性流程修复复跑_20261120_v1" / "02_CT测量" / "restricted" / "逐患者定位CT骨性体廓特征.csv"
    )
    fat_hist_path = outputs / "固定272例病史与计划CT特征_20261119_v2_重试" / "restricted" / "计划CT与病史特征.csv"
    for path, expected in ((bone_body_path, BONE_BODY_SHA), (fat_hist_path, FAT_HIST_SHA)):
        digest = sha256_file(path)
        require(digest == expected, f"Frozen CT feature SHA-256 mismatch: {path.name}")
        input_hashes[path] = digest

    bone_df = pd.read_csv(bone_body_path, encoding="utf-8-sig", dtype={"research_key": str}).set_index(
        "research_key", verify_integrity=True
    )
    fat_df = pd.read_csv(fat_hist_path, encoding="utf-8-sig", dtype={"research_key": str}).set_index(
        "research_key", verify_integrity=True
    )
    clin_idx = clinical.set_index("研究编号", verify_integrity=True)
    require(set(bone_df.index) == set(fat_df.index) == set(clin_idx.index) == set(keys), "Feature key mismatch")

    body_pass = bone_df["body_status"].eq("PASS")
    fat_pass = fat_df["status"].eq("PASS")
    bone_pass = bone_df["bone_status"].eq("PASS") & body_pass & fat_pass
    body_fat_pass = body_pass & fat_pass
    require(int(body_fat_pass.sum()) == 248, "Expected 248 QC-passed body+fat patients")
    require(int(bone_pass.sum()) == 130, "Expected 130 QC-passed bilateral bone+body+fat patients")

    # Strict QC gating: failed/unreviewed CT measurements are masked to NaN (never leaked into ML)
    baseline_features = pd.DataFrame(index=pd.Index(keys, name="research_key"))
    baseline_features["age_yr"] = clin_idx.loc[keys, "可用年龄_岁"].astype(float)
    baseline_features["height_cm"] = clin_idx.loc[keys, "可用身高_cm"].astype(float)
    baseline_features["weight_kg"] = clin_idx.loc[keys, "可用体重_kg"].astype(float)
    baseline_features["bmi_kg_m2"] = clin_idx.loc[keys, "计算BMI_kg_m2"].astype(float)
    baseline_features["sbp_mmhg"] = clin_idx.loc[keys, "收缩压_mmHg"].astype(float)
    baseline_features["dbp_mmhg"] = clin_idx.loc[keys, "舒张压_mmHg"].astype(float)
    baseline_features["diabetes_bin"] = clin_idx.loc[keys, "糖尿病史_空白按无"].eq("有").astype(float)
    baseline_features["gout_bin"] = clin_idx.loc[keys, "痛风史_空白按无"].eq("有").astype(float)

    bf_mask = body_fat_pass.loc[keys]
    bn_mask = bone_pass.loc[keys]
    baseline_features["body_lr_mm"] = bone_df.loc[keys, "body_lr_mm"].astype(float).where(bf_mask)
    baseline_features["body_ap_mm"] = bone_df.loc[keys, "body_ap_mm"].astype(float).where(bf_mask)
    baseline_features["lateral_soft_tissue_thickness_mm"] = (
        bone_df.loc[keys, "lateral_soft_tissue_thickness_mm"].astype(float).where(bf_mask)
    )
    baseline_features["target_level_fat_percent"] = (
        fat_df.loc[keys, "target_level_fat_percent"].astype(float).where(bf_mask)
    )
    baseline_features["lateral_soft_tissue_fat_percent"] = (
        fat_df.loc[keys, "lateral_soft_tissue_fat_percent"].astype(float).where(bf_mask)
    )
    baseline_features["body_fat_available"] = bf_mask.astype(float)

    baseline_features["head_center_distance_mm"] = (
        bone_df.loc[keys, "head_center_distance_mm"].astype(float).where(bn_mask)
    )
    baseline_features["head_L_minus_R_ap_mm"] = (
        bone_df.loc[keys, "head_L_minus_R_ap_mm"].astype(float).where(bn_mask)
    )
    baseline_features["head_L_minus_R_si_mm"] = (
        bone_df.loc[keys, "head_L_minus_R_si_mm"].astype(float).where(bn_mask)
    )
    hip_l = bone_df.loc[keys, "hip_L_radius_mm"].astype(float)
    hip_r = bone_df.loc[keys, "hip_R_radius_mm"].astype(float)
    baseline_features["hip_mean_radius_mm"] = (0.5 * (hip_l + hip_r)).where(bn_mask)
    baseline_features["hip_radius_diff_mm"] = (hip_l - hip_r).where(bn_mask)
    baseline_features["bone_available"] = bn_mask.astype(float)

    return {
        "cohort_name": "固定272例前列腺碳离子放疗队列",
        "keys": keys,
        "sequences": sequences,
        "dates": dates_map,
        "counts": counts,
        "fixed_unique_reference": qc_series.astype(bool).to_dict(),
        "strict_NORMAL": strict_normal,
        "baseline_features": baseline_features,
        "splits": splits,
        "calendar_purged": cal_purged,
        "input_hashes": {str(p): h for p, h in input_hashes.items()},
        "dicom_spot_checks": dicom_checks,
        "excluded_dose20_overlap": 0,
        "is_synthetic": False,
    }


def generate_synthetic_cohort(
    n_patients: int = 120,
    shock_prob: float = 0.06,
    shock_gamma: float = 9.0,
    seed: int = 20261122,
    plane_decoupled: bool = True,
    heterogeneous_sd: bool = True,
    nugget_lambda: float = 1.0,
    feature_signal_strength: float = 0.0,
) -> dict[str, Any]:
    """Generate a synthetic prostate 3-axis cohort matching the 272-cohort schema + baseline features."""
    rng = np.random.default_rng(seed)
    between = np.array([[22.0, 1.2, 3.8], [1.2, 7.0, 4.5], [3.8, 4.5, 19.0]], dtype=float)
    within = np.array([[30.0, 0.4, 1.0], [0.4, 7.2, 4.0], [1.0, 4.0, 12.5]], dtype=float)
    rho = 0.18
    alpha = np.array([-1.3, -0.5, -0.1], dtype=float)
    slope = np.array([-0.01, 0.03, -0.025], dtype=float)

    keys = [f"SYN{i + 1:04d}" for i in range(n_patients)]
    counts = {k: (12 if i < max(12, n_patients // 9) else 16) for i, k in enumerate(keys)}
    sequences: dict[str, np.ndarray] = {}
    dates_map: dict[str, list[str]] = {}
    fixed_ref = {k: (i % 7 != 0) for i, k in enumerate(keys)}
    strict_norm = {k: (i % 10 != 0) for i, k in enumerate(keys)}

    # Synthetic clinical + PlanCT body/fat + bilateral bone features (matching real missingness rates)
    age = rng.normal(71.0, 6.5, size=n_patients)
    height = rng.normal(170.0, 5.5, size=n_patients)
    weight = rng.normal(70.0, 9.0, size=n_patients)
    bmi = weight / np.square(height / 100.0)
    sbp = rng.normal(134.0, 14.0, size=n_patients)
    dbp = rng.normal(79.0, 9.0, size=n_patients)
    sbp[0] = np.nan
    dbp[0] = np.nan
    diabetes = (rng.random(n_patients) < 0.17).astype(float)
    gout = (rng.random(n_patients) < 0.02).astype(float)

    bf_ok = rng.random(n_patients) < 0.91
    bf_ok[: max(10, n_patients // 4)] = True
    bn_ok = bf_ok & (rng.random(n_patients) < 0.55)
    bn_ok[: max(8, n_patients // 6)] = True

    body_lr = np.where(bf_ok, 340.0 + 4.5 * (bmi - 24.0) + rng.normal(0, 15.0, n_patients), np.nan)
    body_ap = np.where(bf_ok, 210.0 + 3.8 * (bmi - 24.0) + rng.normal(0, 12.0, n_patients), np.nan)
    lat_soft = np.where(bf_ok, 42.0 + 1.5 * (bmi - 24.0) + rng.normal(0, 6.0, n_patients), np.nan)
    tgt_fat = np.where(bf_ok, np.clip(28.0 + 1.2 * (bmi - 24.0) + rng.normal(0, 5.0, n_patients), 5.0, 60.0), np.nan)
    lat_fat = np.where(bf_ok, np.clip(45.0 + 1.5 * (bmi - 24.0) + rng.normal(0, 7.0, n_patients), 5.0, 80.0), np.nan)

    head_dist = np.where(bn_ok, 178.0 + rng.normal(0, 8.0, n_patients), np.nan)
    head_ap = np.where(bn_ok, rng.normal(0, 3.0, n_patients), np.nan)
    head_si = np.where(bn_ok, rng.normal(0, 2.5, n_patients), np.nan)
    hip_rad = np.where(bn_ok, 24.0 + rng.normal(0, 1.5, n_patients), np.nan)
    hip_rdiff = np.where(bn_ok, rng.normal(0, 0.8, n_patients), np.nan)

    baseline_features = pd.DataFrame(
        {
            "age_yr": age,
            "height_cm": height,
            "weight_kg": weight,
            "bmi_kg_m2": bmi,
            "sbp_mmhg": sbp,
            "dbp_mmhg": dbp,
            "diabetes_bin": diabetes,
            "gout_bin": gout,
            "body_lr_mm": body_lr,
            "body_ap_mm": body_ap,
            "lateral_soft_tissue_thickness_mm": lat_soft,
            "target_level_fat_percent": tgt_fat,
            "lateral_soft_tissue_fat_percent": lat_fat,
            "body_fat_available": bf_ok.astype(float),
            "head_center_distance_mm": head_dist,
            "head_L_minus_R_ap_mm": head_ap,
            "head_L_minus_R_si_mm": head_si,
            "hip_mean_radius_mm": hip_rad,
            "hip_radius_diff_mm": hip_rdiff,
            "bone_available": bn_ok.astype(float),
        },
        index=pd.Index(keys, name="research_key"),
    )

    chol_b = np.linalg.cholesky(between)
    # Build temporal correlation for max 16 days
    t_max = 16
    idx = np.arange(t_max)
    corr_t = nugget_lambda * np.power(rho, np.abs(idx[:, None] - idx)) + (1.0 - nugget_lambda) * np.eye(t_max)
    chol_t = np.linalg.cholesky(corr_t)
    chol_w = np.linalg.cholesky(within)
    chol_lv = np.linalg.cholesky(within[1:, 1:])

    bmi_z = (bmi - np.mean(bmi)) / np.std(bmi)
    bone_z = np.where(bn_ok, (head_ap - np.nanmean(head_ap)) / np.nanstd(head_ap), 0.0)

    for i, key in enumerate(keys):
        t_len = counts[key]
        b_i = chol_b @ rng.standard_normal(DIMENSION)
        if feature_signal_strength > 0.0:
            b_i[0] += feature_signal_strength * 2.5 * bmi_z[i]
            b_i[2] += feature_signal_strength * 2.5 * bone_z[i]
        # Optional patient-level variance heterogeneity (inverse-gamma scale)
        if heterogeneous_sd:
            sd_scale = np.sqrt(1.0 / rng.gamma(shape=3.0, scale=1.0 / 3.0, size=DIMENSION))
        else:
            sd_scale = np.ones(DIMENSION, dtype=float)
        if feature_signal_strength > 0.0:
            sd_scale = sd_scale * np.exp(np.clip(0.35 * feature_signal_strength * bmi_z[i], -0.8, 0.8))
        z_noise = rng.standard_normal((t_len, DIMENSION))
        e_i = (chol_t[:t_len, :t_len] @ z_noise @ chol_w.T) * sd_scale[None, :]

        # Add transient shocks
        if shock_prob > 0.0:
            shock_sd_factor = np.sqrt(shock_gamma - 1.0)
            if plane_decoupled:
                z_lat = rng.random(t_len) < shock_prob
                z_lv = rng.random(t_len) < shock_prob
                if z_lat.any():
                    e_i[z_lat, 0] += shock_sd_factor * np.sqrt(within[0, 0]) * rng.standard_normal(int(z_lat.sum()))
                if z_lv.any():
                    e_i[z_lv, 1:] += (
                        shock_sd_factor * (rng.standard_normal((int(z_lv.sum()), 2)) @ chol_lv.T)
                    )
            else:
                z_all = rng.random(t_len) < shock_prob
                if z_all.any():
                    e_i[z_all] += shock_sd_factor * (rng.standard_normal((int(z_all.sum()), DIMENSION)) @ chol_w.T)

        days = np.arange(1, t_len + 1, dtype=float) - float(REFERENCE_RECORD)
        y_i = alpha[None, :] + days[:, None] * slope[None, :] + b_i[None, :] + e_i
        sequences[key] = y_i
        dates_map[key] = [f"2023-{(i % 12) + 1:02d}-{d + 1:02d}" for d in range(t_len)]

    # Split: 5 patient folds + calendar-forward (75% train, 20% test, 5% purged)
    n_train = int(round(0.75 * n_patients))
    n_purged = max(2, int(round(0.05 * n_patients)))
    cal_train = keys[:n_train]
    cal_purged = keys[n_train : n_train + n_purged]
    cal_test = keys[n_train + n_purged :]

    splits: dict[str, tuple[list[str], list[str]]] = {"calendar_forward": (cal_train, cal_test)}
    perm = rng.permutation(n_patients)
    fold_bins = np.array_split(perm, 5)
    for f_idx, test_pos in enumerate(fold_bins, 1):
        test_set = {keys[int(p)] for p in test_pos}
        splits[f"patient_fold{f_idx}"] = (
            [k for k in keys if k not in test_set],
            [k for k in keys if k in test_set],
        )

    return {
        "cohort_name": "合成验证队列",
        "keys": keys,
        "sequences": sequences,
        "dates": dates_map,
        "counts": counts,
        "fixed_unique_reference": fixed_ref,
        "strict_NORMAL": strict_norm,
        "baseline_features": baseline_features,
        "splits": splits,
        "calendar_purged": cal_purged,
        "input_hashes": {},
        "dicom_spot_checks": [],
        "excluded_dose20_overlap": 0,
        "is_synthetic": True,
        "synthetic_truth": {
            "n_patients": n_patients,
            "shock_prob": shock_prob,
            "shock_gamma": shock_gamma,
            "plane_decoupled": plane_decoupled,
            "heterogeneous_sd": heterogeneous_sd,
            "nugget_lambda": nugget_lambda,
            "feature_signal_strength": feature_signal_strength,
            "seed": seed,
        },
    }


def _bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        val = float(arr[0])
        return val, val, val
    draw = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[draw].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return float(arr.mean()), float(lo), float(hi)


def summarize_primary(
    pred_df: pd.DataFrame,
    seed: int,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute primary performance summary, paired patient bootstrap diffs, and disentanglement table."""
    rng = np.random.default_rng(seed)
    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    subset_defs = [
        ("全部", lambda d: np.ones(len(d), dtype=bool)),
        ("早期高度不一致(三轴)", lambda d: d["早期高度不一致_三轴"].to_numpy(bool)),
        ("早期一致", lambda d: ~d["早期高度不一致_三轴"].to_numpy(bool)),
        ("早期Lat不一致", lambda d: d["早期不一致_Lat"].to_numpy(bool)),
        ("早期矢状面不一致", lambda d: d["早期不一致_矢状面"].to_numpy(bool)),
        ("共同唯一参考CT", lambda d: d["共同唯一参考CT"].to_numpy(bool)),
        ("严格NORMAL", lambda d: d["严格NORMAL"].to_numpy(bool)),
        ("12候选日", lambda d: d["候选日期数"].eq(12).to_numpy(bool)),
        ("16候选日", lambda d: d["候选日期数"].eq(16).to_numpy(bool)),
    ]

    for validation, vpart in pred_df.groupby("验证", sort=False):
        by_method = {
            m: frame.set_index(["研究编号", "方向"], verify_integrity=True).sort_index()
            for m, frame in vpart.groupby("模型", sort=False)
        }
        ref = by_method["Gaussian_RI_AR1"]
        for m_name, frame in by_method.items():
            require(frame.index.equals(ref.index), f"Patient-axis mismatch for {m_name} in {validation}")
            require(
                np.allclose(frame["后续实测代理_mm"].to_numpy(float), ref["后续实测代理_mm"].to_numpy(float), atol=1e-12),
                f"Detrended observation proxy mismatch for {m_name} in {validation}",
            )

        for sub_name, mask_fn in subset_defs:
            sub_mask = mask_fn(ref)
            n_sub_patients = int(sub_mask.sum()) // DIMENSION
            if n_sub_patients == 0:
                continue

            for m_name in ALL_METHODS:
                if m_name not in by_method:
                    continue
                data = by_method[m_name].iloc[sub_mask]
                has_interval = m_name != "Mean4_Detrended"
                axis_mae = data.groupby(level="方向")["持续偏移代理绝对误差_mm"].mean()
                proxy_vals = data["后续实测代理_mm"].to_numpy(float)
                if has_interval:
                    lo = data["后续预测下限95_mm"].to_numpy(float)
                    hi = data["后续预测上限95_mm"].to_numpy(float)
                    cov95 = float(np.mean((lo <= proxy_vals) & (proxy_vals <= hi)))
                    width95 = float(np.mean(hi - lo))
                    iscore = float(np.mean(interval_score(lo, hi, proxy_vals, alpha=0.05)))
                    proxy_mae = float(np.mean(np.abs(proxy_vals - data["后续均值预测_mm"].to_numpy(float))))
                    lat_width95 = float(
                        np.mean(data["潜在持续偏移上限95_mm"].to_numpy(float) - data["潜在持续偏移下限95_mm"].to_numpy(float))
                    )
                else:
                    cov95 = width95 = iscore = proxy_mae = lat_width95 = float("nan")

                summary_rows.append(
                    {
                        "验证": validation,
                        "组别": sub_name,
                        "模型": m_name,
                        "患者数": n_sub_patients,
                        "三轴平均代理MAE_mm": float(data["持续偏移代理绝对误差_mm"].mean()),
                        "Lat_MAE_mm": float(axis_mae["Lat"]),
                        "Long_MAE_mm": float(axis_mae["Long"]),
                        "Vert_MAE_mm": float(axis_mae["Vert"]),
                        "后续均值预测MAE_mm": proxy_mae,
                        "后续均值95覆盖率": cov95,
                        "后续均值95区间均宽_mm": width95,
                        "后续均值95区间评分_mm": iscore,
                        "潜在持续偏移95区间均宽_mm": lat_width95,
                    }
                )

            # Paired patient bootstrap relative to Gaussian_RI_AR1
            ref_sub = ref.iloc[sub_mask]
            ref_err_mat = ref_sub["持续偏移代理绝对误差_mm"].unstack().reindex(columns=list(AXES))
            ref_iscore_mat = ref_sub["后续均值95区间评分_mm"].unstack().reindex(columns=list(AXES))
            ref_cov_mat = ref_sub["后续均值95覆盖标记"].unstack().reindex(columns=list(AXES))
            draw = rng.integers(0, len(ref_err_mat), size=(n_boot, len(ref_err_mat)))

            for m_name in ALL_METHODS:
                if m_name == "Gaussian_RI_AR1" or m_name not in by_method:
                    continue
                m_sub = by_method[m_name].iloc[sub_mask]
                m_err_mat = m_sub["持续偏移代理绝对误差_mm"].unstack().reindex(columns=list(AXES))
                diff_err = m_err_mat - ref_err_mat
                diff_err["三轴平均"] = diff_err.mean(axis=1)

                for axis_label in (*AXES, "三轴平均"):
                    delta = diff_err[axis_label].to_numpy(float)
                    est = float(delta.mean())
                    if len(delta) == 1:
                        lo, hi = est, est
                    else:
                        boot = delta[draw].mean(axis=1)
                        lo, hi = (float(q) for q in np.quantile(boot, (0.025, 0.975)))
                    paired_rows.append(
                        {
                            "验证": validation,
                            "组别": sub_name,
                            "模型": m_name,
                            "对照": "Gaussian_RI_AR1",
                            "指标": "代理MAE差_mm",
                            "方向": axis_label,
                            "患者数": len(delta),
                            "配对差值": est,
                            "区间下限95": lo,
                            "区间上限95": hi,
                        }
                    )

                if m_name != "Mean4_Detrended":
                    m_iscore_mat = m_sub["后续均值95区间评分_mm"].unstack().reindex(columns=list(AXES))
                    m_cov_mat = m_sub["后续均值95覆盖标记"].unstack().reindex(columns=list(AXES))
                    for metric_name, mat_m, mat_r in (
                        ("后续均值95区间评分差_mm", m_iscore_mat, ref_iscore_mat),
                        ("后续均值95覆盖率差", m_cov_mat, ref_cov_mat),
                    ):
                        delta = (mat_m - mat_r).mean(axis=1).to_numpy(float)
                        est = float(delta.mean())
                        if len(delta) == 1:
                            lo, hi = est, est
                        else:
                            boot = delta[draw].mean(axis=1)
                            lo, hi = (float(q) for q in np.quantile(boot, (0.025, 0.975)))
                        paired_rows.append(
                            {
                                "验证": validation,
                                "组别": sub_name,
                                "模型": m_name,
                                "对照": "Gaussian_RI_AR1",
                                "指标": metric_name,
                                "方向": "三轴平均",
                                "患者数": len(delta),
                                "配对差值": est,
                                "区间下限95": lo,
                                "区间上限95": hi,
                            }
                        )

    summary_df = pd.DataFrame(summary_rows)
    paired_df = pd.DataFrame(paired_rows)

    # Focused disentanglement view on subset == "全部"
    disentangle_models = [
        "Gaussian_RI_AR1",
        "Gaussian_Nugget_AR1",
        "VSOM_Anchor_Shared",
        "VSOM_Anchor_Plane",
        "Diag_OldRobust_CorrOnly_p010",
        "Diag_OldRobust_p010",
    ]
    role_map = {
        "Gaussian_RI_AR1": "现行基准（纯AR1高斯，无异常降权）",
        "Gaussian_Nugget_AR1": "机制B单独检验（REML白噪声块金+AR1，无异常降权）",
        "VSOM_Anchor_Shared": "机制A单独检验-三轴共用（普通日零扭曲k=1，16态异常降权）",
        "VSOM_Anchor_Plane": "主挑战者：机制A-平面解耦（普通日零扭曲k=1，侧向/矢状面256态）",
        "Diag_OldRobust_CorrOnly_p010": "旧稳健拆解-纯相关衰减部分（p=0.10边际协方差匹配高斯，无降权）",
        "Diag_OldRobust_p010": "旧稳健复现（p=0.10，相关衰减+普通日方差缩水+三轴共用降权混杂）",
    }
    dis_df = summary_df[summary_df["组别"].eq("全部") & summary_df["模型"].isin(disentangle_models)].copy()
    dis_df["机制定位"] = dis_df["模型"].map(role_map)
    delta_mae = paired_df[
        paired_df["组别"].eq("全部") & paired_df["指标"].eq("代理MAE差_mm") & paired_df["方向"].eq("三轴平均")
    ][["验证", "模型", "配对差值", "区间下限95", "区间上限95"]].rename(
        columns={"配对差值": "相对高斯MAE差_mm", "区间下限95": "MAE差下限95_mm", "区间上限95": "MAE差上限95_mm"}
    )
    dis_df = dis_df.merge(delta_mae, on=["验证", "模型"], how="left")
    return summary_df, paired_df, dis_df


def summarize_multimodal_ml(
    ml_pred_df: pd.DataFrame,
    stat_pred_df: pd.DataFrame,
    seed: int,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize tiered multimodal ML models (clinical + body/fat + bone) across fair QC scopes."""
    rng = np.random.default_rng(seed + 303)
    ref_stat = stat_pred_df[stat_pred_df["模型"].isin(["Gaussian_RI_AR1", "VSOM_Anchor_Plane"])].copy()
    # Align availability columns onto reference statistical rows
    avail_cols = ["验证", "研究编号", "体廓与脂肪可用", "体廓脂肪骨性全可用"]
    avail_map = ml_pred_df[avail_cols].drop_duplicates(subset=["验证", "研究编号"])
    ref_stat = ref_stat.merge(avail_map, on=["验证", "研究编号"], how="inner")

    common_cols = [
        "验证",
        "划分",
        "研究编号",
        "方向",
        "模型",
        "体廓与脂肪可用",
        "体廓脂肪骨性全可用",
        "潜在持续偏移_mm",
        "后续实测代理_mm",
        "持续偏移代理绝对误差_mm",
        "后续均值预测_mm",
        "后续预测下限95_mm",
        "后续预测上限95_mm",
        "后续均值95覆盖标记",
        "后续均值95区间评分_mm",
    ]
    combined = pd.concat([ref_stat[common_cols], ml_pred_df[common_cols]], ignore_index=True)

    scopes = (
        ("全部队列", lambda d: np.ones(len(d), dtype=bool)),
        ("体廓与脂肪可用", lambda d: d["体廓与脂肪可用"].to_numpy(bool)),
        ("体廓脂肪骨性全可用", lambda d: d["体廓脂肪骨性全可用"].to_numpy(bool)),
    )
    method_order = ("Gaussian_RI_AR1", "VSOM_Anchor_Plane", *ML_PRIMARY_METHODS)

    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for validation, vpart in combined.groupby("验证", sort=False):
        by_method = {
            m: frame.set_index(["研究编号", "方向"], verify_integrity=True).sort_index()
            for m, frame in vpart.groupby("模型", sort=False)
        }
        ref_g = by_method["Gaussian_RI_AR1"]
        for m_name, frame in by_method.items():
            require(frame.index.equals(ref_g.index), f"Multimodal index mismatch: {m_name}")
            require(
                np.allclose(frame["后续实测代理_mm"].to_numpy(float), ref_g["后续实测代理_mm"].to_numpy(float), atol=1e-12),
                f"Multimodal proxy mismatch: {m_name}",
            )

        for scope_name, mask_fn in scopes:
            sub_mask = mask_fn(ref_g)
            n_pat = int(sub_mask.sum()) // DIMENSION
            if n_pat == 0:
                continue

            for m_name in method_order:
                if m_name not in by_method:
                    continue
                data = by_method[m_name].iloc[sub_mask]
                axis_mae = data.groupby(level="方向")["持续偏移代理绝对误差_mm"].mean()
                lo = data["后续预测下限95_mm"].to_numpy(float)
                hi = data["后续预测上限95_mm"].to_numpy(float)
                proxy = data["后续实测代理_mm"].to_numpy(float)
                summary_rows.append(
                    {
                        "验证": validation,
                        "范围": scope_name,
                        "模型": m_name,
                        "患者数": n_pat,
                        "三轴平均代理MAE_mm": float(data["持续偏移代理绝对误差_mm"].mean()),
                        "Lat_MAE_mm": float(axis_mae["Lat"]),
                        "Long_MAE_mm": float(axis_mae["Long"]),
                        "Vert_MAE_mm": float(axis_mae["Vert"]),
                        "后续均值95覆盖率": float(np.mean((lo <= proxy) & (proxy <= hi))),
                        "后续均值95区间均宽_mm": float(np.mean(hi - lo)),
                        "后续均值95区间评分_mm": float(np.mean(interval_score(lo, hi, proxy, alpha=0.05))),
                    }
                )

            ref_g_mat = ref_g.iloc[sub_mask]["持续偏移代理绝对误差_mm"].unstack().reindex(columns=list(AXES))
            draw = rng.integers(0, len(ref_g_mat), size=(n_boot, len(ref_g_mat)))

            # Paired comparisons: (a) each ML vs Gaussian_RI_AR1; (b) tiered feature blocks vs ML_Huber_XrayOnly
            pair_defs = [(m, "Gaussian_RI_AR1") for m in ML_PRIMARY_METHODS] + [
                ("ML_Huber_Clin", "ML_Huber_XrayOnly"),
                ("ML_Huber_Clin_BodyFat", "ML_Huber_XrayOnly"),
                ("ML_Huber_All_Bone", "ML_Huber_XrayOnly"),
                ("ML_Huber_All_Bone", "ML_Huber_Clin_BodyFat"),
                ("ML_MLP_All_Bone", "ML_Huber_XrayOnly"),
            ]
            for left, right in pair_defs:
                if left not in by_method or right not in by_method:
                    continue
                l_mat = by_method[left].iloc[sub_mask]["持续偏移代理绝对误差_mm"].unstack().reindex(columns=list(AXES))
                r_mat = by_method[right].iloc[sub_mask]["持续偏移代理绝对误差_mm"].unstack().reindex(columns=list(AXES))
                diff = l_mat - r_mat
                diff["三轴平均"] = diff.mean(axis=1)
                for axis_label in (*AXES, "三轴平均"):
                    delta = diff[axis_label].to_numpy(float)
                    est = float(delta.mean())
                    if len(delta) == 1:
                        lo_ci, hi_ci = est, est
                    else:
                        boot = delta[draw].mean(axis=1)
                        lo_ci, hi_ci = (float(q) for q in np.quantile(boot, (0.025, 0.975)))
                    paired_rows.append(
                        {
                            "验证": validation,
                            "范围": scope_name,
                            "模型": left,
                            "对照": right,
                            "方向": axis_label,
                            "患者数": len(delta),
                            "配对MAE差_mm": est,
                            "区间下限95_mm": lo_ci,
                            "区间上限95_mm": hi_ci,
                        }
                    )

    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows)


def summarize_secondary_sd(
    sd_df: pd.DataFrame,
    seed: int,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize individualized random fluctuation SD secondary endpoint (statistical + multimodal ML)."""
    rng = np.random.default_rng(seed + 101)
    summary_rows = []
    paired_rows = []

    for validation, vpart in sd_df.groupby("验证", sort=False):
        by_method = {
            m: frame.set_index(["研究编号", "方向"], verify_integrity=True).sort_index()
            for m, frame in vpart.groupby("模型", sort=False)
        }
        for m_name, data in by_method.items():
            obs = data["后续实测SD_mm"].to_numpy(float)
            pred = data["预测后续SD_mm"].to_numpy(float)
            abs_err = np.abs(pred - obs)
            log_abs_err = np.abs(np.log(np.maximum(pred, 1e-6)) - np.log(np.maximum(obs, 1e-6)))
            axis_mae = data.groupby(level="方向")["SD绝对误差_mm"].mean()
            spearman_r = {}
            for ax in AXES:
                sub = data.xs(ax, level="方向")
                if sub["预测后续SD_mm"].nunique() <= 1 or sub["后续实测SD_mm"].nunique() <= 1:
                    spearman_r[ax] = float("nan")
                else:
                    spearman_r[ax] = float(spearmanr(sub["预测后续SD_mm"], sub["后续实测SD_mm"]).statistic)
            summary_rows.append(
                {
                    "验证": validation,
                    "模型": m_name,
                    "患者数": len(data) // DIMENSION,
                    "三轴平均SD_MAE_mm": float(abs_err.mean()),
                    "Lat_SD_MAE_mm": float(axis_mae["Lat"]),
                    "Long_SD_MAE_mm": float(axis_mae["Long"]),
                    "Vert_SD_MAE_mm": float(axis_mae["Vert"]),
                    "平均logSD绝对误差": float(log_abs_err.mean()),
                    "Lat_Spearman_r": spearman_r["Lat"],
                    "Long_Spearman_r": spearman_r["Long"],
                    "Vert_Spearman_r": spearman_r["Vert"],
                }
            )

        ref = by_method["Pooled_Train_SD"]
        ref_mat = ref["SD绝对误差_mm"].unstack().reindex(columns=list(AXES))
        draw = rng.integers(0, len(ref_mat), size=(n_boot, len(ref_mat)))

        sd_pair_defs = [(m, "Pooled_Train_SD") for m in ("Raw_F4_SD", "EB_Shrunk_SD", *ML_SD_METHODS)] + [
            ("ML_SD_Ridge_All_Bone", "ML_SD_Ridge_XrayOnly"),
            ("ML_SD_MLP_All_Bone", "ML_SD_MLP_XrayOnly"),
            ("ML_SD_Ridge_All_Bone", "EB_Shrunk_SD"),
            ("ML_SD_MLP_All_Bone", "EB_Shrunk_SD"),
        ]
        for left, right in sd_pair_defs:
            if left not in by_method or right not in by_method:
                continue
            l_mat = by_method[left]["SD绝对误差_mm"].unstack().reindex(columns=list(AXES))
            r_mat = by_method[right]["SD绝对误差_mm"].unstack().reindex(columns=list(AXES))
            diff = l_mat - r_mat
            diff["三轴平均"] = diff.mean(axis=1)
            for axis_label in (*AXES, "三轴平均"):
                delta = diff[axis_label].to_numpy(float)
                est = float(delta.mean())
                boot = delta[draw].mean(axis=1)
                lo, hi = (float(q) for q in np.quantile(boot, (0.025, 0.975)))
                paired_rows.append(
                    {
                        "验证": validation,
                        "模型": left,
                        "对照": right,
                        "方向": axis_label,
                        "患者数": len(delta),
                        "配对SD_MAE差_mm": est,
                        "区间下限95_mm": lo,
                        "区间上限95_mm": hi,
                    }
                )

    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows)


def evaluate_window_exploration(
    cohort: dict[str, Any],
    fold_models: dict[str, dict[str, Any]],
    seed: int,
    n_boot: int,
) -> pd.DataFrame:
    """Exploratory F4 / F5 / F6 updating on common window F7-12 + waiting-cost simulation."""
    rng = np.random.default_rng(seed + 202)
    sequences = cohort["sequences"]
    splits = cohort["splits"]

    patient_rows = []
    for split_name, (_, test_keys) in splits.items():
        validation = "日历留出" if split_name == "calendar_forward" else "患者五折"
        g_model = fold_models[split_name]["Gaussian_RI_AR1"]
        vsom_choice = fold_models[split_name]["VSOM_Anchor_Plane_selection"]
        slope = np.asarray(g_model["beta"], dtype=float)[DIMENSION:]
        alpha = np.asarray(g_model["beta"], dtype=float)[:DIMENSION]
        test_y = np.stack([sequences[k][:TRAIN_LENGTH] for k in test_keys])
        proxy_f7_12 = detrend_window_mean(test_y, slope, start_record=7, end_record=12)
        days_1_12 = np.arange(1, 13, dtype=float) - float(REFERENCE_RECORD)
        pop_traj = alpha[None, :] + days_1_12[:, None] * slope[None, :]  # (12, 3)

        for n_hist in (4, 5, 6):
            for model_label, mode, prob, gamma in (
                ("Gaussian_RI_AR1", "gaussian", 0.0, 4.0),
                (
                    "VSOM_Anchor_Plane",
                    "gaussian" if vsom_choice["selected_shock_prob"] == 0.0 else "plane_anchor",
                    vsom_choice["selected_shock_prob"],
                    vsom_choice["selected_gamma"],
                ),
            ):
                predictor = VSOMPredictor(
                    g_model,
                    mode=mode,
                    shock_prob=prob,
                    gamma=gamma,
                    history_records=n_hist,
                    target_start=7,
                    target_end=12,
                    reference_slope=slope,
                )
                out = predictor.predict(test_y[:, :n_hist], intervals=True)
                s_hat = out["persistent_mean_mm"]  # (N, 3)
                mae_f7_12 = np.abs(s_hat - proxy_f7_12).mean(axis=1)
                iscore_f7_12 = interval_score(
                    out["proxy_lower95_mm"], out["proxy_upper95_mm"], proxy_f7_12, alpha=0.05
                ).mean(axis=1)
                cov_f7_12 = (
                    (out["proxy_lower95_mm"] <= proxy_f7_12) & (proxy_f7_12 <= out["proxy_upper95_mm"])
                ).mean(axis=1)

                # Waiting-included F1-12 cumulative error simulation:
                # fractions 1..N use population trajectory; N+1..12 use s_hat + slope*(t-4)
                sim_pred = np.broadcast_to(pop_traj[None, :, :], test_y.shape).copy()
                sim_pred[:, n_hist:, :] = (
                    s_hat[:, None, :] + days_1_12[None, n_hist:, None] * slope[None, None, :]
                )
                sim_mse = np.square(test_y - sim_pred).mean(axis=(1, 2))
                sim_mae = np.abs(test_y - sim_pred).mean(axis=(1, 2))

                for i, key in enumerate(test_keys):
                    patient_rows.append(
                        {
                            "验证": validation,
                            "模型": model_label,
                            "输入窗口N": n_hist,
                            "研究编号": key,
                            "F7_12代理MAE_mm": float(mae_f7_12[i]),
                            "F7_12后续95覆盖": float(cov_f7_12[i]),
                            "F7_12后续95区间评分_mm": float(iscore_f7_12[i]),
                            "含等待F1_12模拟MSE_mm2": float(sim_mse[i]),
                            "含等待F1_12模拟MAE_mm": float(sim_mae[i]),
                        }
                    )

    df = pd.DataFrame(patient_rows)
    out_rows = []
    for (validation, model_label), part in df.groupby(["验证", "模型"], sort=False):
        piv_mae = part.pivot(index="研究编号", columns="输入窗口N", values="F7_12代理MAE_mm")
        piv_mse = part.pivot(index="研究编号", columns="输入窗口N", values="含等待F1_12模拟MSE_mm2")
        for n_hist in (4, 5, 6):
            sub = part[part["输入窗口N"].eq(n_hist)]
            if n_hist == 4:
                d_mae, d_mae_lo, d_mae_hi = 0.0, 0.0, 0.0
                d_mse, d_mse_lo, d_mse_hi = 0.0, 0.0, 0.0
            else:
                d_mae, d_mae_lo, d_mae_hi = _bootstrap_mean_ci(
                    (piv_mae[n_hist] - piv_mae[4]).to_numpy(float), rng, n_boot
                )
                d_mse, d_mse_lo, d_mse_hi = _bootstrap_mean_ci(
                    (piv_mse[n_hist] - piv_mse[4]).to_numpy(float), rng, n_boot
                )
            out_rows.append(
                {
                    "验证": validation,
                    "模型": model_label,
                    "输入窗口N": n_hist,
                    "患者数": len(sub),
                    "疗程12次剩余可干预占比": (12 - n_hist) / 12.0,
                    "疗程16次剩余可干预占比": (16 - n_hist) / 16.0,
                    "F7_12代理MAE_mm": float(sub["F7_12代理MAE_mm"].mean()),
                    "相对N4_F7_12_MAE差_mm": d_mae,
                    "MAE差下限95_mm": d_mae_lo,
                    "MAE差上限95_mm": d_mae_hi,
                    "F7_12后续95覆盖率": float(sub["F7_12后续95覆盖"].mean()),
                    "F7_12后续95区间评分_mm": float(sub["F7_12后续95区间评分_mm"].mean()),
                    "含等待F1_12模拟MSE_mm2": float(sub["含等待F1_12模拟MSE_mm2"].mean()),
                    "相对N4_模拟MSE差_mm2": d_mse,
                    "MSE差下限95_mm2": d_mse_lo,
                    "MSE差上限95_mm2": d_mse_hi,
                    "含等待F1_12模拟MAE_mm": float(sub["含等待F1_12模拟MAE_mm"].mean()),
                }
            )
    return pd.DataFrame(out_rows)


def evaluate_replacement_rule(
    summary_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    challenger: str = "VSOM_Anchor_Plane",
) -> dict[str, Any]:
    """Evaluate pre-specified decision rules for replacing Gaussian_RI_AR1."""
    def get_pair(validation: str, metric: str, axis: str = "三轴平均") -> pd.Series:
        rows = paired_df[
            paired_df["验证"].eq(validation)
            & paired_df["组别"].eq("全部")
            & paired_df["模型"].eq(challenger)
            & paired_df["指标"].eq(metric)
            & paired_df["方向"].eq(axis)
        ]
        require(len(rows) == 1, f"Missing paired row for {validation}/{metric}/{axis}")
        return rows.iloc[0]

    mae_5f = get_pair("患者五折", "代理MAE差_mm", "三轴平均")
    mae_cal = get_pair("日历留出", "代理MAE差_mm", "三轴平均")
    is_5f = get_pair("患者五折", "后续均值95区间评分差_mm", "三轴平均")
    is_cal = get_pair("日历留出", "后续均值95区间评分差_mm", "三轴平均")
    cov_5f = get_pair("患者五折", "后续均值95覆盖率差", "三轴平均")
    cov_cal = get_pair("日历留出", "后续均值95覆盖率差", "三轴平均")

    axis_5f_harm = {}
    for ax in AXES:
        row = get_pair("患者五折", "代理MAE差_mm", ax)
        axis_5f_harm[ax] = {
            "delta_mm": float(row["配对差值"]),
            "low95_mm": float(row["区间下限95"]),
            "high95_mm": float(row["区间上限95"]),
            "significant_harm": bool(row["区间下限95"] > 0.0),
        }

    checks = {
        "criterion_1_fivefold_mae_improved_and_ci_below_zero_and_min_effect": bool(
            mae_5f["配对差值"] <= -0.020 and mae_5f["区间上限95"] < 0.0
        ),
        "criterion_2_calendar_mae_same_direction_and_ci_guard": bool(
            mae_cal["配对差值"] < 0.0 and mae_cal["区间上限95"] <= 0.020
        ),
        "criterion_3_interval_score_non_inferior_both_splits": bool(
            (is_5f["区间下限95"] <= 0.0 and is_5f["配对差值"] <= 0.10)
            and (is_cal["区间下限95"] <= 0.0 and is_cal["配对差值"] <= 0.10)
        ),
        "criterion_4_coverage_drop_within_1p5_pct_both_splits": bool(
            cov_5f["配对差值"] >= -0.015 and cov_cal["配对差值"] >= -0.015
        ),
        "criterion_5_no_single_axis_significant_harm_fivefold": bool(
            not any(v["significant_harm"] for v in axis_5f_harm.values())
        ),
    }
    replace = all(checks.values())
    return {
        "challenger_model": challenger,
        "baseline_model": "Gaussian_RI_AR1",
        "replace_primary_model": bool(replace),
        "decision_text": (
            f"满足全部预定替换门槛，建议以 {challenger} 替换 Gaussian_RI_AR1 作为新主模型。"
            if replace
            else "未同时满足全部预定替换门槛，明确保留 Gaussian_RI_AR1 作为全队列默认主模型。"
        ),
        "checks": checks,
        "key_metrics": {
            "fivefold_mae_diff_mm": [float(mae_5f["配对差值"]), float(mae_5f["区间下限95"]), float(mae_5f["区间上限95"])],
            "calendar_mae_diff_mm": [float(mae_cal["配对差值"]), float(mae_cal["区间下限95"]), float(mae_cal["区间上限95"])],
            "fivefold_interval_score_diff_mm": [float(is_5f["配对差值"]), float(is_5f["区间下限95"]), float(is_5f["区间上限95"])],
            "calendar_interval_score_diff_mm": [float(is_cal["配对差值"]), float(is_cal["区间下限95"]), float(is_cal["区间上限95"])],
            "fivefold_coverage_diff": [float(cov_5f["配对差值"]), float(cov_5f["区间下限95"]), float(cov_5f["区间上限95"])],
            "calendar_coverage_diff": [float(cov_cal["配对差值"]), float(cov_cal["区间下限95"]), float(cov_cal["区间上限95"])],
            "fivefold_per_axis": axis_5f_harm,
        },
    }


def write_markdown_report(
    out_dir: Path,
    cohort: dict[str, Any],
    summary_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    dis_df: pd.DataFrame,
    sd_summary_df: pd.DataFrame,
    sd_paired_df: pd.DataFrame,
    window_df: pd.DataFrame | None,
    decision: dict[str, Any],
    ml_summary_df: pd.DataFrame | None = None,
    ml_paired_df: pd.DataFrame | None = None,
) -> None:
    """Write concise Chinese summary report with clear endpoint distinctions."""
    lines = [
        f"# {cohort['cohort_name']}：F4三轴持续偏移独立审查与建模结果",
        "",
        f"**预定规则判定**：{decision['decision_text']}",
        "",
        "## 一、概念口径说明",
        "- **潜在持续偏移**：患者在 F4 参考时点的三轴有符号持久偏移 $s_i = \\alpha + b_i$（骨性配准床移总校正量，单位 mm）；其 95% 模型区间反映模型估计不确定度，当前无独立真值核对覆盖率。",
        "- **后续实测代理**：F5–12 观测床移减去各自外层训练折 `Gaussian_RI_AR1` 共同线性趋势后的 8 次均值（同一外层折内对所有模型完全一致），包含有限分次随机波动。",
        "- **后续观测预测区间**：针对 F5–12 后续实测代理的 95% 边际预测区间，用于核对覆盖率、宽度及 Gneiting-Raftery 区间评分（越低越好）。",
        "- **次要终点（患者随机波动 SD）**：逐患者三轴分次间随机波动幅度 $\\sigma_{i,a}$，与持续偏移估计不确定度严格分列。",
        "",
        "## 二、主比较（F4输入 → F5–12去趋势观测代理，全部患者）",
        "",
        "| 验证 | 模型 | 人数 | 三轴MAE mm | Lat mm | Long mm | Vert mm | 后续均值95%覆盖 | 后续均宽 mm | 区间评分 mm | 潜在均宽 mm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    main_all = summary_df[summary_df["组别"].eq("全部") & summary_df["模型"].isin(PRIMARY_METHODS)]
    for r in main_all.itertuples(index=False):
        cov = f"{r.后续均值95覆盖率:.1%}" if np.isfinite(r.后续均值95覆盖率) else "—"
        wid = f"{r.后续均值95区间均宽_mm:.3f}" if np.isfinite(r.后续均值95区间均宽_mm) else "—"
        isc = f"{r.后续均值95区间评分_mm:.3f}" if np.isfinite(r.后续均值95区间评分_mm) else "—"
        lwid = f"{r.潜在持续偏移95区间均宽_mm:.3f}" if np.isfinite(r.潜在持续偏移95区间均宽_mm) else "—"
        lines.append(
            f"| {r.验证} | {r.模型} | {r.患者数} | {r.三轴平均代理MAE_mm:.3f} | {r.Lat_MAE_mm:.3f} | "
            f"{r.Long_MAE_mm:.3f} | {r.Vert_MAE_mm:.3f} | {cov} | {wid} | {isc} | {lwid} |"
        )

    lines += [
        "",
        "## 三、机制拆解（降低单次极端读数影响 vs 改变分次间相关结构）",
        "",
        "| 验证 | 模型 | 机制定位 | 三轴MAE mm | 相对高斯差及95%区间 mm | 后续95%覆盖 | 区间评分 mm |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in dis_df.itertuples(index=False):
        if pd.isna(r.相对高斯MAE差_mm):
            diff_str = "基准"
        else:
            diff_str = f"{r.相对高斯MAE差_mm:+.4f} [{r.MAE差下限95_mm:+.4f}, {r.MAE差上限95_mm:+.4f}]"
        lines.append(
            f"| {r.验证} | {r.模型} | {r.机制定位} | {r.三轴平均代理MAE_mm:.3f} | {diff_str} | "
            f"{r.后续均值95覆盖率:.1%} | {r.后续均值95区间评分_mm:.3f} |"
        )

    lines += [
        "",
        "## 四、主挑战者与原模型的亚组与逐轴配对比较（`VSOM_Anchor_Plane - Gaussian_RI_AR1`）",
        "",
        "| 验证 | 组别 | 方向 | 人数 | 配对MAE差及95%区间 mm |",
        "|---|---|---|---:|---:|",
    ]
    sub_pairs = paired_df[
        paired_df["模型"].eq("VSOM_Anchor_Plane")
        & paired_df["指标"].eq("代理MAE差_mm")
        & paired_df["组别"].isin(["全部", "早期高度不一致(三轴)", "早期一致", "早期Lat不一致", "早期矢状面不一致"])
    ]
    for r in sub_pairs.itertuples(index=False):
        lines.append(
            f"| {r.验证} | {r.组别} | {r.方向} | {r.患者数} | {r.配对差值:+.4f} [{r.区间下限95:+.4f}, {r.区间上限95:+.4f}] |"
        )

    lines += [
        "",
        "## 五、次要终点：逐患者三轴分次间随机波动 SD（F4 → F5–12实测SD代理）",
        "",
        "| 验证 | 模型 | 人数 | 三轴SD MAE mm | Lat mm | Long mm | Vert mm | 平均logSD误差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sd_summary_df.itertuples(index=False):
        lines.append(
            f"| {r.验证} | {r.模型} | {r.患者数} | {r.三轴平均SD_MAE_mm:.3f} | {r.Lat_SD_MAE_mm:.3f} | "
            f"{r.Long_SD_MAE_mm:.3f} | {r.Vert_SD_MAE_mm:.3f} | {r.平均logSD绝对误差:.3f} |"
        )
    lines += [
        "",
        "| 验证 | 模型 | 对照 | 方向 | 人数 | 配对SD MAE差及95%区间 mm |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in sd_paired_df[sd_paired_df["方向"].eq("三轴平均")].itertuples(index=False):
        lines.append(
            f"| {r.验证} | {r.模型} | {r.对照} | {r.方向} | {r.患者数} | "
            f"{r.配对SD_MAE差_mm:+.4f} [{r.区间下限95_mm:+.4f}, {r.区间上限95_mm:+.4f}] |"
        )

    if ml_summary_df is not None and not ml_summary_df.empty:
        lines += [
            "",
            "## 六、多模态特征增量与机器学习对照（临床基线 + 计划CT体廓/局部脂肪 + 骨性股骨头）",
            "",
            "ML 模型以 `Gaussian_RI_AR1` 折外预测为基线做残差学习（Huber 与 2 层 16→8 正则 MLP），在训练折内 4 折嵌套选择正则系数与残差收缩门控 $\\eta\\in\\{0,0.25,0.5,1\\}$，并采用训练折内折外残差保形分位数构造 F5–12 代理 95% 预测区间。下表展示全部队列及骨性全可用匹配子集结果：",
            "",
            "| 验证 | 范围 | 模型 | 人数 | 三轴MAE mm | Lat mm | Long mm | Vert mm | 后续95%覆盖 | 区间评分 mm |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        ml_view = ml_summary_df[ml_summary_df["范围"].isin(["全部队列", "体廓脂肪骨性全可用"])]
        for r in ml_view.itertuples(index=False):
            lines.append(
                f"| {r.验证} | {r.范围} | {r.模型} | {r.患者数} | {r.三轴平均代理MAE_mm:.3f} | {r.Lat_MAE_mm:.3f} | "
                f"{r.Long_MAE_mm:.3f} | {r.Vert_MAE_mm:.3f} | {r.后续均值95覆盖率:.1%} | {r.后续均值95区间评分_mm:.3f} |"
            )
        if ml_paired_df is not None and not ml_paired_df.empty:
            lines += [
                "",
                "| 验证 | 范围 | 模型 | 对照 | 人数 | 三轴配对MAE差及95%区间 mm |",
                "|---|---|---|---|---:|---:|",
            ]
            mp_view = ml_paired_df[
                ml_paired_df["方向"].eq("三轴平均")
                & ml_paired_df["范围"].isin(["全部队列", "体廓脂肪骨性全可用"])
                & ml_paired_df["对照"].isin(["Gaussian_RI_AR1", "ML_Huber_XrayOnly"])
            ]
            for r in mp_view.itertuples(index=False):
                lines.append(
                    f"| {r.验证} | {r.范围} | {r.模型} | {r.对照} | {r.患者数} | "
                    f"{r.配对MAE差_mm:+.4f} [{r.区间下限95_mm:+.4f}, {r.区间上限95_mm:+.4f}] |"
                )

    if window_df is not None and not window_df.empty:
        lines += [
            "",
            "## 七、探索性更新窗口比较（F4 / F5 / F6 → 共同窗口 F7–12 及推迟代价）",
            "",
            "| 验证 | 模型 | 窗口N | 12/16次剩余比例 | F7–12 MAE mm | 相对N4差值 mm | 含等待F1–12 MSE mm² | 相对N4 MSE差 mm² |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in window_df.itertuples(index=False):
            rem = f"{r.疗程12次剩余可干预占比:.1%}/{r.疗程16次剩余可干预占比:.1%}"
            lines.append(
                f"| {r.验证} | {r.模型} | N={r.输入窗口N} | {rem} | {r.F7_12代理MAE_mm:.3f} | "
                f"{r.相对N4_F7_12_MAE差_mm:+.3f} [{r.MAE差下限95_mm:+.3f}, {r.MAE差上限95_mm:+.3f}] | "
                f"{r.含等待F1_12模拟MSE_mm2:.3f} | "
                f"{r.相对N4_模拟MSE差_mm2:+.3f} [{r.MSE差下限95_mm2:+.3f}, {r.MSE差上限95_mm2:+.3f}] |"
            )

    lines += ["", "注：日历留出为同中心历史时间验证，并非外部多中心验证。结论仅限定于治疗位正交X线骨性配准有符号床移总校正量。", ""]
    (out_dir / "结果说明.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    cohort: dict[str, Any],
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP,
    n_inner_splits: int = 4,
    vsom_grid: tuple[tuple[float, float], ...] = DEFAULT_VSOM_GRID,
    explore_windows: bool = True,
    include_multimodal_ml: bool = True,
) -> dict[str, Any]:
    """Execute complete outer-split evaluation on a verified (real or synthetic) cohort."""
    sequences = cohort["sequences"]
    splits = cohort["splits"]
    counts = cohort["counts"]
    fixed_ref = cohort["fixed_unique_reference"]
    strict_norm = cohort["strict_NORMAL"]
    baseline_df: pd.DataFrame | None = cohort.get("baseline_features")
    run_ml = bool(include_multimodal_ml and baseline_df is not None)

    pred_rows: list[dict[str, Any]] = []
    ml_pred_rows: list[dict[str, Any]] = []
    sd_rows: list[dict[str, Any]] = []
    fold_records: dict[str, dict[str, Any]] = {}
    fold_summary_rows: list[dict[str, Any]] = []

    for split_idx, (split_name, (train_keys, test_keys)) in enumerate(splits.items()):
        require(set(train_keys).isdisjoint(test_keys), f"Train/test patient leakage in {split_name}")
        validation = "日历留出" if split_name == "calendar_forward" else "患者五折"

        train_y = np.stack([sequences[k][:TRAIN_LENGTH] for k in train_keys])
        test_y = np.stack([sequences[k][:TRAIN_LENGTH] for k in test_keys])

        # 1. Fit Gaussian RI-AR(1) baseline and Gaussian Nugget+AR(1) strictly on outer train F1-12
        g_model = fit_gaussian_reml(train_y, include_nugget=False)
        nug_model = fit_gaussian_reml(train_y, include_nugget=True, warm_start=g_model)
        ref_slope = np.asarray(g_model["beta"], dtype=float)[DIMENSION:]

        # 2. Inner 4-fold cross-fitting strictly inside outer train for VSOM hyperparameters (proper NLL)
        #    Shared inner REML fits guarantee identical inner folds for plane_anchor vs shared_anchor ablation.
        sel_both = select_vsom_hyperparams_multi(
            train_y,
            modes=("plane_anchor", "shared_anchor"),
            grid=vsom_grid,
            n_inner_splits=n_inner_splits,
            seed=seed + split_idx * 17,
        )
        plane_sel = sel_both["plane_anchor"]
        shared_sel = sel_both["shared_anchor"]

        # 3. Secondary endpoint: Smyth (2004) EB inverse-gamma SD model fitted strictly on outer train
        sd_model = IndividualizedSDModel(rho=g_model["rho"], slope=ref_slope)
        sd_params = sd_model.fit(train_y)

        fold_records[split_name] = {
            "validation": validation,
            "train_patients": len(train_keys),
            "test_patients": len(test_keys),
            "train_research_keys": train_keys,
            "test_research_keys": test_keys,
            "Gaussian_RI_AR1": g_model,
            "Gaussian_Nugget_AR1": nug_model,
            "VSOM_Anchor_Plane_selection": plane_sel,
            "VSOM_Anchor_Shared_selection": shared_sel,
            "IndividualizedSD": sd_params,
        }
        fold_summary_rows.append(
            {
                "划分": split_name,
                "验证": validation,
                "训练人数": len(train_keys),
                "测试人数": len(test_keys),
                "AR1_rho": g_model["rho"],
                "AR1_near_boundary": g_model["near_boundary"],
                "Nugget_rho": nug_model["rho"],
                "Nugget_lambda": nug_model["lambda_ar"],
                "Nugget_reml_gain": float(g_model["reml_objective"] - nug_model["reml_objective"]),
                "Plane_selected_p": plane_sel["selected_shock_prob"],
                "Plane_selected_gamma": plane_sel["selected_gamma"],
                "Plane_inner_boundary": plane_sel["inner_boundary_count"],
                "Shared_selected_p": shared_sel["selected_shock_prob"],
                "Shared_selected_gamma": shared_sel["selected_gamma"],
                "SD_d0_Lat": sd_params["d0_prior_df"][0],
                "SD_d0_Long": sd_params["d0_prior_df"][1],
                "SD_d0_Vert": sd_params["d0_prior_df"][2],
                "SD_F4weight_Lat": sd_params["f4_shrinkage_weight"][0],
                "SD_F4weight_Long": sd_params["f4_shrinkage_weight"][1],
                "SD_F4weight_Vert": sd_params["f4_shrinkage_weight"][2],
            }
        )

        # 4. Construct common detrended F5-12 observation proxy for all held-out patients
        history_f4 = test_y[:, :4, :]
        obs_proxy = detrend_window_mean(test_y, ref_slope, start_record=5, end_record=12)
        mean4_est = detrend_window_mean(history_f4, ref_slope, start_record=1, end_record=4)

        # 5. Predict all compared methods using ONLY held-out F1-4
        g_pred_obj = VSOMPredictor(g_model, mode="gaussian", reference_slope=ref_slope)
        early_diag = early_discrepancy_diagnostics(g_pred_obj, history_f4, alpha=0.01)

        predictors: dict[str, VSOMPredictor] = {
            "Gaussian_RI_AR1": g_pred_obj,
            "Gaussian_Nugget_AR1": VSOMPredictor(nug_model, mode="gaussian", reference_slope=ref_slope),
            "VSOM_Anchor_Plane": VSOMPredictor(
                g_model,
                mode="gaussian" if plane_sel["selected_shock_prob"] == 0.0 else "plane_anchor",
                shock_prob=plane_sel["selected_shock_prob"],
                gamma=plane_sel["selected_gamma"],
                reference_slope=ref_slope,
            ),
            "VSOM_Anchor_Shared": VSOMPredictor(
                g_model,
                mode="gaussian" if shared_sel["selected_shock_prob"] == 0.0 else "shared_anchor",
                shock_prob=shared_sel["selected_shock_prob"],
                gamma=shared_sel["selected_gamma"],
                reference_slope=ref_slope,
            ),
            "Diag_OldRobust_p010": VSOMPredictor(
                g_model, mode="old_scaled_shared", shock_prob=0.10, gamma=4.0, reference_slope=ref_slope
            ),
            "Diag_OldRobust_CorrOnly_p010": VSOMPredictor(
                g_model, mode="old_corr_only", shock_prob=0.10, gamma=4.0, reference_slope=ref_slope
            ),
        }

        outputs_by_method = {name: obj.predict(history_f4, intervals=True) for name, obj in predictors.items()}

        for i, key in enumerate(test_keys):
            ctx = {
                "验证": validation,
                "划分": split_name,
                "研究编号": key,
                "候选日期数": int(counts[key]),
                "共同唯一参考CT": bool(fixed_ref[key]),
                "严格NORMAL": bool(strict_norm[key]),
                "早期高度不一致_三轴": bool(early_diag["joint_flag"][i]),
                "早期不一致_Lat": bool(early_diag["lat_flag"][i]),
                "早期不一致_矢状面": bool(early_diag["lv_flag"][i]),
                "早期最大三轴马氏距离平方": float(early_diag["max_joint_d2"][i]),
            }
            for a, axis in enumerate(AXES):
                proxy_val = float(obs_proxy[i, a])
                # Mean4 NAL point baseline
                m4_val = float(mean4_est[i, a])
                pred_rows.append(
                    {
                        **ctx,
                        "方向": axis,
                        "模型": "Mean4_Detrended",
                        "潜在持续偏移_mm": m4_val,
                        "潜在持续偏移下限95_mm": float("nan"),
                        "潜在持续偏移上限95_mm": float("nan"),
                        "后续实测代理_mm": proxy_val,
                        "持续偏移代理绝对误差_mm": abs(m4_val - proxy_val),
                        "后续均值预测_mm": float("nan"),
                        "后续预测下限95_mm": float("nan"),
                        "后续预测上限95_mm": float("nan"),
                        "后续均值95覆盖标记": float("nan"),
                        "后续均值95区间评分_mm": float("nan"),
                        "最大单日异常后验概率": float("nan"),
                    }
                )
                for m_name, m_out in outputs_by_method.items():
                    s_val = float(m_out["persistent_mean_mm"][i, a])
                    s_lo = float(m_out["persistent_lower95_mm"][i, a])
                    s_hi = float(m_out["persistent_upper95_mm"][i, a])
                    p_val = float(m_out["proxy_mean_mm"][i, a])
                    p_lo = float(m_out["proxy_lower95_mm"][i, a])
                    p_hi = float(m_out["proxy_upper95_mm"][i, a])
                    cov_flag = float(p_lo <= proxy_val <= p_hi)
                    isc = float(interval_score(p_lo, p_hi, proxy_val, alpha=0.05))
                    max_shock = (
                        float(np.max(m_out["shock_prob_lat"][i]))
                        if a == 0
                        else float(np.max(m_out["shock_prob_lv"][i]))
                    )
                    pred_rows.append(
                        {
                            **ctx,
                            "方向": axis,
                            "模型": m_name,
                            "潜在持续偏移_mm": s_val,
                            "潜在持续偏移下限95_mm": s_lo,
                            "潜在持续偏移上限95_mm": s_hi,
                            "后续实测代理_mm": proxy_val,
                            "持续偏移代理绝对误差_mm": abs(s_val - proxy_val),
                            "后续均值预测_mm": p_val,
                            "后续预测下限95_mm": p_lo,
                            "后续预测上限95_mm": p_hi,
                            "后续均值95覆盖标记": cov_flag,
                            "后续均值95区间评分_mm": isc,
                            "最大单日异常后验概率": max_shock,
                        }
                    )

        # 6. Secondary endpoint: individualized random fluctuation SD on F5-12 observed SD proxy
        obs_sd_f5_12 = detrend_window_sd(test_y, ref_slope, start_record=5, end_record=12)
        sd_out = sd_model.predict(history_f4)

        ml_sd_preds: dict[str, np.ndarray] = {}
        if run_ml and baseline_df is not None:
            ml_prim_preds, ml_prim_diag = fit_predict_multimodal_primary_fold(
                train_keys=train_keys,
                test_keys=test_keys,
                train_y=train_y,
                test_y=test_y,
                baseline_df=baseline_df,
                outer_gauss_model=g_model,
                outer_ref_slope=ref_slope,
                seed=seed + split_idx * 23,
                n_inner_splits=n_inner_splits,
            )
            ml_sd_preds, ml_sd_diag = fit_predict_multimodal_sd_fold(
                train_keys=train_keys,
                test_keys=test_keys,
                train_y=train_y,
                test_y=test_y,
                baseline_df=baseline_df,
                outer_gauss_model=g_model,
                outer_ref_slope=ref_slope,
                seed=seed + split_idx * 29,
                n_inner_splits=n_inner_splits,
            )
            fold_records[split_name]["Multimodal_ML_Primary"] = ml_prim_diag
            fold_records[split_name]["Multimodal_ML_SD"] = ml_sd_diag

            for i, key in enumerate(test_keys):
                bf_ok_i = bool(baseline_df.loc[key, "body_fat_available"] >= 0.5)
                bn_ok_i = bool(baseline_df.loc[key, "bone_available"] >= 0.5)
                for a, axis in enumerate(AXES):
                    proxy_val = float(obs_proxy[i, a])
                    for m_name, m_out in ml_prim_preds.items():
                        s_val = float(m_out["persistent_mean_mm"][i, a])
                        p_val = float(m_out["proxy_mean_mm"][i, a])
                        p_lo = float(m_out["proxy_lower95_mm"][i, a])
                        p_hi = float(m_out["proxy_upper95_mm"][i, a])
                        ml_pred_rows.append(
                            {
                                "验证": validation,
                                "划分": split_name,
                                "研究编号": key,
                                "方向": axis,
                                "模型": m_name,
                                "体廓与脂肪可用": bf_ok_i,
                                "体廓脂肪骨性全可用": bn_ok_i,
                                "潜在持续偏移_mm": s_val,
                                "后续实测代理_mm": proxy_val,
                                "持续偏移代理绝对误差_mm": abs(s_val - proxy_val),
                                "后续均值预测_mm": p_val,
                                "后续预测下限95_mm": p_lo,
                                "后续预测上限95_mm": p_hi,
                                "后续均值95覆盖标记": float(p_lo <= proxy_val <= p_hi),
                                "后续均值95区间评分_mm": float(interval_score(p_lo, p_hi, proxy_val, alpha=0.05)),
                            }
                        )

        for i, key in enumerate(test_keys):
            for a, axis in enumerate(AXES):
                target_sd = float(obs_sd_f5_12[i, a])
                sd_items = [
                    ("Raw_F4_SD", float(sd_out["raw_f4_sd_mm"][i, a]), float("nan"), float("nan"), float("nan")),
                    ("Pooled_Train_SD", float(sd_out["pooled_future_sd_mm"][i, a]), float("nan"), float("nan"), float("nan")),
                    (
                        "EB_Shrunk_SD",
                        float(sd_out["eb_pred_future_sd_mm"][i, a]),
                        float(sd_out["eb_latent_process_sd_mm"][i, a]),
                        float(sd_out["eb_latent_sd_lower95_mm"][i, a]),
                        float(sd_out["eb_latent_sd_upper95_mm"][i, a]),
                    ),
                ]
                for ml_sd_name, ml_sd_arr in ml_sd_preds.items():
                    sd_items.append((ml_sd_name, float(ml_sd_arr[i, a]), float("nan"), float("nan"), float("nan")))
                for m_label, pred_val, lat_sd, lat_lo, lat_hi in sd_items:
                    sd_rows.append(
                        {
                            "验证": validation,
                            "划分": split_name,
                            "研究编号": key,
                            "方向": axis,
                            "模型": m_label,
                            "预测后续SD_mm": pred_val,
                            "后续实测SD_mm": target_sd,
                            "SD绝对误差_mm": abs(pred_val - target_sd),
                            "估计潜在过程SD_mm": lat_sd,
                            "潜在过程SD下限95_mm": lat_lo,
                            "潜在过程SD上限95_mm": lat_hi,
                        }
                    )

    pred_df = pd.DataFrame(pred_rows)
    sd_df = pd.DataFrame(sd_rows)
    fold_summary_df = pd.DataFrame(fold_summary_rows)

    summary_df, paired_df, dis_df = summarize_primary(pred_df, seed=seed, n_boot=n_boot)
    sd_summary_df, sd_paired_df = summarize_secondary_sd(sd_df, seed=seed, n_boot=n_boot)
    ml_pred_df = pd.DataFrame(ml_pred_rows) if ml_pred_rows else None
    if ml_pred_df is not None and not ml_pred_df.empty:
        ml_summary_df, ml_paired_df = summarize_multimodal_ml(ml_pred_df, pred_df, seed=seed, n_boot=n_boot)
    else:
        ml_summary_df, ml_paired_df = None, None
    window_df = (
        evaluate_window_exploration(cohort, fold_records, seed=seed, n_boot=n_boot) if explore_windows else None
    )
    decision = evaluate_replacement_rule(summary_df, paired_df, challenger="VSOM_Anchor_Plane")

    # Save artifacts with round-trip verification
    restricted = out_dir / "restricted"
    restricted.mkdir(parents=True, exist_ok=True)
    csv_outputs: list[tuple[Path, pd.DataFrame]] = [
        (restricted / "逐患者F4三轴持续偏移估计.csv", pred_df),
        (restricted / "逐患者随机波动SD估计.csv", sd_df),
        (out_dir / "训练折参数与选参汇总.csv", fold_summary_df),
        (out_dir / "主比较性能汇总.csv", summary_df),
        (out_dir / "患者配对差值汇总.csv", paired_df),
        (out_dir / "机制拆解对比汇总.csv", dis_df),
        (out_dir / "次要终点_随机波动SD汇总.csv", sd_summary_df),
        (out_dir / "次要终点_SD配对差值.csv", sd_paired_df),
    ]
    if ml_pred_df is not None and ml_summary_df is not None and ml_paired_df is not None:
        csv_outputs.extend(
            [
                (restricted / "逐患者多模态ML持续偏移估计.csv", ml_pred_df),
                (out_dir / "多模态ML主终点性能汇总.csv", ml_summary_df),
                (out_dir / "多模态ML配对增量汇总.csv", ml_paired_df),
            ]
        )
    if window_df is not None:
        csv_outputs.append((out_dir / "探索性_F4_F5_F6窗口更新与等待代价.csv", window_df))

    for csv_path, frame in csv_outputs:
        frame.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.10f")
        reloaded = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"研究编号": str})
        pd.testing.assert_frame_equal(reloaded, frame, check_dtype=False, atol=1e-9, rtol=0.0)

    write_json(restricted / "各折模型参数与内层选参记录.json", fold_records)
    write_json(out_dir / "替换规则判定与结论.json", decision)
    write_markdown_report(
        out_dir,
        cohort,
        summary_df,
        paired_df,
        dis_df,
        sd_summary_df,
        sd_paired_df,
        window_df,
        decision,
        ml_summary_df=ml_summary_df,
        ml_paired_df=ml_paired_df,
    )

    # Snapshot code and record provenance
    code_dir = Path(__file__).resolve().parent
    snap_dir = out_dir / "code_snapshot"
    snap_dir.mkdir(exist_ok=True)
    code_hashes = {}
    for fname in (
        "方案.md",
        "models.py",
        "ml_features.py",
        "run_evaluation.py",
        "test_rewrite.py",
        "F4摆位偏移预测_交互运行版.ipynb",
    ):
        src = code_dir / fname
        if src.is_file():
            code_hashes[fname] = sha256_file(src)
            shutil.copy2(src, (out_dir if fname == "方案.md" else snap_dir) / fname)

    provenance = {
        "status": "COMPLETE",
        "is_synthetic": bool(cohort["is_synthetic"]),
        "cohort_name": cohort["cohort_name"],
        "patients": len(cohort["keys"]),
        "total_records": int(sum(counts.values())),
        "excluded_dose20_overlap": int(cohort["excluded_dose20_overlap"]),
        "calendar_purged_count": len(cohort["calendar_purged"]),
        "seed": int(seed),
        "n_bootstrap": int(n_boot),
        "n_inner_splits": int(n_inner_splits),
        "explore_windows": bool(explore_windows),
        "include_multimodal_ml": bool(run_ml),
        "latent_interval_clinical_coverage_verified": False,
        "input_sha256": cohort["input_hashes"],
        "dicom_spot_checks": cohort["dicom_spot_checks"],
        "code_sha256": code_hashes,
        "decision_summary": decision["decision_text"],
    }
    if cohort["is_synthetic"]:
        provenance["synthetic_truth"] = cohort["synthetic_truth"]
    write_json(out_dir / "数据来源与完整性追溯.json", provenance)

    manifest = {
        p.relative_to(out_dir).as_posix(): sha256_file(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    write_json(out_dir / "manifest.json", manifest)
    require(all(sha256_file(out_dir / rel) == h for rel, h in manifest.items()), "Output manifest verification failed")

    return {
        "summary": summary_df,
        "paired": paired_df,
        "disentangle": dis_df,
        "sd_summary": sd_summary_df,
        "sd_paired": sd_paired_df,
        "ml_summary": ml_summary_df,
        "ml_paired": ml_paired_df,
        "window": window_df,
        "decision": decision,
        "provenance": provenance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Data workspace (default for real data: F:\\90例数据)")
    parser.add_argument("--out", type=Path, default=None, help="New non-existing output directory")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--dicom-spot-check", type=int, default=5, help="Raw DICOM spot-check count (real cohort only)")
    parser.add_argument("--skip-window-explore", action="store_true", help="Skip exploratory F4/F5/F6 window update")
    parser.add_argument("--skip-multimodal-ml", action="store_true", help="Skip clinical/CT/bone multimodal ML extension")
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run end-to-end verification on synthetic data ONLY (never touches real 272-patient files)",
    )
    parser.add_argument("--synthetic-n", type=int, default=90, help="Patient count for --synthetic-smoke")
    parser.add_argument("--synthetic-shock-prob", type=float, default=0.06, help="Shock prob for --synthetic-smoke")
    args = parser.parse_args()

    workspace = (args.workspace or (Path.cwd() if args.synthetic_smoke else DEFAULT_WORKSPACE)).resolve()
    if args.synthetic_smoke:
        default_out = workspace / "outputs" / "smoke" / "fixed272_f4_audit_rewrite_synthetic_smoke"
        out_path = (args.out or default_out).resolve()
        cohort = generate_synthetic_cohort(
            n_patients=args.synthetic_n,
            shock_prob=args.synthetic_shock_prob,
            seed=args.seed,
        )
    else:
        out_path = (args.out or (workspace / "outputs" / DEFAULT_OUTPUT_NAME)).resolve()
        cohort = load_frozen_272_cohort(workspace, dicom_spot_checks=args.dicom_spot_check)

    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".f4_rewrite_", dir=out_path.parent) as tmp:
        staged = Path(tmp) / out_path.name
        staged.mkdir()
        result = run_pipeline(
            cohort=cohort,
            out_dir=staged,
            seed=args.seed,
            n_boot=args.bootstrap,
            explore_windows=not args.skip_window_explore,
            include_multimodal_ml=not args.skip_multimodal_ml,
        )
        staged.rename(out_path)

    print(f"COMPLETE: {out_path}", flush=True)
    print(result["decision"]["decision_text"], flush=True)


if __name__ == "__main__":
    main()
