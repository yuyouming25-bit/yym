# -*- coding: utf-8 -*-
"""High-Dimensional 3D Radiomics Extraction & Strict Temporal Holdout Ablation (248-pt Planning CT).

1. Extraction (local raw Planning CT DICOMs -> strictly anonymized M001-M248 CSV, Zero-PHI):
   - Extracts 200 IBSI-aligned 3D radiomics features per ROI across 4 ROIs on Planning CT:
     Rectum, Bladder, PelvisBody (clean human pelvis slab iso +/- 20 mm), and SubcutRing (outer 25 mm soft-tissue shell).
   - Total = 800 high-dimensional radiomics features per patient.

2. Strict Temporal Frozen Holdout Benchmark (train_197=197 -> holdout_48=48, identical to dl_ct_image_setup_benchmark.py):
   - Evaluates Lat, Long, Vert setup SD (MAE, Spearman rho) and High-Jitter Risk (top-25% train threshold: AUROC, ECE).
   - Compares 5 arms (all preprocessing & feature selection strictly inside train_197):
     (1) Explicit_CT_Physics      : 92 explicit CT physical/biomechanical features
     (2) Radiomics_ElasticNet     : Pure 800-dim radiomics -> train-internal top-60 + ElasticNet / L1-LR
     (3) Radiomics_LASSO_SVM      : Pure 800-dim radiomics -> train-internal top-30 + RBF-SVR / Calibrated RBF-SVM
     (4) Radiomics_RF             : Pure 800-dim radiomics -> train-internal top-50 + Random Forest
     (5) Fusion_Physics_Radiomics : Explicit CT Physics + top-15 train-selected radiomics
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pydicom
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_erosion, binary_fill_holes, binary_opening, distance_transform_edt, label as cc_label
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from radiomics_ibsi_core import extract_roi_radiomics_200
from dl_ct_image_setup_benchmark import AXES, PHYSICS_FEATURES, TARGETS

OUT_ROOT = Path(r"F:\90例数据\outputs")
PLAN_248_CSV = OUT_ROOT / "固定272例病史与计划CT特征_20261119_v2_重试" / "restricted" / "计划CT与病史特征.csv"
PX_248_CSV = OUT_ROOT / "固定248例CT像素真体廓与异方差VSOM优化_20261203_v6" / "restricted" / "逐患者CT像素真体廓与肌脂特征_248例.csv"
T0_ANON_CSV = OUT_ROOT / "Prostate_CIRT_Anonymized_Colab_20261214" / "09_cohort248_t0_targets_and_features.csv"
DEST_DIR = OUT_ROOT / "高维影像组学消融实验_20261216"


def clean_pelvis_mask_2d(hu: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Segment true human pelvic skin mask on one axial slice, stripping vacuum cushion & couch."""
    for r_mm, thresh in ((8.0, -250.0), (4.0, -350.0)):
        hy, hx = max(1, int(np.ceil(r_mm / dy))), max(1, int(np.ceil(r_mm / dx)))
        yy, xx = np.ogrid[-hy : hy + 1, -hx : hx + 1]
        disk = (yy * dy) ** 2 + (xx * dx) ** 2 <= (r_mm * r_mm)
        solid = binary_opening(hu >= thresh, structure=disk)
        lbl, n_comp = cc_label(solid)
        if n_comp == 0:
            continue
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        comp = int(np.argmax(counts))
        mask = binary_fill_holes(lbl == comp)
        if float(mask.sum()) * dy * dx / 100.0 >= 150.0:
            return mask
    return hu >= -250.0


def match_organ_polys(rs: pydicom.Dataset, organ: str) -> List[np.ndarray]:
    helper_tokens = (
        "3mm", "_3", "_1", "prv", "margin", "copy", "x.", "h.", "w.", "z.",
        "+", "&", "olap", "ring", "dose", "v36", "ana", "95", "99", "opt", "ptv", "otv", "ctv", "wall",
    )
    if organ == "rectum":
        exact_set = {"rectum", "rec", "rect", "直肠"}
        prefixes = ("rectum", "rect", "直肠")
    else:
        exact_set = {"bladder", "blad", "膀胱"}
        prefixes = ("bladder", "blad", "膀胱")

    roi_names = {int(r.ROINumber): str(getattr(r, "ROIName", "")).strip() for r in getattr(rs, "StructureSetROISequence", [])}
    rc_map = {}
    for rc in getattr(rs, "ROIContourSequence", []):
        num = int(rc.ReferencedROINumber)
        cseq = getattr(rc, "ContourSequence", None)
        if num in roi_names and cseq and len(cseq) > 0:
            rc_map[num] = (roi_names[num], list(cseq))

    chosen_num = None
    tiers: List[List[int]] = [[], [], []]
    for num, (raw, _) in rc_map.items():
        low = raw.lower()
        clean = re.sub(r"[\W_]+", "", low)
        has_helper = any(tok in low for tok in helper_tokens)
        if low in exact_set or clean in exact_set:
            tiers[0].append(num)
        elif not has_helper and any(low.startswith(p) for p in prefixes):
            tiers[1].append(num)
        elif not has_helper and any(p in low for p in prefixes):
            tiers[2].append(num)
    for t in tiers:
        if t:
            chosen_num = t[0]
            break
    if chosen_num is None:
        return []
    polys = []
    for cs in rc_map[chosen_num][1]:
        data = getattr(cs, "ContourData", None)
        if data is not None and len(data) >= 9:
            polys.append(np.asarray(data, dtype=np.float64).reshape(-1, 3))
    return polys


def rasterize_polys(polys: List[np.ndarray], z_coords: np.ndarray, x0: float, y0: float, dx: float, dy: float, rows: int, cols: int) -> np.ndarray:
    nz = len(z_coords)
    mask = np.zeros((nz, rows, cols), dtype=bool)
    if not polys or nz == 0:
        return mask
    xs = x0 + np.arange(cols, dtype=np.float64) * dx
    ys = y0 + np.arange(rows, dtype=np.float64) * dy
    dz = float(np.median(np.abs(np.diff(z_coords)))) if nz > 1 else 2.0
    z_tol = 0.55 * dz

    by_slice: Dict[int, List[np.ndarray]] = {}
    for p in polys:
        zp = float(np.median(p[:, 2]))
        zi = int(np.argmin(np.abs(z_coords - zp)))
        if abs(z_coords[zi] - zp) <= z_tol:
            by_slice.setdefault(zi, []).append(p[:, :2])

    for zi, plist in by_slice.items():
        sl = np.zeros((rows, cols), dtype=bool)
        for p2 in plist:
            c0 = max(0, int(np.floor((float(p2[:, 0].min()) - xs[0]) / dx)) - 1)
            c1 = min(cols, int(np.ceil((float(p2[:, 0].max()) - xs[0]) / dx)) + 2)
            r0 = max(0, int(np.floor((float(p2[:, 1].min()) - ys[0]) / dy)) - 1)
            r1 = min(rows, int(np.ceil((float(p2[:, 1].max()) - ys[0]) / dy)) + 2)
            if r1 <= r0 or c1 <= c0:
                continue
            gx, gy = np.meshgrid(xs[c0:c1], ys[r0:r1])
            inside = MplPath(p2).contains_points(np.column_stack([gx.ravel(), gy.ravel()])).reshape(r1 - r0, c1 - c0)
            sl[r0:r1, c0:c1] ^= inside
        mask[zi] = sl
    return mask


def _worker_plan248(task: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"anon_patient_id": str(task["anon_patient_id"]), "status": "ok"}
    try:
        ct_dir = Path(str(task["ct_directory"]))
        rs_path = Path(str(task["structure_file"]))
        ct_files = sorted(ct_dir.glob("*.dcm"))
        if len(ct_files) < 5:
            out["status"] = "few_ct"
            return out

        # Fast z-sort
        slices = []
        d0 = pydicom.dcmread(str(ct_files[0]), stop_before_pixels=True, specific_tags=["ImagePositionPatient", "PixelSpacing", "Rows", "Columns"])
        dy, dx = float(d0.PixelSpacing[0]), float(d0.PixelSpacing[1])
        x0, y0 = float(d0.ImagePositionPatient[0]), float(d0.ImagePositionPatient[1])
        rows, cols = int(d0.Rows), int(d0.Columns)

        for fp in ct_files:
            d = pydicom.dcmread(str(fp), stop_before_pixels=True, specific_tags=["ImagePositionPatient"])
            slices.append((float(d.ImagePositionPatient[2]), fp))
        slices.sort(key=lambda t: t[0])
        z_all = np.array([t[0] for t in slices], dtype=np.float64)
        dz = float(np.median(np.abs(np.diff(z_all)))) if len(z_all) > 1 else 2.0

        rs = pydicom.dcmread(str(rs_path), stop_before_pixels=True)
        rec_polys = match_organ_polys(rs, "rectum")
        bld_polys = match_organ_polys(rs, "bladder")

        # Determine pelvic z-window: union of Rectum, Bladder, and central iso slab
        z_refs = []
        for pl in (rec_polys, bld_polys):
            for p in pl:
                z_refs.append(float(np.median(p[:, 2])))
        if z_refs:
            z_mid = float(np.median(z_refs))
            z_lo = min(min(z_refs) - 6.0, z_mid - 22.0)
            z_hi = max(max(z_refs) + 6.0, z_mid + 22.0)
        else:
            z_mid = float(np.median(z_all))
            z_lo, z_hi = z_mid - 24.0, z_mid + 24.0

        z_keep = np.where((z_all >= z_lo) & (z_all <= z_hi))[0]
        if len(z_keep) < 4:
            z_keep = np.arange(max(0, len(z_all) // 2 - 12), min(len(z_all), len(z_all) // 2 + 12))
        z_sub = z_all[z_keep]

        # Load cropped z-slab HU volume (downsample xy by 2x for body/subcut if needed, keep native 1x for organs)
        hu_vol = np.empty((len(z_keep), rows, cols), dtype=np.float32)
        for zi, gidx in enumerate(z_keep):
            ds = pydicom.dcmread(str(slices[int(gidx)][1]))
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            inter = float(getattr(ds, "RescaleIntercept", 0.0))
            hu_vol[zi] = ds.pixel_array.astype(np.float32) * slope + inter

        m_rec = rasterize_polys(rec_polys, z_sub, x0, y0, dx, dy, rows, cols)
        m_bld = rasterize_polys(bld_polys, z_sub, x0, y0, dx, dy, rows, cols)

        # Clean human PelvisBody mask on central iso +/- 18 mm slab (downsampled 2x in XY for blazing speed!)
        slab_z = np.where(np.abs(z_sub - z_mid) <= 18.0)[0]
        if len(slab_z) < 4:
            slab_z = np.arange(len(z_sub))
        hu_slab = hu_vol[slab_z, ::2, ::2]
        dy2, dx2 = dy * 2.0, dx * 2.0
        m_body = np.zeros_like(hu_slab, dtype=bool)
        for i in range(len(slab_z)):
            m_body[i] = clean_pelvis_mask_2d(hu_slab[i], dy2, dx2)

        # Outer 25 mm subcutaneous shell inside PelvisBody
        dist_in = np.zeros_like(hu_slab, dtype=np.float32)
        for i in range(len(slab_z)):
            if m_body[i].any():
                dist_in[i] = distance_transform_edt(m_body[i], sampling=(dy2, dx2))
        m_subcut = m_body & (dist_in > 0.0) & (dist_in <= 25.0)

        feats: Dict[str, float] = {}
        feats.update(extract_roi_radiomics_200(hu_vol, m_rec, (dz, dy, dx), "Rectum"))
        feats.update(extract_roi_radiomics_200(hu_vol, m_bld, (dz, dy, dx), "Bladder"))
        feats.update(extract_roi_radiomics_200(hu_slab, m_body, (dz, dy2, dx2), "PelvisBody"))
        feats.update(extract_roi_radiomics_200(hu_slab, m_subcut, (dz, dy2, dx2), "SubcutRing"))
        out.update(feats)
    except Exception as ex:
        out["status"] = f"err:{type(ex).__name__}:{ex}"
    return out


def extract_248_radiomics(workers: int = 10, force: bool = False) -> pd.DataFrame:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DEST_DIR / "cohort248_planct_radiomics.csv"
    if out_csv.exists() and not force:
        print(f"[Cache] Loading existing 248-pt radiomics table: {out_csv}", flush=True)
        return pd.read_csv(out_csv)

    t0 = time.time()
    plan_df = pd.read_csv(PLAN_248_CSV, dtype=str)
    px_df = pd.read_csv(PX_248_CSV, dtype={"research_key": str})
    t0_df = pd.read_csv(T0_ANON_CSV)

    px_df["_k"] = px_df["px_iso_area_cm2"].round(6).astype(str) + "_" + px_df["px_hip_fat_area_cm2"].round(6).astype(str)
    t0_df["_k"] = t0_df["px_iso_area_cm2"].round(6).astype(str) + "_" + t0_df["px_hip_fat_area_cm2"].round(6).astype(str)
    id_map = px_df[["research_key", "_k"]].merge(t0_df[["anon_patient_id", "_k"]], on="_k", how="inner")
    if len(id_map) != 248:
        raise RuntimeError(f"Expected 248 exact ID matches, got {len(id_map)}")

    tasks_df = id_map[["research_key", "anon_patient_id"]].merge(
        plan_df[["research_key", "ct_directory", "structure_file"]], on="research_key", how="inner"
    ).sort_values("anon_patient_id")

    print(f"Extracting 800-dim 3D radiomics for {len(tasks_df)} Planning CTs (workers={workers})...", flush=True)
    tasks = tasks_df[["anon_patient_id", "ct_directory", "structure_file"]].to_dict(orient="records")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(_worker_plan248, tasks), 1):
            rows.append(r)
            if i % 40 == 0 or i == len(tasks):
                print(f"  248-pt Plan CT progress: {i}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values("anon_patient_id").reset_index(drop=True)
    print("  248-pt status:", df["status"].value_counts().to_dict(), flush=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved anonymized 248-pt radiomics ({df.shape[0]} rows x {df.shape[1]} cols) in {time.time()-t0:.1f}s -> {out_csv}", flush=True)
    return df


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def select_features_train_only(X_tr: np.ndarray, y_tr_cont: np.ndarray, y_tr_bin: np.ndarray, X_te: np.ndarray, max_k: int = 40) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(X_tr)
    Xte = imp.transform(X_te)
    stds = np.std(Xtr, axis=0)
    keep = np.where(stds > 1e-7)[0]
    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(Xtr[:, keep]), -5.0, 5.0)
    Xte_s = np.clip(sc.transform(Xte[:, keep]), -5.0, 5.0)

    f_reg, _ = f_regression(Xtr_s, y_tr_cont)
    f_clf, _ = f_classif(Xtr_s, y_tr_bin)
    score = np.nan_to_num(f_reg, 0.0) + np.nan_to_num(f_clf, 0.0)
    order = np.argsort(score)[::-1]

    chosen_local: List[int] = []
    for idx in order[: min(300, len(order))]:
        if len(chosen_local) >= max_k:
            break
        v = Xtr_s[:, idx]
        if chosen_local:
            corrs = np.abs(Xtr_s[:, chosen_local].T @ v) / len(v)
            if np.max(corrs) > 0.85:
                continue
        chosen_local.append(int(idx))
    if not chosen_local:
        chosen_local = [int(order[0])]
    return Xtr_s[:, chosen_local], Xte_s[:, chosen_local], keep[chosen_local]


def run_248_holdout_ablation(rad_df: pd.DataFrame) -> pd.DataFrame:
    t0_df = pd.read_csv(T0_ANON_CSV).sort_values("anon_patient_id").reset_index(drop=True)
    merged = t0_df.merge(rad_df.drop(columns=["status"], errors="ignore"), on="anon_patient_id", how="inner", validate="1:1")
    rad_cols = [c for c in rad_df.columns if c not in ("anon_patient_id", "status")]
    phys_cols = list(PHYSICS_FEATURES)

    tr_mask = merged["calendar_split"].eq("train_197").to_numpy()
    te_mask = merged["calendar_split"].eq("holdout_48").to_numpy()
    print(f"\nMerged 248-pt T0 + radiomics: N={len(merged)}, train={tr_mask.sum()}, holdout={te_mask.sum()}, rad_dims={len(rad_cols)}", flush=True)

    summary_rows = []
    top_feats_report: Dict[str, List[str]] = {}

    for axis, tcol in zip(AXES, TARGETS):
        y_all = merged[tcol].to_numpy(dtype=float)
        y_tr, y_te = y_all[tr_mask], y_all[te_mask]
        thr75 = float(np.quantile(y_tr, 0.75))
        yb_tr = (y_tr >= thr75).astype(int)
        yb_te = (y_te >= thr75).astype(int)

        # Physics features (standardized strictly on train_197)
        imp_p = SimpleImputer(strategy="median")
        sc_p = StandardScaler()
        Xp_tr = np.clip(sc_p.fit_transform(imp_p.fit_transform(merged.loc[tr_mask, phys_cols].to_numpy(dtype=float))), -5.0, 5.0)
        Xp_te = np.clip(sc_p.transform(imp_p.transform(merged.loc[te_mask, phys_cols].to_numpy(dtype=float))), -5.0, 5.0)

        # Radiomics features (selected strictly on train_197)
        X_rad_tr_raw = merged.loc[tr_mask, rad_cols].to_numpy(dtype=float)
        X_rad_te_raw = merged.loc[te_mask, rad_cols].to_numpy(dtype=float)
        Xr60_tr, Xr60_te, idx60 = select_features_train_only(X_rad_tr_raw, y_tr, yb_tr, X_rad_te_raw, max_k=60)
        top_feats_report[axis] = [rad_cols[int(i)] for i in idx60[:12]]

        preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # 1. Explicit CT Physics Baseline (exact same LogL1 HistGradientBoosting as dl_ct_image_setup_benchmark.py)
        Xp_tr_raw = merged.loc[tr_mask, phys_cols].to_numpy(dtype=float)
        Xp_te_raw = merged.loc[te_mask, phys_cols].to_numpy(dtype=float)
        reg_p = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
            min_samples_leaf=12, l2_regularization=1.0, early_stopping=False, random_state=42,
        )
        reg_p.fit(Xp_tr_raw, np.log1p(y_tr))
        yhat_p = np.expm1(reg_p.predict(Xp_te_raw))
        cal_p = LogisticRegression(C=1.0).fit(reg_p.predict(Xp_tr_raw).reshape(-1, 1), yb_tr)
        prob_p = cal_p.predict_proba(reg_p.predict(Xp_te_raw).reshape(-1, 1))[:, 1]
        preds["Explicit_CT_Physics"] = (yhat_p, prob_p)

        # 2. Pure Radiomics: ElasticNet + L1 Logistic Regression
        reg_en = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 20), cv=5, random_state=42, max_iter=5000)
        reg_en.fit(Xr60_tr, np.log1p(y_tr))
        yhat_en = np.expm1(reg_en.predict(Xr60_te))
        clf_en = LogisticRegression(C=0.2, penalty="l1", solver="liblinear", max_iter=1000)
        clf_en.fit(Xr60_tr, yb_tr)
        prob_en = clf_en.predict_proba(Xr60_te)[:, 1]
        preds["Radiomics_ElasticNet"] = (yhat_en, prob_en)

        # 3. Pure Radiomics: Top-30 + RBF-SVR / Calibrated RBF-SVM
        k30 = min(30, Xr60_tr.shape[1])
        reg_svr = SVR(C=1.0, kernel="rbf", epsilon=0.05)
        reg_svr.fit(Xr60_tr[:, :k30], np.log1p(y_tr))
        yhat_svr = np.expm1(reg_svr.predict(Xr60_te[:, :k30]))
        clf_svm = CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", class_weight="balanced"), cv=5, method="sigmoid")
        clf_svm.fit(Xr60_tr[:, :k30], yb_tr)
        prob_svm = clf_svm.predict_proba(Xr60_te[:, :k30])[:, 1]
        preds["Radiomics_LASSO_SVM"] = (yhat_svr, prob_svm)

        # 4. Pure Radiomics: Random Forest
        k50 = min(50, Xr60_tr.shape[1])
        reg_rf = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=1)
        reg_rf.fit(Xr60_tr[:, :k50], np.log1p(y_tr))
        yhat_rf = np.expm1(reg_rf.predict(Xr60_te[:, :k50]))
        clf_rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=1)
        clf_rf.fit(Xr60_tr[:, :k50], yb_tr)
        prob_rf = clf_rf.predict_proba(Xr60_te[:, :k50])[:, 1]
        preds["Radiomics_RF"] = (yhat_rf, prob_rf)

        # 5. Fusion: Explicit CT Physics + Top-15 Radiomics (same LogL1 HistGradientBoosting)
        k15 = min(15, Xr60_tr.shape[1])
        Xf_tr = np.hstack([Xp_tr_raw, Xr60_tr[:, :k15]])
        Xf_te = np.hstack([Xp_te_raw, Xr60_te[:, :k15]])
        reg_f = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
            min_samples_leaf=12, l2_regularization=1.0, early_stopping=False, random_state=42,
        )
        reg_f.fit(Xf_tr, np.log1p(y_tr))
        yhat_f = np.expm1(reg_f.predict(Xf_te))
        cal_f = LogisticRegression(C=1.0).fit(reg_f.predict(Xf_tr).reshape(-1, 1), yb_tr)
        prob_f = cal_f.predict_proba(reg_f.predict(Xf_te).reshape(-1, 1))[:, 1]
        preds["Fusion_Physics_Radiomics"] = (yhat_f, prob_f)

        for mname, (yhat, prob) in preds.items():
            mae = float(mean_absolute_error(y_te, yhat))
            rho = float(spearmanr(y_te, yhat)[0])
            auroc = float(roc_auc_score(yb_te, prob))
            ece = compute_ece(yb_te, prob)
            summary_rows.append({
                "Axis": axis,
                "Model": mname,
                "N_holdout": int(len(y_te)),
                "N_high_jitter": int(yb_te.sum()),
                "Holdout_MAE_mm": round(mae, 4),
                "Holdout_Spearman_rho": round(rho, 4),
                "Holdout_AUROC": round(auroc, 4),
                "Holdout_ECE": round(ece, 4),
            })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(DEST_DIR / "cohort248_radiomics_holdout_summary.csv", index=False, encoding="utf-8-sig")
    (DEST_DIR / "cohort248_top_radiomics_features.json").write_text(
        json.dumps(top_feats_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Cohort-248 Frozen Holdout (48 pts) Radiomics Ablation Summary ===", flush=True)
    print(res_df.to_string(index=False), flush=True)
    mean_auc = res_df.groupby("Model", sort=False)["Holdout_AUROC"].mean().round(4)
    print("\n3-Axis Mean Holdout AUROC:\n", mean_auc.to_string(), flush=True)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()
    rad_df = extract_248_radiomics(workers=args.workers, force=args.force_extract)
    run_248_holdout_ablation(rad_df)


if __name__ == "__main__":
    main()
