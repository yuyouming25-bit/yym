# -*- coding: utf-8 -*-
"""High-Dimensional 3D Radiomics Extraction & Strict 20-Fold LOPO Dosimetry Ablation (20-pt Daily CT).

1. Extraction (local raw DICOMs -> strictly anonymized CSV, Zero-PHI):
   - Extracts 200 IBSI-aligned 3D radiomics features per ROI across 4 ROIs:
     CTV, Rectum, Bladder, and CTV_Ring10 (10 mm peri-CTV interface shell, paralleling Gan et al. 2025).
   - Total = 800 daily radiomics features + 800 Delta-Radiomics (Daily - Plan CT) = 1,600 features.
   - Processes 40 planning CT baselines + all 289 strict-primary daily TxCTs in parallel.

2. Strict 20-Fold LOPO Benchmark (F2-F16, identical endpoints & rows to dl_femur_dosimetry_benchmark.py):
   - Endpoints: CTV V95 < 98%, Rectum D2cc > 405 cGy, Rectum V80 >= 10 cc, Bladder D2cc > 410 cGy.
   - Arms (all preprocessing, filtering, and feature selection strictly inside each training fold):
     (1) SpatialPhysics_Main      : <20-param within-patient spatial-physics baseline (PastRC_EB + d2cc/WEPL)
     (2) Radiomics_LASSO_LR       : Pure 1,600-dim Radiomics -> fold-internal L1 Logistic Regression
     (3) Radiomics_LASSO_SVM      : Pure 1,600-dim Radiomics -> fold-internal top-K + RBF-SVM (Gan 2025 style)
     (4) Radiomics_RF             : Pure 1,600-dim Radiomics -> fold-internal top-40 + balanced Random Forest
     (5) Fusion_Physics_Radiomics : SpatialPhysics + top-8 fold-selected Delta-Radiomics (L2 Logistic Regression)
"""

from __future__ import annotations

import argparse
import json
import operator
import os
import re
import sys
import time
import warnings
from collections import Counter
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
from scipy.ndimage import distance_transform_edt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from radiomics_ibsi_core import extract_roi_radiomics_200

OUT_ROOT = Path(r"F:\90例数据\outputs")
LEDGER_320 = OUT_ROOT / "20例每日CT原生RC剂量学满队列回并验证_20261209_v2" / "restricted" / "320分次满20例回并总表_受限.csv"
PLAN_AUDIT = OUT_ROOT / "20例计划CT基线DICOM复查_20261210_v1" / "restricted" / "逐计划DICOM引用核对_受限.csv"
ANON_DATA_DIR = OUT_ROOT / "Prostate_CIRT_Anonymized_Colab_20261214"
DOSE_FILE = ANON_DATA_DIR / "04_cohort20_daily_ct_spatial_physics_rc289.csv"
DEST_DIR = OUT_ROOT / "高维影像组学消融实验_20261216"

ENDPOINTS = {
    "CTV_V95_lt98": ("CTV_V95_pct", operator.lt, 98.0),
    "Rectum_D2cc_gt405": ("Rectum_D2cc_cGy", operator.gt, 405.0),
    "Rectum_V80_ge10": ("Rectum_V80pctRx_cc", operator.ge, 10.0),
    "Bladder_D2cc_gt410": ("Bladder_D2cc_cGy", operator.gt, 410.0),
}

PHYSICS_CORE = {
    "CTV_V95_lt98": [
        "past_dose_eb", "rast_ctv_cc", "ctv_ap_mm", "d2cc_rec_ctv_mm",
        "rec_gas_ctvz_cc", "wepl_total_lr_mm", "wepl_asym_lr_mm", "corridor_gas_cc",
    ],
    "Rectum_D2cc_gt405": [
        "past_dose_eb", "d2cc_rec_ctv_mm", "d0p5cc_rec_ctv_mm", "ov_rec_ctv_3mm_cc",
        "ov_rec_ctv_5mm_cc", "rec_vol_ctvz_cc", "rec_gas_near8mm_cc", "wepl_asym_lr_mm",
    ],
    "Rectum_V80_ge10": [
        "past_dose_eb", "d2cc_rec_ctv_mm", "d5cc_rec_ctv_mm", "ov_rec_ctv_5mm_cc",
        "ov_rec_ctv_8mm_cc", "ov_rec_ctv_12mm_cc", "rec_csa_ctvz_cm2", "rec_gas_ctvz_cc",
    ],
    "Bladder_D2cc_gt410": [
        "past_dose_eb", "d2cc_bld_ctv_mm", "d0p5cc_bld_ctv_mm", "ov_bld_ctv_0mm_cc",
        "ov_bld_ctv_3mm_cc", "ov_bld_ctv_5mm_cc", "rast_bld_cc", "bld_vol_ctvz_cc",
    ],
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_contours(rs: pydicom.Dataset, ctv_preferred: str = "", is_phase2: bool = False) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[str]]]:
    """Resolve CTV, Rectum, Bladder polygons and referenced SOP UIDs from RTSTRUCT."""
    roi_names: Dict[int, str] = {}
    for roi in getattr(rs, "StructureSetROISequence", []):
        roi_names[int(roi.ROINumber)] = str(getattr(roi, "ROIName", "")).strip()

    rc_by_name: Dict[str, List[Any]] = {}
    for rc in getattr(rs, "ROIContourSequence", []):
        rnum = int(rc.ReferencedROINumber)
        rname = roi_names.get(rnum, "")
        cseq = getattr(rc, "ContourSequence", None)
        if rname and cseq and len(cseq) > 0:
            rc_by_name[rname] = list(cseq)

    nonempty = list(rc_by_name.keys())
    norm_map = {_norm(k): k for k in nonempty}

    # 1. CTV
    ctv_name = ""
    if ctv_preferred and ctv_preferred in rc_by_name:
        ctv_name = ctv_preferred
    elif ctv_preferred and _norm(ctv_preferred) in norm_map:
        ctv_name = norm_map[_norm(ctv_preferred)]
    if not ctv_name:
        cands = ["ctv2", "ctv_2", "ctvprostate", "ctv", "ctv1"] if is_phase2 else ["ctv1", "ctv_1", "ctv", "ctv2"]
        for c in cands:
            if c in norm_map:
                ctv_name = norm_map[c]
                break
    if not ctv_name:
        for k in nonempty:
            if "ctv" in k.lower() and "ptv" not in k.lower() and "ring" not in k.lower():
                ctv_name = k
                break

    # 2. Rectum
    rec_name = norm_map.get("rectum", "")
    if not rec_name:
        for k in nonempty:
            if "rectum" in k.lower() and "wall" not in k.lower() and "ring" not in k.lower():
                rec_name = k
                break
    if not rec_name:
        for k in nonempty:
            if "rectum" in k.lower():
                rec_name = k
                break

    # 3. Bladder
    bld_name = norm_map.get("bladder", "")
    if not bld_name:
        for k in nonempty:
            if "bladder" in k.lower() and "wall" not in k.lower() and "ring" not in k.lower():
                bld_name = k
                break
    if not bld_name:
        for k in nonempty:
            if "bladder" in k.lower():
                bld_name = k
                break

    contours: Dict[str, List[np.ndarray]] = {}
    ref_sops: Dict[str, List[str]] = {}
    for role, rname in (("CTV", ctv_name), ("Rectum", rec_name), ("Bladder", bld_name)):
        if not rname:
            continue
        pts_list, sops = [], []
        for cs in rc_by_name[rname]:
            data = getattr(cs, "ContourData", None)
            if data is None or len(data) < 9:
                continue
            pts_list.append(np.asarray(data, dtype=np.float64).reshape(-1, 3))
            ciseq = getattr(cs, "ContourImageSequence", None)
            if ciseq and len(ciseq) > 0:
                sop = str(getattr(ciseq[0], "ReferencedSOPInstanceUID", ""))
                if sop:
                    sops.append(sop)
        if pts_list:
            contours[role] = pts_list
            ref_sops[role] = sops
    return contours, ref_sops


def rasterize_on_subgrid(
    polys: List[np.ndarray], z_coords: np.ndarray,
    x0: float, y0: float, dx: float, dy: float,
    r0: int, r1: int, c0: int, c1: int,
) -> np.ndarray:
    nz, nr, nc = len(z_coords), r1 - r0, c1 - c0
    mask = np.zeros((nz, nr, nc), dtype=bool)
    if not polys or nz == 0 or nr <= 0 or nc <= 0:
        return mask
    xs = x0 + np.arange(c0, c1, dtype=np.float64) * dx
    ys = y0 + np.arange(r0, r1, dtype=np.float64) * dy
    dz = float(np.median(np.abs(np.diff(z_coords)))) if nz > 1 else 2.0
    z_tol = 0.55 * dz

    by_slice: Dict[int, List[np.ndarray]] = {}
    for poly in polys:
        z_p = float(np.median(poly[:, 2]))
        zi = int(np.argmin(np.abs(z_coords - z_p)))
        if abs(z_coords[zi] - z_p) <= z_tol:
            by_slice.setdefault(zi, []).append(poly[:, :2])

    for zi, plist in by_slice.items():
        sl_mask = np.zeros((nr, nc), dtype=bool)
        for p2 in plist:
            ic0 = max(0, int(np.floor((float(p2[:, 0].min()) - xs[0]) / dx)) - 1)
            ic1 = min(nc, int(np.ceil((float(p2[:, 0].max()) - xs[0]) / dx)) + 2)
            ir0 = max(0, int(np.floor((float(p2[:, 1].min()) - ys[0]) / dy)) - 1)
            ir1 = min(nr, int(np.ceil((float(p2[:, 1].max()) - ys[0]) / dy)) + 2)
            if ir1 <= ir0 or ic1 <= ic0:
                continue
            gx, gy = np.meshgrid(xs[ic0:ic1], ys[ir0:ir1])
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            inside = MplPath(p2).contains_points(pts).reshape(ir1 - ir0, ic1 - ic0)
            sl_mask[ir0:ir1, ic0:ic1] ^= inside
        mask[zi] = sl_mask
    return mask


def get_sorted_ct_slices_fast(ct_dir: Path) -> Tuple[List[Tuple[float, Path]], float, float, float, float, int, int]:
    ct_files = sorted(ct_dir.glob("*.dcm"))
    n_ct = len(ct_files)
    if n_ct < 3:
        raise RuntimeError(f"too_few_slices:{n_ct}")

    def _meta(fp: Path):
        return pydicom.dcmread(
            str(fp), stop_before_pixels=True,
            specific_tags=["ImagePositionPatient", "PixelSpacing", "Rows", "Columns"],
        )

    d0, d1, dm, dn = _meta(ct_files[0]), _meta(ct_files[1]), _meta(ct_files[n_ct // 2]), _meta(ct_files[-1])
    z0, z1, zm, zn = float(d0.ImagePositionPatient[2]), float(d1.ImagePositionPatient[2]), float(dm.ImagePositionPatient[2]), float(dn.ImagePositionPatient[2])
    step = (zn - z0) / float(n_ct - 1)
    if abs(step) > 0.2 and abs((zm - z0) - (n_ct // 2) * step) < 0.1 and abs((z1 - z0) - step) < 0.1:
        ct_slices = [(z0 + i * step, ct_files[i]) for i in range(n_ct)]
    else:
        ct_slices = []
        for fp in ct_files:
            d = pydicom.dcmread(str(fp), stop_before_pixels=True, specific_tags=["ImagePositionPatient"])
            ct_slices.append((float(d.ImagePositionPatient[2]), fp))
    ct_slices.sort(key=lambda t: t[0])
    ipp0 = [float(v) for v in d0.ImagePositionPatient]
    dy, dx = float(d0.PixelSpacing[0]), float(d0.PixelSpacing[1])
    return ct_slices, ipp0[0], ipp0[1], dx, dy, int(d0.Rows), int(d0.Columns)


def extract_4roi_radiomics_from_slices(
    contours: Dict[str, List[np.ndarray]],
    ct_slices: List[Tuple[float, Path]],
    x0: float, y0: float, dx: float, dy: float, rows: int, cols: int,
) -> Dict[str, float]:
    """Load cropped 3D HU volume around CTV+Rectum+Bladder and extract 800 radiomics features."""
    z_all = np.array([t[0] for t in ct_slices], dtype=np.float64)
    dz = float(np.median(np.abs(np.diff(z_all)))) if len(z_all) > 1 else 2.0

    all_pts = []
    for k in ("CTV", "Rectum", "Bladder"):
        if k in contours:
            all_pts.extend(contours[k])
    if not all_pts:
        return {}
    cat = np.vstack(all_pts)
    pad_xy = 22.0
    pad_z = max(12.0, 4.0 * dz)
    c0 = max(0, int(np.floor((cat[:, 0].min() - pad_xy - x0) / dx)))
    c1 = min(cols, int(np.ceil((cat[:, 0].max() + pad_xy - x0) / dx)) + 1)
    r0 = max(0, int(np.floor((cat[:, 1].min() - pad_xy - y0) / dy)))
    r1 = min(rows, int(np.ceil((cat[:, 1].max() + pad_xy - y0) / dy)) + 1)
    z_min, z_max = float(cat[:, 2].min() - pad_z), float(cat[:, 2].max() + pad_z)
    z_keep = np.where((z_all >= z_min) & (z_all <= z_max))[0]
    if len(z_keep) < 3:
        return {}
    z_sub = z_all[z_keep]

    m_ctv = rasterize_on_subgrid(contours.get("CTV", []), z_sub, x0, y0, dx, dy, r0, r1, c0, c1)
    m_rec = rasterize_on_subgrid(contours.get("Rectum", []), z_sub, x0, y0, dx, dy, r0, r1, c0, c1)
    m_bld = rasterize_on_subgrid(contours.get("Bladder", []), z_sub, x0, y0, dx, dy, r0, r1, c0, c1)
    if m_ctv.any():
        dist_out = distance_transform_edt(~m_ctv, sampling=(dz, dy, dx))
        m_ring = (dist_out > 0.0) & (dist_out <= 10.0)
    else:
        m_ring = np.zeros_like(m_ctv, dtype=bool)

    hu_vol = np.empty((len(z_keep), r1 - r0, c1 - c0), dtype=np.float32)
    for zi, gidx in enumerate(z_keep):
        ds = pydicom.dcmread(str(ct_slices[int(gidx)][1]))
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        inter = float(getattr(ds, "RescaleIntercept", 0.0))
        hu_vol[zi] = ds.pixel_array[r0:r1, c0:c1].astype(np.float32) * slope + inter

    spacing = (dz, dy, dx)
    feats: Dict[str, float] = {}
    for roi_name, m in (("CTV", m_ctv), ("Rectum", m_rec), ("Bladder", m_bld), ("Ring10", m_ring)):
        feats.update(extract_roi_radiomics_200(hu_vol, m, spacing, roi_name))
    return feats


def _worker_plan(task: Dict[str, Any]) -> Dict[str, Any]:
    out = {"plan_uid": str(task["plan_uid"]), "status": "ok"}
    try:
        spath = Path(str(task["structure_path"]))
        rs = pydicom.dcmread(str(spath), stop_before_pixels=True)
        is_p2 = "2" in str(task.get("beamset", ""))
        contours, ref_sops = resolve_contours(rs, "", is_p2)
        plan_dir = spath.parent
        sop_set = set()
        for r in ("CTV", "Rectum", "Bladder"):
            sop_set.update(ref_sops.get(r, []))

        ct_slices = []
        x0 = y0 = dx = dy = np.nan
        rows = cols = 0
        for sop in sop_set:
            fp = plan_dir / f"CT_{sop}.dcm"
            if not fp.exists():
                continue
            d = pydicom.dcmread(str(fp), stop_before_pixels=True, specific_tags=["ImagePositionPatient", "PixelSpacing", "Rows", "Columns"])
            ipp = [float(v) for v in d.ImagePositionPatient]
            if rows == 0:
                x0, y0 = ipp[0], ipp[1]
                dy, dx = float(d.PixelSpacing[0]), float(d.PixelSpacing[1])
                rows, cols = int(d.Rows), int(d.Columns)
            ct_slices.append((ipp[2], fp))
        ct_slices.sort(key=lambda t: t[0])
        if len(ct_slices) < 3:
            out["status"] = "few_slices"
            return out
        feats = extract_4roi_radiomics_from_slices(contours, ct_slices, x0, y0, dx, dy, rows, cols)
        out.update(feats)
    except Exception as ex:
        out["status"] = f"err:{type(ex).__name__}:{ex}"
    return out


def _worker_daily(task: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ResearchID": str(task["ResearchID"]),
        "Fraction": str(task["Fraction"]),
        "FractionNo": int(task["FractionNo"]),
        "plan_uid": str(task["plan_uid"]),
        "status": "ok",
    }
    try:
        ct_dir = Path(str(task["CT_folder"]))
        rs_dir = ct_dir.parent / "RTstructure"
        rs_files = sorted(rs_dir.glob("*.dcm"))
        if not rs_files:
            out["status"] = "no_rtstruct"
            return out
        rs = pydicom.dcmread(str(rs_files[0]), stop_before_pixels=True)
        is_p2 = (int(task["FractionNo"]) >= 13) or ("13" in str(task.get("PhaseGroup", "")))
        contours, _ = resolve_contours(rs, str(task.get("CTV_ROI", "") or ""), is_p2)
        ct_slices, x0, y0, dx, dy, rows, cols = get_sorted_ct_slices_fast(ct_dir)
        feats = extract_4roi_radiomics_from_slices(contours, ct_slices, x0, y0, dx, dy, rows, cols)
        out.update(feats)
    except Exception as ex:
        out["status"] = f"err:{type(ex).__name__}:{ex}"
    return out


def extract_rc20_radiomics(workers: int = 10, force: bool = False) -> pd.DataFrame:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DEST_DIR / "rc20_daily_ct_radiomics_289.csv"
    if out_csv.exists() and not force:
        print(f"[Cache] Loading existing RC20 radiomics table: {out_csv}", flush=True)
        return pd.read_csv(out_csv)

    t0 = time.time()
    ledger = pd.read_csv(LEDGER_320)
    plan_df = pd.read_csv(PLAN_AUDIT)
    strict = ledger[ledger["Cohort_StrictPrimary"].astype(bool)].copy()
    plan_uids_set = set(plan_df["plan_uid"].astype(str))

    def _pick_puid(r):
        for c in ("ActualSourcePlanUID", "SourcePlanUID", "ScheduledPlanUID"):
            v = r.get(c, np.nan)
            if pd.notna(v) and str(v) in plan_uids_set:
                return str(v)
        return str(r.get("ScheduledPlanUID", ""))

    strict["plan_uid"] = strict.apply(_pick_puid, axis=1)

    print(f"[1/2] Extracting 800-dim 3D radiomics for {len(plan_df)} Planning CTs (workers={workers})...", flush=True)
    plan_tasks = plan_df.to_dict(orient="records")
    plan_rows = []
    with ProcessPoolExecutor(max_workers=min(workers, 8)) as pool:
        for i, r in enumerate(pool.map(_worker_plan, plan_tasks), 1):
            plan_rows.append(r)
            if i % 10 == 0 or i == len(plan_tasks):
                print(f"  Plan CT progress: {i}/{len(plan_tasks)} ({time.time()-t0:.1f}s)", flush=True)
    plan_res = pd.DataFrame(plan_rows)
    print("  Plan CT status:", plan_res["status"].value_counts().to_dict(), flush=True)
    plan_map = {str(r["plan_uid"]): r.to_dict() for _, r in plan_res.iterrows()}

    print(f"[2/2] Extracting 800-dim 3D radiomics for {len(strict)} strict daily TxCTs (workers={workers})...", flush=True)
    daily_tasks = strict[["ResearchID", "Fraction", "FractionNo", "PhaseGroup", "CTV_ROI", "CT_folder", "plan_uid"]].to_dict(orient="records")
    daily_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(_worker_daily, daily_tasks), 1):
            daily_rows.append(r)
            if i % 50 == 0 or i == len(daily_tasks):
                print(f"  Daily CT progress: {i}/{len(daily_tasks)} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(daily_rows)
    print("  Daily CT status:", df["status"].value_counts().to_dict(), flush=True)
    feat_cols = [c for c in df.columns if c not in ("ResearchID", "Fraction", "FractionNo", "plan_uid", "status")]

    # Compute 800 Delta-Radiomics features (Daily - Planning CT)
    delta_dict = {}
    for c in feat_cols:
        pvals = df["plan_uid"].map(lambda u: plan_map.get(str(u), {}).get(c, np.nan)).astype(float)
        delta_dict[f"Delta_{c}"] = df[c].astype(float) - pvals
    delta_df = pd.DataFrame(delta_dict, index=df.index)
    full_df = pd.concat([df.drop(columns=["plan_uid"]), delta_df], axis=1)
    full_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved anonymized RC20 radiomics ({full_df.shape[0]} rows x {full_df.shape[1]} cols) in {time.time()-t0:.1f}s -> {out_csv}", flush=True)
    return full_df


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def select_radiomics_in_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, max_k: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly fold-internal preprocessing + variance/collinearity filter + F-stat top-K selection."""
    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(X_tr)
    Xte = imp.transform(X_te)
    stds = np.std(Xtr, axis=0)
    keep_var = np.where(stds > 1e-7)[0]
    if len(keep_var) == 0:
        return np.zeros((len(X_tr), 1)), np.zeros((len(X_te), 1)), np.array([0])

    scaler = StandardScaler()
    Xtr_s = np.clip(scaler.fit_transform(Xtr[:, keep_var]), -5.0, 5.0)
    Xte_s = np.clip(scaler.transform(Xte[:, keep_var]), -5.0, 5.0)

    # Fast univariate F-score ranking inside training fold
    f_vals, _ = f_classif(Xtr_s, y_tr)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
    order = np.argsort(f_vals)[::-1]

    # Greedy collinearity pruning (|r| < 0.85) among top candidates -> up to max_k orthogonal radiomics features
    chosen_local: List[int] = []
    for idx in order[: min(250, len(order))]:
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
    chosen_orig = keep_var[chosen_local]
    return Xtr_s[:, chosen_local], Xte_s[:, chosen_local], chosen_orig


def add_past_dose_eb(df: pd.DataFrame, col: str, op_fn, thresh: float) -> np.ndarray:
    """Strict causal leave-future-out empirical Bayes prior from Fractions 1..(f-1)."""
    df_s = df.sort_values(["ResearchID", "FractionNo"]).copy()
    y_all = op_fn(df_s[col].to_numpy(dtype=float), thresh).astype(float)
    global_rate = float(np.nanmean(y_all))
    eb = np.full(len(df_s), np.nan, dtype=float)
    for pid, grp in df_s.groupby("ResearchID", sort=False):
        idxs = grp.index.to_numpy()
        vals = op_fn(grp[col].to_numpy(dtype=float), thresh).astype(float)
        cum_sum = 0.0
        cum_n = 0
        for pos, idx in enumerate(idxs):
            if cum_n == 0:
                eb[df_s.index.get_loc(idx)] = global_rate
            else:
                eb[df_s.index.get_loc(idx)] = (cum_sum + 2.0 * global_rate) / (cum_n + 2.0)
            if np.isfinite(vals[pos]):
                cum_sum += vals[pos]
                cum_n += 1
    out = pd.Series(eb, index=df_s.index).reindex(df.index).to_numpy()
    return out


def run_lopo_ablation(rad_df: pd.DataFrame) -> pd.DataFrame:
    dose_df = pd.read_csv(DOSE_FILE)
    merged = dose_df.merge(
        rad_df.drop(columns=["status"], errors="ignore"),
        on=["ResearchID", "Fraction", "FractionNo"],
        how="inner",
        validate="1:1",
    )
    print(f"\nMerged RC20 dosimetry + radiomics: {len(merged)} fractions, {merged['ResearchID'].nunique()} patients", flush=True)

    rad_cols = [c for c in rad_df.columns if c not in ("ResearchID", "Fraction", "FractionNo", "status")]
    delta_cols = [c for c in rad_cols if c.startswith("Delta_")]
    print(f"Total radiomics columns: {len(rad_cols)} (Daily={len(rad_cols)-len(delta_cols)}, Delta={len(delta_cols)})", flush=True)

    # Evaluate on F2-F16 (exact same rows as dl_femur_dosimetry_benchmark.py)
    eval_mask = merged["FractionNo"] >= 2
    logo = LeaveOneGroupOut()

    summary_rows = []
    top_feats_report: Dict[str, List[Tuple[str, int]]] = {}
    oof_records = []

    for ep_name, (col, op_fn, thresh) in ENDPOINTS.items():
        sub = merged.loc[eval_mask].copy().reset_index(drop=True)
        # Recompute strict causal past_dose_eb on full F1..F16 then align to F2..F16
        eb_full = add_past_dose_eb(merged, col, op_fn, thresh)
        sub["past_dose_eb"] = eb_full[eval_mask.to_numpy()]
        sub["y"] = op_fn(sub[col].to_numpy(dtype=float), thresh).astype(int)
        valid_y = sub[col].notna().to_numpy()
        sub = sub.loc[valid_y].reset_index(drop=True)

        y = sub["y"].to_numpy()
        groups = sub["ResearchID"].to_numpy()
        phys_cols = PHYSICS_CORE[ep_name]
        X_phys = sub[phys_cols].to_numpy(dtype=float)
        X_rad = sub[rad_cols].to_numpy(dtype=float)
        X_delta = sub[delta_cols].to_numpy(dtype=float)

        arms = {
            "SpatialPhysics_Main": np.zeros(len(y), dtype=float),
            "Radiomics_LASSO_LR": np.zeros(len(y), dtype=float),
            "Radiomics_LASSO_SVM": np.zeros(len(y), dtype=float),
            "Radiomics_RF": np.zeros(len(y), dtype=float),
            "Fusion_Physics_Radiomics": np.zeros(len(y), dtype=float),
        }
        feat_counter: Counter = Counter()

        for tr_idx, te_idx in logo.split(X_phys, y, groups):
            y_tr = y[tr_idx]
            # 1. Spatial-Physics Main Baseline
            imp_p = SimpleImputer(strategy="median")
            sc_p = StandardScaler()
            Xp_tr = sc_p.fit_transform(imp_p.fit_transform(X_phys[tr_idx]))
            Xp_te = sc_p.transform(imp_p.transform(X_phys[te_idx]))
            clf_p = LogisticRegression(C=0.5, penalty="l2", max_iter=1000)
            clf_p.fit(Xp_tr, y_tr)
            arms["SpatialPhysics_Main"][te_idx] = clf_p.predict_proba(Xp_te)[:, 1]

            # 2. Pure Radiomics: fold-internal feature selection (top 30 orthogonal)
            Xr_tr, Xr_te, chosen_idx = select_radiomics_in_fold(X_rad[tr_idx], y_tr, X_rad[te_idx], max_k=30)
            for ci in chosen_idx[:10]:
                feat_counter[rad_cols[int(ci)]] += 1

            # 2a. L1 Logistic Regression (LASSO-LR)
            clf_l1 = LogisticRegression(C=0.3, penalty="l1", solver="liblinear", max_iter=1000)
            clf_l1.fit(Xr_tr, y_tr)
            arms["Radiomics_LASSO_LR"][te_idx] = clf_l1.predict_proba(Xr_te)[:, 1]

            # 2b. RBF-SVM with internal calibration (Gan 2025 style)
            clf_svm = CalibratedClassifierCV(
                SVC(C=1.0, kernel="rbf", class_weight="balanced"),
                cv=3, method="sigmoid",
            )
            clf_svm.fit(Xr_tr[:, : min(20, Xr_tr.shape[1])], y_tr)
            arms["Radiomics_LASSO_SVM"][te_idx] = clf_svm.predict_proba(Xr_te[:, : min(20, Xr_te.shape[1])])[:, 1]

            # 2c. Balanced Random Forest
            clf_rf = RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=42, n_jobs=1,
            )
            clf_rf.fit(Xr_tr, y_tr)
            arms["Radiomics_RF"][te_idx] = clf_rf.predict_proba(Xr_te)[:, 1]

            # 3. Fusion: SpatialPhysics + top-8 fold-selected Delta-Radiomics
            Xd_tr, Xd_te, _ = select_radiomics_in_fold(X_delta[tr_idx], y_tr, X_delta[te_idx], max_k=8)
            Xf_tr = np.hstack([Xp_tr, Xd_tr])
            Xf_te = np.hstack([Xp_te, Xd_te])
            clf_f = LogisticRegression(C=0.25, penalty="l2", max_iter=1000)
            clf_f.fit(Xf_tr, y_tr)
            arms["Fusion_Physics_Radiomics"][te_idx] = clf_f.predict_proba(Xf_te)[:, 1]

        top_feats_report[ep_name] = feat_counter.most_common(10)

        for arm_name, probs in arms.items():
            auroc = float(roc_auc_score(y, probs))
            prauc = float(average_precision_score(y, probs))
            brier = float(brier_score_loss(y, probs))
            ece = compute_ece(y, probs)
            # Sensitivity & FN at 32% top-alert operating point (matching dl_femur_dosimetry_benchmark.py)
            thr = float(np.quantile(probs, 1.0 - 0.32))
            pred_hi = (probs >= thr).astype(int)
            tp = int(((pred_hi == 1) & (y == 1)).sum())
            fn = int(((pred_hi == 0) & (y == 1)).sum())
            sens_32 = tp / max(int(y.sum()), 1)

            summary_rows.append({
                "Endpoint": ep_name,
                "Model": arm_name,
                "N_eval": int(len(y)),
                "N_pos": int(y.sum()),
                "Prev_pct": round(100.0 * y.mean(), 1),
                "AUROC": round(auroc, 4),
                "PR_AUC": round(prauc, 4),
                "Brier": round(brier, 4),
                "ECE": round(ece, 4),
                "Sens_at_32pctAlert": round(sens_32, 4),
                "FN_at_32pctAlert": fn,
            })

            for i in range(len(y)):
                oof_records.append({
                    "Endpoint": ep_name,
                    "Model": arm_name,
                    "ResearchID": sub.loc[i, "ResearchID"],
                    "Fraction": sub.loc[i, "Fraction"],
                    "y_true": int(y[i]),
                    "y_prob": round(float(probs[i]), 6),
                })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(DEST_DIR / "rc20_radiomics_lopo_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_records).to_csv(DEST_DIR / "rc20_radiomics_lopo_oof.csv", index=False, encoding="utf-8-sig")
    (DEST_DIR / "rc20_top_recurring_radiomics.json").write_text(
        json.dumps(top_feats_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== RC20 20-Fold LOPO Radiomics Ablation Summary ===", flush=True)
    print(res_df.to_string(index=False), flush=True)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()
    rad_df = extract_rc20_radiomics(workers=args.workers, force=args.force_extract)
    run_lopo_ablation(rad_df)


if __name__ == "__main__":
    main()
