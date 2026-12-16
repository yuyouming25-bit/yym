# -*- coding: utf-8 -*-
"""IBSI-aligned 3D High-Dimensional Radiomics Feature Extractor (Pure Python/SciPy/PyWavelets).

Extracts 200 standardized features per 3D ROI mask on CT HU volumes:
  - Shape 3D (14): volume, surface area, SVR, sphericity, compactness1, max 3D diameter,
    major/minor/least PCA axes, elongation, flatness, 3D bounding box spans.
  - Original First-Order (18): mean, median, std, var, skew, kurtosis, energy, total energy,
    entropy, uniformity, min, max, range, p10, p90, iqr, mad, rms.
  - Original 3D GLCM (10): contrast, dissimilarity, homogeneity, energy, correlation, ASM,
    joint entropy, IDM, cluster shade, cluster prominence (multi-axis averaged).
  - Original 3D GLRLM (11): SRE, LRE, GLN, GLNN, RLN, RLNN, RP, LGLRE, HGLRE, SRLGLE, SRHGLE.
  - Original 3D GLSZM (11): SZE, LZE, GLN, GLNN, ZSN, ZSNN, ZP, LGLZE, HGLZE, ZoneEntropy, ZoneVariance.
  - LoG-filtered (sigma = 1.5 mm and 3.0 mm): 18 First-Order + 10 GLCM each (56 features).
  - 3D Haar Wavelet subbands (LLL, LLH, LHL, HHH): 14 First-Order + 6 GLCM each (80 features).

Total = 200 features per ROI (e.g., 4 ROIs -> 800 high-dimensional radiomics features per CT).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pywt
from scipy.ndimage import binary_erosion, gaussian_laplace, label as cc_label
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew


def _quantize_hu(vals: np.ndarray, bin_width: float = 25.0, hu_min: float = -1000.0, hu_max: float = 1000.0) -> Tuple[np.ndarray, int]:
    """Fixed bin-width IBSI discretization for CT HU values -> 1..N_bins."""
    clipped = np.clip(vals, hu_min, hu_max)
    q = np.floor((clipped - hu_min) / bin_width).astype(np.int32) + 1
    n_bins = int(math.ceil((hu_max - hu_min) / bin_width)) + 1
    q = np.clip(q, 1, n_bins)
    return q, n_bins


def _quantize_filtered(vol: np.ndarray, mask: np.ndarray, n_bins: int = 32) -> Tuple[np.ndarray, int]:
    """Robust P1-P99 fixed-bin-count discretization for LoG/Wavelet filtered volumes."""
    vals = vol[mask]
    if vals.size == 0:
        return np.zeros_like(vol, dtype=np.int32), n_bins
    lo, hi = np.percentile(vals, [1.0, 99.0])
    if hi - lo < 1e-6:
        q = np.ones_like(vol, dtype=np.int32)
        q[~mask] = 0
        return q, n_bins
    scaled = np.clip((vol - lo) / (hi - lo), 0.0, 1.0 - 1e-7)
    q = np.floor(scaled * n_bins).astype(np.int32) + 1
    q[~mask] = 0
    return q, n_bins


def compute_shape_3d(mask: np.ndarray, spacing: Tuple[float, float, float]) -> Dict[str, float]:
    """14 IBSI-aligned 3D shape features."""
    dz, dy, dx = spacing
    vox_mm3 = dz * dy * dx
    n_vox = int(mask.sum())
    out_keys = [
        "Shape_VoxelVolume_cc", "Shape_SurfaceArea_cm2", "Shape_SurfaceVolumeRatio",
        "Shape_Sphericity", "Shape_Compactness1", "Shape_Max3DDiameter_mm",
        "Shape_MajorAxis_mm", "Shape_MinorAxis_mm", "Shape_LeastAxis_mm",
        "Shape_Elongation", "Shape_Flatness", "Shape_BBox_SI_mm", "Shape_BBox_AP_mm", "Shape_BBox_LR_mm",
    ]
    if n_vox < 5:
        return {k: np.nan for k in out_keys}

    vol_mm3 = float(n_vox * vox_mm3)
    vol_cc = vol_mm3 / 1000.0

    # Exact face-counting surface area (mm^2)
    m = mask.astype(np.uint8)
    face_z = int(np.sum(m[1:, :, :] != m[:-1, :, :])) + int(m[0].sum()) + int(m[-1].sum())
    face_y = int(np.sum(m[:, 1:, :] != m[:, :-1, :])) + int(m[:, 0, :].sum()) + int(m[:, -1, :].sum())
    face_x = int(np.sum(m[:, :, 1:] != m[:, :, :-1])) + int(m[:, :, 0].sum()) + int(m[:, :, -1].sum())
    # Crofton-adjusted voxel surface area (~0.66 factor accounts for Manhattan staircase overestimation)
    area_mm2 = float(0.66 * (face_z * dy * dx + face_y * dz * dx + face_x * dz * dy))
    area_cm2 = area_mm2 / 100.0
    svr = area_mm2 / max(vol_mm3, 1e-6)
    sphericity = float((36.0 * math.pi * (vol_mm3 ** 2)) ** (1.0 / 3.0) / max(area_mm2, 1e-6))
    sphericity = min(sphericity, 1.0)
    compactness1 = float(vol_mm3 / max(math.sqrt(math.pi) * (area_mm2 ** 1.5), 1e-6))

    # Coordinates in mm
    zz, yy, xx = np.where(mask)
    bbox_si = float((zz.max() - zz.min() + 1) * dz)
    bbox_ap = float((yy.max() - yy.min() + 1) * dy)
    bbox_lr = float((xx.max() - xx.min() + 1) * dx)

    pts = np.column_stack([zz * dz, yy * dy, xx * dx])
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts_c, rowvar=False)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    major = float(4.0 * math.sqrt(eigvals[0]))
    minor = float(4.0 * math.sqrt(eigvals[1]))
    least = float(4.0 * math.sqrt(eigvals[2]))
    elongation = float(math.sqrt(eigvals[1] / max(eigvals[0], 1e-9)))
    flatness = float(math.sqrt(eigvals[2] / max(eigvals[0], 1e-9)))

    # Approximate Max 3D diameter from boundary points (fast exact on subsampled surface)
    eroded = binary_erosion(mask)
    surf = mask & (~eroded)
    sz, sy, sx = np.where(surf)
    if sz.size > 0:
        spts = np.column_stack([sz * dz, sy * dy, sx * dx])
        if len(spts) > 400:
            step = max(1, len(spts) // 400)
            spts = spts[::step]
        diff = spts[:, None, :] - spts[None, :, :]
        max_diam = float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))
    else:
        max_diam = float(math.sqrt(bbox_si**2 + bbox_ap**2 + bbox_lr**2))

    return {
        "Shape_VoxelVolume_cc": vol_cc,
        "Shape_SurfaceArea_cm2": area_cm2,
        "Shape_SurfaceVolumeRatio": svr,
        "Shape_Sphericity": sphericity,
        "Shape_Compactness1": compactness1,
        "Shape_Max3DDiameter_mm": max_diam,
        "Shape_MajorAxis_mm": major,
        "Shape_MinorAxis_mm": minor,
        "Shape_LeastAxis_mm": least,
        "Shape_Elongation": elongation,
        "Shape_Flatness": flatness,
        "Shape_BBox_SI_mm": bbox_si,
        "Shape_BBox_AP_mm": bbox_ap,
        "Shape_BBox_LR_mm": bbox_lr,
    }


def compute_first_order(vals: np.ndarray, vox_mm3: float, prefix: str, compact: bool = False) -> Dict[str, float]:
    """18 (full) or 14 (compact) IBSI First-Order intensity features."""
    full_keys = [
        "Mean", "Median", "Std", "Var", "Skew", "Kurtosis",
        "Energy", "TotalEnergy", "Entropy", "Uniformity",
        "Min", "Max", "Range", "P10", "P90", "IQR", "MAD", "RMS",
    ]
    comp_keys = [
        "Mean", "Median", "Std", "Skew", "Kurtosis",
        "Energy", "Entropy", "Uniformity",
        "P10", "P90", "IQR", "MAD", "RMS", "Range",
    ]
    keys = comp_keys if compact else full_keys
    if vals.size < 5:
        return {f"{prefix}_FO_{k}": np.nan for k in keys}

    v = vals.astype(np.float64)
    mean_v = float(np.mean(v))
    med_v = float(np.median(v))
    std_v = float(np.std(v))
    var_v = float(std_v * std_v)
    sk_v = float(sp_skew(v)) if std_v > 1e-8 else 0.0
    ku_v = float(sp_kurtosis(v)) if std_v > 1e-8 else 0.0
    energy = float(np.sum(v * v))
    tot_energy = float(energy * vox_mm3)
    rms = float(math.sqrt(energy / v.size))
    p10, p25, p75, p90 = [float(x) for x in np.percentile(v, [10, 25, 75, 90])]
    vmin, vmax = float(np.min(v)), float(np.max(v))
    iqr = p75 - p25
    mad = float(np.mean(np.abs(v - mean_v)))

    # Histogram entropy & uniformity (32 bins across P1-P99)
    lo, hi = np.percentile(v, [1.0, 99.0])
    if hi - lo < 1e-6:
        ent, unif = 0.0, 1.0
    else:
        hist, _ = np.histogram(np.clip(v, lo, hi), bins=32, range=(lo, hi))
        p = hist.astype(np.float64)
        p = p[p > 0] / p.sum()
        ent = float(-np.sum(p * np.log2(p)))
        unif = float(np.sum(p * p))

    d = {
        "Mean": mean_v, "Median": med_v, "Std": std_v, "Var": var_v,
        "Skew": sk_v, "Kurtosis": ku_v, "Energy": energy, "TotalEnergy": tot_energy,
        "Entropy": ent, "Uniformity": unif, "Min": vmin, "Max": vmax,
        "Range": vmax - vmin, "P10": p10, "P90": p90, "IQR": iqr, "MAD": mad, "RMS": rms,
    }
    return {f"{prefix}_FO_{k}": d[k] for k in keys}


def compute_glcm_3d(q_vol: np.ndarray, mask: np.ndarray, n_bins: int, prefix: str, compact: bool = False) -> Dict[str, float]:
    """Vectorized 3D symmetric GLCM across 7 principal 3D offsets (4 in-plane + 3 out-of-plane)."""
    full_keys = [
        "Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation",
        "ASM", "JointEntropy", "IDM", "ClusterShade", "ClusterProminence",
    ]
    comp_keys = ["Contrast", "Homogeneity", "Energy", "Correlation", "JointEntropy", "IDM"]
    keys = comp_keys if compact else full_keys
    if int(mask.sum()) < 10:
        return {f"{prefix}_GLCM_{k}": np.nan for k in keys}

    offsets = [(0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, -1), (1, 0, 0), (1, 0, 1), (1, 1, 0)]
    mat = np.zeros((n_bins, n_bins), dtype=np.float64)
    Z, Y, X = q_vol.shape
    for dz, dy, dx in offsets:
        z0 = slice(max(0, -dz), Z - max(0, dz))
        z1 = slice(max(0, dz), Z - max(0, -dz))
        y0 = slice(max(0, -dy), Y - max(0, dy))
        y1 = slice(max(0, dy), Y - max(0, -dy))
        x0 = slice(max(0, -dx), X - max(0, dx))
        x1 = slice(max(0, dx), X - max(0, -dx))
        valid = mask[z0, y0, x0] & mask[z1, y1, x1]
        if not np.any(valid):
            continue
        a = q_vol[z0, y0, x0][valid] - 1
        b = q_vol[z1, y1, x1][valid] - 1
        idx = a * n_bins + b
        counts = np.bincount(idx, minlength=n_bins * n_bins).reshape(n_bins, n_bins)
        mat += counts + counts.T

    tot = mat.sum()
    if tot <= 0:
        return {f"{prefix}_GLCM_{k}": np.nan for k in keys}
    P = mat / tot
    levels = np.arange(1, n_bins + 1, dtype=np.float64)
    I, J = np.meshgrid(levels, levels, indexing="ij")
    diff = I - J
    adiff = np.abs(diff)
    contrast = float(np.sum(P * (diff ** 2)))
    dissim = float(np.sum(P * adiff))
    homog = float(np.sum(P / (1.0 + adiff)))
    idm = float(np.sum(P / (1.0 + diff ** 2)))
    asm = float(np.sum(P * P))
    energy = float(math.sqrt(asm))
    nz = P[P > 0]
    jent = float(-np.sum(nz * np.log2(nz)))

    px = P.sum(axis=1)
    mu = float(np.sum(levels * px))
    sig = float(math.sqrt(max(np.sum(((levels - mu) ** 2) * px), 1e-12)))
    corr = float(np.sum(P * (I - mu) * (J - mu)) / (sig * sig))
    s_mu = (I + J - 2.0 * mu)
    cshade = float(np.sum(P * (s_mu ** 3)))
    cprom = float(np.sum(P * (s_mu ** 4)))

    d = {
        "Contrast": contrast, "Dissimilarity": dissim, "Homogeneity": homog,
        "Energy": energy, "Correlation": corr, "ASM": asm, "JointEntropy": jent,
        "IDM": idm, "ClusterShade": cshade, "ClusterProminence": cprom,
    }
    return {f"{prefix}_GLCM_{k}": d[k] for k in keys}


def compute_glrlm_3d(q_vol: np.ndarray, mask: np.ndarray, n_bins: int, prefix: str) -> Dict[str, float]:
    """3D Gray-Level Run-Length Matrix along X, Y, Z axes (11 IBSI features)."""
    keys = ["SRE", "LRE", "GLN", "GLNN", "RLN", "RLNN", "RP", "LGLRE", "HGLRE", "SRLGLE", "SRHGLE"]
    n_vox = int(mask.sum())
    if n_vox < 10:
        return {f"{prefix}_GLRLM_{k}": np.nan for k in keys}

    q = np.where(mask, q_vol, 0)
    max_len = max(q.shape)
    rlm = np.zeros((n_bins, max_len), dtype=np.float64)

    def _accumulate_1d(arr_2d: np.ndarray) -> None:
        # arr_2d shape: (N_lines, L)
        L = arr_2d.shape[1]
        if L == 0:
            return
        # Pad with 0 on both ends to detect run starts & ends cleanly
        padded = np.pad(arr_2d, ((0, 0), (1, 1)), mode="constant", constant_values=0)
        diffs = padded[:, 1:] != padded[:, :-1]
        for row_idx in range(arr_2d.shape[0]):
            row = arr_2d[row_idx]
            if not np.any(row):
                continue
            ch = np.flatnonzero(diffs[row_idx])
            starts = ch[:-1]
            ends = ch[1:]
            vals = row[starts]
            valid = vals > 0
            if not np.any(valid):
                continue
            g = vals[valid] - 1
            r = (ends[valid] - starts[valid]) - 1
            np.add.at(rlm, (g, r), 1.0)

    # X-axis lines
    _accumulate_1d(q.reshape(-1, q.shape[2]))
    # Y-axis lines
    _accumulate_1d(np.transpose(q, (0, 2, 1)).reshape(-1, q.shape[1]))
    # Z-axis lines
    _accumulate_1d(np.transpose(q, (1, 2, 0)).reshape(-1, q.shape[0]))

    Nr = float(rlm.sum())
    if Nr <= 0:
        return {f"{prefix}_GLRLM_{k}": np.nan for k in keys}

    i = np.arange(1, n_bins + 1, dtype=np.float64)[:, None]
    j = np.arange(1, max_len + 1, dtype=np.float64)[None, :]
    g_sum = rlm.sum(axis=1)
    r_sum = rlm.sum(axis=0)

    sre = float(np.sum(rlm / (j ** 2)) / Nr)
    lre = float(np.sum(rlm * (j ** 2)) / Nr)
    gln = float(np.sum(g_sum ** 2) / Nr)
    glnn = float(gln / Nr)
    rln = float(np.sum(r_sum ** 2) / Nr)
    rlnn = float(rln / Nr)
    rp = float(Nr / (3.0 * n_vox))
    lglre = float(np.sum(rlm / (i ** 2)) / Nr)
    hglre = float(np.sum(rlm * (i ** 2)) / Nr)
    srlgle = float(np.sum(rlm / ((i ** 2) * (j ** 2))) / Nr)
    srhgle = float(np.sum(rlm * (i ** 2) / (j ** 2)) / Nr)

    d = {
        "SRE": sre, "LRE": lre, "GLN": gln, "GLNN": glnn, "RLN": rln, "RLNN": rlnn,
        "RP": rp, "LGLRE": lglre, "HGLRE": hglre, "SRLGLE": srlgle, "SRHGLE": srhgle,
    }
    return {f"{prefix}_GLRLM_{k}": d[k] for k in keys}


def compute_glszm_3d(q_vol: np.ndarray, mask: np.ndarray, n_bins: int, prefix: str) -> Dict[str, float]:
    """3D Gray-Level Size Zone Matrix (26-connected, 11 IBSI features)."""
    keys = ["SZE", "LZE", "GLN", "GLNN", "ZSN", "ZSNN", "ZP", "LGLZE", "HGLZE", "ZoneEntropy", "ZoneVariance"]
    n_vox = int(mask.sum())
    if n_vox < 10:
        return {f"{prefix}_GLSZM_{k}": np.nan for k in keys}

    q = np.where(mask, q_vol, 0)
    uniq_g = np.unique(q[mask])
    struct = np.ones((3, 3, 3), dtype=np.int32)
    zones_g = []
    zones_s = []
    for g in uniq_g:
        lbl, n_cc = cc_label(q == g, structure=struct)
        if n_cc == 0:
            continue
        sizes = np.bincount(lbl.ravel())[1:]
        zones_g.append(np.full(len(sizes), g, dtype=np.float64))
        zones_s.append(sizes.astype(np.float64))

    if not zones_g:
        return {f"{prefix}_GLSZM_{k}": np.nan for k in keys}

    zg = np.concatenate(zones_g)
    zs = np.concatenate(zones_s)
    Nz = float(len(zs))

    sze = float(np.sum(1.0 / (zs ** 2)) / Nz)
    lze = float(np.sum(zs ** 2) / Nz)
    _, g_counts = np.unique(zg, return_counts=True)
    _, s_counts = np.unique(zs, return_counts=True)
    gln = float(np.sum(g_counts.astype(np.float64) ** 2) / Nz)
    glnn = float(gln / Nz)
    zsn = float(np.sum(s_counts.astype(np.float64) ** 2) / Nz)
    zsnn = float(zsn / Nz)
    zp = float(Nz / n_vox)
    lglze = float(np.sum(1.0 / (zg ** 2)) / Nz)
    hglze = float(np.sum(zg ** 2) / Nz)

    # Joint (g, s) probabilities for ZoneEntropy
    pairs = np.column_stack([zg, zs])
    _, p_counts = np.unique(pairs, axis=0, return_counts=True)
    p = p_counts.astype(np.float64) / Nz
    zent = float(-np.sum(p * np.log2(p)))
    zvar = float(np.var(zs))

    d = {
        "SZE": sze, "LZE": lze, "GLN": gln, "GLNN": glnn, "ZSN": zsn, "ZSNN": zsnn,
        "ZP": zp, "LGLZE": lglze, "HGLZE": hglze, "ZoneEntropy": zent, "ZoneVariance": zvar,
    }
    return {f"{prefix}_GLSZM_{k}": d[k] for k in keys}


def extract_roi_radiomics_200(
    hu_vol: np.ndarray,
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
    roi_prefix: str,
) -> Dict[str, float]:
    """Extract 200 IBSI-aligned 3D radiomics features for one ROI on a cropped sub-volume."""
    dz, dy, dx = spacing
    vox_mm3 = float(dz * dy * dx)

    # Crop tightly around ROI with padding for LoG & Wavelet
    if not np.any(mask) or int(mask.sum()) < 10:
        # Return all-NaN schema with exact 200 keys
        dummy = np.zeros((4, 4, 4), dtype=np.float32)
        dmask = np.zeros((4, 4, 4), dtype=bool)
        out = {}
        out.update(compute_shape_3d(dmask, spacing))
        out.update(compute_first_order(np.array([]), vox_mm3, "Orig", compact=False))
        out.update(compute_glcm_3d(dummy.astype(np.int32), dmask, 32, "Orig", compact=False))
        out.update(compute_glrlm_3d(dummy.astype(np.int32), dmask, 32, "Orig"))
        out.update(compute_glszm_3d(dummy.astype(np.int32), dmask, 32, "Orig"))
        for sig_tag in ("LoG15", "LoG30"):
            out.update(compute_first_order(np.array([]), vox_mm3, sig_tag, compact=False))
            out.update(compute_glcm_3d(dummy.astype(np.int32), dmask, 32, sig_tag, compact=False))
        for sb in ("WavLLL", "WavLLH", "WavLHL", "WavHHH"):
            out.update(compute_first_order(np.array([]), vox_mm3, sb, compact=True))
            out.update(compute_glcm_3d(dummy.astype(np.int32), dmask, 32, sb, compact=True))
        return {f"{roi_prefix}_{k}": np.nan for k in out.keys()}

    zz, yy, xx = np.where(mask)
    pad_z = max(2, int(math.ceil(6.0 / dz)))
    pad_y = max(4, int(math.ceil(8.0 / dy)))
    pad_x = max(4, int(math.ceil(8.0 / dx)))
    z0, z1 = max(0, int(zz.min()) - pad_z), min(hu_vol.shape[0], int(zz.max()) + pad_z + 1)
    y0, y1 = max(0, int(yy.min()) - pad_y), min(hu_vol.shape[1], int(yy.max()) + pad_y + 1)
    x0, x1 = max(0, int(xx.min()) - pad_x), min(hu_vol.shape[2], int(xx.max()) + pad_x + 1)

    sub_hu = hu_vol[z0:z1, y0:y1, x0:x1].astype(np.float32)
    sub_m = mask[z0:z1, y0:y1, x0:x1]

    out: Dict[str, float] = {}
    # 1. Shape 3D (14)
    out.update(compute_shape_3d(sub_m, spacing))

    # 2. Original First-Order (18) + GLCM (10) + GLRLM (11) + GLSZM (11)
    vals = sub_hu[sub_m]
    out.update(compute_first_order(vals, vox_mm3, "Orig", compact=False))
    q_orig, n_bins = _quantize_hu(sub_hu, bin_width=25.0)
    q_orig[~sub_m] = 0
    out.update(compute_glcm_3d(q_orig, sub_m, n_bins, "Orig", compact=False))
    out.update(compute_glrlm_3d(q_orig, sub_m, n_bins, "Orig"))
    out.update(compute_glszm_3d(q_orig, sub_m, n_bins, "Orig"))

    # 3. LoG sigma = 1.5 mm and 3.0 mm (28 * 2 = 56)
    for sig_mm, tag in ((1.5, "LoG15"), (3.0, "LoG30")):
        sig_vox = (sig_mm / dz, sig_mm / dy, sig_mm / dx)
        log_vol = gaussian_laplace(sub_hu, sigma=sig_vox)
        out.update(compute_first_order(log_vol[sub_m], vox_mm3, tag, compact=False))
        q_log, nb_log = _quantize_filtered(log_vol, sub_m, n_bins=32)
        out.update(compute_glcm_3d(q_log, sub_m, nb_log, tag, compact=False))

    # 4. 3D Haar Wavelet (4 key subbands: LLL, LLH, LHL, HHH -> 20 * 4 = 80)
    # Pad to even dimensions >= 4 for clean 1-level 3D DWT
    pz = max(4, sub_hu.shape[0] + (sub_hu.shape[0] % 2))
    py = max(4, sub_hu.shape[1] + (sub_hu.shape[1] % 2))
    px = max(4, sub_hu.shape[2] + (sub_hu.shape[2] % 2))
    vol_p = np.pad(sub_hu, ((0, pz - sub_hu.shape[0]), (0, py - sub_hu.shape[1]), (0, px - sub_hu.shape[2])), mode="edge")
    m_p = np.pad(sub_m, ((0, pz - sub_m.shape[0]), (0, py - sub_m.shape[1]), (0, px - sub_m.shape[2])), mode="constant", constant_values=False)
    # Downsample mask to DWT subband grid (any voxel inside 2x2x2 block)
    m_half = m_p.reshape(pz // 2, 2, py // 2, 2, px // 2, 2).any(axis=(1, 3, 5))
    coeffs = pywt.dwtn(vol_p, wavelet="haar", axes=(0, 1, 2))
    half_vox_mm3 = vox_mm3 * 8.0
    for key_wt, tag in (("aaa", "WavLLL"), ("aad", "WavLLH"), ("ada", "WavLHL"), ("ddd", "WavHHH")):
        sb_vol = coeffs[key_wt].astype(np.float32)
        out.update(compute_first_order(sb_vol[m_half], half_vox_mm3, tag, compact=True))
        q_w, nb_w = _quantize_filtered(sb_vol, m_half, n_bins=32)
        out.update(compute_glcm_3d(q_w, m_half, nb_w, tag, compact=True))

    return {f"{roi_prefix}_{k}": float(v) if np.isfinite(v) else np.nan for k, v in out.items()}
