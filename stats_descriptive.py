"""Audited descriptive statistics, cohort balance, temporal-drift, and univariate correlation analysis for the frozen 272-patient cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, kurtosis, levene, mannwhitneyu, skew, spearmanr

from models import AXES, DIMENSION, TRAIN_LENGTH
from run_evaluation import DEFAULT_WORKSPACE, load_frozen_272_cohort, require, sha256_file, write_json


DEFAULT_STATS_OUT = "固定272例基线与摆位分布统计学分析_20261123_v1"

CONTINUOUS_VARS: tuple[tuple[str, str], ...] = (
    ("age_yr", "年龄 (岁)"),
    ("height_cm", "身高 (cm)"),
    ("weight_kg", "体重 (kg)"),
    ("bmi_kg_m2", "BMI (kg/m²)"),
    ("sbp_mmhg", "收缩压 (mmHg)"),
    ("dbp_mmhg", "舒张压 (mmHg)"),
    ("body_lr_mm", "计划CT体廓左右径 (mm)"),
    ("body_ap_mm", "计划CT体廓前后径 (mm)"),
    ("lateral_soft_tissue_thickness_mm", "侧方软组织厚度 (mm)"),
    ("target_level_fat_percent", "靶区层面局部脂肪占比 (%)"),
    ("lateral_soft_tissue_fat_percent", "侧方软组织脂肪占比 (%)"),
    ("head_center_distance_mm", "双侧股骨头中心距 (mm)"),
    ("head_L_minus_R_ap_mm", "股骨头双侧前后差 L-R (mm)"),
    ("head_L_minus_R_si_mm", "股骨头双侧头脚差 L-R (mm)"),
    ("hip_mean_radius_mm", "股骨头均半径 (mm)"),
    ("hip_radius_diff_mm", "股骨头半径差 L-R (mm)"),
)

BINARY_VARS: tuple[tuple[str, str], ...] = (
    ("diabetes_bin", "糖尿病史 (有)"),
    ("gout_bin", "痛风史 (有)"),
    ("body_fat_available", "计划CT体廓与脂肪质控PASS"),
    ("bone_available", "双侧股骨头骨性质控PASS"),
)


def _fmt_cont(arr: np.ndarray) -> tuple[int, float, float, float, float, float]:
    vals = arr[np.isfinite(arr)]
    if len(vals) == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    q25, med, q75 = np.quantile(vals, (0.25, 0.50, 0.75))
    return int(len(vals)), float(vals.mean()), float(vals.std(ddof=1)), float(med), float(q25), float(q75)


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaN."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if len(valid) == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m, dtype=float)
    res[order] = adj
    out[valid] = res
    return out


def build_table1_baseline(cohort: dict[str, Any]) -> pd.DataFrame:
    """Table 1: Baseline clinical, CT body/fat, and bone balance (All 272, Calendar 214 vs 54, 12 vs 16 fx)."""
    keys = cohort["keys"]
    bf = cohort["baseline_features"].loc[keys].copy()
    bf["course_16"] = [1.0 if cohort["counts"][k] == 16 else 0.0 for k in keys]
    bf["fixed_ref"] = [1.0 if cohort["fixed_unique_reference"][k] else 0.0 for k in keys]
    bf["strict_norm"] = [1.0 if cohort["strict_NORMAL"][k] else 0.0 for k in keys]

    cal_tr, cal_te = cohort["splits"]["calendar_forward"]
    k12 = [k for k in keys if cohort["counts"][k] == 12]
    k16 = [k for k in keys if cohort["counts"][k] == 16]

    rows: list[dict[str, Any]] = []
    for col, label in CONTINUOUS_VARS:
        n_all, m_all, sd_all, med_all, q25_all, q75_all = _fmt_cont(bf[col].to_numpy(float))
        n_tr, m_tr, sd_tr, med_tr, q25_tr, q75_tr = _fmt_cont(bf.loc[cal_tr, col].to_numpy(float))
        n_te, m_te, sd_te, med_te, q25_te, q75_te = _fmt_cont(bf.loc[cal_te, col].to_numpy(float))
        v_tr = bf.loc[cal_tr, col].dropna().to_numpy(float)
        v_te = bf.loc[cal_te, col].dropna().to_numpy(float)
        p_cal = float(mannwhitneyu(v_tr, v_te, alternative="two-sided").pvalue) if len(v_tr) > 0 and len(v_te) > 0 else float("nan")

        v_12 = bf.loc[k12, col].dropna().to_numpy(float)
        v_16 = bf.loc[k16, col].dropna().to_numpy(float)
        p_len = float(mannwhitneyu(v_12, v_16, alternative="two-sided").pvalue) if len(v_12) > 0 and len(v_16) > 0 else float("nan")

        rows.append(
            {
                "变量": label,
                "类型": "连续",
                "全队列可用数": n_all,
                "全队列_均值±SD": f"{m_all:.2f} ± {sd_all:.2f}",
                "全队列_中位数[IQR]": f"{med_all:.2f} [{q25_all:.2f}, {q75_all:.2f}]",
                "日历训练214_可用数": n_tr,
                "日历训练214_中位数[IQR]": f"{med_tr:.2f} [{q25_tr:.2f}, {q75_tr:.2f}]",
                "日历留出54_可用数": n_te,
                "日历留出54_中位数[IQR]": f"{med_te:.2f} [{q25_te:.2f}, {q75_te:.2f}]",
                "日历214vs54_p值": p_cal,
                "疗程12vs16_p值": p_len,
            }
        )

    all_binary = (*BINARY_VARS, ("course_16", "16次候选日疗程"), ("fixed_ref", "共同唯一参考CT"), ("strict_norm", "严格NORMAL正碳离子"))
    for col, label in all_binary:
        s_all = bf[col].to_numpy(float)
        s_tr = bf.loc[cal_tr, col].to_numpy(float)
        s_te = bf.loc[cal_te, col].to_numpy(float)
        s_12 = bf.loc[k12, col].to_numpy(float)
        s_16 = bf.loc[k16, col].to_numpy(float)

        c_tr, c_te = int(s_tr.sum()), int(s_te.sum())
        p_cal = float(fisher_exact([[c_tr, len(s_tr) - c_tr], [c_te, len(s_te) - c_te]]).pvalue)
        c_12, c_16 = int(s_12.sum()), int(s_16.sum())
        p_len = float(fisher_exact([[c_12, len(s_12) - c_12], [c_16, len(s_16) - c_16]]).pvalue) if col != "course_16" else float("nan")

        rows.append(
            {
                "变量": label,
                "类型": "分类",
                "全队列可用数": len(s_all),
                "全队列_均值±SD": f"{int(s_all.sum())} ({100.0 * s_all.mean():.1f}%)",
                "全队列_中位数[IQR]": "—",
                "日历训练214_可用数": len(s_tr),
                "日历训练214_中位数[IQR]": f"{c_tr} ({100.0 * s_tr.mean():.1f}%)",
                "日历留出54_可用数": len(s_te),
                "日历留出54_中位数[IQR]": f"{c_te} ({100.0 * s_te.mean():.1f}%)",
                "日历214vs54_p值": p_cal,
                "疗程12vs16_p值": p_len,
            }
        )

    return pd.DataFrame(rows)


def build_table2_setup_distribution_and_drift(cohort: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 2: Overall 3-axis setup error statistics (Van Herk M/Sigma/sigma, tails) + Calendar 214 vs 54 drift."""
    keys = cohort["keys"]
    seq = cohort["sequences"]
    cal_tr, cal_te = cohort["splits"]["calendar_forward"]

    def summarize_group(group_keys: list[str], window_label: str, use_all_records: bool) -> list[dict[str, Any]]:
        if use_all_records:
            all_obs = np.vstack([seq[k] for k in group_keys])
            p_means = np.vstack([seq[k].mean(axis=0) for k in group_keys])
            p_vars = np.vstack([seq[k].var(axis=0, ddof=1) for k in group_keys])
            within_res = np.vstack([seq[k] - seq[k].mean(axis=0, keepdims=True) for k in group_keys])
        else:
            cube = np.stack([seq[k][:TRAIN_LENGTH] for k in group_keys])  # (N, 12, 3)
            all_obs = cube.reshape(-1, DIMENSION)
            p_means = cube.mean(axis=1)
            p_vars = cube.var(axis=1, ddof=1)
            within_res = (cube - p_means[:, None, :]).reshape(-1, DIMENSION)

        # Lag-1 autocorrelation of within-patient centered F1-12 residuals
        cube12 = np.stack([seq[k][:TRAIN_LENGTH] for k in group_keys])
        c12 = cube12 - cube12.mean(axis=1, keepdims=True)
        out = []
        for a, ax in enumerate(AXES):
            x = all_obs[:, a]
            r = within_res[:, a]
            # Empirical lag-1 correlation across patients' F1-12 centered trajectories
            num = float(np.sum(c12[:, :-1, a] * c12[:, 1:, a]))
            den = float(np.sqrt(np.sum(c12[:, :-1, a] ** 2) * np.sum(c12[:, 1:, a] ** 2)))
            lag1_r = num / den if den > 0 else float("nan")
            out.append(
                {
                    "人群与窗口": window_label,
                    "方向": ax,
                    "患者数": len(group_keys),
                    "记录数": len(x),
                    "群体均值M_mm": float(x.mean()),
                    "总体SD_mm": float(x.std(ddof=1)),
                    "患者间系统误差Sigma_mm": float(p_means[:, a].std(ddof=1)),
                    "患者内随机误差RMS_sigma_mm": float(np.sqrt(p_vars[:, a].mean())),
                    "患者内残差偏度": float(skew(r)),
                    "患者内残差超额峰度": float(kurtosis(r, fisher=True)),
                    "F1_12滞后1阶相关": lag1_r,
                    "绝对值超5mm占比": float(np.mean(np.abs(x) > 5.0)),
                    "绝对值超10mm占比": float(np.mean(np.abs(x) > 10.0)),
                    "绝对值超15mm占比": float(np.mean(np.abs(x) > 15.0)),
                    "单日残差超10mm占比": float(np.mean(np.abs(r) > 10.0)),
                }
            )
        return out

    dist_rows = (
        summarize_group(keys, "全队列272例_全部候选记录(4232条)", use_all_records=True)
        + summarize_group(keys, "全队列272例_共同F1-12(3264条)", use_all_records=False)
        + summarize_group(cal_tr, "日历训练214例_共同F1-12", use_all_records=False)
        + summarize_group(cal_te, "日历留出54例_共同F1-12", use_all_records=False)
    )

    # Direct statistical drift tests: Calendar train 214 vs Calendar test 54 on patient-level F1-12 mean & SD
    c_tr = np.stack([seq[k][:TRAIN_LENGTH] for k in cal_tr])
    c_te = np.stack([seq[k][:TRAIN_LENGTH] for k in cal_te])
    drift_rows = []
    for a, ax in enumerate(AXES):
        m_tr, m_te = c_tr[:, :, a].mean(axis=1), c_te[:, :, a].mean(axis=1)
        sd_tr, sd_te = c_tr[:, :, a].std(axis=1, ddof=1), c_te[:, :, a].std(axis=1, ddof=1)
        max_dev_tr = np.max(np.abs(c_tr[:, :4, a] - c_tr[:, :4, a].mean(axis=1, keepdims=True)), axis=1)
        max_dev_te = np.max(np.abs(c_te[:, :4, a] - c_te[:, :4, a].mean(axis=1, keepdims=True)), axis=1)
        drift_rows.append(
            {
                "方向": ax,
                "训练214_患者均值SD(Sigma)_mm": float(m_tr.std(ddof=1)),
                "留出54_患者均值SD(Sigma)_mm": float(m_te.std(ddof=1)),
                "患者均值方差齐性Levene_p": float(levene(m_tr, m_te).pvalue),
                "患者均值位置MWU_p": float(mannwhitneyu(m_tr, m_te).pvalue),
                "训练214_患者内SD中位数_mm": float(np.median(sd_tr)),
                "留出54_患者内SD中位数_mm": float(np.median(sd_te)),
                "患者内SD分布MWU_p": float(mannwhitneyu(sd_tr, sd_te).pvalue),
                "训练214_F1_4最大偏离中位数_mm": float(np.median(max_dev_tr)),
                "留出54_F1_4最大偏离中位数_mm": float(np.median(max_dev_te)),
                "F1_4最大偏离MWU_p": float(mannwhitneyu(max_dev_tr, max_dev_te).pvalue),
            }
        )

    return pd.DataFrame(dist_rows), pd.DataFrame(drift_rows)


def build_table3_univariate_correlations(cohort: dict[str, Any]) -> pd.DataFrame:
    """Table 3: Univariate Spearman correlations between baseline clinical/CT/bone features and F5-12 mean/SD."""
    keys = cohort["keys"]
    bf = cohort["baseline_features"].loc[keys]
    cube = np.stack([cohort["sequences"][k][:TRAIN_LENGTH] for k in keys])  # (272, 12, 3)

    # Full-cohort OLS linear trend removal purely for descriptive univariate summary (never used in modeling!)
    days = np.arange(1, 13, dtype=float) - 4.0
    slope = np.array([np.polyfit(days, cube[:, :, a].mean(axis=0), 1)[0] for a in range(DIMENSION)])
    f5_12_detr = cube[:, 4:12, :] - (np.arange(5, 13, dtype=float) - 4.0)[None, :, None] * slope[None, None, :]
    f5_12_mean = f5_12_detr.mean(axis=1)  # (272, 3)
    f5_12_abs_mean = np.abs(f5_12_mean)
    f5_12_sd = f5_12_detr.std(axis=1, ddof=1)  # (272, 3)

    rows = []
    all_vars = (*CONTINUOUS_VARS, ("diabetes_bin", "糖尿病史 (有)"), ("gout_bin", "痛风史 (有)"))
    for col, label in all_vars:
        x_raw = bf[col].to_numpy(float)
        valid = np.isfinite(x_raw)
        n_v = int(valid.sum())
        for target_label, mat in (
            ("F5-12有符号持续偏移代理", f5_12_mean),
            ("F5-12绝对偏移幅值", f5_12_abs_mean),
            ("F5-12随机波动SD", f5_12_sd),
        ):
            for a, ax in enumerate(AXES):
                res = spearmanr(x_raw[valid], mat[valid, a])
                rows.append(
                    {
                        "特征": label,
                        "结局类型": target_label,
                        "方向": ax,
                        "可用人数": n_v,
                        "Spearman_r": float(res.statistic),
                        "p值": float(res.pvalue),
                    }
                )
    df = pd.DataFrame(rows)
    # Apply BH-FDR within each outcome family (3 axes x 18 features = 54 tests per family)
    df["FDR_q值"] = np.nan
    for outcome, idx in df.groupby("结局类型").groups.items():
        df.loc[idx, "FDR_q值"] = _bh_fdr(df.loc[idx, "p值"].to_numpy(float))
    return df


def execute_stats(workspace: Path, out_dir: Path) -> None:
    cohort = load_frozen_272_cohort(workspace, dicom_spot_checks=0)
    t1 = build_table1_baseline(cohort)
    t2_dist, t2_drift = build_table2_setup_distribution_and_drift(cohort)
    t3_corr = build_table3_univariate_correlations(cohort)

    for fname, frame in (
        ("表1_272例基线特征与均衡性检验.csv", t1),
        ("表2A_三轴摆位床移分布特征.csv", t2_dist),
        ("表2B_日历前推214vs54时间漂移检验.csv", t2_drift),
        ("表3_基线临床与CT骨性特征单因素Spearman相关.csv", t3_corr),
    ):
        frame.to_csv(out_dir / fname, index=False, encoding="utf-8-sig", float_format="%.6f")

    sig_corr = t3_corr[t3_corr["FDR_q值"] < 0.05].sort_values("FDR_q值")
    nom_corr = t3_corr[t3_corr["p值"] < 0.05].sort_values("p值").head(15)

    lines = [
        "# 固定272例前列腺碳离子放疗：基线特征、摆位分布与时间漂移统计学分析",
        "",
        "本报告仅基于冻结 272 例（4,232 条候选治疗日 SREG 记录，与剂量 20 例零交集）执行规范的描述性统计、分组均衡性检验、分布尾部与时间漂移诊断及单因素关联分析（Benjamini-Hochberg FDR 校正）。",
        "",
        "## 一、表 1：临床基线、计划 CT 体廓/脂肪与双侧股骨头特征及均衡性检验",
        "",
        "| 变量 | 可用数 | 全队列均值±SD / n(%) | 全队列中位数[IQR] | 日历训练214 | 日历留出54 | 214vs54 p | 12vs16次 p |",
        "|---|---:|---|---|---|---|---:|---:|",
    ]
    for r in t1.to_dict("records"):
        p1 = f"{r['日历214vs54_p值']:.4f}" if np.isfinite(r["日历214vs54_p值"]) else "—"
        p2 = f"{r['疗程12vs16_p值']:.4f}" if np.isfinite(r["疗程12vs16_p值"]) else "—"
        lines.append(
            f"| {r['变量']} | {r['全队列可用数']} | {r['全队列_均值±SD']} | {r['全队列_中位数[IQR]']} | "
            f"{r['日历训练214_中位数[IQR]']} | {r['日历留出54_中位数[IQR]']} | {p1} | {p2} |"
        )

    lines += [
        "",
        "## 二、表 2A：三轴有符号床移分布与系统/随机误差分解",
        "",
        "| 人群与窗口 | 方向 | 患者/记录 | 群体均值M mm | 患者间Σ mm | 患者内σ mm | 残差峰度 | 滞后1阶相关 | |x|>5mm | |x|>10mm | |r|>10mm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t2_dist.itertuples(index=False):
        lines.append(
            f"| {r.人群与窗口} | {r.方向} | {r.患者数}/{r.记录数} | {r.群体均值M_mm:+.2f} | {r.患者间系统误差Sigma_mm:.2f} | "
            f"{r.患者内随机误差RMS_sigma_mm:.2f} | {r.患者内残差超额峰度:.2f} | {r.F1_12滞后1阶相关:.3f} | "
            f"{r.绝对值超5mm占比:.1%} | {r.绝对值超10mm占比:.1%} | {r.单日残差超10mm占比:.1%} |"
        )

    lines += [
        "",
        "## 三、表 2B：日历前推早期训练（214 例）vs 后期留出（54 例）分布漂移检验",
        "",
        "| 方向 | 训练214 Σ mm | 留出54 Σ mm | Levene p | 均值MWU p | 训练214 患者内SD中位 | 留出54 患者内SD中位 | SD MWU p | 训练214 F1-4最大偏离 | 留出54 F1-4最大偏离 | F1-4偏离 MWU p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t2_drift.to_dict("records"):
        lines.append(
            f"| {r['方向']} | {r['训练214_患者均值SD(Sigma)_mm']:.2f} | {r['留出54_患者均值SD(Sigma)_mm']:.2f} | "
            f"{r['患者均值方差齐性Levene_p']:.4f} | {r['患者均值位置MWU_p']:.4f} | "
            f"{r['训练214_患者内SD中位数_mm']:.2f} | {r['留出54_患者内SD中位数_mm']:.2f} | {r['患者内SD分布MWU_p']:.4f} | "
            f"{r['训练214_F1_4最大偏离中位数_mm']:.2f} | {r['留出54_F1_4最大偏离中位数_mm']:.2f} | {r['F1_4最大偏离MWU_p']:.4f} |"
        )

    lines += [
        "",
        f"## 四、表 3：基线临床、体廓脂肪与骨性特征的单因素 Spearman 相关（共 {len(t3_corr)} 项检验）",
        "",
        f"- 经 Benjamini-Hochberg FDR 校正后 `q < 0.05` 的显著关联共 **{len(sig_corr)}** 项；未经校正 `p < 0.05` 的前若干名义关联如下：",
        "",
        "| 特征 | 结局类型 | 方向 | 可用人数 | Spearman r | 原始 p 值 | FDR q 值 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    show_corr = sig_corr if len(sig_corr) > 0 else nom_corr
    for r in show_corr.itertuples(index=False):
        lines.append(
            f"| {r.特征} | {r.结局类型} | {r.方向} | {r.可用人数} | {r.Spearman_r:+.3f} | {r.p值:.4f} | {r.FDR_q值:.4f} |"
        )

    lines += ["", "注：单因素相关仅作探索性描述，不用于特征筛选或模型训练；全部预测评估以独立外层折外与日历前推结果为准。", ""]
    (out_dir / "统计学分析报告.md").write_text("\n".join(lines), encoding="utf-8")

    write_json(out_dir / "input_sources.json", cohort["input_hashes"])
    manifest = {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in sorted(out_dir.rglob("*")) if p.is_file()}
    write_json(out_dir / "manifest.json", manifest)
    require(all(sha256_file(out_dir / rel) == h for rel, h in manifest.items()), "Stats manifest failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    out_dir = (args.out or (workspace / "outputs" / DEFAULT_STATS_OUT)).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing stats directory: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stats272_", dir=out_dir.parent) as tmp:
        staged = Path(tmp) / out_dir.name
        staged.mkdir()
        execute_stats(workspace, staged)
        staged.rename(out_dir)
    print(f"COMPLETE: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
