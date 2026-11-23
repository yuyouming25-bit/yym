"""Render the four English manuscript figures from frozen aggregate tables.

Run with Python 3.11, pandas and matplotlib:
    python plot_manuscript_figures.py --out PATH_TO_NEW_FIGURE_DIRECTORY

When --out is omitted, publish to the dated manuscript directory under the
data workspace. An existing output directory is preserved. The input files
are allowlisted and verified against their original SHA-256 manifests.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE = Path(r"F:\90例数据")
MODEL_DIR = "固定272例F4独立审查重写_20261123_v1"
STATS_DIR = "固定272例基线与摆位分布统计学分析_20261123_v1"
OUTPUT_DIR = "固定272例SCI论文方法结果与图表_20261123_v1"

MODEL_TABLES = {
    "primary": "主比较性能汇总.csv",
    "primary_pairs": "患者配对差值汇总.csv",
    "mechanisms": "机制拆解对比汇总.csv",
    "folds": "训练折参数与选参汇总.csv",
    "ml": "多模态ML主终点性能汇总.csv",
    "ml_pairs": "多模态ML配对增量汇总.csv",
    "sd": "次要终点_随机波动SD汇总.csv",
    "sd_pairs": "次要终点_SD配对差值.csv",
    "windows": "探索性_F4_F5_F6窗口更新与等待代价.csv",
}
STATS_TABLES = {
    "baseline": "表1_272例基线特征与均衡性检验.csv",
    "distribution": "表2A_三轴摆位床移分布特征.csv",
    "drift": "表2B_日历前推214vs54时间漂移检验.csv",
    "correlations": "表3_基线临床与CT骨性特征单因素Spearman相关.csv",
}

AXES = ("Lat", "Long", "Vert")
CV, CAL = "患者五折", "日历留出"
SPLITS = (CV, CAL)
SPLIT_LABEL = {CV: "Patient five-fold", CAL: "Calendar holdout"}
SPLIT_N = {CV: 272, CAL: 54}
COLORS = {CV: "#1E647A", CAL: "#A05A29"}
MARKERS = {CV: "o", CAL: "s"}
INK, MUTED, GRID = "#1C2830", "#54636B", "#DDE4E7"

GAUSS, PLANE = "Gaussian_RI_AR1", "VSOM_Anchor_Plane"
NUGGET, SHARED = "Gaussian_Nugget_AR1", "VSOM_Anchor_Shared"
MEAN4, OLD, CORR = "Mean4_Detrended", "Diag_OldRobust_p010", "Diag_OldRobust_CorrOnly_p010"
RAW, POOLED, EB = "Raw_F4_SD", "Pooled_Train_SD", "EB_Shrunk_SD"
XRAY, CLIN, BODY, BONE, MLP = (
    "ML_Huber_XrayOnly", "ML_Huber_Clin", "ML_Huber_Clin_BodyFat",
    "ML_Huber_All_Bone", "ML_MLP_All_Bone",
)
PRIMARY_LABEL = {
    MEAN4: "F1–4 mean", GAUSS: "Gaussian AR(1)", PLANE: "Plane VSOM",
    NUGGET: "Gaussian nugget", SHARED: "Shared VSOM", OLD: "Legacy robust",
    CORR: "Legacy correlation only",
}
SD_LABEL = {
    POOLED: "Pooled", RAW: "Raw F4 SD", EB: "EB shrinkage",
    "ML_SD_Ridge_XrayOnly": "Ridge · X-ray",
    "ML_SD_Ridge_All_Bone": "Ridge · all features",
    "ML_SD_MLP_XrayOnly": "MLP · X-ray",
    "ML_SD_MLP_All_Bone": "MLP · all features",
}
ML_LABEL = {
    GAUSS: "Gaussian AR(1)", XRAY: "X-ray Huber", CLIN: "+ Clinical",
    BODY: "+ Body/fat", BONE: "+ Bone", MLP: "All features · MLP",
}
FEATURE_LABEL = {
    "年龄 (岁)": "Age", "身高 (cm)": "Height", "体重 (kg)": "Weight",
    "BMI (kg/m²)": "BMI", "收缩压 (mmHg)": "Systolic BP", "舒张压 (mmHg)": "Diastolic BP",
    "糖尿病史 (有)": "Diabetes history", "痛风史 (有)": "Gout history",
    "计划CT体廓左右径 (mm)": "Body LR diameter", "计划CT体廓前后径 (mm)": "Body AP diameter",
    "侧方软组织厚度 (mm)": "Lateral tissue thickness", "靶区层面局部脂肪占比 (%)": "Target-level fat",
    "侧方软组织脂肪占比 (%)": "Lateral tissue fat", "双侧股骨头中心距 (mm)": "Femoral head distance",
    "股骨头双侧前后差 L-R (mm)": "Head AP difference", "股骨头双侧头脚差 L-R (mm)": "Head SI difference",
    "股骨头均半径 (mm)": "Mean head radius", "股骨头半径差 L-R (mm)": "Head radius difference",
}
FIGURE_WIDTH = 180 / 25.4
FIGURES = (
    "Fig1_Primary_Disentanglement",
    "Fig2_Secondary_Random_SD",
    "Fig3_Multimodal_Paradox",
    "Fig4_Window_Updating_Tradeoff",
)


def load_tables(workspace, model_tables, stats_tables):
    tables = {}
    hashes = {}
    for directory, names in ((MODEL_DIR, model_tables), (STATS_DIR, stats_tables)):
        root = workspace / "outputs" / directory
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
        for key, filename in names.items():
            payload = (root / filename).read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != manifest.get(filename):
                raise ValueError(f"Frozen input hash mismatch: {directory}/{filename}")
            tables[key] = pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
            hashes[f"{directory}/{filename}"] = digest
    return tables, hashes


def row(frame, **criteria):
    result = frame
    for key, value in criteria.items():
        result = result.loc[result[key] == value]
    if len(result) != 1:
        raise ValueError(f"Expected one aggregate row for {criteria}, found {len(result)}")
    return result.iloc[0]


def style():
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def title(ax, label, text):
    ax.set_title(f"{label}   {text}", loc="left", fontsize=9, fontweight="bold", pad=8)


def xgrid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def forest(ax, x, y, lo, hi, split, legend=None):
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt=MARKERS[split], color=COLORS[split],
                markersize=3.8, capsize=2, linewidth=1.05, label=legend, zorder=4)


def grouped_y(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    xgrid(ax)


def split_legend(ax, *, loc="upper center", anchor=(0.5, -0.21), counts=None):
    handles = [
        mpl.lines.Line2D([], [], marker=MARKERS[split], color=COLORS[split], linestyle="none",
                         markersize=4, label=f"{SPLIT_LABEL[split]} (n={(counts or SPLIT_N)[split]})")
        for split in SPLITS
    ]
    ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=2, borderaxespad=0)


def primary_figure(data):
    fig = plt.figure(figsize=(FIGURE_WIDTH, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.03, 1], height_ratios=[1.34, 1])
    ax = fig.add_subplot(grid[0, 0])
    pairs = data["primary_pairs"]
    methods = (MEAN4, NUGGET, PLANE, SHARED, OLD, CORR)
    for k, model in enumerate(methods):
        for j, split in enumerate(SPLITS):
            r = row(pairs, 验证=split, 组别="全部", 模型=model, 对照=GAUSS, 指标="代理MAE差_mm", 方向="三轴平均")
            forest(ax, r["配对差值"], k + (j - 0.5) * 0.28, r["区间下限95"], r["区间上限95"], split)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    grouped_y(ax, [PRIMARY_LABEL[m] for m in methods])
    ax.set_xlabel("Paired ΔMAE vs Gaussian AR(1) (mm)")
    title(ax, "a", "Persistent offset proxy")
    split_legend(ax, anchor=(0.43, -0.21))

    interval_grid = grid[0, 1].subgridspec(1, 2, wspace=0.02)
    cv_ax, is_ax = (fig.add_subplot(interval_grid[0, k]) for k in range(2))
    interval_methods = (GAUSS, NUGGET, PLANE, SHARED, OLD, CORR)
    for k, model in enumerate(interval_methods):
        for j, split in enumerate(SPLITS):
            r = row(data["primary"], 验证=split, 组别="全部", 模型=model)
            for panel, value in (
                (cv_ax, 100 * r["后续均值95覆盖率"]), (is_ax, r["后续均值95区间评分_mm"]),
            ):
                panel.plot(value, k + (j - 0.5) * 0.28, MARKERS[split], color=COLORS[split], markersize=4)
    grouped_y(cv_ax, [PRIMARY_LABEL[m].replace("Legacy correlation only", "Legacy corr. only") for m in interval_methods])
    grouped_y(is_ax, [""] * len(interval_methods))
    cv_ax.axvline(95, color=MUTED, linewidth=0.8, linestyle="--")
    cv_ax.set_xticks([92, 94, 96])
    cv_ax.set_xlabel("Coverage (%)")
    is_ax.set_xlabel("Interval score (mm)")
    title(cv_ax, "b", "95% proxy intervals")

    ax = fig.add_subplot(grid[1, 0])
    groups = (("早期一致", "Consistent"), ("早期矢状面不一致", "Sagittal discrepancy"))
    labels = []
    for k, (group, label) in enumerate(groups):
        counts = []
        for j, split in enumerate(SPLITS):
            r = row(pairs, 验证=split, 组别=group, 模型=PLANE, 对照=GAUSS, 指标="代理MAE差_mm", 方向="三轴平均")
            counts.append(int(r["患者数"]))
            forest(ax, r["配对差值"], k + (j - 0.5) * 0.29, r["区间下限95"], r["区间上限95"], split)
        labels.append(f"{label}\nn = {counts[0]} / {counts[1]}")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    grouped_y(ax, labels)
    ax.set_xlabel("Plane VSOM − Gaussian AR(1) ΔMAE (mm)")
    title(ax, "c", "Early-history subgroups")

    ax = fig.add_subplot(grid[1, 1])
    r = row(data["drift"], 方向="Vert")
    for k, (early, late) in enumerate((
        ("训练214_患者均值SD(Sigma)_mm", "留出54_患者均值SD(Sigma)_mm"),
        ("训练214_患者内SD中位数_mm", "留出54_患者内SD中位数_mm"),
        ("训练214_F1_4最大偏离中位数_mm", "留出54_F1_4最大偏离中位数_mm"),
    )):
        a, b = r[early], r[late]
        ax.hlines(k, b, a, color="#A6B3B9", linewidth=1.15)
        ax.plot(a, k, marker="o", color=COLORS[CV], markersize=4)
        ax.plot(b, k, marker="s", color=COLORS[CAL], markersize=4)
        ax.annotate(f"{a:.2f}", (a, k), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
        ax.annotate(f"{b:.2f}", (b, k), xytext=(-5, 0), textcoords="offset points", va="center", ha="right", fontsize=7)
    grouped_y(ax, ["Between-patient Σ", "Within-patient SD", "F1–4 max deviation"])
    ax.set_xlim(1.4, 5.8)
    ax.set_xlabel("Vertical correction (mm)")
    title(ax, "d", "Calendar drift")
    ax.text(0.02, 0.06, "■  Late (n = 54)", transform=ax.transAxes, color=COLORS[CAL], fontsize=7)
    ax.text(0.98, 0.06, "●  Early (n = 214)", transform=ax.transAxes, color=COLORS[CV], fontsize=7, ha="right")
    return fig


def secondary_figure(data):
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.44, 1], width_ratios=[1, 1.3])
    ax = fig.add_subplot(grid[0, 0])
    methods = (RAW, POOLED, EB)
    style_map = {RAW: ("#9CA9AF", "^"), POOLED: ("#4A5961", "s"), EB: ("#1E647A", "o")}
    ticks, ticklabels = [], []
    for j, split in enumerate(SPLITS):
        for k, axis in enumerate(AXES):
            y = j * 3.6 + k
            ticks.append(y)
            ticklabels.append(axis)
            for i, model in enumerate(methods):
                r = row(data["sd"], 验证=split, 模型=model)
                color, marker = style_map[model]
                ax.plot(r[f"{axis}_SD_MAE_mm"], y + (i - 1) * 0.22, marker, color=color, markersize=3.8)
    ax.axhline(2.8, color=GRID, linewidth=0.8)
    ax.set_yticks(ticks, ticklabels)
    ax.set_ylim(6.2, -0.6)
    ax.set_xlim(0.58, 2.55)
    xgrid(ax)
    ax.text(2.53, -0.23, "Five-fold\nn = 272", va="top", ha="right", fontsize=6.7, color=MUTED)
    ax.text(2.53, 3.40, "Calendar\nn = 54", va="top", ha="right", fontsize=6.7, color=MUTED)
    ax.legend(handles=[
        mpl.lines.Line2D([], [], color=color, marker=marker, linestyle="none", markersize=4, label=SD_LABEL[model])
        for model, (color, marker) in style_map.items()
    ], loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3)
    ax.set_xlabel("F5–12 SD proxy MAE (mm)")
    title(ax, "a", "Axis-specific SD prediction")

    ax = fig.add_subplot(grid[0, 1])
    methods = [RAW, EB, *list(SD_LABEL)[3:]]
    for k, model in enumerate(methods):
        for j, split in enumerate(SPLITS):
            r = row(data["sd_pairs"], 验证=split, 模型=model, 对照=POOLED, 方向="三轴平均")
            forest(ax, r["配对SD_MAE差_mm"], k + (j - 0.5) * 0.29, r["区间下限95_mm"], r["区间上限95_mm"], split)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    grouped_y(ax, [SD_LABEL[m] for m in methods])
    ax.set_xlabel("Paired ΔSD MAE vs pooled SD (mm)")
    title(ax, "b", "Patient-paired comparison")
    split_legend(ax, anchor=(0.5, -0.19))

    folds = data["folds"].set_index("划分", verify_integrity=True).loc[
        ["calendar_forward", *[f"patient_fold{k}" for k in range(1, 6)]]
    ]
    for j, (prefix, ylabel) in enumerate((
        ("SD_F4weight", "Weight (%)"), ("SD_d0", "Prior degrees of freedom"),
    )):
        ax = fig.add_subplot(grid[1, j])
        for axis, color, marker in zip(AXES, ("#1E647A", "#746292", "#A05A29"), ("o", "D", "^")):
            values = folds[f"{prefix}_{axis}"].to_numpy() * (100 if j == 0 else 1)
            ax.plot(range(6), values, linestyle="none", marker=marker, color=color, label=axis, markersize=4)
        ax.set_xticks(range(6), ["Cal.", "1", "2", "3", "4", "5"])
        ax.set_xlabel("Outer training split")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        if j == 0:
            ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.50))
            ax.set_xlim(-0.35, 6.5)
        title(ax, "cd"[j], ["F4 variance weight", "Empirical Bayes prior"][j])
    return fig


def multimodal_figure(data):
    fig = plt.figure(figsize=(FIGURE_WIDTH, 6.35), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.19, 1])
    left = grid[0, 0].subgridspec(2, 1, height_ratios=[22, 0.7])
    ax = fig.add_subplot(left[0])
    features = list(FEATURE_LABEL)
    outcomes = ("F5-12有符号持续偏移代理", "F5-12随机波动SD")
    corr = data["correlations"].set_index(["特征", "结局类型", "方向"], verify_integrity=True)
    keys = pd.MultiIndex.from_product([features, outcomes, AXES], names=corr.index.names)
    values = corr.loc[keys, "Spearman_r"].to_numpy().reshape(len(features), -1)
    q = corr.loc[keys, "FDR_q值"].to_numpy().reshape(values.shape)
    cm = mpl.colors.LinearSegmentedColormap.from_list("correlations", ["#306887", "#FAFAF8", "#AD5034"])
    mesh = ax.pcolormesh(values, cmap=cm, norm=mpl.colors.CenteredNorm(halfrange=0.30),
                         edgecolors="white", linewidth=0.5, shading="flat")
    ys, xs = np.where(q < 0.05)
    ax.scatter(xs + 0.5, ys + 0.5, marker="*", s=22, color=INK, edgecolors="white", linewidth=0.25)
    ax.axvline(3, linewidth=1.1, color="white")
    ax.hlines([8, 13], 0, 6, color=INK, linewidth=0.6)
    ax.set_xticks(np.arange(6) + 0.5, AXES * 2)
    ax.set_yticks(np.arange(len(features)) + 0.5, [FEATURE_LABEL[f] for f in features])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.text(0.25, 1.045, "Signed offset", transform=ax.transAxes, ha="center", fontsize=8)
    ax.text(0.75, 1.045, "Random SD", transform=ax.transAxes, ha="center", fontsize=8)
    ax.set_title("a   Baseline feature correlations", loc="left", fontsize=9, fontweight="bold", pad=39)
    cbar = fig.colorbar(mesh, cax=fig.add_subplot(left[1]), orientation="horizontal", ticks=[-0.3, 0, 0.3])
    cbar.outline.set_visible(False)
    cbar.solids.set_rasterized(False)
    cbar.set_label("Spearman ρ     ·     ★  BH q < 0.05")

    right = grid[0, 1].subgridspec(2, 1, hspace=0.14)
    methods = (GAUSS, XRAY, CLIN, BODY, BONE, MLP)
    colors = ("#1E647A", "#746292")
    scopes = ("全部队列", "体廓脂肪骨性全可用")
    for panel, (scope, scope_label, n_expected) in enumerate(zip(scopes, ("Full cohort", "Bone-QC matched"), (272, 130))):
        sub = right[panel].subgridspec(1, 2, width_ratios=[1.4, 1], wspace=0.04)
        da, ca = (fig.add_subplot(sub[0, k]) for k in range(2))
        color = colors[panel]
        for y, model in enumerate(methods):
            r = row(data["ml"], 验证=CV, 范围=scope, 模型=model)
            if r["患者数"] != n_expected:
                raise ValueError(f"Unexpected multimodal denominator: {scope}")
            ca.plot(100 * r["后续均值95覆盖率"], y, "o" if model != GAUSS else "s", color=color, markersize=3.7)
            if model in (GAUSS, XRAY):
                continue
            p = row(data["ml_pairs"], 验证=CV, 范围=scope, 模型=model, 对照=XRAY, 方向="三轴平均")
            x, lo, hi = p[["配对MAE差_mm", "区间下限95_mm", "区间上限95_mm"]]
            da.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="o", color=color, markersize=3.7,
                        linewidth=1.0, capsize=2)
        grouped_y(da, [ML_LABEL[m] for m in methods])
        grouped_y(ca, [""] * len(methods))
        da.axvline(0, color=MUTED, linewidth=0.8)
        ca.axvline(95, color=MUTED, linewidth=0.8, linestyle="--")
        da.set_xlim(-0.065, 0.095)
        da.set_xticks([-0.05, 0, 0.05])
        ca.set_xlim(91.4, 98.0)
        ca.set_xticks([92, 95, 98])
        if panel == 0:
            title(da, "b", f"{scope_label} (n = {n_expected})")
        else:
            da.set_title(f"{scope_label} (n = {n_expected})", loc="left", fontsize=8, fontweight="bold", pad=8)
            da.set_xlabel("ΔMAE vs X-ray Huber (mm)")
            ca.set_xlabel("95% coverage (%)")
    return fig


def window_figure(data):
    fig, axs = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 3.15), layout="constrained",
                            gridspec_kw={"width_ratios": [1.04, 0.83, 1.28]})
    windows = data["windows"]
    series = {}
    for split in SPLITS:
        for model in (GAUSS, PLANE):
            series[split, model] = pd.DataFrame([
                row(windows, 验证=split, 模型=model, 输入窗口N=n) for n in (4, 5, 6)
            ]).set_index("输入窗口N")
    for j, ((split, model), r) in enumerate(series.items()):
        color = COLORS[split]
        solid = model == GAUSS
        marker = MARKERS[split] if solid else ("^" if split == CV else "v")
        line = "-" if solid else "--"
        face = color if solid else "white"
        x = r.index.to_numpy() + (j - 1.5) * 0.07
        axs[0].plot(x, r["F7_12代理MAE_mm"], line, marker=marker, color=color,
                    markerfacecolor=face, markersize=4, linewidth=1)
        change = r["相对N4_模拟MSE差_mm2"].to_numpy()
        lo = r["MSE差下限95_mm2"].to_numpy()
        hi = r["MSE差上限95_mm2"].to_numpy()
        axs[2].errorbar(x[1:], change[1:], yerr=[change[1:] - lo[1:], hi[1:] - change[1:]],
                        fmt=line, marker=marker, color=color, markerfacecolor=face,
                        markersize=4, capsize=2, linewidth=1,
                        label=f"{SPLIT_LABEL[split]} (n={SPLIT_N[split]}) · {PRIMARY_LABEL[model]}")
    first = series[CV, GAUSS]
    for length, marker, color in ((12, "o", INK), (16, "s", "#74868D")):
        vals = 100 * first[f"疗程{length}次剩余可干预占比"]
        axs[1].plot(first.index, vals, marker=marker, color=color, linewidth=1.15, markersize=4,
                    label=f"{length} fractions")
    axs[1].legend(loc="upper right", bbox_to_anchor=(1.02, 0.98), borderaxespad=0)
    axs[2].axhline(0, linewidth=0.8, color=MUTED)
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.49, -0.24), ncol=1, borderaxespad=0)
    for ax, label, heading, ylabel in zip(
        axs, "abc", ("Common F7–12 target", "Course remaining", "Waiting-inclusive MSE"),
        ("F7–12 proxy MAE (mm)", "Fractions remaining (%)", "Paired ΔMSE vs F4 (mm²)"),
    ):
        title(ax, label, heading)
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.set_xlabel("Landmark")
        ax.set_ylabel(ylabel)
    for ax in axs[:2]:
        ax.set_xticks([4, 5, 6], ["F4", "F5", "F6"])
        ax.set_xlim(3.7, 6.3)
    axs[2].set_xticks([5, 6], ["F5", "F6"])
    axs[2].set_xlim(4.65, 6.35)
    return fig


def render(workspace, out):
    if out.exists():
        raise FileExistsError(f"Output must be a new directory: {out}")
    tables, _ = load_tables(workspace, MODEL_TABLES, STATS_TABLES)
    style()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".manuscript_figures_", dir=out.parent) as temporary:
        staged = Path(temporary) / "figures"
        staged.mkdir()
        for name, draw in zip(FIGURES, (primary_figure, secondary_figure, multimodal_figure, window_figure)):
            fig = draw(tables)
            try:
                fig.savefig(staged / f"{name}.png", dpi=300)
                fig.savefig(staged / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
            finally:
                plt.close(fig)
        staged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--out", type=Path, help="New output directory. Existing directories are preserved.")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    out = (args.out or (workspace / "outputs" / OUTPUT_DIR)).resolve()
    render(workspace, out)
    print(out)


if __name__ == "__main__":
    main()
