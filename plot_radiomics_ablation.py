# -*- coding: utf-8 -*-
"""Generate 600-DPI publication comparison figures for the High-Dimensional Radiomics Ablation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEST_DIR = Path(r"F:\90例数据\outputs\高维影像组学消融实验_20261216")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_rc20_comparison() -> Path:
    df = pd.read_csv(DEST_DIR / "rc20_radiomics_lopo_summary.csv")
    endpoints = ["CTV_V95_lt98", "Rectum_D2cc_gt405", "Rectum_V80_ge10", "Bladder_D2cc_gt410"]
    ep_labels = ["CTV V95<98%", "直肠 D2cc>405", "直肠 V80≥10cc", "膀胱 D2cc>410"]
    models = [
        ("SpatialPhysics_Main", "空间物理先验主模型 (<20参)", "#1F4E79"),
        ("Radiomics_LASSO_LR", "纯高维影像组学 (LASSO-LR)", "#C0504D"),
        ("Radiomics_LASSO_SVM", "纯高维影像组学 (SVM, 对标Gan2025)", "#E67E22"),
        ("Radiomics_RF", "纯高维影像组学 (随机森林)", "#8E44AD"),
        ("Fusion_Physics_Radiomics", "空间物理 + Δ影像组学融合", "#2E8B57"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    x = np.arange(len(endpoints))
    w = 0.16

    for i, (mkey, mlabel, col) in enumerate(models):
        sub = df[df["Model"] == mkey].set_index("Endpoint")
        aucs = [float(sub.loc[e, "AUROC"]) for e in endpoints]
        eces = [float(sub.loc[e, "ECE"]) for e in endpoints]
        offset = (i - (len(models) - 1) / 2.0) * w
        b1 = ax1.bar(x + offset, aucs, width=w * 0.92, label=mlabel, color=col, edgecolor="white", linewidth=0.5)
        ax2.bar(x + offset, eces, width=w * 0.92, label=mlabel, color=col, edgecolor="white", linewidth=0.5)
        for rect, val in zip(b1, aucs):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ep_labels, fontsize=10)
    ax1.set_ylim(0.0, 1.09)
    ax1.axhline(0.5, color="#888888", linestyle="--", linewidth=0.8)
    ax1.set_ylabel("20折 LOPO AUROC", fontsize=10.5)
    ax1.set_title("(A) 20例每日CT原位剂量预警：AUROC对比", fontsize=11.5, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax2.set_xticks(x)
    ax2.set_xticklabels(ep_labels, fontsize=10)
    ax2.set_ylabel("期望校准误差 ECE（越低越好）", fontsize=10.5)
    ax2.set_title("(B) 概率校准误差 ECE 对比", fontsize=11.5, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.09, 1, 1])
    out = DEST_DIR / "图1_20例每日CT高维影像组学与空间物理消融对比.png"
    fig.savefig(out, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_248_comparison() -> Path:
    df = pd.read_csv(DEST_DIR / "cohort248_radiomics_holdout_summary.csv")
    axes_list = ["Lat", "Long", "Vert"]
    ax_labels = ["左右方向 (Lat)", "头脚方向 (Long)", "前后方向 (Vert)"]
    models = [
        ("Explicit_CT_Physics", "显式CT物理特征 (92维)", "#1F4E79"),
        ("Radiomics_ElasticNet", "纯高维影像组学 (ElasticNet)", "#C0504D"),
        ("Radiomics_LASSO_SVM", "纯高维影像组学 (SVM)", "#E67E22"),
        ("Radiomics_RF", "纯高维影像组学 (随机森林)", "#8E44AD"),
        ("Fusion_Physics_Radiomics", "显式物理 + 影像组学融合", "#2E8B57"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=300)
    x = np.arange(len(axes_list))
    w = 0.16

    for i, (mkey, mlabel, col) in enumerate(models):
        sub = df[df["Model"] == mkey].set_index("Axis")
        aucs = [float(sub.loc[a, "Holdout_AUROC"]) for a in axes_list]
        maes = [float(sub.loc[a, "Holdout_MAE_mm"]) for a in axes_list]
        offset = (i - (len(models) - 1) / 2.0) * w
        b1 = ax1.bar(x + offset, aucs, width=w * 0.92, label=mlabel, color=col, edgecolor="white", linewidth=0.5)
        b2 = ax2.bar(x + offset, maes, width=w * 0.92, label=mlabel, color=col, edgecolor="white", linewidth=0.5)
        for rect, val in zip(b1, aucs):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        for rect, val in zip(b2, maes):
            ax2.text(rect.get_x() + rect.get_width() / 2.0, val + 0.018, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ax_labels, fontsize=10)
    ax1.set_ylim(0.30, 0.95)
    ax1.axhline(0.5, color="#888888", linestyle="--", linewidth=0.8)
    ax1.set_ylabel("48例冻结测试集 高波动风险 AUROC", fontsize=10.5)
    ax1.set_title("(A) 248例计划CT摆位高波动筛查：AUROC对比", fontsize=11.5, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax2.set_xticks(x)
    ax2.set_xticklabels(ax_labels, fontsize=10)
    ax2.set_ylabel("48例冻结测试集 摆位波动 MAE (mm)", fontsize=10.5)
    ax2.set_title("(B) 摆位波动连续回归误差 MAE 对比", fontsize=11.5, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.09, 1, 1])
    out = DEST_DIR / "图2_248例计划CT高维影像组学与显式物理消融对比.png"
    fig.savefig(out, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    if (DEST_DIR / "rc20_radiomics_lopo_summary.csv").exists():
        p1 = plot_rc20_comparison()
        print("Saved:", p1)
    if (DEST_DIR / "cohort248_radiomics_holdout_summary.csv").exists():
        p2 = plot_248_comparison()
        print("Saved:", p2)
