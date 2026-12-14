"""Exploratory F4 elastic-net comparison on the frozen or synthetic cohort.

Predict the F5–12 mean proxy directly from the 12 signed F1–4 observations.
Fit detrending, scaling, and model selection inside the relevant training folds.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from models import AXES, DIMENSION, REFERENCE_RECORD, TRAIN_LENGTH, VSOMPredictor
from models import detrend_window_mean, fit_gaussian_reml
from run_evaluation import DEFAULT_BOOTSTRAP, DEFAULT_SEED, DEFAULT_WORKSPACE
from run_evaluation import _bootstrap_mean_ci, generate_synthetic_cohort, load_frozen_272_cohort
from run_evaluation import require, sha256_file, write_json


ELASTIC_NET = "ElasticNet_F4"
GAUSSIAN_PROXY = "Gaussian_RI_AR1_后续均值"
GAUSSIAN_PERSISTENT = "Gaussian_RI_AR1_持续偏移"
MEAN4 = "Mean4_Detrended"
BASELINES = (GAUSSIAN_PROXY, GAUSSIAN_PERSISTENT, MEAN4)
ALPHAS = tuple(float(alpha) for alpha in np.geomspace(3.0, 0.001, 17))
L1_RATIOS = (0.10, 0.25, 0.50, 0.75, 0.90)
INNER_FOLDS = 4
KEY_COLUMNS = ["验证", "划分", "研究编号", "方向"]
TARGET_COLUMN = "F5–12去趋势均值_mm"


def fit_outer_fold(
    training: np.ndarray, test_history: np.ndarray, seed: int
) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict]]:
    """Fit one outer fold. The prediction interface accepts just F1–4."""
    training = np.asarray(training, dtype=float)
    test_history = np.asarray(test_history, dtype=float)
    require(
        test_history.ndim == 3 and test_history.shape[1:] == (REFERENCE_RECORD, DIMENSION),
        "Test histories must contain exactly four records per patient",
    )
    require(
        training.ndim == 3 and training.shape[1:] == (TRAIN_LENGTH, DIMENSION),
        "Training histories must contain exactly 12 records per patient",
    )
    require(np.isfinite(training).all() and np.isfinite(test_history).all(), "Nonfinite correction")

    x_train = training[:, :REFERENCE_RECORD, :].reshape(len(training), -1)
    x_test = test_history.reshape(len(test_history), -1)
    grid = list(itertools.product(ALPHAS, L1_RATIOS))
    error_sum = np.zeros((len(grid), DIMENSION))
    inner = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)

    for train_idx, valid_idx in inner.split(x_train):
        inner_model = fit_gaussian_reml(training[train_idx])
        inner_slope = np.asarray(inner_model["beta"])[DIMENSION:]
        y_train = detrend_window_mean(training[train_idx], inner_slope, 5, 12)
        y_valid = detrend_window_mean(training[valid_idx], inner_slope, 5, 12)
        scaler = StandardScaler().fit(x_train[train_idx])
        scaled_train = scaler.transform(x_train[train_idx])
        scaled_valid = scaler.transform(x_train[valid_idx])
        for grid_pos, (alpha, ratio) in enumerate(grid):
            for axis in range(DIMENSION):
                model = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=20_000, tol=1e-6)
                model.fit(scaled_train, y_train[:, axis])
                error_sum[grid_pos, axis] += np.abs(model.predict(scaled_valid) - y_valid[:, axis]).sum()

    gaussian = fit_gaussian_reml(training)
    ref_slope = np.asarray(gaussian["beta"])[DIMENSION:]
    y_train = detrend_window_mean(training, ref_slope, 5, 12)
    mean4 = detrend_window_mean(test_history, ref_slope, 1, 4)
    g_pred = VSOMPredictor(gaussian, mode="gaussian", reference_slope=ref_slope).predict(
        test_history, intervals=False
    )
    scaler = StandardScaler().fit(x_train)
    scaled_train = scaler.transform(x_train)
    scaled_test = scaler.transform(x_test)
    elastic_predictions = np.empty((len(x_test), DIMENSION))
    tuning_rows = []
    for axis, axis_name in enumerate(AXES):
        selected = int(np.argmin(error_sum[:, axis]))
        alpha, ratio = grid[selected]
        model = ElasticNet(alpha=alpha, l1_ratio=ratio, max_iter=20_000, tol=1e-6)
        model.fit(scaled_train, y_train[:, axis])
        elastic_predictions[:, axis] = model.predict(scaled_test)
        tuning_rows.append(
            {
                "方向": axis_name,
                "alpha": alpha,
                "l1_ratio": ratio,
                "内层验证MAE_mm": error_sum[selected, axis] / len(training),
                "非零系数": int(np.count_nonzero(model.coef_)),
                "alpha位于网格边界": alpha in (ALPHAS[0], ALPHAS[-1]),
                "l1_ratio位于网格边界": ratio in (L1_RATIOS[0], L1_RATIOS[-1]),
            }
        )

    return (
        {
            ELASTIC_NET: elastic_predictions,
            GAUSSIAN_PROXY: g_pred["proxy_mean_mm"],
            GAUSSIAN_PERSISTENT: g_pred["persistent_mean_mm"],
            MEAN4: mean4,
        },
        ref_slope,
        tuning_rows,
    )


def evaluate_cohort(cohort: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_frames = []
    tuning = []
    for index, (name, (train_keys, test_keys)) in enumerate(cohort["splits"].items()):
        require(set(train_keys).isdisjoint(test_keys), f"Train/test overlap in {name}")
        validation = "日历留出" if name == "calendar_forward" else "患者五折"
        sequences = cohort["sequences"]
        training = np.stack([sequences[key][:TRAIN_LENGTH] for key in train_keys])
        testing = np.stack([sequences[key][:TRAIN_LENGTH] for key in test_keys])
        predictions, slope, parameters = fit_outer_fold(training, testing[:, :REFERENCE_RECORD], seed + index)
        actual = detrend_window_mean(testing, slope, 5, 12)
        require(np.isfinite(actual).all() and all(np.isfinite(v).all() for v in predictions.values()),
                f"Nonfinite predictions or targets in {name}")
        prediction_frames.append(
            pd.DataFrame(
                {
                    "验证": validation,
                    "划分": name,
                    "研究编号": np.repeat(test_keys, DIMENSION),
                    "方向": np.tile(AXES, len(test_keys)),
                    TARGET_COLUMN: actual.ravel(),
                    **{model: values.ravel() for model, values in predictions.items()},
                }
            )
        )
        tuning.extend(
            {"验证": validation, "划分": name, "训练人数": len(train_keys), "测试人数": len(test_keys), **row}
            for row in parameters
        )
    patients = pd.concat(prediction_frames, ignore_index=True)
    require(not patients.duplicated(["验证", "研究编号", "方向"]).any(), "Repeated test patient/axis")
    return patients, pd.DataFrame(tuning)


def summarize(patients: pd.DataFrame, seed: int, draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    performance = []
    deltas = []
    rng = np.random.default_rng(seed)
    for validation, records in patients.groupby("验证", sort=False):
        for axis in ("三轴平均", *AXES):
            group = records if axis == "三轴平均" else records[records["方向"] == axis]
            errors = group[[ELASTIC_NET, *BASELINES]].sub(group[TARGET_COLUMN], axis=0)
            abs_errors = errors.abs()
            n_patients = group["研究编号"].nunique()
            for model in errors.columns:
                performance.append(
                    {
                        "验证": validation, "方向": axis, "模型": model, "患者数": n_patients,
                        "MAE_mm": abs_errors[model].mean(),
                        "RMSE_mm": np.sqrt((errors[model] ** 2).mean()),
                        "平均有符号误差_mm": errors[model].mean(),
                    }
                )
            for baseline in BASELINES:
                differences = abs_errors[ELASTIC_NET] - abs_errors[baseline]
                patient_differences = differences.groupby(group["研究编号"]).mean().to_numpy()
                mean, low, high = _bootstrap_mean_ci(patient_differences, rng, draws)
                deltas.append(
                    {
                        "验证": validation, "方向": axis, "对照": baseline, "患者数": n_patients,
                        "配对MAE差_mm": mean, "95%下限_mm": low, "95%上限_mm": high,
                    }
                )
    return pd.DataFrame(performance), pd.DataFrame(deltas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists(), f"Output directory already exists: {out}")
    require(args.bootstrap >= 100, "At least 100 bootstrap draws are required")
    cohort = (
        generate_synthetic_cohort(n_patients=60, seed=args.seed)
        if args.synthetic_smoke
        else load_frozen_272_cohort(args.workspace.resolve(), dicom_spot_checks=0)
    )
    patients, parameters = evaluate_cohort(cohort, args.seed)
    performance, deltas = summarize(patients, args.seed, args.bootstrap)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".elastic_net_", dir=out.parent) as staging:
        stage = Path(staging) / "result"
        (stage / "restricted").mkdir(parents=True)
        tables = {
            "模型性能.csv": performance,
            "患者配对MAE差值.csv": deltas,
            "外层折选参与稀疏性.csv": parameters,
            "restricted/逐患者逐轴折外预测.csv": patients,
        }
        for name, table in tables.items():
            table.to_csv(stage / name, index=False, encoding="utf-8-sig", float_format="%.10f")
        code_root = Path(__file__).resolve().parent
        write_json(
            stage / "manifest.json",
            {
                "is_synthetic": cohort["is_synthetic"],
                "patients": len(cohort["keys"]),
                "seed": args.seed,
                "bootstrap_draws": args.bootstrap,
                "inner_folds": INNER_FOLDS,
                "alpha_grid": ALPHAS,
                "l1_ratio_grid": L1_RATIOS,
                "scikit_learn_version": sklearn.__version__,
                "input_sha256": cohort["input_hashes"],
                "source_sha256": {
                    name: sha256_file(code_root / name)
                    for name in ("run_elastic_net.py", "run_evaluation.py", "models.py", "ml_features.py")
                },
                "output_sha256": {name: sha256_file(stage / name) for name in tables},
            },
        )
        stage.rename(out)
    print(f"Completed: {out}")


if __name__ == "__main__":
    main()
