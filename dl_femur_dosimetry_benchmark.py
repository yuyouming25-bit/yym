"""Patient-held-out ablation on treatment-CT recalculated dose endpoints."""

import argparse
import hashlib
import io
import math
import operator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DOSE_FILE = "04_cohort20_daily_ct_spatial_physics_rc289.csv"
FEMUR_FILE = "08_cohort20_daily_ct_femoral_head_features.csv"
SUMMARY_FILE = "dl_femur_ablation_summary.csv"
KEYS = ["ResearchID", "Fraction", "FractionNo"]
PATIENT_FRACTION = ["ResearchID", "FractionNo"]
ENDPOINTS = {
    "CTV_V95_lt98": ("CTV_V95_pct", operator.lt, 98.0),
    "Rectum_D2cc_gt405": ("Rectum_D2cc_cGy", operator.gt, 405.0),
    "Rectum_V80_ge10": ("Rectum_V80pctRx_cc", operator.ge, 10.0),
    "Bladder_D2cc_gt410": ("Bladder_D2cc_cGy", operator.gt, 410.0),
}
BASE_FEATURES = (
    "rast_ctv_cc", "rast_rec_cc", "rast_bld_cc",
    "ctv_lr_mm", "ctv_ap_mm", "ctv_si_mm",
    "d2cc_rec_ctv_mm", "d0p5cc_rec_ctv_mm", "d5cc_rec_ctv_mm",
    "ov_rec_ctv_0mm_cc", "ov_rec_ctv_3mm_cc", "ov_rec_ctv_5mm_cc", "ov_rec_ctv_8mm_cc",
    "ov_rec_ctv_12mm_cc", "rec_vol_ctvz_cc", "rec_csa_ctvz_cm2", "rec_ctv_ap_sep_mm",
    "rec_ant_intrusion_max_mm", "rec_ant_intrusion_mean_mm", "rec_ap_diam_ctvz_mm",
    "rec_near8_zlen_mm", "d2cc_bld_ctv_mm", "d0p5cc_bld_ctv_mm", "ov_bld_ctv_0mm_cc",
    "ov_bld_ctv_3mm_cc", "ov_bld_ctv_5mm_cc", "ov_bld_ctv_8mm_cc", "bld_vol_ctvz_cc",
    "rec_gas_ctvz_cc", "rec_gas_near8mm_cc", "rec_gas_frac_ctvz",
    "rec_hu_mean_ctvz", "rec_hu_p10_ctvz", "rec_hu_sd_ctvz",
    "ctv_bone_dx_mm", "ctv_bone_dy_mm", "ctv_bone_dz_mm",
    "wepl_L_prox_mm", "wepl_L_mid_mm", "wepl_L_dist_mm",
    "wepl_R_prox_mm", "wepl_R_mid_mm", "wepl_R_dist_mm",
    "wepl_total_lr_mm", "wepl_asym_lr_mm", "wepl_L_sd_mm", "wepl_R_sd_mm",
    "corridor_gas_cc", "body_lr_ctvz_mm",
)
FEMUR_FEATURES = (
    "FemurL_dLR_mm", "FemurL_dAP_post_mm", "FemurL_dSI_sup_mm", "FemurL_d3D_mm",
    "FemurR_dLR_mm", "FemurR_dAP_post_mm", "FemurR_dSI_sup_mm", "FemurR_d3D_mm",
    "femur_inter_dist_mm", "femur_pelvic_roll_deg", "femur_pelvic_yaw_deg",
    "femur_asym_dAP_mm", "femur_asym_dSI_mm", "femur_mean_d3D_mm", "bone_reg_qa_femur_3d_mm",
)
BONE_WEPL = ("bone_wepl_L_mm", "bone_wepl_R_mm")
HISTORY = "past_dose_eb"
LEGACY_FEMUR_SHA256 = "db87158b21b74bd2a1580bc5b8d4d192bb38f6fcebeb19b5419e647673208eea"
ALERT_RATE = 0.32
PATIENCE = 15
MIN_DELTA = 1e-4
WIDTH = 32


def validate_keys(frame, label):
    if not set(KEYS).issubset(frame):
        raise ValueError(f"{label}: required fraction keys are missing.")
    if not frame["ResearchID"].str.fullmatch(r"R(?:0[1-9]|1[0-9]|20)").fillna(False).all():
        raise ValueError(f"{label}: expected anonymized cohort-20 ResearchID values.")
    numbers = pd.to_numeric(frame["FractionNo"], errors="coerce")
    if not numbers.between(1, 16).all() or not numbers.mod(1).eq(0).all():
        raise ValueError(f"{label}: expected integer fraction numbers from 1 to 16.")
    frame["FractionNo"] = numbers.astype(int)
    if not frame["Fraction"].eq(numbers.astype(int).map("F{:02d}".format)).fillna(False).all():
        raise ValueError(f"{label}: Fraction and FractionNo disagree.")


def select_treatment_ct(femur, contents):
    if "is_final_tx" in femur:
        flags = femur["is_final_tx"].astype(str).str.strip().str.casefold()
        if not flags.isin(["true", "false", "1", "0", "1.0", "0.0"]).all():
            raise ValueError("08: invalid or missing is_final_tx flags.")
        selected = flags.isin(["true", "1", "1.0"])
    elif "scan_role" in femur or "role" in femur:
        name = "scan_role" if "scan_role" in femur else "role"
        roles = femur[name].astype(str).str.strip().str.casefold()
        treatment_roles = ["single_txct", "repeat_final_txct"]
        if not roles.isin(treatment_roles + ["repeat_first_ct", "repeat_intermediate_ct"]).all():
            raise ValueError("08: unknown scan roles; provide explicit is_final_tx flags.")
        selected = roles.isin(treatment_roles)
    elif hashlib.sha256(contents).hexdigest() == LEGACY_FEMUR_SHA256:
        # The 426-row legacy export omitted roles. Its last-per-fraction rule was
        # verified against every source row and is restricted to this exact export.
        print("08 legacy export: using source-verified treatment CT row order.", flush=True)
        selected = ~femur.duplicated(PATIENT_FRACTION, keep="last")
    else:
        raise ValueError("08: provide scan_role or is_final_tx to identify treatment CT rows.")
    final = femur.loc[selected]
    if final.duplicated(PATIENT_FRACTION).any():
        raise ValueError("08: more than one treatment CT per patient and fraction.")
    return final


def load_data(data_dir):
    dose = pd.read_csv(data_dir / DOSE_FILE, dtype={"ResearchID": "string", "Fraction": "string"})
    contents = (data_dir / FEMUR_FILE).read_bytes().removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    femur = pd.read_csv(io.BytesIO(contents), dtype={"ResearchID": "string", "Fraction": "string"})
    validate_keys(dose, "04")
    validate_keys(femur, "08")
    if dose["ResearchID"].nunique() != 20 or dose.duplicated(PATIENT_FRACTION).any():
        raise ValueError("04: expected 20 patients and one RC record per patient and fraction.")

    dose_columns = tuple(spec[0] for spec in ENDPOINTS.values()) + BASE_FEATURES + BONE_WEPL
    for frame, columns, label in ((dose, dose_columns, "04"), (femur, FEMUR_FEATURES, "08")):
        missing = [column for column in columns if column not in frame]
        if missing:
            raise ValueError(f"{label}: required fields absent: {', '.join(missing)}.")
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

    final = select_treatment_ct(femur, contents)
    merged = dose[KEYS + list(dose_columns)].merge(
        final[KEYS + list(FEMUR_FEATURES)], on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    matched = int(merged["_merge"].eq("both").sum())
    if matched != len(dose):
        raise ValueError(f"Only {matched}/{len(dose)} RC rows matched a treatment CT in 08.")
    print(f"Anonymized inputs: RC {len(dose)}, CT {len(femur)}, treatment CT {len(final)}, matched RC {matched}.", flush=True)
    return merged.drop(columns="_merge").sort_values(PATIENT_FRACTION, ignore_index=True)


def prior_from_training(stats):
    """Normal random-intercept prior, fitted by patient-level moments."""
    count = stats["count"].to_numpy()
    means = stats["mean"].to_numpy()
    if len(count) < 2:
        raise ValueError("At least two training patients with observed dose are required.")
    within_df = int(count.sum() - len(count))
    within = float(stats["ss"].sum() / within_df) if within_df else 0.0
    between = max(0.0, float(means.var(ddof=1) - within * np.mean(1 / count)))
    return float(means.mean()), within, between


class EndpointData:
    def __init__(self, frame, dose_column, compare, threshold):
        self.eligible = frame["FractionNo"].ge(2) & frame[dose_column].notna()
        outcome = frame[dose_column]
        self.labels = compare(outcome, threshold).to_numpy(dtype=int)
        groups = frame["ResearchID"]
        history = pd.DataFrame({"count": outcome.notna().astype(int), "sum": outcome.fillna(0.0)})
        running = history.groupby(groups).cumsum()
        previous = running.groupby(groups).shift(fill_value=0)
        self.history_count = previous["count"].to_numpy()
        self.history_sum = previous["sum"].to_numpy()
        observed_frame = frame.loc[outcome.notna(), ["ResearchID", dose_column]]
        by_patient = observed_frame.groupby("ResearchID")[dose_column]
        self.stats = by_patient.agg(["mean", "count"])
        self.stats["ss"] = ((observed_frame[dose_column] - by_patient.transform("mean")) ** 2).groupby(
            observed_frame["ResearchID"]
        ).sum()
        self.groups = groups.to_numpy()

    def history(self, rows, training_groups, *, cross_fit=False):
        stats = self.stats.loc[self.stats.index.isin(training_groups)]
        patients = self.groups[rows]
        count = self.history_count[rows]
        total = self.history_sum[rows]

        def posterior(n, s, stats_subset):
            mean, within, between = prior_from_training(stats_subset)
            if between == 0:
                return np.full(len(n), mean)
            strength = max(within / between, np.finfo(float).eps)
            return (s + strength * mean) / (n + strength)

        if not cross_fit:
            return posterior(count, total, stats)
        result = np.empty(len(rows))
        for patient in np.unique(patients):
            mask = patients == patient
            # A training row's current and future doses cannot enter its prior.
            result[mask] = posterior(count[mask], total[mask], stats.loc[stats.index != patient])
        return result


def fold_features(frame, endpoint, columns, fit, evaluation):
    groups = np.unique(endpoint.groups[fit])
    selected = [name for name in columns if frame[name].iloc[fit].nunique(dropna=True) > 1]
    if not selected:
        raise ValueError("No varying physics features in this training split.")
    train = frame.iloc[fit][selected].copy()
    test = frame.iloc[evaluation][selected].copy()
    train.insert(0, HISTORY, endpoint.history(fit, groups, cross_fit=True))
    test.insert(0, HISTORY, endpoint.history(evaluation, groups))
    imputer = SimpleImputer(strategy="median")
    train_imputed = imputer.fit_transform(train)
    scaler = StandardScaler().fit(train_imputed)
    return scaler.transform(train_imputed), scaler.transform(imputer.transform(test))


class NeuralBackend:
    def __init__(self, require_cuda):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch" or require_cuda:
                raise
            self.torch = None
            self.name = "sklearn_mlp_fallback"
            return
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if require_cuda and self.device.type != "cuda":
            raise RuntimeError("CUDA is required for this run. Select a GPU runtime in Colab.")
        torch.set_num_threads(1)
        self.name = f"pytorch_{self.device.type}"

    def initialize(self, train, y, evaluation, seed):
        """Create epoch-update and probability functions for one fit."""
        if self.torch is None:
            model = MLPClassifier(
                hidden_layer_sizes=(WIDTH, WIDTH), activation="relu", alpha=1e-2,
                solver="adam", batch_size=len(train), learning_rate_init=1e-3, random_state=seed,
            )

            def update():
                model.partial_fit(train, y, classes=[0, 1])

            return update, lambda: model.predict_proba(evaluation)[:, 1], None

        torch = self.torch
        nn = torch.nn
        torch.manual_seed(seed)

        class ResidualBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Dropout(0.3),
                    nn.Linear(WIDTH, WIDTH), nn.Dropout(0.3),
                )

            def forward(self, x):
                return x + self.layers(x)

        class ResMLP(nn.Module):
            def __init__(self, n_physics):
                super().__init__()
                self.history = nn.Sequential(nn.Linear(1, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
                self.physics = nn.Sequential(nn.Linear(n_physics, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
                self.head = nn.Sequential(
                    ResidualBlock(), ResidualBlock(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1)
                )

            def forward(self, x):
                fused = self.history(x[:, :1]) + self.physics(x[:, 1:])
                return self.head(fused).squeeze(-1)

        model = ResMLP(train.shape[1] - 1).to(self.device)
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if parameters >= 10_000:
            raise ValueError(f"ResMLP parameter budget exceeded: {parameters}.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        loss = nn.BCEWithLogitsLoss()
        x_train, y_train, x_eval = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in (train, y, evaluation)
        ]

        def update():
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss(model(x_train), y_train).backward()
            optimizer.step()

        def predict():
            model.eval()
            with torch.inference_mode():
                return model(x_eval).sigmoid().cpu().numpy()

        return update, predict, parameters


def choose_epochs(backend, train, y_train, validation, y_validation, max_epochs, seed):
    update, predict, _ = backend.initialize(train, y_train, validation, seed)
    best_loss, best_epoch = math.inf, 0
    for epoch in range(1, max_epochs + 1):
        update()
        loss = log_loss(y_validation, predict().astype(float), labels=[0, 1])
        if loss < best_loss - MIN_DELTA:
            best_loss, best_epoch = loss, epoch
        if epoch - best_epoch >= PATIENCE:
            break
    return best_epoch


def metrics(y, predictions):
    brier = brier_score_loss(y, predictions)
    prevalence = y.mean()
    # Reference forecast is the pooled event rate, used only to score the OOF predictions.
    null_brier = prevalence * (1 - prevalence)
    buckets = np.minimum((predictions * 10).astype(int), 9)
    # Weight absolute bin calibration error by the number of pooled OOF rows.
    ece = np.abs(np.bincount(buckets, weights=predictions - y, minlength=10)).sum() / len(y)
    # Exact budget to the nearest whole fraction. Ties use the stable patient/fraction order.
    alert_count = math.floor(ALERT_RATE * len(y) + 0.5)
    alerts = np.zeros(len(y), dtype=bool)
    alerts[np.argsort(-predictions, kind="stable")[:alert_count]] = True
    positives = y == 1
    fn = int(np.count_nonzero(positives & ~alerts))
    return {
        "AUROC": roc_auc_score(y, predictions),
        "Brier": brier,
        "Scaled_Brier_pct": 100 * (1 - brier / null_brier),
        "ECE": ece,
        "Alert_Count_at32": alert_count,
        "Alert_Rate_pct_at32": 100 * alerts.mean(),
        "Sensitivity_at32": 1 - fn / positives.sum(),
        "Specificity_at32": np.mean(~alerts[~positives]),
        "FN_at32": fn,
    }


def evaluate(frame, backend, epochs, seed):
    feature_sets = {
        "BasePhysics": BASE_FEATURES,
        "PlusFemur": BASE_FEATURES + FEMUR_FEATURES + BONE_WEPL,
    }
    model_names = [f"{method}_{variant}" for method in ("L2Logit", "DL_ResMLP") for variant in feature_sets]
    results = []
    for name, (dose_column, compare, threshold) in ENDPOINTS.items():
        endpoint = EndpointData(frame, dose_column, compare, threshold)
        eligible = np.flatnonzero(endpoint.eligible)
        y = endpoint.labels[eligible]
        groups = endpoint.groups[eligible]
        if len(np.unique(groups)) != 20 or np.unique(y).size != 2:
            raise ValueError(f"{name}: all 20 patients and both outcome classes are required.")
        oof = {model: np.full(len(eligible), np.nan) for model in model_names}
        counts = {model: [] for model in model_names}

        for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(eligible, y, groups=groups)):
            fold_seed = (seed + fold) % 2**32
            train, test = eligible[tr], eligible[te]
            if np.unique(y[tr]).size != 2:
                raise ValueError(f"{name}: outer training fold must contain both outcome classes.")
            splitter = GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=fold_seed)
            for inner_tr, inner_val in splitter.split(tr, y[tr], groups[tr]):
                if np.unique(y[tr[inner_tr]]).size == 2:
                    break
            else:
                raise ValueError(f"{name}: no patient-disjoint early-stopping split with two training classes.")
            inner_fit, validation = train[inner_tr], train[inner_val]

            for variant, columns in feature_sets.items():
                x_train, x_test = fold_features(frame, endpoint, columns, train, test)
                # The lbfgs solver uses L2 regularization by default.
                logistic = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
                logistic.fit(x_train, y[tr])
                oof[f"L2Logit_{variant}"][te] = logistic.predict_proba(x_test)[:, 1]

                x_inner, x_validation = fold_features(frame, endpoint, columns, inner_fit, validation)
                best = choose_epochs(
                    backend, x_inner, endpoint.labels[inner_fit], x_validation,
                    endpoint.labels[validation], epochs, fold_seed,
                )
                # Refit with the selected epoch count on all 19 outer training patients.
                update, predict, parameters = backend.initialize(x_train, y[tr], x_test, fold_seed)
                for _ in range(best):
                    update()
                model_name = f"DL_ResMLP_{variant}"
                oof[model_name][te] = predict()
                if parameters is not None:
                    counts[model_name].append(parameters)

        for model in model_names:
            if not np.isfinite(oof[model]).all():
                raise RuntimeError(f"{name}/{model}: missing or nonfinite LOPO predictions.")
            results.append({
                "Endpoint": name, "Model": model,
                "Backend": backend.name if model.startswith("DL_") else "sklearn_logit",
                "N": len(y), "Events": int(y.sum()), "Folds": 20,
                "Max_Trainable_Params": max(counts[model], default=None),
                **metrics(y, oof[model]),
            })
        print(f"{name}: finished all 20 folds ({len(y)} fractions, {int(y.sum())} events).", flush=True)
    return pd.DataFrame(results)


def print_markdown(summary):
    columns = ["Endpoint", "Model", "Backend", "N", "Events", "AUROC", "Brier", "Scaled_Brier_pct",
               "ECE", "Alert_Rate_pct_at32", "Sensitivity_at32", "Specificity_at32", "FN_at32"]
    print("\n| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in summary[columns].itertuples(index=False, name=None):
        print("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120, help="Maximum neural epochs per fit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-cuda", action="store_true", help="Fail unless PyTorch CUDA is available.")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("--epochs must be positive and --seed must be in [0, 2**32).")
    if args.out_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("--out-dir must be outside the source data folder.")

    backend = NeuralBackend(args.require_cuda)
    print(f"Neural backend: {backend.name}", flush=True)
    frame = load_data(args.data_dir)
    with threadpool_limits(limits=1):
        summary = evaluate(frame, backend, args.epochs, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary["Max_Trainable_Params"] = summary["Max_Trainable_Params"].astype("Int64")
    summary.to_csv(args.out_dir / SUMMARY_FILE, index=False, float_format="%.8g")
    print_markdown(summary)
    print(f"\nSaved {SUMMARY_FILE}.")


if __name__ == "__main__":
    main()
