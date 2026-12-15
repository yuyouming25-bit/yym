"""Compare T0 planning CT images and physics features on patient-level setup SD."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


TABLE_FILE = "09_cohort248_t0_targets_and_features.csv"
IMAGE_FILE = "10_cohort248_planct_25d_224x224.npz"
SUMMARY_FILE = "dl_ct_image_t0_summary.csv"
REPORT_FILE = "dl_ct_image_t0_report.md"
ID_COLUMN = "anon_patient_id"
SPLIT_COLUMN = "calendar_split"
AXES = ("Lat", "Long", "Vert")
TARGETS = tuple(f"y_sd_{axis}_mm" for axis in AXES)
SPLIT_COUNTS = {"train_197": 197, "holdout_48": 48, "bridge_3": 3}
PHYSICS_FEATURES = (
    "contour_iso_perimeter_mm", "contour_iso_area_cm2", "contour_iso_lr_span_mm",
    "contour_iso_ap_span_mm", "contour_ap_lr_ratio", "contour_circularity",
    "contour_belly_sag_mm", "skin_ant_depth_mm", "skin_post_depth_mm",
    "skin_lr_asym_mm", "contour_flank_bulge_lr_mm", "contour_area_taper_per_cm",
    "contour_lr_taper_per_cm", "contour_ap_taper_per_cm", "contour_lr_sd_30mm",
    "bone_recovered_pass", "head_center_distance_rec_mm", "head_L_minus_R_ap_rec_mm",
    "head_L_minus_R_si_rec_mm", "pelvic_roll_deg", "pelvic_yaw_deg",
    "hip_mean_radius_rec_mm", "hip_radius_diff_rec_mm", "iso_to_hip_lat_mm",
    "iso_to_hip_ap_mm", "iso_to_hip_si_mm", "hip_plane_lr_hld_mm", "hip_plane_ap_hapd_mm",
    "hip_plane_hc_perim_mm", "hip_plane_area_cm2", "hip_cortex_to_skin_total_mm",
    "hip_cortex_to_skin_asym_mm", "skin_to_bone_span_ratio", "rectum_available",
    "rectum_vol_cm3", "rectum_mean_area_cm2", "rectum_ap_max_mm", "rectum_to_iso_lat_mm",
    "rectum_to_iso_ap_mm", "rectum_to_iso_si_mm", "bladder_available", "bladder_vol_cm3",
    "bladder_to_iso_lat_mm", "bladder_to_iso_ap_mm", "bladder_to_iso_si_mm",
    "laser_available", "iso_minus_laser_lat_mm", "iso_minus_laser_ap_mm",
    "iso_minus_laser_si_mm", "planned_shift_norm_mm", "px_iso_lr_mm", "px_iso_ap_mm",
    "px_iso_area_cm2", "px_iso_perim_mm", "px_iso_ap_lr_ratio", "px_iso_circularity",
    "px_iso_belly_sag_mm", "px_iso_skin_ant_mm", "px_iso_skin_post_mm",
    "px_iso_skin_lr_asym_mm", "px_area_taper_per_cm", "px_lr_taper_per_cm",
    "px_ap_taper_per_cm", "px_hip_lr_hld_mm", "px_hip_ap_hapd_mm", "px_hip_hc_perim_mm",
    "px_hip_area_cm2", "px_hip_cortex_to_skin_total_mm", "px_hip_cortex_to_skin_asym_mm",
    "px_skin_to_bone_ratio", "px_iso_fat_area_cm2", "px_iso_fat_pct", "px_hip_fat_area_cm2",
    "px_hip_fat_pct", "px_lat_subcut_fat_mm", "px_lat_subcut_fat_asym_mm",
    "px_ant_subcut_fat_mm", "px_post_subcut_fat_mm", "px_eff_lat_fat_pad_mm",
    "px_hip_muscle_area_cm2", "px_hip_muscle_pct", "px_hip_muscle_mean_hu",
    "px_hip_fat_to_muscle_ratio", "px_iso_muscle_area_cm2", "px_iso_muscle_mean_hu",
    "px_iso_fat_to_muscle_ratio", "px_hip_bone_area_cm2", "px_hip_bone_mean_hu",
    "px_rectum_gas_area_cm2", "px_rectum_gas_pct", "mold_cushion_lr_gap_mm",
    "mold_cushion_ap_gap_mm",
)
TABULAR = "Tabular_Physics_LogL1"
SCRATCH = "CT_Image_Scratch_2D_CNN"
TRANSFER = "CT_Image_ResNet18_Transfer"
FUSION = "Multimodal_CT_Plus_Physics"
MODELS = (TABULAR, SCRATCH, TRANSFER, FUSION)
PCA_COMPONENTS = 16
BATCH_SIZE = 16
PATIENCE = 8
ECE_BINS = 10


def load_data(data_dir):
    columns = (ID_COLUMN, SPLIT_COLUMN, *TARGETS, *PHYSICS_FEATURES)
    frame = pd.read_csv(
        data_dir / TABLE_FILE, usecols=columns, encoding="utf-8-sig",
        dtype={ID_COLUMN: str, SPLIT_COLUMN: str},
    ).sort_values(ID_COLUMN, ignore_index=True)
    expected_ids = [f"M{index:03d}" for index in range(1, 249)]
    if frame[ID_COLUMN].tolist() != expected_ids:
        raise ValueError("The T0 table must contain one row per anonymized cohort patient.")
    if frame[SPLIT_COLUMN].value_counts(dropna=False).to_dict() != SPLIT_COUNTS:
        raise ValueError("The T0 table must contain the frozen 197/48/3 calendar split.")

    with np.load(data_dir / IMAGE_FILE, allow_pickle=False) as archive:
        image_ids = archive[ID_COLUMN]
        images = archive["images"]
    if (image_ids.shape != (248,) or image_ids.dtype.kind != "U"
            or sorted(image_ids.tolist()) != expected_ids):
        raise ValueError("CT tensor keys must match the unique anonymized T0 table keys.")
    if images.shape != (248, 3, 224, 224) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 CT tensors with shape (248, 3, 224, 224).")
    images = images[np.argsort(image_ids)]

    try:
        targets = frame[list(TARGETS)].to_numpy(dtype=np.float64)
        physics = frame[list(PHYSICS_FEATURES)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("Expected numeric T0 features and SD targets.") from None
    if not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("Expected finite, non-negative SD targets on all three axes.")
    physics[~np.isfinite(physics)] = np.nan
    return physics, images, targets, frame[SPLIT_COLUMN].to_numpy()


def validation_splits(calendar, seed):
    patients = np.arange(len(calendar))
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    yield "patient_5fold", list(folds.split(patients))
    yield "calendar_holdout", [
        (patients[calendar == "train_197"], patients[calendar == "holdout_48"]),
    ]


def classical_predictions(physics, embeddings, targets_log, fit, evaluate, seed):
    physics_fit = physics[fit]
    physics_eval = physics[evaluate]
    tabular = np.column_stack([
        HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
            min_samples_leaf=12, l2_regularization=1.0, early_stopping=False,
            random_state=seed,
        ).fit(physics_fit, axis).predict(physics_eval)
        for axis in targets_log[fit].T
    ])
    predictions = {TABULAR: tabular}
    if embeddings is None:
        return predictions

    image_pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=seed),
        StandardScaler(),
    )
    image_fit = image_pipeline.fit_transform(embeddings[fit])
    image_eval = image_pipeline.transform(embeddings[evaluate])
    predictions[TRANSFER] = Ridge(alpha=10.0).fit(image_fit, targets_log[fit]).predict(image_eval)
    physics_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    fusion_fit = np.column_stack((image_fit, physics_pipeline.fit_transform(physics_fit)))
    fusion_eval = np.column_stack((image_eval, physics_pipeline.transform(physics_eval)))
    predictions[FUSION] = np.column_stack([
        HuberRegressor(alpha=1.0, max_iter=1000).fit(fusion_fit, axis).predict(fusion_eval)
        for axis in targets_log[fit].T
    ])
    return predictions


class ImageBackend:
    """Lazy PyTorch imports keep the tabular benchmark usable by itself."""

    def __init__(self, device, seed):
        self.torch = None
        self.device = None
        self.device_name = "tabular only"
        self.scratch_unavailable = ""
        self.transfer_unavailable = ""
        try:
            import torch
        except (ImportError, OSError, RuntimeError):
            if device == "cuda":
                raise RuntimeError("Install CUDA-enabled PyTorch to run with --device cuda.") from None
            self.scratch_unavailable = "PyTorch unavailable"
            self.transfer_unavailable = "PyTorch unavailable"
            return

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab.")
        self.torch = torch
        self.device = torch.device(
            "cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu"
        )
        torch.set_num_threads(4)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed)
        self.device_name = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )

    def resnet_embeddings(self, images, require_cuda):
        if self.torch is None:
            return None
        try:
            from torchvision.models import ResNet18_Weights, resnet18

            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        except (ImportError, OSError, RuntimeError, AttributeError):
            if require_cuda:
                raise RuntimeError(
                    "Load ImageNet ResNet-18 weights with a compatible torchvision and network or cache."
                ) from None
            self.transfer_unavailable = "TorchVision or ImageNet ResNet-18 weights unavailable"
            return None

        torch = self.torch
        backbone.fc = torch.nn.Identity()
        backbone.requires_grad_(False)
        backbone.eval().to(self.device)
        mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)
        embeddings = []
        with torch.inference_mode():
            for batch in np.array_split(images, (len(images) + BATCH_SIZE - 1) // BATCH_SIZE):
                inputs = torch.as_tensor(batch, device=self.device, dtype=torch.float32) / 255
                # Keep the exported 480 mm field of view. ImageNet normalization is fixed.
                embeddings.append(backbone((inputs - mean) / std).cpu().numpy())
        return np.concatenate(embeddings)

    def make_cnn(self):
        nn = self.torch.nn
        blocks = []
        source = 3
        for width in (8, 16, 24, 40):
            blocks.extend([
                nn.Conv2d(source, width, kernel_size=3, stride=2 if source == 3 else 1,
                          padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.SiLU(),
                nn.MaxPool2d(2),
            ])
            source = width
        return nn.Sequential(
            *blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(source, 3),
        ).to(self.device)

    def cnn_predictions(self, images, targets_log, fit, evaluate, epochs, seed, validation=None):
        torch = self.torch
        torch.manual_seed(seed)
        model = self.make_cnn()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = torch.nn.SmoothL1Loss(beta=0.5)
        scaler = StandardScaler().fit(targets_log[fit])
        fit_images = torch.as_tensor(images[fit], device=self.device, dtype=torch.float32) / 255
        fit_targets = torch.as_tensor(
            scaler.transform(targets_log[fit]), device=self.device, dtype=torch.float32
        )
        eval_images = torch.as_tensor(images[evaluate], device=self.device, dtype=torch.float32) / 255
        rng = np.random.default_rng(seed)

        best_epoch = 0
        best_loss = np.inf
        best_state = None
        if validation is not None:
            val_images = torch.as_tensor(
                images[validation], device=self.device, dtype=torch.float32
            ) / 255
            val_targets = torch.as_tensor(
                scaler.transform(targets_log[validation]), device=self.device, dtype=torch.float32
            )

        for epoch in range(1, epochs + 1):
            model.train()
            indices = torch.as_tensor(rng.permutation(len(fit)), device=self.device)
            for batch in indices.split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(fit_images[batch]), fit_targets[batch])
                loss.backward()
                optimizer.step()
            if validation is None:
                continue
            model.eval()
            with torch.inference_mode():
                val_predictions = torch.cat([model(batch) for batch in val_images.split(BATCH_SIZE)])
                val_loss = criterion(val_predictions, val_targets).item()
            if val_loss < best_loss - 1e-4:
                best_epoch, best_loss = epoch, val_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            if epoch - best_epoch >= PATIENCE:
                break

        if validation is not None:
            if best_state is None:
                raise RuntimeError("No finite CNN validation loss was obtained.")
            model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([model(batch) for batch in eval_images.split(BATCH_SIZE)])
        return scaler.inverse_transform(predictions.cpu().numpy().astype(np.float64)), best_epoch


def calibrated_risk(calibration_predictions, test_predictions, calibration_events):
    scores = np.empty_like(test_predictions)
    for axis, labels in enumerate(calibration_events.T):
        if np.unique(labels).size == 1:
            # Laplace smoothing gives a finite probability when calibration has one class.
            scores[:, axis] = (labels.sum() + 1) / (labels.size + 2)
            continue
        calibrator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
        calibrator.fit(calibration_predictions[:, [axis]], labels)
        scores[:, axis] = calibrator.predict_proba(test_predictions[:, [axis]])[:, 1]
    return scores


def evaluate_fold(physics, images, embeddings, targets, fit, test, backend, epochs, seed):
    targets_log = np.log1p(targets)
    development, calibration = train_test_split(fit, test_size=0.20, random_state=seed)
    reference = np.quantile(targets[fit], 0.75, axis=0)
    calibration_events = targets[calibration] >= reference
    held_out = classical_predictions(physics, embeddings, targets_log, development, calibration, seed)
    final = classical_predictions(physics, embeddings, targets_log, fit, test, seed)
    selected_epoch = None
    if backend.torch is not None:
        cnn_train, cnn_validation = train_test_split(development, test_size=0.15, random_state=seed)
        held_out[SCRATCH], selected_epoch = backend.cnn_predictions(
            images, targets_log, cnn_train, calibration, epochs, seed, validation=cnn_validation,
        )
        final[SCRATCH], _ = backend.cnn_predictions(
            images, targets_log, fit, test, selected_epoch, seed,
        )
    predictions = {}
    for model, prediction in final.items():
        predictions[model] = (
            np.maximum(np.expm1(prediction), 0.0),
            calibrated_risk(held_out[model], prediction, calibration_events),
        )
    return predictions, reference, len(calibration), selected_epoch


def expected_calibration_error(events, risk):
    bins = np.minimum((risk * ECE_BINS).astype(int), ECE_BINS - 1)
    counts = np.bincount(bins, minlength=ECE_BINS)
    errors = np.bincount(bins, weights=risk - events, minlength=ECE_BINS)
    return np.abs(errors[counts > 0]).sum() / len(events)


def summarize(validation, observed, events, predictions, unavailable):
    for model in MODELS:
        for index, axis in enumerate(AXES):
            labels = events[:, index]
            metrics = {
                "validation": validation, "model": model, "axis": axis,
                "n_patients": len(observed), "n_events": int(labels.sum()),
                "status": "skipped", "detail": unavailable.get(model, ""),
                "mae_mm": np.nan, "spearman_r": np.nan, "auroc": np.nan, "ece": np.nan,
            }
            if model in predictions:
                point, risk = predictions[model]
                point, risk = point[:, index], risk[:, index]
                truth = observed[:, index]
                if not (np.isfinite(point).all() and np.isfinite(risk).all()):
                    raise RuntimeError(f"Non-finite predictions for {model} on {validation}.")
                metrics.update(
                    status="ok", mae_mm=mean_absolute_error(truth, point),
                    spearman_r=(
                        spearmanr(truth, point).correlation
                        if np.ptp(truth) > 0 and np.ptp(point) > 0 else np.nan
                    ),
                    auroc=roc_auc_score(labels, risk) if np.unique(labels).size == 2 else np.nan,
                    ece=expected_calibration_error(labels, risk),
                )
            yield metrics


def make_report(summary, folds, backend, seed, epochs):
    lines = [
        "# T0 计划 CT 图像与物理特征基准",
        "",
        f"随机种子 {seed}。CNN 每次早停选轮上限 {epochs}。图像计算设备 {backend.device_name}。",
        "终点为患者级 Lat、Long、Vert 摆位校正量标准差，单位为 mm。",
        "患者五折汇总 248 例折外预测。时间留出用 197 例训练并评估 48 例，",
        "3 例 bridge 仅参与患者五折。",
        "",
        "每个外层训练集的轴向 SD 第 75 百分位数定义该折的事件标签（实际 SD ≥ Q75）。",
        "四个模型共用相同的患者切分与 Q75。先合并折外患者预测，再计算各项指标。",
        "连续预测用于 MAE 和 Spearman r。",
        "AUROC 和 10 个等宽概率区间的 ECE 使用校准风险概率。",
        "校准器使用外层训练集中预留的 20% 患者及其独立预测拟合。",
        "CNN 进一步在开发集内通过 SmoothL1 早停选轮，随后各预测模型用完整外层训练集重拟合。",
        "HGB、CNN、Ridge 和 Huber 拟合 log1p(SD)。CNN 拟合前按轴标准化该变换。",
        "融合使用 16 个 ResNet PCA 分量与 92 个计划物理特征。",
        "ResNet-18 冻结 ImageNet 权重并输出 512 维特征。插补、标准化和 PCA 均在各自的拟合集上学习。",
        "",
        "| 验证 | 折 | 训练人数 | 校准人数 | 测试人数 | Lat Q75 | Long Q75 | Vert Q75 | CNN 选定轮数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, fold, fit, calibration, test, reference, cnn_epoch in folds:
        lat, long, vert = reference
        lines.append(
            f"| {name} | {fold} | {fit} | {calibration} | {test} | "
            f"{lat:.3f} | {long:.3f} | {vert:.3f} | {cnn_epoch or '—'} |"
        )
    lines.extend([
        "",
        "| 验证 | 模型 | 轴 | N | 事件 | MAE (mm) | Spearman r | AUROC | ECE | 状态 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in summary.itertuples(index=False):
        metrics = " | ".join(
            f"{value:.4f}" if np.isfinite(value) else "—"
            for value in (row.mae_mm, row.spearman_r, row.auroc, row.ece)
        )
        status = row.status if row.status == "ok" else row.detail
        lines.append(
            f"| {row.validation} | {row.model} | {row.axis} | {row.n_patients} | "
            f"{row.n_events} | {metrics} | {status} |"
        )
    return "\n".join(lines) + "\n"


def run(args):
    physics, images, targets, calendar = load_data(args.data_dir)
    backend = ImageBackend(args.device, args.seed)
    embeddings = backend.resnet_embeddings(images, require_cuda=args.device == "cuda")
    unavailable = {
        SCRATCH: backend.scratch_unavailable,
        TRANSFER: backend.transfer_unavailable,
        FUSION: backend.transfer_unavailable,
    }
    print(f"Aligned {len(targets)} patients, {physics.shape[1]} T0 features. Device: {backend.device_name}.",
          flush=True)
    for model, reason in unavailable.items():
        if reason:
            print(f"Skipping {model}: {reason}.", flush=True)
    if backend.torch is not None:
        trainable = sum(param.numel() for param in backend.make_cnn().parameters() if param.requires_grad)
        print(f"Scratch CNN trainable parameters: {trainable:,}.", flush=True)

    rows = []
    fold_details = []
    for validation, splits in validation_splits(calendar, args.seed):
        observed_parts = []
        event_parts = []
        prediction_parts = {}
        for fold, (fit, test) in enumerate(splits, start=1):
            fold_seed = args.seed + fold
            print(f"{validation} fold {fold}/{len(splits)}: train={len(fit)}, "
                  f"test={len(test)}.", flush=True)
            predictions, reference, n_calibration, cnn_epoch = evaluate_fold(
                physics, images, embeddings, targets, fit, test, backend, args.epochs, fold_seed,
            )
            observed_parts.append(targets[test])
            event_parts.append(targets[test] >= reference)
            fold_details.append((validation, fold, len(fit), n_calibration, len(test), reference, cnn_epoch))
            for model, result in predictions.items():
                prediction_parts.setdefault(model, []).append(result)

        pooled = {}
        for model, parts in prediction_parts.items():
            points, risks = zip(*parts)
            pooled[model] = (np.concatenate(points), np.concatenate(risks))
        rows.extend(summarize(
            validation, np.concatenate(observed_parts), np.concatenate(event_parts), pooled, unavailable,
        ))

    summary = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / SUMMARY_FILE
    report_path = args.out_dir / REPORT_FILE
    report_path.write_text(make_report(summary, fold_details, backend, args.seed, args.epochs), encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig", float_format="%.8g")
    print(f"Saved {SUMMARY_FILE} and {REPORT_FILE}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Anonymized inputs 09 and 10.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Aggregate CSV and Markdown output.")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum scratch CNN selection epochs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or args.seed > 2**32 - 6:
        parser.error("Use positive epochs and a seed between 0 and 4294967290.")
    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
