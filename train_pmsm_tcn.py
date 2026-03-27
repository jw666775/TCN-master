import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from TCN.tcn import TemporalConvNet

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DEFAULT_FEATURE_COLS = [
    "torque",
    "motor_speed",
    "stator_winding",
    "stator_tooth",
    "stator_yoke",
    "ambient",
    "coolant",
]


def parse_bool_flag(raw):
    value = str(raw).strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise ValueError("Invalid boolean flag: {0}".format(raw))


def parse_args():
    parser = argparse.ArgumentParser(description="Train a baseline TCN regressor on PMSM data")
    parser.add_argument("--csv-path", type=str, default="measures_v2.csv")
    parser.add_argument("--feature-cols", type=str, default=",".join(DEFAULT_FEATURE_COLS))
    parser.add_argument("--target-col", type=str, default="torque")
    parser.add_argument("--target-columns", type=str, default="torque,motor_speed,stator_winding")
    parser.add_argument("--group-col", type=str, default="profile_id")
    parser.add_argument("--window-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=1,
                        help="Predict target horizon steps after the end of the input window")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-mode", type=str, default="group_random", choices=["group_random", "group_sorted"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-train-windows", type=int, default=0,
                        help="Optional cap for train windows, useful for smoke tests")
    parser.add_argument("--max-val-windows", type=int, default=0,
                        help="Optional cap for validation windows, useful for smoke tests")
    parser.add_argument("--max-test-windows", type=int, default=0,
                        help="Optional cap for test windows, useful for smoke tests")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--clip-grad", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--baseline-type", type=str, default="tcn", choices=["tcn", "persistence"])
    parser.add_argument("--target-loss-weights", type=str, default="",
                        help="Optional comma-separated per-target loss weights aligned with --target-columns")
    parser.add_argument("--loss-weight-torque", type=float, default=1.0)
    parser.add_argument("--loss-weight-speed", type=float, default=1.0)
    parser.add_argument("--loss-weight-temp", type=float, default=1.0)
    parser.add_argument("--use-film", type=str, default="false", choices=["true", "false"])
    parser.add_argument("--film-condition-mode", type=str, default="window_stats", choices=["window_stats"])
    parser.add_argument("--film-hidden-dim", type=int, default=16)
    parser.add_argument("--film-apply-layer", type=str, default="pre_output",
                        choices=["input_proj", "tcn_hidden", "pre_output"])
    parser.add_argument("--film-gamma-limit", type=float, default=0.5)
    parser.add_argument("--film-beta-limit", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="runs/pmsm_tcn")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_feature_cols(raw):
    cols = [col.strip() for col in raw.split(",") if col.strip()]
    if not cols:
        raise ValueError("No feature columns were provided")
    deduped = []
    seen = set()
    for col in cols:
        if col not in seen:
            deduped.append(col)
            seen.add(col)
    return deduped


def resolve_target_columns(args):
    if getattr(args, "target_columns", None):
        return parse_feature_cols(args.target_columns)
    return [args.target_col]


def load_csv_grouped(csv_path, feature_cols, target_col, group_col):
    target_columns = [target_col] if isinstance(target_col, str) else list(target_col)
    grouped = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [col for col in feature_cols + target_columns + [group_col] if col not in reader.fieldnames]
        if missing:
            raise ValueError("Missing required columns: {0}".format(", ".join(missing)))

        for row_idx, row in enumerate(reader):
            group_id = str(row[group_col])
            if group_id not in grouped:
                grouped[group_id] = {
                    "features": [],
                    "targets": [],
                    "row_ids": [],
                }
            grouped[group_id]["features"].append([float(row[col]) for col in feature_cols])
            grouped[group_id]["targets"].append([float(row[col]) for col in target_columns])
            grouped[group_id]["row_ids"].append(row_idx)

    sequences = []
    for group_id, payload in grouped.items():
        sequences.append({
            "group_id": group_id,
            "features": np.asarray(payload["features"], dtype=np.float32),
            "targets": np.asarray(payload["targets"], dtype=np.float32),
            "target_names": target_columns,
            "row_ids": np.asarray(payload["row_ids"], dtype=np.int64),
        })
    return sequences


def split_sequences(sequences, train_ratio, val_ratio, seed, split_mode="group_random"):
    total = len(sequences)
    if total < 3:
        raise ValueError("Need at least 3 groups to create train/val/test splits")

    def group_sort_key(item):
        group_id = item["group_id"]
        try:
            return int(group_id)
        except ValueError:
            return group_id

    ordered_sequences = sorted(sequences, key=group_sort_key)
    if split_mode == "group_random":
        shuffled = list(ordered_sequences)
        rng = random.Random(seed)
        rng.shuffle(shuffled)
        sequences = shuffled
    else:
        sequences = ordered_sequences
    train_end = max(1, int(total * train_ratio))
    val_end = max(train_end + 1, int(total * (train_ratio + val_ratio)))
    val_end = min(val_end, total - 1)

    train_sequences = sequences[:train_end]
    val_sequences = sequences[train_end:val_end]
    test_sequences = sequences[val_end:]

    if not train_sequences or not val_sequences or not test_sequences:
        raise ValueError("Invalid split sizes: train={0}, val={1}, test={2}".format(
            len(train_sequences), len(val_sequences), len(test_sequences)))
    return train_sequences, val_sequences, test_sequences


def fit_standardizer(train_sequences):
    stacked = np.concatenate([seq["features"] for seq in train_sequences], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def fit_target_standardizer(train_sequences):
    stacked = np.concatenate([seq["targets"] for seq in train_sequences], axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def apply_standardizer(sequences, mean, std, target_mean, target_std):
    normalized = []
    for seq in sequences:
        normalized.append({
            "group_id": seq["group_id"],
            "features": ((seq["features"] - mean) / std).astype(np.float32),
            "features_raw": seq["features"].astype(np.float32),
            "targets": ((seq["targets"] - target_mean) / target_std).astype(np.float32),
            "targets_raw": seq["targets"].astype(np.float32),
            "target_names": seq.get("target_names", []),
            "row_ids": seq["row_ids"],
        })
    return normalized


def allocate_group_quotas(sequences, window_size, horizon, max_windows):
    available = []
    total_available = 0
    for seq in sequences:
        count = max(0, len(seq["targets"]) - window_size - horizon + 1)
        available.append(count)
        total_available += count

    if max_windows <= 0 or total_available <= max_windows:
        return available

    quotas = [0] * len(sequences)
    remaining = max_windows
    non_zero = [idx for idx, count in enumerate(available) if count > 0]

    for idx in non_zero:
        quotas[idx] = 1
        remaining -= 1
    if remaining < 0:
        remaining = 0

    extra_targets = []
    for idx, count in enumerate(available):
        extra = max(0, count - quotas[idx])
        extra_targets.append(extra)

    total_extra = sum(extra_targets)
    if total_extra == 0 or remaining == 0:
        return quotas

    fractional = []
    for idx, extra in enumerate(extra_targets):
        if extra == 0:
            fractional.append((0.0, idx))
            continue
        share = remaining * extra / total_extra
        whole = min(extra, int(math.floor(share)))
        quotas[idx] += whole
        fractional.append((share - whole, idx))

    assigned = sum(quotas)
    leftovers = max_windows - assigned
    for _, idx in sorted(fractional, reverse=True):
        if leftovers <= 0:
            break
        if quotas[idx] < available[idx]:
            quotas[idx] += 1
            leftovers -= 1

    return quotas


@dataclass
class SampleIndex:
    seq_idx: int
    start: int
    target_idx: int


class WindowedSequenceDataset(Dataset):
    def __init__(self, sequences, window_size, horizon, max_windows=0):
        self.sequences = sequences
        self.window_size = window_size
        self.horizon = horizon
        self.samples = []
        quotas = allocate_group_quotas(sequences, window_size, horizon, max_windows)
        for seq_idx, seq in enumerate(sequences):
            seq_len = len(seq["targets"])
            last_start = seq_len - window_size - horizon + 1
            if last_start <= 0:
                continue
            limit = quotas[seq_idx] if max_windows > 0 else last_start
            if limit <= 0:
                continue
            stride = max(1, last_start // limit)
            chosen = 0
            for start in range(last_start):
                if start % stride != 0 and chosen < limit:
                    continue
                target_idx = start + window_size + horizon - 1
                self.samples.append(SampleIndex(seq_idx=seq_idx, start=start, target_idx=target_idx))
                chosen += 1
                if chosen >= limit:
                    break

        if not self.samples:
            raise ValueError("No windows could be created. Check window size and horizon.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        seq = self.sequences[sample.seq_idx]
        window = seq["features"][sample.start: sample.start + self.window_size]
        window_raw = seq["features_raw"][sample.start: sample.start + self.window_size]
        target = seq["targets"][sample.target_idx]
        target_raw = seq["targets_raw"][sample.target_idx]
        target_features_raw = seq["features_raw"][sample.target_idx]
        condition_features = build_window_condition_features(window, seq.get("feature_names", DEFAULT_FEATURE_COLS))
        return {
            "x": torch.from_numpy(window.T.copy()),
            "x_raw": torch.from_numpy(window_raw.T.copy()),
            "condition_features": torch.from_numpy(condition_features.copy()),
            "y": torch.from_numpy(np.asarray(target, dtype=np.float32).copy()),
            "y_raw": torch.from_numpy(np.asarray(target_raw, dtype=np.float32).copy()),
            "target_features_raw": torch.from_numpy(target_features_raw.copy()),
            "group_id": seq["group_id"],
            "target_row_id": int(seq["row_ids"][sample.target_idx]),
        }


def get_condition_feature_names(feature_names):
    required = ["torque", "motor_speed", "stator_winding"]
    for name in required:
        if name not in feature_names:
            raise ValueError("Condition feature requires column {0}".format(name))
    return [
        "torque_mean",
        "torque_std",
        "motor_speed_mean",
        "motor_speed_std",
        "stator_winding_mean",
        "stator_winding_std",
    ]


def build_window_condition_features(window, feature_names):
    feature_index = {name: idx for idx, name in enumerate(feature_names)}
    condition_values = []
    for base_name in ["torque", "motor_speed", "stator_winding"]:
        series = window[:, feature_index[base_name]]
        condition_values.append(float(np.mean(series)))
        condition_values.append(float(np.std(series)))
    return np.asarray(condition_values, dtype=np.float32)


class FiLMConditioner(nn.Module):
    def __init__(self, condition_dim, feature_dim, hidden_dim, gamma_limit, beta_limit):
        super().__init__()
        self.gamma_limit = gamma_limit
        self.beta_limit = beta_limit
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim * 2),
        )

    def forward(self, condition_features):
        params = self.net(condition_features)
        gamma_raw, beta_raw = torch.chunk(params, 2, dim=-1)
        if self.gamma_limit > 0:
            gamma = 1.0 + self.gamma_limit * torch.tanh(gamma_raw)
        else:
            gamma = 1.0 + gamma_raw
        if self.beta_limit > 0:
            beta = self.beta_limit * torch.tanh(beta_raw)
        else:
            beta = beta_raw
        return gamma, beta


class TCNRegressor(nn.Module):
    def __init__(
        self,
        input_size,
        num_channels,
        kernel_size,
        dropout,
        output_size=1,
        use_film=False,
        film_condition_dim=6,
        film_hidden_dim=16,
        film_apply_layer="pre_output",
        film_gamma_limit=0.5,
        film_beta_limit=0.5,
    ):
        super().__init__()
        self.use_film = use_film
        self.film_apply_layer = film_apply_layer
        self.input_proj = nn.Identity()
        if use_film and film_apply_layer == "input_proj":
            self.input_proj = nn.Conv1d(input_size, input_size, kernel_size=1)
        self.tcn = TemporalConvNet(input_size, num_channels, kernel_size=kernel_size, dropout=dropout)
        self.head = nn.Linear(num_channels[-1], output_size)
        self.film = None
        if use_film:
            film_feature_dim = input_size if film_apply_layer == "input_proj" else num_channels[-1]
            self.film = FiLMConditioner(
                condition_dim=film_condition_dim,
                feature_dim=film_feature_dim,
                hidden_dim=film_hidden_dim,
                gamma_limit=film_gamma_limit,
                beta_limit=film_beta_limit,
            )
        self._init_weights()

    def _init_weights(self):
        self.head.weight.data.normal_(0, 0.01)
        self.head.bias.data.zero_()

    def apply_film(self, features, condition_features):
        gamma, beta = self.film(condition_features)
        if features.dim() == 3:
            gamma = gamma.unsqueeze(-1)
            beta = beta.unsqueeze(-1)
        return gamma * features + beta

    def forward(self, x, condition_features=None):
        if self.use_film and self.film_apply_layer == "input_proj":
            x = self.input_proj(x)
            x = self.apply_film(x, condition_features)

        features = self.tcn(x)
        if self.use_film and self.film_apply_layer == "tcn_hidden":
            features = self.apply_film(features, condition_features)
        last_hidden = features[:, :, -1]
        if self.use_film and self.film_apply_layer == "pre_output":
            last_hidden = self.apply_film(last_hidden, condition_features)
        return self.head(last_hidden)


def inverse_transform_targets(values, mean, std):
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return values * std + mean


def build_loss_weights(target_columns, args):
    raw = getattr(args, "target_loss_weights", "").strip()
    if raw:
        values = [float(item.strip()) for item in raw.split(",") if item.strip()]
        if len(values) != len(target_columns):
            raise ValueError(
                "--target-loss-weights length {0} does not match target columns length {1}".format(
                    len(values), len(target_columns)
                )
            )
        return torch.tensor(values, dtype=torch.float32)
    lookup = {
        "torque": args.loss_weight_torque,
        "motor_speed": args.loss_weight_speed,
        "stator_winding": args.loss_weight_temp,
    }
    weights = [lookup.get(name, 1.0) for name in target_columns]
    return torch.tensor(weights, dtype=torch.float32)


def weighted_mse_loss(outputs, targets, loss_weights):
    loss = (outputs - targets) ** 2
    return (loss * loss_weights.view(1, -1)).mean()


def per_target_mse_losses(outputs, targets):
    return ((outputs - targets) ** 2).mean(dim=0)


def summarize_metrics(predictions, targets, target_columns):
    residuals = predictions - targets
    overall_mae = float(np.mean(np.abs(residuals)))
    overall_rmse = float(math.sqrt(np.mean(residuals ** 2)))

    per_target = {}
    for idx, target_name in enumerate(target_columns):
        current_pred = predictions[:, idx]
        current_true = targets[:, idx]
        current_residual = current_pred - current_true
        target_var = float(np.var(current_true))
        r2 = float(1.0 - np.mean(current_residual ** 2) / target_var) if target_var > 0 else float("nan")
        pearson = (
            float(np.corrcoef(current_true, current_pred)[0, 1])
            if len(current_true) > 1 else float("nan")
        )
        per_target[target_name] = {
            "mae": float(np.mean(np.abs(current_residual))),
            "rmse": float(math.sqrt(np.mean(current_residual ** 2))),
            "r2": r2,
            "pearson": pearson,
            "residuals": current_true - current_pred,
        }

    primary_name = target_columns[0]
    return {
        "mae": overall_mae,
        "rmse": overall_rmse,
        "per_target": per_target,
        "residuals": per_target[primary_name]["residuals"],
    }


def evaluate(model, data_loader, loss_weights, device, split_name, target_mean, target_std, target_columns):
    model.eval()
    total_loss = 0.0
    total_count = 0
    component_loss_sum = np.zeros(len(target_columns), dtype=np.float64)
    preds_norm = []
    trues_norm = []
    preds = []
    trues = []
    group_ids = []
    row_ids = []

    with torch.no_grad():
        for batch in data_loader:
            inputs = batch["x"].to(device)
            condition_features = batch["condition_features"].to(device)
            targets = batch["y"].to(device)
            outputs = model(inputs, condition_features=condition_features)

            if not torch.isfinite(outputs).all():
                raise RuntimeError("Non-finite predictions detected in {0}".format(split_name))

            loss = weighted_mse_loss(outputs, targets, loss_weights.to(device))
            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size
            component_loss_sum += per_target_mse_losses(outputs, targets).cpu().numpy() * batch_size

            batch_preds_norm = outputs.cpu().numpy()
            batch_trues_norm = targets.cpu().numpy()
            preds_norm.append(batch_preds_norm)
            trues_norm.append(batch_trues_norm)
            preds.append(inverse_transform_targets(batch_preds_norm, target_mean, target_std))
            trues.append(batch["y_raw"].cpu().numpy())
            group_ids.extend(batch["group_id"])
            row_ids.extend(batch["target_row_id"].tolist())

    predictions_norm = np.concatenate(preds_norm, axis=0)
    targets_norm = np.concatenate(trues_norm, axis=0)
    predictions = np.concatenate(preds, axis=0)
    targets = np.concatenate(trues, axis=0)
    metrics = summarize_metrics(predictions, targets, target_columns)
    avg_loss = total_loss / max(total_count, 1)
    component_loss_avg = component_loss_sum / max(total_count, 1)
    primary_idx = 0
    return {
        "loss_norm": avg_loss,
        "component_loss_norm": {
            target_name: float(component_loss_avg[idx]) for idx, target_name in enumerate(target_columns)
        },
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "residuals": metrics["residuals"],
        "per_target": metrics["per_target"],
        "predictions_norm": predictions_norm,
        "targets_norm": targets_norm,
        "predictions": predictions,
        "targets": targets,
        "predictions_primary": predictions[:, primary_idx],
        "targets_primary": targets[:, primary_idx],
        "group_ids": group_ids,
        "row_ids": row_ids,
    }


def evaluate_persistence(data_loader, feature_cols, split_name, target_mean, target_std, target_columns):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    preds_norm = []
    trues_norm = []
    preds = []
    trues = []
    group_ids = []
    row_ids = []

    for batch in data_loader:
        inputs = batch["x"]
        targets_norm = batch["y"].cpu().numpy()
        batch_preds = []
        for target_name in target_columns:
            if target_name not in feature_index:
                raise ValueError("Persistence baseline requires target column {0} in feature columns".format(target_name))
            batch_preds.append(inputs[:, feature_index[target_name], -1].cpu().numpy())
        batch_preds_norm = np.stack(batch_preds, axis=1)

        preds_norm.append(batch_preds_norm)
        trues_norm.append(targets_norm)
        preds.append(inverse_transform_targets(batch_preds_norm, target_mean, target_std))
        trues.append(batch["y_raw"].cpu().numpy())
        group_ids.extend(batch["group_id"])
        row_ids.extend(batch["target_row_id"].tolist())

    predictions_norm = np.concatenate(preds_norm, axis=0)
    targets_norm = np.concatenate(trues_norm, axis=0)
    predictions = np.concatenate(preds, axis=0)
    targets = np.concatenate(trues, axis=0)
    metrics = summarize_metrics(predictions, targets, target_columns)

    print(
        "{0} persistence | mae={1:.6f} | rmse={2:.6f}".format(
            split_name.capitalize(),
            metrics["mae"],
            metrics["rmse"],
        )
    )

    return {
        "loss_norm": float(np.mean((predictions_norm - targets_norm) ** 2)),
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "residuals": metrics["residuals"],
        "per_target": metrics["per_target"],
        "predictions_norm": predictions_norm,
        "targets_norm": targets_norm,
        "predictions": predictions,
        "targets": targets,
        "predictions_primary": predictions[:, 0],
        "targets_primary": targets[:, 0],
        "group_ids": group_ids,
        "row_ids": row_ids,
    }


def save_predictions(path, result, target_columns):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["group_id", "target_row_id"]
        for target_name in target_columns:
            header.extend([
                "{0}_true".format(target_name),
                "{0}_pred".format(target_name),
                "{0}_abs_error".format(target_name),
                "{0}_true_norm".format(target_name),
                "{0}_pred_norm".format(target_name),
            ])
        writer.writerow(header)
        for idx, group_id in enumerate(result["group_ids"]):
            row = [group_id, result["row_ids"][idx]]
            for target_idx, target_name in enumerate(target_columns):
                y_true = float(result["targets"][idx, target_idx])
                y_pred = float(result["predictions"][idx, target_idx])
                y_true_norm = float(result["targets_norm"][idx, target_idx])
                y_pred_norm = float(result["predictions_norm"][idx, target_idx])
                row.extend([y_true, y_pred, abs(y_true - y_pred), y_true_norm, y_pred_norm])
            writer.writerow(row)


def save_prediction_plots(save_dir, result):
    if plt is None:
        print("matplotlib is not installed; skipping prediction plots")
        return

    full_plot_path = os.path.join(save_dir, "test_predictions_full.png")
    plt.figure(figsize=(14, 5))
    plt.plot(result["targets_primary"], label="y_true", linewidth=1.0)
    plt.plot(result["predictions_primary"], label="y_pred", linewidth=1.0)
    plt.title("Test Predictions: All Exported Samples")
    plt.xlabel("Sample Index")
    plt.ylabel("Torque")
    plt.legend()
    plt.tight_layout()
    plt.savefig(full_plot_path, dpi=150)
    plt.close()

    group_to_indices = {}
    for idx, group_id in enumerate(result["group_ids"]):
        group_to_indices.setdefault(group_id, []).append(idx)

    segment_length = min(300, len(result["targets_primary"]))
    candidate_segments = []
    for group_id, indices in group_to_indices.items():
        if len(indices) < segment_length:
            continue
        step = max(1, segment_length // 4)
        for start in range(0, len(indices) - segment_length + 1, step):
            segment_indices = indices[start:start + segment_length]
            y_true = np.asarray([result["targets_primary"][idx] for idx in segment_indices])
            y_pred = np.asarray([result["predictions_primary"][idx] for idx in segment_indices])
            residual = y_true - y_pred
            diff_true = np.diff(y_true) if len(y_true) > 1 else np.asarray([0.0])
            candidate_segments.append({
                "group_id": group_id,
                "indices": segment_indices,
                "y_true": y_true,
                "y_pred": y_pred,
                "residual": residual,
                "volatility": float(np.std(diff_true)),
                "trend": float(np.mean(np.abs(diff_true))),
                "amplitude": float(np.std(y_true)),
            })

    if candidate_segments:
        steady_segment = min(candidate_segments, key=lambda item: (item["volatility"], item["amplitude"]))
        change_segment = max(candidate_segments, key=lambda item: item["trend"])
        fluct_segment = max(candidate_segments, key=lambda item: item["amplitude"])
        segment_specs = [
            ("Steady Segment", steady_segment),
            ("Change Segment", change_segment),
            ("High-Fluctuation Segment", fluct_segment),
        ]

        segment_plot_path = os.path.join(save_dir, "test_predictions_segments.png")
        fig, axes = plt.subplots(3, 1, figsize=(14, 12), squeeze=False)
        for row_idx, (title, segment) in enumerate(segment_specs):
            ax = axes[row_idx, 0]
            ax.plot(segment["y_true"], label="y_true", linewidth=1.3)
            ax.plot(segment["y_pred"], label="y_pred", linewidth=1.3)
            ax.set_title("{0} | profile {1}".format(title, segment["group_id"]))
            ax.set_xlabel("Sample Index Within Segment")
            ax.set_ylabel("Torque")
            ax.legend()
        fig.tight_layout()
        fig.savefig(segment_plot_path, dpi=150)
        plt.close(fig)

    residual_series_path = os.path.join(save_dir, "test_residual_series.png")
    plt.figure(figsize=(14, 5))
    plt.plot(result["residuals"], linewidth=0.9, color="#c53030")
    plt.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    plt.title("Test Residual Time Series")
    plt.xlabel("Sample Index")
    plt.ylabel("Residual (y_true - y_pred)")
    plt.tight_layout()
    plt.savefig(residual_series_path, dpi=150)
    plt.close()

    residual_plot_path = os.path.join(save_dir, "test_residual_hist.png")
    plt.figure(figsize=(10, 5))
    plt.hist(result["residuals"], bins=80, color="#2b6cb0", edgecolor="white")
    plt.title("Test Residual Distribution")
    plt.xlabel("Residual (y_pred - y_true)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(residual_plot_path, dpi=150)
    plt.close()


def summarize_group_distribution(name, sequences):
    lengths = [(seq["group_id"], len(seq["targets"])) for seq in sequences]
    print("{0} groups ({1}): {2}".format(
        name,
        len(sequences),
        ", ".join("{0}:{1}".format(group_id, length) for group_id, length in lengths),
    ))


def gradients_are_finite(model):
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            return False
    return True


def get_metric_by_target(result, target_name, metric_name):
    payload = result["per_target"].get(target_name)
    if payload is None:
        return float("nan")
    return float(payload.get(metric_name, float("nan")))


def get_target_std_map(target_columns, target_std):
    return {name: float(target_std[idx]) for idx, name in enumerate(target_columns)}


def summarize_split_metrics(result, target_std_map):
    payload = {}
    for name, metrics in result["per_target"].items():
        scale = max(target_std_map.get(name, 1.0), 1e-6)
        payload[name] = {
            "loss_norm": float(result.get("component_loss_norm", {}).get(name, float("nan"))),
            "mae": float(metrics["mae"]),
            "rmse": float(metrics["rmse"]),
            "r2": float(metrics["r2"]),
            "pearson": float(metrics["pearson"]),
            "nmae": float(metrics["mae"] / scale),
            "nrmse": float(metrics["rmse"] / scale),
        }
    return payload


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    use_film = parse_bool_flag(args.use_film)

    feature_cols = parse_feature_cols(args.feature_cols)
    target_columns = resolve_target_columns(args)
    device = resolve_device(args.device)

    sequences = load_csv_grouped(args.csv_path, feature_cols, target_columns, args.group_col)
    train_sequences, val_sequences, test_sequences = split_sequences(
        sequences,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        split_mode=args.split_mode,
    )
    train_groups = [seq["group_id"] for seq in train_sequences]
    val_groups = [seq["group_id"] for seq in val_sequences]
    test_groups = [seq["group_id"] for seq in test_sequences]

    feature_mean, feature_std = fit_standardizer(train_sequences)
    target_mean, target_std = fit_target_standardizer(train_sequences)
    condition_feature_names = get_condition_feature_names(feature_cols)
    loss_weights = build_loss_weights(target_columns, args)
    for seq in train_sequences + val_sequences + test_sequences:
        seq["feature_names"] = feature_cols
    train_sequences = apply_standardizer(train_sequences, feature_mean, feature_std, target_mean, target_std)
    val_sequences = apply_standardizer(val_sequences, feature_mean, feature_std, target_mean, target_std)
    test_sequences = apply_standardizer(test_sequences, feature_mean, feature_std, target_mean, target_std)
    for seq in train_sequences + val_sequences + test_sequences:
        seq["feature_names"] = feature_cols

    train_dataset = WindowedSequenceDataset(
        train_sequences,
        args.window_size,
        args.horizon,
        max_windows=args.max_train_windows,
    )
    val_dataset = WindowedSequenceDataset(
        val_sequences,
        args.window_size,
        args.horizon,
        max_windows=args.max_val_windows,
    )
    test_dataset = WindowedSequenceDataset(
        test_sequences,
        args.window_size,
        args.horizon,
        max_windows=args.max_test_windows,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    num_channels = [args.hidden_size] * args.levels
    model = TCNRegressor(
        input_size=len(feature_cols),
        num_channels=num_channels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        output_size=len(target_columns),
        use_film=use_film,
        film_condition_dim=len(condition_feature_names),
        film_hidden_dim=args.film_hidden_dim,
        film_apply_layer=args.film_apply_layer,
        film_gamma_limit=args.film_gamma_limit,
        film_beta_limit=args.film_beta_limit,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    metadata = {
        "baseline_type": args.baseline_type,
        "csv_path": args.csv_path,
        "feature_cols": feature_cols,
        "target_col": args.target_col,
        "target_columns": target_columns,
        "group_col": args.group_col,
        "batch_size": args.batch_size,
        "window_size": args.window_size,
        "horizon": args.horizon,
        "kernel_size": args.kernel_size,
        "levels": args.levels,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "max_train_windows": args.max_train_windows,
        "max_val_windows": args.max_val_windows,
        "max_test_windows": args.max_test_windows,
        "split_mode": args.split_mode,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": test_groups,
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "target_mean": target_mean.tolist(),
        "target_std": target_std.tolist(),
        "loss_weights": loss_weights.tolist(),
        "target_loss_weights_raw": args.target_loss_weights,
        "use_film": use_film,
        "film_condition_mode": args.film_condition_mode,
        "film_hidden_dim": args.film_hidden_dim,
        "film_apply_layer": args.film_apply_layer,
        "film_gamma_limit": args.film_gamma_limit,
        "film_beta_limit": args.film_beta_limit,
        "film_condition_feature_names": condition_feature_names,
    }

    with open(os.path.join(args.save_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with open(os.path.join(args.save_dir, "split_groups.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "split_mode": args.split_mode,
                "seed": args.seed,
                "train_groups": train_groups,
                "val_groups": val_groups,
                "test_groups": test_groups,
            },
            handle,
            indent=2,
        )

    sample_batch = next(iter(train_loader))
    print("Device:", device)
    print("Baseline type:", args.baseline_type)
    print("Split mode:", args.split_mode)
    print("Train groups:", train_groups)
    print("Val groups:", val_groups)
    print("Test groups:", test_groups)
    print("Train/Val/Test groups:", len(train_sequences), len(val_sequences), len(test_sequences))
    print("Train/Val/Test windows:", len(train_dataset), len(val_dataset), len(test_dataset))
    print("Input batch shape:", tuple(sample_batch["x"].shape))
    print("Target batch shape:", tuple(sample_batch["y"].shape))
    print("Target columns:", target_columns)
    print("Target normalization mean:", target_mean.tolist())
    print("Target normalization std:", target_std.tolist())
    summarize_group_distribution("Train", train_sequences)
    summarize_group_distribution("Val", val_sequences)
    summarize_group_distribution("Test", test_sequences)

    best_model_path = os.path.join(args.save_dir, "best_model.pt")
    training_history = []
    best_epoch = None
    target_std_map = get_target_std_map(target_columns, target_std)
    train_result = None

    if args.baseline_type == "persistence":
        train_result = evaluate_persistence(train_loader, feature_cols, "train", target_mean, target_std, target_columns)
        val_result = evaluate_persistence(val_loader, feature_cols, "validation", target_mean, target_std, target_columns)
        test_result = evaluate_persistence(test_loader, feature_cols, "test", target_mean, target_std, target_columns)
    else:
        best_val_loss = float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0
            train_component_loss_sum = np.zeros(len(target_columns), dtype=np.float64)

            for batch_idx, batch in enumerate(train_loader, start=1):
                inputs = batch["x"].to(device)
                condition_features = batch["condition_features"].to(device)
                targets = batch["y"].to(device)

                optimizer.zero_grad()
                outputs = model(inputs, condition_features=condition_features)

                if not torch.isfinite(outputs).all():
                    raise RuntimeError(
                        "Non-finite predictions detected in training at epoch {0}, batch {1}".format(
                            epoch, batch_idx
                        )
                    )

                loss = weighted_mse_loss(outputs, targets, loss_weights.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss detected in training at epoch {0}, batch {1}".format(
                            epoch, batch_idx
                        )
                    )

                loss.backward()
                if not gradients_are_finite(model):
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        "Skipped non-finite gradient update at epoch {0}, batch {1}".format(
                            epoch, batch_idx
                        )
                    )
                    continue
                if args.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                optimizer.step()

                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                seen += batch_size
                train_component_loss_sum += per_target_mse_losses(outputs, targets).detach().cpu().numpy() * batch_size

                if batch_idx == 1:
                    print(
                        "Epoch {0} first batch: input={1}, output={2}, target={3}, loss={4:.6f}".format(
                            epoch,
                            tuple(inputs.shape),
                            tuple(outputs.shape),
                            tuple(targets.shape),
                            loss.item(),
                        )
                    )

            train_loss = running_loss / max(seen, 1)
            train_component_loss_avg = train_component_loss_sum / max(seen, 1)
            val_result = evaluate(model, val_loader, loss_weights, device, "validation", target_mean, target_std, target_columns)
            epoch_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_loss_torque": float(train_component_loss_avg[target_columns.index("torque")]) if "torque" in target_columns else float("nan"),
                "train_loss_speed": float(train_component_loss_avg[target_columns.index("motor_speed")]) if "motor_speed" in target_columns else float("nan"),
                "train_loss_temp": float(train_component_loss_avg[target_columns.index("stator_winding")]) if "stator_winding" in target_columns else float("nan"),
                "val_loss": val_result["loss_norm"],
                "val_loss_torque": float(val_result["component_loss_norm"].get("torque", float("nan"))),
                "val_loss_speed": float(val_result["component_loss_norm"].get("motor_speed", float("nan"))),
                "val_loss_temp": float(val_result["component_loss_norm"].get("stator_winding", float("nan"))),
                "val_mae_torque": get_metric_by_target(val_result, "torque", "mae"),
                "val_mae_speed": get_metric_by_target(val_result, "motor_speed", "mae"),
                "val_mae_temp": get_metric_by_target(val_result, "stator_winding", "mae"),
                "val_rmse_torque": get_metric_by_target(val_result, "torque", "rmse"),
                "val_rmse_speed": get_metric_by_target(val_result, "motor_speed", "rmse"),
                "val_rmse_temp": get_metric_by_target(val_result, "stator_winding", "rmse"),
            }
            epoch_row.update({
                "val_nmae_torque": epoch_row["val_mae_torque"] / max(target_std_map.get("torque", 1.0), 1e-6),
                "val_nmae_speed": epoch_row["val_mae_speed"] / max(target_std_map.get("motor_speed", 1.0), 1e-6),
                "val_nmae_temp": epoch_row["val_mae_temp"] / max(target_std_map.get("stator_winding", 1.0), 1e-6),
                "val_nrmse_torque": epoch_row["val_rmse_torque"] / max(target_std_map.get("torque", 1.0), 1e-6),
                "val_nrmse_speed": epoch_row["val_rmse_speed"] / max(target_std_map.get("motor_speed", 1.0), 1e-6),
                "val_nrmse_temp": epoch_row["val_rmse_temp"] / max(target_std_map.get("stator_winding", 1.0), 1e-6),
            })
            training_history.append(epoch_row)
            print(
                "Epoch {0:02d} | train_loss={1:.6f} | val_loss={2:.6f} | "
                "val_loss_torque={3:.6f} | val_loss_speed={4:.6f} | val_loss_temp={5:.6f} | "
                "val_mae_torque={6:.6f} | val_mae_speed={7:.6f} | val_mae_temp={8:.6f} | "
                "val_rmse_torque={9:.6f} | val_rmse_speed={10:.6f} | val_rmse_temp={11:.6f} | "
                "val_nmae_speed={12:.6f} | val_nrmse_speed={13:.6f}".format(
                    epoch,
                    train_loss,
                    val_result["loss_norm"],
                    epoch_row["val_loss_torque"],
                    epoch_row["val_loss_speed"],
                    epoch_row["val_loss_temp"],
                    epoch_row["val_mae_torque"],
                    epoch_row["val_mae_speed"],
                    epoch_row["val_mae_temp"],
                    epoch_row["val_rmse_torque"],
                    epoch_row["val_rmse_speed"],
                    epoch_row["val_rmse_temp"],
                    epoch_row["val_nmae_speed"],
                    epoch_row["val_nrmse_speed"],
                )
            )

            if val_result["loss_norm"] < best_val_loss:
                best_val_loss = val_result["loss_norm"]
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_path)
                print("Saved best model to", best_model_path)

        model.load_state_dict(torch.load(best_model_path, map_location=device))
        train_result = evaluate(model, train_loader, loss_weights, device, "train", target_mean, target_std, target_columns)
        val_result = evaluate(model, val_loader, loss_weights, device, "validation", target_mean, target_std, target_columns)
        test_result = evaluate(model, test_loader, loss_weights, device, "test", target_mean, target_std, target_columns)
        print(
            "Test | loss_norm={0:.6f} | mae={1:.6f} | rmse={2:.6f}".format(
                test_result["loss_norm"],
                test_result["mae"],
                test_result["rmse"],
            )
        )

    save_predictions(os.path.join(args.save_dir, "test_predictions.csv"), test_result, target_columns)
    save_prediction_plots(args.save_dir, test_result)
    if training_history:
        history_path = os.path.join(args.save_dir, "training_history.csv")
        with open(history_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(training_history[0].keys()))
            writer.writeheader()
            writer.writerows(training_history)
    with open(os.path.join(args.save_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        per_target_train = summarize_split_metrics(train_result, target_std_map) if train_result is not None else {}
        per_target_val = summarize_split_metrics(val_result, target_std_map)
        per_target_test = summarize_split_metrics(test_result, target_std_map)
        summary_payload = {
            "baseline_type": args.baseline_type,
            "train_loss_norm": train_result["loss_norm"] if train_result is not None else None,
            "val_loss_norm": val_result["loss_norm"],
            "test_loss_norm": test_result["loss_norm"],
            "test_mae": test_result["mae"],
            "test_rmse": test_result["rmse"],
            "per_target_train": per_target_train,
            "per_target_val": per_target_val,
            "per_target_test": per_target_test,
        }
        if training_history:
            final_row = training_history[-1]
            summary_payload.update({
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "final_val_mae_torque": final_row["val_mae_torque"],
                "final_val_mae_speed": final_row["val_mae_speed"],
                "final_val_mae_temp": final_row["val_mae_temp"],
                "final_val_rmse_torque": final_row["val_rmse_torque"],
                "final_val_rmse_speed": final_row["val_rmse_speed"],
                "final_val_rmse_temp": final_row["val_rmse_temp"],
                "final_val_nmae_torque": final_row["val_nmae_torque"],
                "final_val_nmae_speed": final_row["val_nmae_speed"],
                "final_val_nmae_temp": final_row["val_nmae_temp"],
                "final_val_nrmse_torque": final_row["val_nrmse_torque"],
                "final_val_nrmse_speed": final_row["val_nrmse_speed"],
                "final_val_nrmse_temp": final_row["val_nrmse_temp"],
            })
        json.dump(summary_payload, handle, indent=2)
    print("Saved predictions to", os.path.join(args.save_dir, "test_predictions.csv"))


if __name__ == "__main__":
    main()
