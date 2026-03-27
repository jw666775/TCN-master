import argparse
import csv
import json
import os
import random

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
from torch.utils.data import DataLoader

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from train_pmsm_tcn import (
    WindowedSequenceDataset,
    apply_standardizer,
    load_csv_grouped,
    parse_feature_cols,
    set_seed,
)


DEFAULT_FEATURE_COLS = [
    "torque",
    "motor_speed",
    "stator_winding",
    "stator_tooth",
    "stator_yoke",
    "ambient",
    "coolant",
]

DEFAULT_TARGET_COLS = [
    "torque",
    "motor_speed",
    "stator_winding",
]

ANOMALY_CATEGORY_MAP = {
    "coupling_torque_without_heat": "main_task",
    "thermal_drift": "main_task",
    "speed_drop": "main_task",
    "sensor_freeze": "robustness",
}

ANOMALY_CATEGORY_NAMES = ["main_task", "robustness"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone PMSM relation-dynamic anomaly detection baseline"
    )
    parser.add_argument("--csv-path", type=str, default="measures_v2.csv")
    parser.add_argument("--feature-cols", type=str, default=",".join(DEFAULT_FEATURE_COLS))
    parser.add_argument("--target-columns", type=str, default=",".join(DEFAULT_TARGET_COLS))
    parser.add_argument("--group-col", type=str, default="profile_id")
    parser.add_argument("--train-groups", type=str, required=True)
    parser.add_argument("--val-groups", type=str, required=True)
    parser.add_argument("--test-groups", type=str, required=True)
    parser.add_argument("--window-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-dir", type=str, default="runs/pmsm_relation_dynamic")
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--relation-temp-column", type=str, default="stator_winding")
    parser.add_argument("--relation-weight-temp", type=float, default=1.0)
    parser.add_argument("--relation-weight-speed", type=float, default=1.0)
    parser.add_argument("--relation-weight-torque", type=float, default=1.0)
    parser.add_argument("--dynamic-weight-delta-torque", type=float, default=1.0)
    parser.add_argument("--dynamic-weight-delta-speed", type=float, default=1.0)
    parser.add_argument("--dynamic-weight-delta-temp", type=float, default=1.0)
    parser.add_argument("--dynamic-weight-temp-mismatch", type=float, default=1.0)
    parser.add_argument("--dynamic-weight-torque-speed-mismatch", type=float, default=1.0)
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    parser.add_argument("--smoothing-window", type=int, default=1)
    parser.add_argument("--min-run-length", type=int, default=3)
    parser.add_argument("--inject-anomalies", action="store_true")
    parser.add_argument(
        "--inject-types",
        type=str,
        default="coupling_torque_without_heat,thermal_drift,sensor_freeze",
    )
    parser.add_argument("--inject-per-group", type=int, default=1)
    parser.add_argument("--inject-length", type=int, default=120)
    parser.add_argument("--inject-seed", type=int, default=123)
    parser.add_argument("--plot-groups", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_group_list(raw):
    groups = [item.strip() for item in raw.split(",") if item.strip()]
    if not groups:
        raise ValueError("Expected at least one group id")
    return groups


def fit_feature_standardizer(train_sequences):
    stacked = np.concatenate([seq["features"] for seq in train_sequences], axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def fit_target_standardizer(train_sequences):
    stacked = np.concatenate([seq["targets"] for seq in train_sequences], axis=0)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = stacked.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def split_by_group_ids(sequences, train_groups, val_groups, test_groups):
    group_lookup = {seq["group_id"]: seq for seq in sequences}
    return (
        [group_lookup[group_id] for group_id in train_groups if group_id in group_lookup],
        [group_lookup[group_id] for group_id in val_groups if group_id in group_lookup],
        [group_lookup[group_id] for group_id in test_groups if group_id in group_lookup],
    )


def clone_sequences(sequences):
    cloned = []
    for seq in sequences:
        cloned.append(
            {
                "group_id": seq["group_id"],
                "features": seq["features"].copy(),
                "targets": seq["targets"].copy(),
                "target_names": list(seq.get("target_names", [])),
                "row_ids": seq["row_ids"].copy(),
            }
        )
    return cloned


def extract_window_signals(data_loader):
    group_ids = []
    row_ids = []
    input_last = []
    target_features = []
    for batch in data_loader:
        group_ids.extend(batch["group_id"])
        row_ids.extend(batch["target_row_id"].tolist())
        input_last.append(batch["x_raw"][:, :, -1].cpu().numpy())
        target_features.append(batch["target_features_raw"].cpu().numpy())

    return {
        "group_ids": group_ids,
        "row_ids": row_ids,
        "input_last_features": np.concatenate(input_last, axis=0).astype(np.float32),
        "target_features": np.concatenate(target_features, axis=0).astype(np.float32),
    }


def find_contiguous_regions(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    changes = np.diff(padded.astype(np.int32))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def group_positions(group_ids):
    grouped = {}
    for idx, group_id in enumerate(group_ids):
        grouped.setdefault(group_id, []).append(idx)
    return {group_id: np.asarray(positions, dtype=np.int64) for group_id, positions in grouped.items()}


def moving_average(values, window):
    values = np.asarray(values, dtype=np.float32)
    if window <= 1 or values.size == 0:
        return values.copy()
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(values, kernel, mode="same")


def smooth_per_group(group_ids, values, window):
    values = np.asarray(values, dtype=np.float32)
    smoothed = np.zeros_like(values)
    for pos in group_positions(group_ids).values():
        smoothed[pos] = moving_average(values[pos], window)
    return smoothed


def robust_center_scale(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0, 1.0
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        scale = float(np.std(values))
    if scale < 1e-6:
        scale = 1.0
    return center, scale


def robust_zscore(values, center, scale):
    values = np.asarray(values, dtype=np.float32)
    return np.abs(values - float(center)) / max(float(scale), 1e-6)


def fit_standardized_linear_model(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    mean = x.mean(axis=0).astype(np.float32)
    std = x.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    x_norm = (x - mean) / std
    design = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float32)], axis=1)
    coef_full, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return {
        "mean": mean,
        "std": std,
        "coef": coef_full[:-1].astype(np.float32),
        "intercept": float(coef_full[-1]),
    }


def predict_standardized_linear_model(model, x):
    x = np.asarray(x, dtype=np.float32)
    x_norm = (x - model["mean"]) / model["std"]
    return (x_norm @ model["coef"] + model["intercept"]).astype(np.float32)


def build_pair_features(first, second):
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    return np.stack(
        [
            first,
            second,
            first * second,
            first ** 2,
            second ** 2,
        ],
        axis=1,
    )


def fit_relation_models(raw_train_sequences, feature_cols, temp_column):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    torque_idx = feature_index["torque"]
    speed_idx = feature_index["motor_speed"]
    temp_idx = feature_index[temp_column]

    temp_rows = []
    temp_targets = []
    speed_rows = []
    speed_targets = []
    torque_rows = []
    torque_targets = []
    for seq in raw_train_sequences:
        features = np.asarray(seq["features"], dtype=np.float32)
        torque = features[:, torque_idx]
        speed = features[:, speed_idx]
        temp = features[:, temp_idx]
        temp_rows.append(build_pair_features(torque, speed))
        temp_targets.append(temp)
        speed_rows.append(build_pair_features(torque, temp))
        speed_targets.append(speed)
        torque_rows.append(build_pair_features(speed, temp))
        torque_targets.append(torque)

    return {
        "temp_from_torque_speed": fit_standardized_linear_model(
            np.concatenate(temp_rows, axis=0),
            np.concatenate(temp_targets, axis=0),
        ),
        "speed_from_torque_temp": fit_standardized_linear_model(
            np.concatenate(speed_rows, axis=0),
            np.concatenate(speed_targets, axis=0),
        ),
        "torque_from_speed_temp": fit_standardized_linear_model(
            np.concatenate(torque_rows, axis=0),
            np.concatenate(torque_targets, axis=0),
        ),
    }


def compute_relation_outputs(result, feature_cols, temp_column, relation_models, stats=None, weights=None):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    torque = result["target_features"][:, feature_index["torque"]]
    speed = result["target_features"][:, feature_index["motor_speed"]]
    temp = result["target_features"][:, feature_index[temp_column]]

    expected_temp = predict_standardized_linear_model(
        relation_models["temp_from_torque_speed"],
        build_pair_features(torque, speed),
    )
    expected_speed = predict_standardized_linear_model(
        relation_models["speed_from_torque_temp"],
        build_pair_features(torque, temp),
    )
    expected_torque = predict_standardized_linear_model(
        relation_models["torque_from_speed_temp"],
        build_pair_features(speed, temp),
    )

    relation_error_temp = np.abs(temp - expected_temp).astype(np.float32)
    relation_error_speed = np.abs(speed - expected_speed).astype(np.float32)
    relation_error_torque = np.abs(torque - expected_torque).astype(np.float32)

    if stats is None:
        stats = {
            "temp": robust_center_scale(relation_error_temp),
            "speed": robust_center_scale(relation_error_speed),
            "torque": robust_center_scale(relation_error_torque),
        }
    if weights is None:
        weights = {"temp": 1.0, "speed": 1.0, "torque": 1.0}

    relation_score_temp = robust_zscore(
        relation_error_temp, stats["temp"][0], stats["temp"][1]
    ).astype(np.float32)
    relation_score_speed = robust_zscore(
        relation_error_speed, stats["speed"][0], stats["speed"][1]
    ).astype(np.float32)
    relation_score_torque = robust_zscore(
        relation_error_torque, stats["torque"][0], stats["torque"][1]
    ).astype(np.float32)

    relation_weight_values = np.asarray(
        [weights["temp"], weights["speed"], weights["torque"]],
        dtype=np.float32,
    )
    total_weight = max(float(np.sum(relation_weight_values)), 1e-6)
    relation_score = (
        weights["temp"] * relation_score_temp
        + weights["speed"] * relation_score_speed
        + weights["torque"] * relation_score_torque
    ) / total_weight
    dominant_indices = np.argmax(
        np.stack(
            [relation_score_temp, relation_score_speed, relation_score_torque],
            axis=1,
        ),
        axis=1,
    )
    dominant_relation_component = np.asarray(
        ["temp", "speed", "torque"],
        dtype=object,
    )[dominant_indices]

    return {
        "expected_temp_from_torque_speed": expected_temp.astype(np.float32),
        "expected_speed_from_torque_temp": expected_speed.astype(np.float32),
        "expected_torque_from_speed_temp": expected_torque.astype(np.float32),
        "relation_error_temp": relation_error_temp,
        "relation_error_speed": relation_error_speed,
        "relation_error_torque": relation_error_torque,
        "relation_score_temp": relation_score_temp,
        "relation_score_speed": relation_score_speed,
        "relation_score_torque": relation_score_torque,
        "relation_score": relation_score.astype(np.float32),
        "dominant_relation_component": dominant_relation_component,
        "stats": stats,
    }


def compute_groupwise_deltas(group_ids, current_values, previous_values):
    current_values = np.asarray(current_values, dtype=np.float32)
    previous_values = np.asarray(previous_values, dtype=np.float32)
    deltas = current_values - previous_values
    for idx in range(1, len(group_ids)):
        if group_ids[idx] == group_ids[idx - 1]:
            deltas[idx] = current_values[idx] - current_values[idx - 1]
    return deltas.astype(np.float32)


def fit_dynamic_mismatch_model(raw_train_sequences, feature_cols, temp_column):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    torque_idx = feature_index["torque"]
    speed_idx = feature_index["motor_speed"]
    temp_idx = feature_index[temp_column]

    rows = []
    targets = []
    for seq in raw_train_sequences:
        features = np.asarray(seq["features"], dtype=np.float32)
        if len(features) <= 1:
            continue
        delta_torque = np.diff(features[:, torque_idx])
        delta_speed = np.diff(features[:, speed_idx])
        delta_temp = np.diff(features[:, temp_idx])
        rows.append(build_pair_features(delta_torque, delta_speed))
        targets.append(delta_temp)
    if not rows:
        return None
    return fit_standardized_linear_model(
        np.concatenate(rows, axis=0),
        np.concatenate(targets, axis=0),
    )


def fit_torque_speed_mismatch_model(raw_train_sequences, feature_cols):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    torque_idx = feature_index["torque"]
    speed_idx = feature_index["motor_speed"]

    rows = []
    targets = []
    for seq in raw_train_sequences:
        features = np.asarray(seq["features"], dtype=np.float32)
        if len(features) <= 1:
            continue
        delta_torque = np.diff(features[:, torque_idx])
        delta_speed = np.diff(features[:, speed_idx])
        rows.append(delta_torque.reshape(-1, 1))
        targets.append(delta_speed)
    if not rows:
        return None
    return fit_standardized_linear_model(
        np.concatenate(rows, axis=0),
        np.concatenate(targets, axis=0),
    )


def compute_dynamic_outputs(
    result,
    feature_cols,
    temp_column,
    mismatch_models,
    stats=None,
    weights=None,
):
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    current = result["target_features"]
    previous = result["input_last_features"]
    group_ids = result["group_ids"]

    delta_torque = compute_groupwise_deltas(
        group_ids,
        current[:, feature_index["torque"]],
        previous[:, feature_index["torque"]],
    )
    delta_speed = compute_groupwise_deltas(
        group_ids,
        current[:, feature_index["motor_speed"]],
        previous[:, feature_index["motor_speed"]],
    )
    delta_temp = compute_groupwise_deltas(
        group_ids,
        current[:, feature_index[temp_column]],
        previous[:, feature_index[temp_column]],
    )

    expected_delta_temp = (
        predict_standardized_linear_model(
            mismatch_models["temp_mismatch"],
            build_pair_features(delta_torque, delta_speed),
        )
        if mismatch_models["temp_mismatch"] is not None
        else np.zeros_like(delta_temp, dtype=np.float32)
    )
    dynamic_mismatch_raw = np.abs(delta_temp - expected_delta_temp).astype(np.float32)
    expected_delta_speed = (
        predict_standardized_linear_model(
            mismatch_models["torque_speed_mismatch"],
            delta_torque.reshape(-1, 1),
        )
        if mismatch_models["torque_speed_mismatch"] is not None
        else np.zeros_like(delta_speed, dtype=np.float32)
    )
    torque_speed_mismatch_raw = np.abs(delta_speed - expected_delta_speed).astype(np.float32)

    if stats is None:
        stats = {
            "torque": robust_center_scale(delta_torque),
            "speed": robust_center_scale(delta_speed),
            "temp": robust_center_scale(delta_temp),
            "temp_mismatch": robust_center_scale(dynamic_mismatch_raw),
            "torque_speed_mismatch": robust_center_scale(torque_speed_mismatch_raw),
        }
    if weights is None:
        weights = {
            "delta_torque": 1.0,
            "delta_speed": 1.0,
            "delta_temp": 1.0,
            "temp_mismatch": 1.0,
            "torque_speed_mismatch": 1.0,
        }

    z_torque = robust_zscore(delta_torque, stats["torque"][0], stats["torque"][1]).astype(np.float32)
    z_speed = robust_zscore(delta_speed, stats["speed"][0], stats["speed"][1]).astype(np.float32)
    z_temp = robust_zscore(delta_temp, stats["temp"][0], stats["temp"][1]).astype(np.float32)
    dynamic_mismatch_score = robust_zscore(
        dynamic_mismatch_raw, stats["temp_mismatch"][0], stats["temp_mismatch"][1]
    ).astype(np.float32)
    torque_speed_mismatch_score = robust_zscore(
        torque_speed_mismatch_raw,
        stats["torque_speed_mismatch"][0],
        stats["torque_speed_mismatch"][1],
    ).astype(np.float32)

    dynamic_component_matrix = np.stack(
        [
            z_torque,
            z_speed,
            z_temp,
            dynamic_mismatch_score,
            torque_speed_mismatch_score,
        ],
        axis=1,
    )
    dominant_dynamic_component = np.asarray(
        [
            "delta_torque",
            "delta_speed",
            "delta_temp",
            "temp_mismatch",
            "torque_speed_mismatch",
        ],
        dtype=object,
    )[np.argmax(dynamic_component_matrix, axis=1)]
    total_weight = max(
        float(
            weights["delta_torque"]
            + weights["delta_speed"]
            + weights["delta_temp"]
            + weights["temp_mismatch"]
            + weights["torque_speed_mismatch"]
        ),
        1e-6,
    )
    dynamic_score = (
        weights["delta_torque"] * z_torque
        + weights["delta_speed"] * z_speed
        + weights["delta_temp"] * z_temp
        + weights["temp_mismatch"] * dynamic_mismatch_score
        + weights["torque_speed_mismatch"] * torque_speed_mismatch_score
    ) / total_weight

    return {
        "delta_torque": delta_torque,
        "delta_speed": delta_speed,
        "delta_temp": delta_temp,
        "z_torque": z_torque,
        "z_speed": z_speed,
        "z_temp": z_temp,
        "expected_delta_temp": expected_delta_temp.astype(np.float32),
        "dynamic_mismatch_raw": dynamic_mismatch_raw,
        "dynamic_mismatch_score": dynamic_mismatch_score,
        "expected_delta_speed_from_delta_torque": expected_delta_speed.astype(np.float32),
        "torque_speed_mismatch_raw": torque_speed_mismatch_raw,
        "torque_speed_mismatch_score": torque_speed_mismatch_score,
        "dominant_dynamic_component": dominant_dynamic_component,
        "dynamic_score": dynamic_score.astype(np.float32),
        "stats": stats,
    }


def build_groupwise_alerts(group_ids, scores, threshold, min_run_length):
    scores = np.asarray(scores, dtype=np.float32)
    exceeds = np.zeros(len(scores), dtype=np.int32)
    alerts = np.zeros(len(scores), dtype=np.int32)
    for pos in group_positions(group_ids).values():
        current_exceeds = np.asarray(scores[pos] > threshold, dtype=np.int32)
        current_alerts = np.zeros_like(current_exceeds)
        for start, end in find_contiguous_regions(current_exceeds == 1):
            if end - start >= min_run_length:
                current_alerts[start:end] = 1
        exceeds[pos] = current_exceeds
        alerts[pos] = current_alerts
    return exceeds, alerts


def grouped_segment_count(group_ids, mask):
    total = 0
    mask = np.asarray(mask, dtype=bool)
    for pos in group_positions(group_ids).values():
        total += len(find_contiguous_regions(mask[pos]))
    return total


def grouped_longest_run(group_ids, mask):
    best = 0
    mask = np.asarray(mask, dtype=bool)
    for pos in group_positions(group_ids).values():
        runs = find_contiguous_regions(mask[pos])
        if runs:
            best = max(best, max(end - start for start, end in runs))
    return best


def build_injected_flags(result, raw_test, injection_meta):
    flags = np.zeros(len(result["group_ids"]), dtype=np.int32)
    group_local_positions = {}
    raw_lookup = {seq["group_id"]: seq for seq in raw_test}
    grouped_positions = {}
    grouped_row_ids = {}
    for idx, group_id in enumerate(result["group_ids"]):
        grouped_positions.setdefault(group_id, []).append(idx)
        grouped_row_ids.setdefault(group_id, []).append(int(result["row_ids"][idx]))

    for group_id, payload in injection_meta.items():
        if group_id not in grouped_positions or group_id not in raw_lookup:
            continue
        raw_seq = raw_lookup[group_id]
        row_id_to_local = {
            int(row_id): local_idx for local_idx, row_id in enumerate(raw_seq["row_ids"])
        }
        local_positions = []
        for offset, row_id in enumerate(grouped_row_ids[group_id]):
            local_idx = row_id_to_local.get(int(row_id))
            local_positions.append(local_idx)
            if local_idx is not None and payload["labels"][local_idx] == 1:
                flags[grouped_positions[group_id][offset]] = 1
        group_local_positions[group_id] = local_positions

    return flags, group_local_positions


def compute_point_metrics(alerts, injected):
    y_pred = np.asarray(alerts, dtype=np.int32)
    y_true = np.asarray(injected, dtype=np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    point_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "point_precision": precision,
        "point_recall": recall,
        "point_f1": point_f1,
    }


def compute_threshold_evaluation(score_name, val_scores, test_scores, group_ids, threshold_quantile, min_run_length, injected, result, injection_meta, group_local_positions):
    threshold = float(np.quantile(val_scores, threshold_quantile))
    exceeds, alerts = build_groupwise_alerts(group_ids, test_scores, threshold, min_run_length)
    point_metrics = compute_point_metrics(alerts, injected)
    event_metrics = compute_event_recall(result, alerts, injection_meta, group_local_positions)
    normal_mask = injected == 0
    false_alarm_count = grouped_segment_count(group_ids, (alerts == 1) & normal_mask)
    false_alarm_rate = (
        float(false_alarm_count / max(int(np.sum(normal_mask)), 1))
        if np.any(normal_mask)
        else None
    )
    longest_exceed_run = grouped_longest_run(group_ids, exceeds == 1)
    normal_exceed_ratio = float(np.mean(exceeds[normal_mask])) if np.any(normal_mask) else None
    return {
        "score_name": score_name,
        "threshold": threshold,
        "normal_exceed_ratio": normal_exceed_ratio,
        "false_alarm_count": int(false_alarm_count),
        "false_alarm_rate": false_alarm_rate,
        "longest_exceed_run": int(longest_exceed_run),
        **point_metrics,
        "event_recall": event_metrics["event_recall"],
    }


def compute_event_recall(result, alerts, injection_meta, group_local_positions):
    grouped_positions = group_positions(result["group_ids"])

    event_total = 0
    event_detected = 0
    for group_id, payload in injection_meta.items():
        if not payload["events"]:
            continue
        event_total += len(payload["events"])
        sample_positions = grouped_positions.get(group_id, np.asarray([], dtype=np.int64))
        local_positions = group_local_positions.get(group_id, [])
        if sample_positions.size == 0 or not local_positions:
            continue
        alert_local_positions = [
            local_positions[offset]
            for offset, sample_idx in enumerate(sample_positions.tolist())
            if offset < len(local_positions)
            and local_positions[offset] is not None
            and alerts[sample_idx] == 1
        ]
        for event in payload["events"]:
            if any(event["start"] <= pos < event["end"] for pos in alert_local_positions):
                event_detected += 1

    return {
        "event_total": event_total,
        "event_detected": event_detected,
        "event_recall": (event_detected / event_total) if event_total > 0 else None,
    }


def quantile_stats(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"mean": None, "median": None, "p95": None, "p99": None}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
    }


def component_count_ratio(values, categories):
    values = np.asarray(values, dtype=object)
    counts = {category: int(np.sum(values == category)) for category in categories}
    total = max(sum(counts.values()), 1)
    ratios = {category: float(counts[category] / total) for category in categories}
    return counts, ratios


def component_count_ratio_masked(values, mask, categories):
    mask = np.asarray(mask, dtype=bool)
    return component_count_ratio(np.asarray(values, dtype=object)[mask], categories)


def summarize_component_shift(normal_ratio, anomaly_ratio, categories):
    normal_ratio = normal_ratio or {}
    anomaly_ratio = anomaly_ratio or {}
    best_component = None
    best_delta = None
    for category in categories:
        delta = float(anomaly_ratio.get(category, 0.0) - normal_ratio.get(category, 0.0))
        if best_delta is None or delta > best_delta:
            best_component = category
            best_delta = delta
    return {
        "component": best_component,
        "normal_ratio": float(normal_ratio.get(best_component, 0.0)) if best_component is not None else None,
        "anomaly_ratio": float(anomaly_ratio.get(best_component, 0.0)) if best_component is not None else None,
        "delta": float(best_delta) if best_delta is not None else None,
    }


def dominant_driver_from_ratio(ratio_map, categories):
    ratio_map = ratio_map or {}
    if not categories:
        return None
    return max(categories, key=lambda category: float(ratio_map.get(category, 0.0)))


def build_component_interpretation(analysis, categories):
    normal_ratio = analysis.get("normal_ratio", {})
    anomaly_ratio = analysis.get("anomaly_ratio", {})
    return {
        "background_driver": dominant_driver_from_ratio(normal_ratio, categories),
        "anomaly_driver": dominant_driver_from_ratio(anomaly_ratio, categories),
        "largest_normal_to_anomaly_shift": summarize_component_shift(
            normal_ratio,
            anomaly_ratio,
            categories,
        ),
    }


def build_head_interpretation(head_analysis):
    normal_ratio = head_analysis.get("normal_ratio", {})
    anomaly_ratio = head_analysis.get("anomaly_ratio", {})
    return {
        "background_head_driver": dominant_driver_from_ratio(normal_ratio, ["relation", "dynamic"]),
        "anomaly_head_driver": dominant_driver_from_ratio(anomaly_ratio, ["relation", "dynamic"]),
        "relation_to_dynamic_shift": {
            "normal_relation_ratio": float(normal_ratio.get("relation", 0.0)),
            "anomaly_relation_ratio": float(anomaly_ratio.get("relation", 0.0)),
            "delta_relation_ratio": float(anomaly_ratio.get("relation", 0.0) - normal_ratio.get("relation", 0.0)),
        },
    }


def get_anomaly_category(anomaly_type):
    return ANOMALY_CATEGORY_MAP.get(anomaly_type, "robustness")


def summarize_injection_categories(injection_meta):
    summary = {
        category: {"types": [], "event_count": 0, "point_count": 0}
        for category in ANOMALY_CATEGORY_NAMES
    }
    type_sets = {category: set() for category in ANOMALY_CATEGORY_NAMES}

    for payload in injection_meta.values():
        for event in payload.get("events", []):
            category = get_anomaly_category(event.get("type"))
            summary[category]["event_count"] += 1
            summary[category]["point_count"] += max(int(event["end"]) - int(event["start"]), 0)
            type_sets[category].add(event.get("type"))

    for category in ANOMALY_CATEGORY_NAMES:
        summary[category]["types"] = sorted(type_sets[category])
    return summary


def evaluate_injection_categories(result, alerts, injection_meta, group_local_positions):
    evaluation = {
        category: {
            "event_recall_total": None,
            "point_recall_total": None,
            "detected_event_count": 0,
            "total_event_count": 0,
            "detected_point_count": 0,
            "total_point_count": 0,
        }
        for category in ANOMALY_CATEGORY_NAMES
    }

    grouped_positions = group_positions(result["group_ids"])
    for group_id, payload in injection_meta.items():
        sample_positions = grouped_positions.get(group_id, np.asarray([], dtype=np.int64))
        local_positions = group_local_positions.get(group_id, [])
        if sample_positions.size == 0 or not local_positions:
            for event in payload.get("events", []):
                category = get_anomaly_category(event.get("type"))
                evaluation[category]["total_event_count"] += 1
                evaluation[category]["total_point_count"] += max(int(event["end"]) - int(event["start"]), 0)
            continue

        alert_local_positions = [
            local_positions[offset]
            for offset, sample_idx in enumerate(sample_positions.tolist())
            if offset < len(local_positions)
            and local_positions[offset] is not None
            and alerts[sample_idx] == 1
        ]

        for event in payload.get("events", []):
            category = get_anomaly_category(event.get("type"))
            start = int(event["start"])
            end = int(event["end"])
            evaluation[category]["total_event_count"] += 1
            evaluation[category]["total_point_count"] += max(end - start, 0)

            event_alert_positions = [pos for pos in alert_local_positions if start <= pos < end]
            if event_alert_positions:
                evaluation[category]["detected_event_count"] += 1
                evaluation[category]["detected_point_count"] += len(event_alert_positions)

    for category in ANOMALY_CATEGORY_NAMES:
        payload = evaluation[category]
        if payload["total_event_count"] > 0:
            payload["event_recall_total"] = (
                payload["detected_event_count"] / payload["total_event_count"]
            )
        if payload["total_point_count"] > 0:
            payload["point_recall_total"] = (
                payload["detected_point_count"] / payload["total_point_count"]
            )
    return evaluation


def format_metric(value, digits=6):
    if value is None:
        return "None"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return "{0:.{1}f}".format(float(value), digits)


def save_markdown_summary(path, summary):
    aux = summary.get("aux_threshold_evaluation", {})
    relation_aux = aux.get("relation_only", {})
    dynamic_aux = aux.get("dynamic_only", {})
    relation_dom = summary.get("dominant_component_analysis", {}).get("relation", {})
    dynamic_dom = summary.get("dominant_component_analysis", {}).get("dynamic", {})
    head_dom = summary.get("head_dominance_analysis", {})
    category_eval = summary.get("category_evaluation", {})
    interpretation = summary.get("dominant_component_interpretation", {})
    relation_interp = interpretation.get("relation", {})
    dynamic_interp = interpretation.get("dynamic", {})
    head_interp = summary.get("head_interpretation", {})

    lines = [
        "# PMSM Relation-Dynamic Baseline Summary",
        "",
        "## Main Metrics",
        "",
        "| Metric | Total | Relation-only | Dynamic-only |",
        "| --- | ---: | ---: | ---: |",
        "| Threshold | {0} | {1} | {2} |".format(
            format_metric(summary.get("threshold")),
            format_metric(relation_aux.get("threshold")),
            format_metric(dynamic_aux.get("threshold")),
        ),
        "| Point F1 | {0} | {1} | {2} |".format(
            format_metric(summary.get("point_f1")),
            format_metric(relation_aux.get("point_f1")),
            format_metric(dynamic_aux.get("point_f1")),
        ),
        "| Event Recall | {0} | {1} | {2} |".format(
            format_metric(summary.get("event_recall")),
            format_metric(relation_aux.get("event_recall")),
            format_metric(dynamic_aux.get("event_recall")),
        ),
        "| False Alarm Count | {0} | {1} | {2} |".format(
            format_metric(summary.get("false_alarm_count")),
            format_metric(relation_aux.get("false_alarm_count"), 0),
            format_metric(dynamic_aux.get("false_alarm_count"), 0),
        ),
        "",
        "## Dominant Relation Components",
        "",
        "| Split | Temp | Speed | Torque |",
        "| --- | ---: | ---: | ---: |",
        "| Normal | {0} | {1} | {2} |".format(
            format_metric(relation_dom.get("normal_ratio", {}).get("temp")),
            format_metric(relation_dom.get("normal_ratio", {}).get("speed")),
            format_metric(relation_dom.get("normal_ratio", {}).get("torque")),
        ),
        "| Anomaly | {0} | {1} | {2} |".format(
            format_metric(relation_dom.get("anomaly_ratio", {}).get("temp")),
            format_metric(relation_dom.get("anomaly_ratio", {}).get("speed")),
            format_metric(relation_dom.get("anomaly_ratio", {}).get("torque")),
        ),
        "",
        "## Dominant Dynamic Components",
        "",
        "| Split | dTorque | dSpeed | dTemp | TempMismatch | TorqueSpeedMismatch |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| Normal | {0} | {1} | {2} | {3} | {4} |".format(
            format_metric(dynamic_dom.get("normal_ratio", {}).get("delta_torque")),
            format_metric(dynamic_dom.get("normal_ratio", {}).get("delta_speed")),
            format_metric(dynamic_dom.get("normal_ratio", {}).get("delta_temp")),
            format_metric(dynamic_dom.get("normal_ratio", {}).get("temp_mismatch")),
            format_metric(dynamic_dom.get("normal_ratio", {}).get("torque_speed_mismatch")),
        ),
        "| Anomaly | {0} | {1} | {2} | {3} | {4} |".format(
            format_metric(dynamic_dom.get("anomaly_ratio", {}).get("delta_torque")),
            format_metric(dynamic_dom.get("anomaly_ratio", {}).get("delta_speed")),
            format_metric(dynamic_dom.get("anomaly_ratio", {}).get("delta_temp")),
            format_metric(dynamic_dom.get("anomaly_ratio", {}).get("temp_mismatch")),
            format_metric(dynamic_dom.get("anomaly_ratio", {}).get("torque_speed_mismatch")),
        ),
        "",
        "## Head Dominance",
        "",
        "| Split | Relation | Dynamic |",
        "| --- | ---: | ---: |",
        "| All | {0} | {1} |".format(
            format_metric(head_dom.get("all_ratio", {}).get("relation")),
            format_metric(head_dom.get("all_ratio", {}).get("dynamic")),
        ),
        "| Normal | {0} | {1} |".format(
            format_metric(head_dom.get("normal_ratio", {}).get("relation")),
            format_metric(head_dom.get("normal_ratio", {}).get("dynamic")),
        ),
        "| Anomaly | {0} | {1} |".format(
            format_metric(head_dom.get("anomaly_ratio", {}).get("relation")),
            format_metric(head_dom.get("anomaly_ratio", {}).get("dynamic")),
        ),
        "",
        "## Injection Categories",
        "",
        "- Main-task anomalies: events={0}, event_recall={1}, point_recall={2}".format(
            format_metric(category_eval.get("main_task", {}).get("total_event_count"), 0),
            format_metric(category_eval.get("main_task", {}).get("event_recall_total")),
            format_metric(category_eval.get("main_task", {}).get("point_recall_total")),
        ),
        "- Robustness anomalies: events={0}, event_recall={1}, point_recall={2}".format(
            format_metric(category_eval.get("robustness", {}).get("total_event_count"), 0),
            format_metric(category_eval.get("robustness", {}).get("event_recall_total")),
            format_metric(category_eval.get("robustness", {}).get("point_recall_total")),
        ),
        "",
        "## Interpretation Summary",
        "",
        "- Relation background driver: {0}".format(relation_interp.get("background_driver")),
        "- Relation anomaly driver: {0}".format(relation_interp.get("anomaly_driver")),
        "- Relation largest shift: {0} (normal={1}, anomaly={2}, delta={3})".format(
            relation_interp.get("largest_normal_to_anomaly_shift", {}).get("component"),
            format_metric(relation_interp.get("largest_normal_to_anomaly_shift", {}).get("normal_ratio")),
            format_metric(relation_interp.get("largest_normal_to_anomaly_shift", {}).get("anomaly_ratio")),
            format_metric(relation_interp.get("largest_normal_to_anomaly_shift", {}).get("delta")),
        ),
        "- Dynamic background driver: {0}".format(dynamic_interp.get("background_driver")),
        "- Dynamic anomaly driver: {0}".format(dynamic_interp.get("anomaly_driver")),
        "- Dynamic largest shift: {0} (normal={1}, anomaly={2}, delta={3})".format(
            dynamic_interp.get("largest_normal_to_anomaly_shift", {}).get("component"),
            format_metric(dynamic_interp.get("largest_normal_to_anomaly_shift", {}).get("normal_ratio")),
            format_metric(dynamic_interp.get("largest_normal_to_anomaly_shift", {}).get("anomaly_ratio")),
            format_metric(dynamic_interp.get("largest_normal_to_anomaly_shift", {}).get("delta")),
        ),
        "- Head background driver: {0}".format(head_interp.get("background_head_driver")),
        "- Head anomaly driver: {0}".format(head_interp.get("anomaly_head_driver")),
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def save_scores_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "group_id",
                "row_id",
                "torque",
                "motor_speed",
                "temp",
                "expected_temp_from_torque_speed",
                "expected_speed_from_torque_temp",
                "expected_torque_from_speed_temp",
                "relation_error_temp",
                "relation_error_speed",
                "relation_error_torque",
                "relation_score_temp",
                "relation_score_speed",
                "relation_score_torque",
                "relation_score",
                "dominant_relation_component",
                "delta_torque",
                "delta_speed",
                "delta_temp",
                "z_delta_torque",
                "z_delta_speed",
                "z_delta_temp",
                "expected_delta_temp",
                "dynamic_mismatch_raw",
                "dynamic_mismatch_score",
                "torque_speed_mismatch_score",
                "dominant_dynamic_component",
                "dynamic_score",
                "total_score",
                "smoothed_score",
                "threshold",
                "exceeds",
                "alerts",
                "injected_label",
            ]
        )
        writer.writerows(rows)


def save_profile_summary(path, result, relation_outputs, dynamic_outputs, smoothed_score, exceeds, alerts, injected):
    grouped = group_positions(result["group_ids"])

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "profile_id",
                "score_mean",
                "score_peak",
                "threshold_exceed_ratio",
                "alert_ratio",
                "relation_score_mean",
                "relation_score_temp_mean",
                "relation_score_speed_mean",
                "relation_score_torque_mean",
                "dominant_relation_temp_ratio",
                "dominant_relation_speed_ratio",
                "dominant_relation_torque_ratio",
                "dominant_relation_temp_ratio_normal",
                "dominant_relation_speed_ratio_normal",
                "dominant_relation_torque_ratio_normal",
                "dominant_relation_temp_ratio_anomaly",
                "dominant_relation_speed_ratio_anomaly",
                "dominant_relation_torque_ratio_anomaly",
                "dynamic_score_mean",
                "dynamic_mismatch_score_mean",
                "torque_speed_mismatch_score_mean",
                "dominant_dynamic_delta_torque_ratio",
                "dominant_dynamic_delta_speed_ratio",
                "dominant_dynamic_delta_temp_ratio",
                "dominant_dynamic_temp_mismatch_ratio",
                "dominant_dynamic_torque_speed_mismatch_ratio",
                "dominant_dynamic_delta_torque_ratio_normal",
                "dominant_dynamic_delta_speed_ratio_normal",
                "dominant_dynamic_delta_temp_ratio_normal",
                "dominant_dynamic_temp_mismatch_ratio_normal",
                "dominant_dynamic_torque_speed_mismatch_ratio_normal",
                "dominant_dynamic_delta_torque_ratio_anomaly",
                "dominant_dynamic_delta_speed_ratio_anomaly",
                "dominant_dynamic_delta_temp_ratio_anomaly",
                "dominant_dynamic_temp_mismatch_ratio_anomaly",
                "dominant_dynamic_torque_speed_mismatch_ratio_anomaly",
                "relation_error_temp_mean",
                "relation_error_speed_mean",
                "relation_error_torque_mean",
                "false_alarm_segments_profile",
                "longest_exceed_run_profile",
                "injected_ratio",
            ]
        )
        for group_id in sorted(grouped.keys(), key=lambda value: int(value) if str(value).isdigit() else value):
            pos = grouped[group_id]
            false_alarm_segments = len(find_contiguous_regions((alerts[pos] == 1) & (injected[pos] == 0)))
            exceed_runs = find_contiguous_regions(exceeds[pos] == 1)
            longest_profile_run = max((end - start for start, end in exceed_runs), default=0)
            dominant_components = relation_outputs["dominant_relation_component"][pos]
            dominant_dynamic = dynamic_outputs["dominant_dynamic_component"][pos]
            normal_mask = injected[pos] == 0
            anomaly_mask = injected[pos] > 0
            _, relation_ratio_all = component_count_ratio(dominant_components, ["temp", "speed", "torque"])
            _, relation_ratio_normal = component_count_ratio_masked(dominant_components, normal_mask, ["temp", "speed", "torque"])
            _, relation_ratio_anomaly = component_count_ratio_masked(dominant_components, anomaly_mask, ["temp", "speed", "torque"])
            _, dynamic_ratio_all = component_count_ratio(
                dominant_dynamic,
                ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
            )
            _, dynamic_ratio_normal = component_count_ratio_masked(
                dominant_dynamic,
                normal_mask,
                ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
            )
            _, dynamic_ratio_anomaly = component_count_ratio_masked(
                dominant_dynamic,
                anomaly_mask,
                ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
            )
            writer.writerow(
                [
                    group_id,
                    float(np.mean(smoothed_score[pos])),
                    float(np.max(smoothed_score[pos])),
                    float(np.mean(exceeds[pos])),
                    float(np.mean(alerts[pos])),
                    float(np.mean(relation_outputs["relation_score"][pos])),
                    float(np.mean(relation_outputs["relation_score_temp"][pos])),
                    float(np.mean(relation_outputs["relation_score_speed"][pos])),
                    float(np.mean(relation_outputs["relation_score_torque"][pos])),
                    relation_ratio_all["temp"],
                    relation_ratio_all["speed"],
                    relation_ratio_all["torque"],
                    relation_ratio_normal["temp"],
                    relation_ratio_normal["speed"],
                    relation_ratio_normal["torque"],
                    relation_ratio_anomaly["temp"],
                    relation_ratio_anomaly["speed"],
                    relation_ratio_anomaly["torque"],
                    float(np.mean(dynamic_outputs["dynamic_score"][pos])),
                    float(np.mean(dynamic_outputs["dynamic_mismatch_score"][pos])),
                    float(np.mean(dynamic_outputs["torque_speed_mismatch_score"][pos])),
                    dynamic_ratio_all["delta_torque"],
                    dynamic_ratio_all["delta_speed"],
                    dynamic_ratio_all["delta_temp"],
                    dynamic_ratio_all["temp_mismatch"],
                    dynamic_ratio_all["torque_speed_mismatch"],
                    dynamic_ratio_normal["delta_torque"],
                    dynamic_ratio_normal["delta_speed"],
                    dynamic_ratio_normal["delta_temp"],
                    dynamic_ratio_normal["temp_mismatch"],
                    dynamic_ratio_normal["torque_speed_mismatch"],
                    dynamic_ratio_anomaly["delta_torque"],
                    dynamic_ratio_anomaly["delta_speed"],
                    dynamic_ratio_anomaly["delta_temp"],
                    dynamic_ratio_anomaly["temp_mismatch"],
                    dynamic_ratio_anomaly["torque_speed_mismatch"],
                    float(np.mean(relation_outputs["relation_error_temp"][pos])),
                    float(np.mean(relation_outputs["relation_error_speed"][pos])),
                    float(np.mean(relation_outputs["relation_error_torque"][pos])),
                    false_alarm_segments,
                    longest_profile_run,
                    float(np.mean(injected[pos])),
                ]
            )


def save_detection_plots(
    save_dir,
    result,
    feature_cols,
    temp_column,
    relation_outputs,
    dynamic_outputs,
    smoothed_score,
    alerts,
    threshold,
    plot_groups,
):
    if plt is None or plot_groups <= 0:
        return

    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    grouped_positions = group_positions(result["group_ids"])

    chosen_groups = sorted(
        grouped_positions.keys(),
        key=lambda value: int(value) if str(value).isdigit() else value,
    )[: min(plot_groups, len(grouped_positions))]
    if not chosen_groups:
        return

    fig, axes = plt.subplots(len(chosen_groups), 2, figsize=(16, 4.5 * len(chosen_groups)), squeeze=False)
    for row_idx, group_id in enumerate(chosen_groups):
        pos = grouped_positions[group_id]
        relation_score = relation_outputs["relation_score"][pos]
        dynamic_score = dynamic_outputs["dynamic_score"][pos]
        total_score = smoothed_score[pos]
        current_alerts = alerts[pos]

        ax_left = axes[row_idx, 0]
        ax_left.plot(result["target_features"][pos, feature_index["torque"]], label="torque", linewidth=1.0)
        ax_left.plot(result["target_features"][pos, feature_index["motor_speed"]], label="motor_speed", linewidth=1.0)
        ax_left.plot(result["target_features"][pos, feature_index[temp_column]], label="temp", linewidth=1.0)
        ax_left.set_title("Profile {0}: Signals".format(group_id))
        ax_left.set_xlabel("Sample Index")
        ax_left.legend()

        ax_right = axes[row_idx, 1]
        ax_right.plot(relation_score, label="relation", linewidth=1.0)
        ax_right.plot(dynamic_score, label="dynamic", linewidth=1.0)
        ax_right.plot(total_score, label="total", linewidth=1.2)
        ax_right.axhline(threshold, label="threshold", linestyle="--", color="black", linewidth=1.0)
        alert_positions = np.where(current_alerts == 1)[0]
        if alert_positions.size > 0:
            ax_right.scatter(alert_positions, total_score[alert_positions], s=18, color="#c53030", label="alerts")
        ax_right.set_title("Profile {0}: Scores".format(group_id))
        ax_right.set_xlabel("Sample Index")
        ax_right.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "relation_dynamic_profiles.png"), dpi=150)
    plt.close(fig)

    plt.figure(figsize=(10, 5))
    plt.hist(smoothed_score, bins=80, color="#2f855a", edgecolor="white")
    plt.axvline(threshold, linestyle="--", color="black", linewidth=1.0, label="threshold")
    plt.title("Smoothed Total Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "score_histogram.png"), dpi=150)
    plt.close()
def clamp_slice(values, low=None, high=None):
    if low is not None:
        values[:] = np.maximum(values, low)
    if high is not None:
        values[:] = np.minimum(values, high)


def add_linear_drift(array, start, end, amount):
    drift = np.linspace(0.0, amount, end - start, dtype=np.float32)
    array[start:end] += drift


def add_step_offset(array, start, end, amount):
    array[start:end] += np.float32(amount)


def choose_available_feature(feature_index, names, rng):
    candidates = [name for name in names if name in feature_index]
    if not candidates:
        return None
    return rng.choice(candidates)


def inject_anomalies_into_test(raw_test_sequences, feature_cols, inject_types, inject_per_group, inject_length, seed):
    rng = random.Random(seed)
    injected = {}
    inject_types = [item.strip() for item in inject_types.split(",") if item.strip()]

    for seq in raw_test_sequences:
        seq_len = len(seq["targets"])
        feature_index = {name: idx for idx, name in enumerate(feature_cols)}
        target_index = {name: idx for idx, name in enumerate(seq.get("target_names", []))}
        labels = np.zeros(seq_len, dtype=np.int32)
        events = []

        if seq_len <= inject_length + 5:
            injected[seq["group_id"]] = {"labels": labels, "events": events}
            continue

        def copy_feature_to_target(name, start, end):
            if name in feature_index and name in target_index:
                seq["targets"][start:end, target_index[name]] = seq["features"][start:end, feature_index[name]]

        for _ in range(inject_per_group):
            anomaly_type = rng.choice(inject_types)
            start = rng.randint(0, seq_len - inject_length - 1)
            end = start + inject_length

            torque_col = feature_index.get("torque")
            speed_col = feature_index.get("motor_speed")
            thermal_cols = [
                feature_index[name]
                for name in ["stator_winding", "stator_tooth", "stator_yoke"]
                if name in feature_index
            ]

            event = {"type": anomaly_type, "start": start, "end": end}

            if anomaly_type == "coupling_torque_without_heat":
                if torque_col is not None:
                    seq["features"][start:end, torque_col] *= 1.20
                    copy_feature_to_target("torque", start, end)
                for col in thermal_cols:
                    seq["features"][start:end, col] *= 0.98
                for name in ["stator_winding", "stator_tooth", "stator_yoke"]:
                    copy_feature_to_target(name, start, end)
                event["detail"] = "torque rises while thermal response is muted"

            elif anomaly_type == "thermal_drift":
                for col in thermal_cols:
                    add_linear_drift(seq["features"][:, col], start, end, amount=10.0)
                for name in ["stator_winding", "stator_tooth", "stator_yoke"]:
                    copy_feature_to_target(name, start, end)
                event["detail"] = "thermal channels drift upward"

            elif anomaly_type == "sensor_freeze":
                sensor_name = choose_available_feature(
                    feature_index,
                    ["torque", "motor_speed", "stator_winding", "stator_tooth", "stator_yoke"],
                    rng,
                )
                if sensor_name is not None:
                    freeze_value = seq["features"][start, feature_index[sensor_name]]
                    seq["features"][start:end, feature_index[sensor_name]] = freeze_value
                    copy_feature_to_target(sensor_name, start, end)
                    event["sensor"] = sensor_name
                event["detail"] = "single sensor freeze"

            elif anomaly_type == "speed_drop":
                if speed_col is not None:
                    seq["features"][start:end, speed_col] *= 0.75
                    clamp_slice(seq["features"][start:end, speed_col], low=0.0)
                    copy_feature_to_target("motor_speed", start, end)
                event["detail"] = "sudden speed drop"

            else:
                if torque_col is not None:
                    add_step_offset(seq["features"][:, torque_col], start, end, amount=20.0)
                    copy_feature_to_target("torque", start, end)
                event["detail"] = "generic torque step anomaly"

            labels[start:end] = 1
            events.append(event)

        injected[seq["group_id"]] = {"labels": labels, "events": events}

    return injected


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    alpha = float(np.clip(args.alpha, 0.0, 1.0))

    feature_cols = parse_feature_cols(args.feature_cols)
    target_columns = parse_feature_cols(args.target_columns)
    train_groups = parse_group_list(args.train_groups)
    val_groups = parse_group_list(args.val_groups)
    test_groups = parse_group_list(args.test_groups)
    if args.relation_temp_column not in feature_cols:
        raise ValueError("Temp column {0} not found in feature columns".format(args.relation_temp_column))
    if "torque" not in feature_cols or "motor_speed" not in feature_cols:
        raise ValueError("Feature columns must include torque and motor_speed")
    relation_weights = {
        "temp": float(args.relation_weight_temp),
        "speed": float(args.relation_weight_speed),
        "torque": float(args.relation_weight_torque),
    }
    dynamic_weights = {
        "delta_torque": float(args.dynamic_weight_delta_torque),
        "delta_speed": float(args.dynamic_weight_delta_speed),
        "delta_temp": float(args.dynamic_weight_delta_temp),
        "temp_mismatch": float(args.dynamic_weight_temp_mismatch),
        "torque_speed_mismatch": float(args.dynamic_weight_torque_speed_mismatch),
    }

    sequences = load_csv_grouped(args.csv_path, feature_cols, target_columns, args.group_col)
    for seq in sequences:
        seq["feature_names"] = feature_cols

    raw_train, raw_val, raw_test = split_by_group_ids(
        sequences,
        train_groups,
        val_groups,
        test_groups,
    )
    raw_test = clone_sequences(raw_test)

    injection_meta = {}
    if args.inject_anomalies:
        injection_meta = inject_anomalies_into_test(
            raw_test,
            feature_cols,
            args.inject_types,
            args.inject_per_group,
            args.inject_length,
            args.inject_seed,
        )

    feature_mean, feature_std = fit_feature_standardizer(raw_train)
    target_mean, target_std = fit_target_standardizer(raw_train)
    val_sequences = apply_standardizer(raw_val, feature_mean, feature_std, target_mean, target_std)
    test_sequences = apply_standardizer(raw_test, feature_mean, feature_std, target_mean, target_std)

    val_dataset = WindowedSequenceDataset(val_sequences, args.window_size, args.horizon, max_windows=0)
    test_dataset = WindowedSequenceDataset(test_sequences, args.window_size, args.horizon, max_windows=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    val_result = extract_window_signals(val_loader)
    test_result = extract_window_signals(test_loader)

    relation_models = fit_relation_models(raw_train, feature_cols, args.relation_temp_column)
    mismatch_models = {
        "temp_mismatch": fit_dynamic_mismatch_model(raw_train, feature_cols, args.relation_temp_column),
        "torque_speed_mismatch": fit_torque_speed_mismatch_model(raw_train, feature_cols),
    }
    val_relation = compute_relation_outputs(
        val_result,
        feature_cols,
        args.relation_temp_column,
        relation_models,
        weights=relation_weights,
    )
    test_relation = compute_relation_outputs(
        test_result,
        feature_cols,
        args.relation_temp_column,
        relation_models,
        stats=val_relation["stats"],
        weights=relation_weights,
    )

    val_dynamic = compute_dynamic_outputs(
        val_result,
        feature_cols,
        args.relation_temp_column,
        mismatch_models,
        weights=dynamic_weights,
    )
    test_dynamic = compute_dynamic_outputs(
        test_result,
        feature_cols,
        args.relation_temp_column,
        mismatch_models,
        stats=val_dynamic["stats"],
        weights=dynamic_weights,
    )
    dominant_relation_component_counts = {
        "temp": int(np.sum(test_relation["dominant_relation_component"] == "temp")),
        "speed": int(np.sum(test_relation["dominant_relation_component"] == "speed")),
        "torque": int(np.sum(test_relation["dominant_relation_component"] == "torque")),
    }
    total_dominant_samples = max(sum(dominant_relation_component_counts.values()), 1)
    dominant_relation_component_ratio = {
        key: float(value / total_dominant_samples)
        for key, value in dominant_relation_component_counts.items()
    }
    dominant_dynamic_component_counts = {
        "delta_torque": int(np.sum(test_dynamic["dominant_dynamic_component"] == "delta_torque")),
        "delta_speed": int(np.sum(test_dynamic["dominant_dynamic_component"] == "delta_speed")),
        "delta_temp": int(np.sum(test_dynamic["dominant_dynamic_component"] == "delta_temp")),
        "temp_mismatch": int(np.sum(test_dynamic["dominant_dynamic_component"] == "temp_mismatch")),
        "torque_speed_mismatch": int(np.sum(test_dynamic["dominant_dynamic_component"] == "torque_speed_mismatch")),
    }
    total_dynamic_dominant_samples = max(sum(dominant_dynamic_component_counts.values()), 1)
    dominant_dynamic_component_ratio = {
        key: float(value / total_dynamic_dominant_samples)
        for key, value in dominant_dynamic_component_counts.items()
    }

    val_total = (alpha * val_relation["relation_score"] + (1.0 - alpha) * val_dynamic["dynamic_score"]).astype(np.float32)
    test_total = (alpha * test_relation["relation_score"] + (1.0 - alpha) * test_dynamic["dynamic_score"]).astype(np.float32)

    val_relation_smoothed = smooth_per_group(
        val_result["group_ids"], val_relation["relation_score"], args.smoothing_window
    )
    test_relation_smoothed = smooth_per_group(
        test_result["group_ids"], test_relation["relation_score"], args.smoothing_window
    )
    val_dynamic_smoothed = smooth_per_group(
        val_result["group_ids"], val_dynamic["dynamic_score"], args.smoothing_window
    )
    test_dynamic_smoothed = smooth_per_group(
        test_result["group_ids"], test_dynamic["dynamic_score"], args.smoothing_window
    )
    val_smoothed = smooth_per_group(val_result["group_ids"], val_total, args.smoothing_window)
    test_smoothed = smooth_per_group(test_result["group_ids"], test_total, args.smoothing_window)
    threshold = float(np.quantile(val_smoothed, args.threshold_quantile))

    test_injected, group_local_positions = build_injected_flags(test_result, raw_test, injection_meta)
    exceeds, alerts = build_groupwise_alerts(
        test_result["group_ids"],
        test_smoothed,
        threshold,
        args.min_run_length,
    )

    point_metrics = compute_point_metrics(alerts, test_injected)
    event_metrics = compute_event_recall(test_result, alerts, injection_meta, group_local_positions)
    false_alarm_count = grouped_segment_count(
        test_result["group_ids"],
        (alerts == 1) & (test_injected == 0),
    )
    normal_mask = test_injected == 0
    anomaly_mask = test_injected > 0
    normal_exceed_ratio = float(np.mean(exceeds[normal_mask])) if np.any(normal_mask) else None
    false_alarm_rate = (
        float(false_alarm_count / max(int(np.sum(normal_mask)), 1))
        if np.any(normal_mask)
        else None
    )
    longest_exceed_run = grouped_longest_run(test_result["group_ids"], exceeds == 1)
    relation_normal_counts, relation_normal_ratio = component_count_ratio_masked(
        test_relation["dominant_relation_component"], normal_mask, ["temp", "speed", "torque"]
    )
    relation_anomaly_counts, relation_anomaly_ratio = component_count_ratio_masked(
        test_relation["dominant_relation_component"], anomaly_mask, ["temp", "speed", "torque"]
    )
    dynamic_normal_counts, dynamic_normal_ratio = component_count_ratio_masked(
        test_dynamic["dominant_dynamic_component"],
        normal_mask,
        ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
    )
    dynamic_anomaly_counts, dynamic_anomaly_ratio = component_count_ratio_masked(
        test_dynamic["dominant_dynamic_component"],
        anomaly_mask,
        ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
    )
    relation_contribution = alpha * test_relation["relation_score"]
    dynamic_contribution = (1.0 - alpha) * test_dynamic["dynamic_score"]
    dominant_head_component = np.where(
        relation_contribution >= dynamic_contribution,
        "relation",
        "dynamic",
    )
    head_counts_all, head_ratio_all = component_count_ratio(dominant_head_component, ["relation", "dynamic"])
    head_counts_normal, head_ratio_normal = component_count_ratio_masked(
        dominant_head_component, normal_mask, ["relation", "dynamic"]
    )
    head_counts_anomaly, head_ratio_anomaly = component_count_ratio_masked(
        dominant_head_component, anomaly_mask, ["relation", "dynamic"]
    )
    dominant_component_interpretation = {
        "relation": build_component_interpretation(
            {
                "normal_ratio": relation_normal_ratio,
                "anomaly_ratio": relation_anomaly_ratio,
            },
            ["temp", "speed", "torque"],
        ),
        "dynamic": build_component_interpretation(
            {
                "normal_ratio": dynamic_normal_ratio,
                "anomaly_ratio": dynamic_anomaly_ratio,
            },
            ["delta_torque", "delta_speed", "delta_temp", "temp_mismatch", "torque_speed_mismatch"],
        ),
    }
    head_interpretation = build_head_interpretation(
        {
            "normal_ratio": head_ratio_normal,
            "anomaly_ratio": head_ratio_anomaly,
        }
    )
    relation_only_eval = compute_threshold_evaluation(
        "relation_only",
        val_relation_smoothed,
        test_relation_smoothed,
        test_result["group_ids"],
        args.threshold_quantile,
        args.min_run_length,
        test_injected,
        test_result,
        injection_meta,
        group_local_positions,
    )
    dynamic_only_eval = compute_threshold_evaluation(
        "dynamic_only",
        val_dynamic_smoothed,
        test_dynamic_smoothed,
        test_result["group_ids"],
        args.threshold_quantile,
        args.min_run_length,
        test_injected,
        test_result,
        injection_meta,
        group_local_positions,
    )
    injection_category_summary = summarize_injection_categories(injection_meta)
    category_evaluation = evaluate_injection_categories(
        test_result,
        alerts,
        injection_meta,
        group_local_positions,
    )

    rows = []
    feature_index = {name: idx for idx, name in enumerate(feature_cols)}
    torque_idx = feature_index["torque"]
    speed_idx = feature_index["motor_speed"]
    temp_idx = feature_index[args.relation_temp_column]
    for idx in range(len(test_result["group_ids"])):
        rows.append(
            [
                test_result["group_ids"][idx],
                test_result["row_ids"][idx],
                float(test_result["target_features"][idx, torque_idx]),
                float(test_result["target_features"][idx, speed_idx]),
                float(test_result["target_features"][idx, temp_idx]),
                float(test_relation["expected_temp_from_torque_speed"][idx]),
                float(test_relation["expected_speed_from_torque_temp"][idx]),
                float(test_relation["expected_torque_from_speed_temp"][idx]),
                float(test_relation["relation_error_temp"][idx]),
                float(test_relation["relation_error_speed"][idx]),
                float(test_relation["relation_error_torque"][idx]),
                float(test_relation["relation_score_temp"][idx]),
                float(test_relation["relation_score_speed"][idx]),
                float(test_relation["relation_score_torque"][idx]),
                float(test_relation["relation_score"][idx]),
                str(test_relation["dominant_relation_component"][idx]),
                float(test_dynamic["delta_torque"][idx]),
                float(test_dynamic["delta_speed"][idx]),
                float(test_dynamic["delta_temp"][idx]),
                float(test_dynamic["z_torque"][idx]),
                float(test_dynamic["z_speed"][idx]),
                float(test_dynamic["z_temp"][idx]),
                float(test_dynamic["expected_delta_temp"][idx]),
                float(test_dynamic["dynamic_mismatch_raw"][idx]),
                float(test_dynamic["dynamic_mismatch_score"][idx]),
                float(test_dynamic["torque_speed_mismatch_score"][idx]),
                str(test_dynamic["dominant_dynamic_component"][idx]),
                float(test_dynamic["dynamic_score"][idx]),
                float(test_total[idx]),
                float(test_smoothed[idx]),
                float(threshold),
                int(exceeds[idx]),
                int(alerts[idx]),
                int(test_injected[idx]),
            ]
        )

    save_scores_csv(os.path.join(args.save_dir, "anomaly_scores.csv"), rows)
    save_profile_summary(
        os.path.join(args.save_dir, "profile_summary.csv"),
        test_result,
        test_relation,
        test_dynamic,
        test_smoothed,
        exceeds,
        alerts,
        test_injected,
    )

    summary = {
        "baseline": "relation_dynamic",
        "alpha": alpha,
        "feature_cols": feature_cols,
        "target_columns": target_columns,
        "group_col": args.group_col,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": test_groups,
        "window_size": args.window_size,
        "horizon": args.horizon,
        "relation_weights": relation_weights,
        "dynamic_weights": dynamic_weights,
        "relation_temp_column": args.relation_temp_column,
        "threshold_quantile": args.threshold_quantile,
        "threshold": threshold,
        "smoothing_window": args.smoothing_window,
        "min_run_length": args.min_run_length,
        "val_normal_samples": len(val_smoothed),
        "test_samples": len(test_smoothed),
        "normal_exceed_ratio": normal_exceed_ratio,
        "longest_exceed_run": int(longest_exceed_run),
        "false_alarm_count": int(false_alarm_count),
        "false_alarm_rate": false_alarm_rate,
        "relation_error_temp_stats_val": quantile_stats(val_relation["relation_error_temp"]),
        "relation_error_speed_stats_val": quantile_stats(val_relation["relation_error_speed"]),
        "relation_error_torque_stats_val": quantile_stats(val_relation["relation_error_torque"]),
        "relation_error_temp_stats_test": quantile_stats(test_relation["relation_error_temp"]),
        "relation_error_speed_stats_test": quantile_stats(test_relation["relation_error_speed"]),
        "relation_error_torque_stats_test": quantile_stats(test_relation["relation_error_torque"]),
        "relation_score_temp_stats_val": quantile_stats(val_relation["relation_score_temp"]),
        "relation_score_speed_stats_val": quantile_stats(val_relation["relation_score_speed"]),
        "relation_score_torque_stats_val": quantile_stats(val_relation["relation_score_torque"]),
        "relation_score_stats_val": quantile_stats(val_relation["relation_score"]),
        "dynamic_mismatch_stats_val": quantile_stats(val_dynamic["dynamic_mismatch_score"]),
        "torque_speed_mismatch_stats_val": quantile_stats(val_dynamic["torque_speed_mismatch_score"]),
        "dynamic_score_stats_val": quantile_stats(val_dynamic["dynamic_score"]),
        "total_score_stats_val": quantile_stats(val_smoothed),
        "relation_score_temp_stats_test": quantile_stats(test_relation["relation_score_temp"]),
        "relation_score_speed_stats_test": quantile_stats(test_relation["relation_score_speed"]),
        "relation_score_torque_stats_test": quantile_stats(test_relation["relation_score_torque"]),
        "relation_score_stats_test": quantile_stats(test_relation["relation_score"]),
        "dominant_relation_component_counts_test": dominant_relation_component_counts,
        "dominant_relation_component_ratio_test": dominant_relation_component_ratio,
        "dynamic_mismatch_stats_test": quantile_stats(test_dynamic["dynamic_mismatch_score"]),
        "torque_speed_mismatch_stats_test": quantile_stats(test_dynamic["torque_speed_mismatch_score"]),
        "dynamic_score_stats_test": quantile_stats(test_dynamic["dynamic_score"]),
        "total_score_stats_test": quantile_stats(test_smoothed),
        "z_delta_torque_stats_val": quantile_stats(val_dynamic["z_torque"]),
        "z_delta_speed_stats_val": quantile_stats(val_dynamic["z_speed"]),
        "z_delta_temp_stats_val": quantile_stats(val_dynamic["z_temp"]),
        "z_delta_torque_stats_test": quantile_stats(test_dynamic["z_torque"]),
        "z_delta_speed_stats_test": quantile_stats(test_dynamic["z_speed"]),
        "z_delta_temp_stats_test": quantile_stats(test_dynamic["z_temp"]),
        "dominant_dynamic_component_counts_test": dominant_dynamic_component_counts,
        "dominant_dynamic_component_ratio_test": dominant_dynamic_component_ratio,
        "dominant_component_analysis": {
            "relation": {
                "normal_counts": relation_normal_counts,
                "normal_ratio": relation_normal_ratio,
                "anomaly_counts": relation_anomaly_counts,
                "anomaly_ratio": relation_anomaly_ratio,
            },
            "dynamic": {
                "normal_counts": dynamic_normal_counts,
                "normal_ratio": dynamic_normal_ratio,
                "anomaly_counts": dynamic_anomaly_counts,
                "anomaly_ratio": dynamic_anomaly_ratio,
            },
        },
        "dominant_component_interpretation": dominant_component_interpretation,
        "head_dominance_analysis": {
            "all_counts": head_counts_all,
            "all_ratio": head_ratio_all,
            "normal_counts": head_counts_normal,
            "normal_ratio": head_ratio_normal,
            "anomaly_counts": head_counts_anomaly,
            "anomaly_ratio": head_ratio_anomaly,
        },
        "head_interpretation": head_interpretation,
        "inject_anomalies": args.inject_anomalies,
        "inject_types": [item.strip() for item in args.inject_types.split(",") if item.strip()],
        "injection_events": {group_id: payload["events"] for group_id, payload in injection_meta.items()},
        "injection_category_summary": injection_category_summary,
        "category_evaluation": category_evaluation,
        "aux_threshold_evaluation": {
            "relation_only": relation_only_eval,
            "dynamic_only": dynamic_only_eval,
        },
        **point_metrics,
        **event_metrics,
    }
    with open(os.path.join(args.save_dir, "anomaly_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(args.save_dir, "detection_config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    save_markdown_summary(os.path.join(args.save_dir, "baseline_summary.md"), summary)
    save_detection_plots(
        args.save_dir,
        test_result,
        feature_cols,
        args.relation_temp_column,
        test_relation,
        test_dynamic,
        test_smoothed,
        alerts,
        threshold,
        args.plot_groups,
    )

    print("Baseline: relation_dynamic")
    print(
        "Thresholds | total={0:.6f} | relation={1:.6f} | dynamic={2:.6f}".format(
            threshold,
            relation_only_eval["threshold"],
            dynamic_only_eval["threshold"],
        )
    )
    print(
        "Point F1 | total={0:.6f} | relation={1:.6f} | dynamic={2:.6f}".format(
            summary["point_f1"],
            relation_only_eval["point_f1"],
            dynamic_only_eval["point_f1"],
        )
    )
    print(
        "Event Recall | total={0} | relation={1} | dynamic={2}".format(
            summary["event_recall"],
            relation_only_eval["event_recall"],
            dynamic_only_eval["event_recall"],
        )
    )
    print(
        "Head Dominance | normal relation={0} dynamic={1} | anomaly relation={2} dynamic={3}".format(
            format_metric(summary["head_dominance_analysis"]["normal_ratio"]["relation"]),
            format_metric(summary["head_dominance_analysis"]["normal_ratio"]["dynamic"]),
            format_metric(summary["head_dominance_analysis"]["anomaly_ratio"]["relation"]),
            format_metric(summary["head_dominance_analysis"]["anomaly_ratio"]["dynamic"]),
        )
    )
    print(
        "Interpretation | relation {0}->{1} | dynamic {2}->{3}".format(
            summary["dominant_component_interpretation"]["relation"]["background_driver"],
            summary["dominant_component_interpretation"]["relation"]["anomaly_driver"],
            summary["dominant_component_interpretation"]["dynamic"]["background_driver"],
            summary["dominant_component_interpretation"]["dynamic"]["anomaly_driver"],
        )
    )
    print(
        "Main-task anomalies | events={0} recall={1}".format(
            format_metric(summary["category_evaluation"]["main_task"]["total_event_count"], 0),
            format_metric(summary["category_evaluation"]["main_task"]["event_recall_total"]),
        )
    )
    print(
        "Robustness anomalies | events={0} recall={1}".format(
            format_metric(summary["category_evaluation"]["robustness"]["total_event_count"], 0),
            format_metric(summary["category_evaluation"]["robustness"]["event_recall_total"]),
        )
    )
    print("Saved anomaly scores to", os.path.join(args.save_dir, "anomaly_scores.csv"))
    print("Saved anomaly summary to", os.path.join(args.save_dir, "anomaly_summary.json"))
    print("Saved markdown summary to", os.path.join(args.save_dir, "baseline_summary.md"))


if __name__ == "__main__":
    main()
