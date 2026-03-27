import argparse
import csv
import json
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run a small weight scan for multivariate residual anomaly detection")
    parser.add_argument("--python-bin", type=str, default="./.venv/bin/python")
    parser.add_argument("--detector-script", type=str, default="detect_pmsm_residual_anomaly.py")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--csv-path", type=str, default="measures_v2.csv")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--base-save-dir", type=str, default="runs/multivar_weight_scan")
    parser.add_argument("--temp-column", type=str, default="stator_winding")
    parser.add_argument("--inject-types", type=str, default="coupling_torque_without_heat")
    parser.add_argument("--inject-per-group", type=int, default=1)
    parser.add_argument("--inject-length", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_one(args, weights):
    wt, ws, wtemp = weights
    name = "wt{0:g}_ws{1:g}_wtemp{2:g}".format(wt, ws, wtemp).replace(".", "p")
    save_dir = os.path.join(args.base_save_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    cmd = [
        args.python_bin,
        args.detector_script,
        "--model-dir", args.model_dir,
        "--csv-path", args.csv_path,
        "--device", args.device,
        "--batch-size", str(args.batch_size),
        "--save-dir", save_dir,
        "--score-mode", "abs",
        "--score-normalization", "none",
        "--smoothing-window", "5",
        "--threshold-mode", "quantile",
        "--threshold-quantile", "0.99",
        "--alert-consecutive", "5",
        "--alert-cooldown", "10",
        "--inject-anomalies",
        "--inject-types", args.inject_types,
        "--inject-per-group", str(args.inject_per_group),
        "--inject-length", str(args.inject_length),
        "--residual-score-mode", "multivar",
        "--multivar-score-mode", "weighted_sum",
        "--multivar-temp-column", args.temp_column,
        "--score-weight-torque", str(wt),
        "--score-weight-speed", str(ws),
        "--score-weight-temp", str(wtemp),
        "--final-score-mode", "residual_only",
        "--seed", str(args.seed),
    ]
    subprocess.run(cmd, check=True)
    with open(os.path.join(save_dir, "anomaly_summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    return {
        "experiment_name": name,
        "score_weight_torque": wt,
        "score_weight_speed": ws,
        "score_weight_temp": wtemp,
        "event_recall": summary.get("event_recall"),
        "point_f1": summary.get("point_f1"),
        "false_alarm_count": summary.get("false_alarm_count"),
        "false_alarm_rate": summary.get("false_alarm_rate"),
        "save_dir": save_dir,
    }


def sort_key(item):
    event_recall = item["event_recall"] if item["event_recall"] is not None else -1.0
    point_f1 = item["point_f1"] if item["point_f1"] is not None else -1.0
    false_alarm_count = item["false_alarm_count"] if item["false_alarm_count"] is not None else 10**9
    return (-event_recall, false_alarm_count, -point_f1)


def main():
    args = parse_args()
    os.makedirs(args.base_save_dir, exist_ok=True)

    combos = [
        (1.0, 1.0, 1.0),
        (1.5, 1.0, 1.0),
        (1.0, 1.5, 1.0),
        (1.0, 1.0, 1.5),
        (2.0, 1.0, 1.0),
        (1.0, 2.0, 1.0),
        (1.0, 1.0, 2.0),
    ]

    rows = []
    for weights in combos:
        rows.append(run_one(args, weights))

    rows = sorted(rows, key=sort_key)
    csv_path = os.path.join(args.base_save_dir, "weight_scan_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "experiment_name",
                "score_weight_torque",
                "score_weight_speed",
                "score_weight_temp",
                "event_recall",
                "point_f1",
                "false_alarm_count",
                "false_alarm_rate",
                "save_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved weight scan summary to", csv_path)
    for row in rows:
        print(
            row["experiment_name"],
            "event_recall={0}".format(row["event_recall"]),
            "false_alarm_count={0}".format(row["false_alarm_count"]),
            "point_f1={0}".format(row["point_f1"]),
        )


if __name__ == "__main__":
    main()
