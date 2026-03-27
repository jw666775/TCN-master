import argparse
import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose residual component changes between baseline and FiLM")
    parser.add_argument("--baseline-dir", type=str, required=True)
    parser.add_argument("--film-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--profiles", type=str, default="70,71,72,80,79,73,74,81")
    parser.add_argument("--weight-torque", type=float, default=1.0)
    parser.add_argument("--weight-speed", type=float, default=1.0)
    parser.add_argument("--weight-temp", type=float, default=1.5)
    return parser.parse_args()


def load_profile_summary(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed = {
                "profile_id": str(row["profile_id"]),
                "score_mean": float(row["score_mean"]),
                "score_peak": float(row["score_peak"]),
                "mean_multivar_score": float(row["mean_multivar_score"]),
                "mean_multivar_score_normal": float(row["mean_multivar_score_normal"]) if row["mean_multivar_score_normal"] not in {"", "None"} else None,
                "mean_multivar_score_anomaly": float(row["mean_multivar_score_anomaly"]) if row["mean_multivar_score_anomaly"] not in {"", "None"} else None,
                "mean_abs_residual_torque": float(row["mean_abs_residual_torque"]),
                "mean_abs_residual_speed": float(row["mean_abs_residual_speed"]),
                "mean_abs_residual_temp": float(row["mean_abs_residual_temp"]),
                "max_abs_residual_torque": float(row["max_abs_residual_torque"]),
                "max_abs_residual_speed": float(row["max_abs_residual_speed"]),
                "max_abs_residual_temp": float(row["max_abs_residual_temp"]),
                "alert_count": int(row["alert_count"]),
                "false_alarm_count_profile": int(row["false_alarm_count_profile"]),
            }
            rows.append(parsed)
    return rows


def compute_contributions(row, wt, ws, wtemp):
    contribution_torque = wt * row["mean_abs_residual_torque"]
    contribution_speed = ws * row["mean_abs_residual_speed"]
    contribution_temp = wtemp * row["mean_abs_residual_temp"]
    contributions = {
        "torque": contribution_torque,
        "speed": contribution_speed,
        "temp": contribution_temp,
    }
    dominant_component = max(contributions, key=contributions.get)
    return contribution_torque, contribution_speed, contribution_temp, dominant_component


def save_diagnosis_csv(path, profiles, baseline_rows, film_rows, wt, ws, wtemp):
    baseline_lookup = {row["profile_id"]: row for row in baseline_rows}
    film_lookup = {row["profile_id"]: row for row in film_rows}
    output_rows = []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "profile_id",
            "model_variant",
            "mean_abs_residual_torque",
            "mean_abs_residual_speed",
            "mean_abs_residual_temp",
            "max_abs_residual_torque",
            "max_abs_residual_speed",
            "max_abs_residual_temp",
            "mean_multivar_score",
            "alert_count",
            "false_alarm_count_profile",
            "contribution_torque",
            "contribution_speed",
            "contribution_temp",
            "dominant_component",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for profile_id in profiles:
            for variant, lookup in [("baseline", baseline_lookup), ("film", film_lookup)]:
                row = lookup.get(profile_id)
                if row is None:
                    continue
                ct, cs, ctemp, dominant = compute_contributions(row, wt, ws, wtemp)
                output = {
                    "profile_id": profile_id,
                    "model_variant": variant,
                    "mean_abs_residual_torque": row["mean_abs_residual_torque"],
                    "mean_abs_residual_speed": row["mean_abs_residual_speed"],
                    "mean_abs_residual_temp": row["mean_abs_residual_temp"],
                    "max_abs_residual_torque": row["max_abs_residual_torque"],
                    "max_abs_residual_speed": row["max_abs_residual_speed"],
                    "max_abs_residual_temp": row["max_abs_residual_temp"],
                    "mean_multivar_score": row["mean_multivar_score"],
                    "alert_count": row["alert_count"],
                    "false_alarm_count_profile": row["false_alarm_count_profile"],
                    "contribution_torque": ct,
                    "contribution_speed": cs,
                    "contribution_temp": ctemp,
                    "dominant_component": dominant,
                }
                output_rows.append(output)
                writer.writerow(output)
    return output_rows


def plot_component_profile_compare(save_dir, profiles, baseline_rows, film_rows):
    if plt is None:
        return
    baseline_lookup = {row["profile_id"]: row for row in baseline_rows}
    film_lookup = {row["profile_id"]: row for row in film_rows}
    profiles = [profile_id for profile_id in profiles if profile_id in baseline_lookup and profile_id in film_lookup]
    if not profiles:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), squeeze=False)
    components = [
        ("mean_abs_residual_torque", "Torque"),
        ("mean_abs_residual_speed", "Speed"),
        ("mean_abs_residual_temp", "Temp"),
    ]
    x = list(range(len(profiles)))
    width = 0.35

    for idx, (key, title) in enumerate(components):
        ax = axes[0, idx]
        baseline_values = [baseline_lookup[profile_id][key] for profile_id in profiles]
        film_values = [film_lookup[profile_id][key] for profile_id in profiles]
        ax.bar([item - width / 2 for item in x], baseline_values, width=width, label="baseline", color="#c53030")
        ax.bar([item + width / 2 for item in x], film_values, width=width, label="FiLM", color="#2b6cb0")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(profiles)
        ax.set_xlabel("Profile ID")
        ax.set_ylabel("Mean abs residual")
        if idx == 0:
            ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "film_component_profile_compare.png"), dpi=150)
    plt.close(fig)


def plot_component_contribution_compare(save_dir, profiles, baseline_rows, film_rows, wt, ws, wtemp):
    if plt is None:
        return
    baseline_lookup = {row["profile_id"]: row for row in baseline_rows}
    film_lookup = {row["profile_id"]: row for row in film_rows}
    profiles = [profile_id for profile_id in profiles if profile_id in baseline_lookup and profile_id in film_lookup]
    if not profiles:
        return

    fig, axes = plt.subplots(len(profiles), 2, figsize=(14, 3.6 * len(profiles)), squeeze=False)
    for row_idx, profile_id in enumerate(profiles):
        for col_idx, (label, lookup) in enumerate([("baseline", baseline_lookup), ("FiLM", film_lookup)]):
            row = lookup[profile_id]
            ct, cs, ctemp, _ = compute_contributions(row, wt, ws, wtemp)
            ax = axes[row_idx, col_idx]
            ax.bar(["torque", "speed", "temp"], [ct, cs, ctemp], color=["#c53030", "#2b6cb0", "#2f855a"])
            ax.set_title("Profile {0} - {1}".format(profile_id, label))
            ax.set_ylabel("Contribution")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "film_component_contribution_compare.png"), dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]

    baseline_rows = load_profile_summary(os.path.join(args.baseline_dir, "profile_summary.csv"))
    film_rows = load_profile_summary(os.path.join(args.film_dir, "profile_summary.csv"))

    save_diagnosis_csv(
        os.path.join(args.save_dir, "film_residual_component_diagnosis.csv"),
        profiles,
        baseline_rows,
        film_rows,
        args.weight_torque,
        args.weight_speed,
        args.weight_temp,
    )
    plot_component_profile_compare(save_dir=args.save_dir, profiles=profiles, baseline_rows=baseline_rows, film_rows=film_rows)
    plot_component_contribution_compare(
        save_dir=args.save_dir,
        profiles=profiles,
        baseline_rows=baseline_rows,
        film_rows=film_rows,
        wt=args.weight_torque,
        ws=args.weight_speed,
        wtemp=args.weight_temp,
    )
    print("Saved FiLM component diagnosis to", args.save_dir)


if __name__ == "__main__":
    main()
