import argparse
import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def parse_args():
    parser = argparse.ArgumentParser(description="Compare baseline vs FiLM detection outputs")
    parser.add_argument("--baseline-dir", type=str, required=True)
    parser.add_argument("--film-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--profiles", type=str, default="70,71,72,80")
    parser.add_argument("--top-k-bars", type=int, default=8)
    return parser.parse_args()


def load_scores_csv(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["group_id"] = str(row["group_id"])
            row["target_row_id"] = int(row["target_row_id"])
            for key in ["multivar_score_smoothed", "threshold"]:
                row[key] = float(row[key])
            row["is_alert"] = int(row["is_alert"])
            rows.append(row)
    return rows


def load_profile_summary(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row["profile_id"] = str(row["profile_id"])
            row["alert_count"] = int(row["alert_count"])
            row["false_alarm_count_profile"] = int(row["false_alarm_count_profile"])
            rows.append(row)
    return rows


def plot_profile_comparison(save_dir, baseline_rows, film_rows, profiles):
    if plt is None:
        print("matplotlib is not installed; skipping FiLM comparison plots")
        return

    fig, axes = plt.subplots(len(profiles), 1, figsize=(16, 4.5 * len(profiles)), squeeze=False)
    for row_idx, profile_id in enumerate(profiles):
        base = [row for row in baseline_rows if row["group_id"] == profile_id]
        film = [row for row in film_rows if row["group_id"] == profile_id]
        if not base or not film:
            continue
        base = sorted(base, key=lambda item: item["target_row_id"])
        film = sorted(film, key=lambda item: item["target_row_id"])
        length = min(len(base), len(film))
        base = base[:length]
        film = film[:length]

        ax = axes[row_idx, 0]
        ax.plot([row["multivar_score_smoothed"] for row in base], label="baseline score", linewidth=1.2, color="#c53030")
        ax.plot([row["multivar_score_smoothed"] for row in film], label="FiLM score", linewidth=1.2, color="#2b6cb0")
        ax.axhline(base[0]["threshold"], label="baseline threshold", linestyle="--", color="#805ad5", linewidth=1.0)
        ax.axhline(film[0]["threshold"], label="FiLM threshold", linestyle=":", color="#2f855a", linewidth=1.0)
        base_alerts = [idx for idx, row in enumerate(base) if row["is_alert"] == 1]
        film_alerts = [idx for idx, row in enumerate(film) if row["is_alert"] == 1]
        if base_alerts:
            ax.scatter(base_alerts, [base[idx]["multivar_score_smoothed"] for idx in base_alerts], s=16, color="#e53e3e", label="baseline alerts")
        if film_alerts:
            ax.scatter(film_alerts, [film[idx]["multivar_score_smoothed"] for idx in film_alerts], s=16, color="#3182ce", label="FiLM alerts")
        ax.set_title("Profile {0}: baseline vs FiLM multivariate score".format(profile_id))
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Smoothed score")
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "film_profile_comparison.png"), dpi=150)
    plt.close(fig)


def plot_alert_bar_comparison(save_dir, baseline_summary, film_summary, top_k):
    if plt is None:
        return

    all_profiles = {}
    for row in baseline_summary:
        all_profiles.setdefault(row["profile_id"], {})["baseline"] = row["alert_count"]
    for row in film_summary:
        all_profiles.setdefault(row["profile_id"], {})["film"] = row["alert_count"]

    profile_ids = sorted(
        all_profiles.keys(),
        key=lambda profile_id: -max(all_profiles[profile_id].get("baseline", 0), all_profiles[profile_id].get("film", 0)),
    )[:top_k]

    baseline_values = [all_profiles[profile_id].get("baseline", 0) for profile_id in profile_ids]
    film_values = [all_profiles[profile_id].get("film", 0) for profile_id in profile_ids]

    x = list(range(len(profile_ids)))
    width = 0.38
    plt.figure(figsize=(12, 5))
    plt.bar([item - width / 2 for item in x], baseline_values, width=width, label="baseline", color="#c53030")
    plt.bar([item + width / 2 for item in x], film_values, width=width, label="FiLM", color="#2b6cb0")
    plt.xticks(x, profile_ids)
    plt.xlabel("Profile ID")
    plt.ylabel("Alert count")
    plt.title("Top profile alert counts: baseline vs FiLM")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "film_alert_count_comparison.png"), dpi=150)
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]

    baseline_rows = load_scores_csv(os.path.join(args.baseline_dir, "anomaly_scores.csv"))
    film_rows = load_scores_csv(os.path.join(args.film_dir, "anomaly_scores.csv"))
    baseline_summary = load_profile_summary(os.path.join(args.baseline_dir, "profile_summary.csv"))
    film_summary = load_profile_summary(os.path.join(args.film_dir, "profile_summary.csv"))

    plot_profile_comparison(args.save_dir, baseline_rows, film_rows, profiles)
    plot_alert_bar_comparison(args.save_dir, baseline_summary, film_summary, args.top_k_bars)

    print("Saved FiLM comparison plots to", args.save_dir)


if __name__ == "__main__":
    main()
