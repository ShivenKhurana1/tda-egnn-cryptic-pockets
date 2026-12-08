
#!/usr/bin/env python3

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.stats import gaussian_kde
except ImportError:
    gaussian_kde = None


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_figures"
OUT.mkdir(exist_ok=True)

# Directories that are usually temporary/cache/model directories.
IGNORE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    "wandb",
    "checkpoints",
    "models",
}


def configure_matplotlib():
    """Use clean publication-style defaults without hard-coded colors."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    })


def discover_files():
    """Find tabular result files in the repository."""
    files = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue

        if any(part in IGNORE_DIRS for part in path.parts):
            continue

        if path.suffix.lower() in {".csv", ".json", ".jsonl"}:
            files.append(path)

    return sorted(files)


def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def find_tables():
    """
    Load all readable CSV files and return them with their paths.
    """
    tables = []

    for path in discover_files():
        if path.suffix.lower() == ".csv":
            df = safe_read_csv(path)

            if df is not None and not df.empty:
                tables.append((path, df))

    print(f"Discovered {len(tables)} readable CSV result files.")

    for path, df in tables:
        print(f"  {path.relative_to(ROOT)} -> {df.shape}")

    return tables


def normalize_columns(df):
    out = df.copy()
    out.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")
        for c in out.columns
    ]
    return out


def find_column(df, candidates):
    """
    Find a column using flexible matching.
    """
    cols = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        candidate = candidate.lower()

        if candidate in cols:
            return cols[candidate]

    for col in df.columns:
        low = str(col).lower()

        for candidate in candidates:
            if candidate.lower() in low:
                return col

    return None


def find_table_with_columns(tables, required_groups):
    """
    required_groups:
        [
            ["model", "arm"],
            ["auprc", "pr_auc"],
        ]

    A table is accepted if it contains at least one column
    from every group.
    """
    for path, original in tables:
        df = normalize_columns(original)

        matches = {}

        ok = True

        for group_name, candidates in required_groups.items():
            col = find_column(df, candidates)

            if col is None:
                ok = False
                break

            matches[group_name] = col

        if ok:
            return path, df, matches

    return None, None, None


def savefig(name):
    """
    Save both PNG and SVG.
    """
    png = OUT / f"{name}.png"
    svg = OUT / f"{name}.svg"

    plt.savefig(png, bbox_inches="tight")
    plt.savefig(svg, bbox_inches="tight")

    print(f"  wrote {png.relative_to(ROOT)}")
    print(f"  wrote {svg.relative_to(ROOT)}")


def architecture_diagram():
    """
    Architecture is conceptual rather than data-derived.
    """
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.axis("off")

    boxes = [
        (0.03, 0.65, 0.18, 0.18, "Apo protein\nstructure"),
        (0.28, 0.78, 0.18, 0.12, "Sequence\nfeatures"),
        (0.28, 0.59, 0.18, 0.12, "3D geometry"),
        (0.28, 0.40, 0.18, 0.12, "ESM2\nrepresentation"),
        (0.28, 0.21, 0.18, 0.12, "Persistent\nhomology"),
        (0.57, 0.47, 0.20, 0.22, "Equivariant\nGNN\nmessage passing"),
        (0.86, 0.62, 0.11, 0.14, "Residue\nprobabilities"),
        (0.86, 0.25, 0.11, 0.14, "Pocket\ncenter"),
    ]

    for x, y, w, h, label in boxes:
        rect = plt.Rectangle(
            (x, y),
            w,
            h,
            fill=False,
            linewidth=1.5,
        )
        ax.add_patch(rect)

        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
        )

    arrows = [
        ((0.21, 0.74), (0.28, 0.84)),
        ((0.21, 0.74), (0.28, 0.65)),
        ((0.21, 0.74), (0.28, 0.46)),
        ((0.21, 0.74), (0.28, 0.27)),
        ((0.46, 0.84), (0.57, 0.60)),
        ((0.46, 0.65), (0.57, 0.60)),
        ((0.46, 0.46), (0.57, 0.55)),
        ((0.46, 0.27), (0.57, 0.50)),
        ((0.77, 0.60), (0.86, 0.69)),
        ((0.77, 0.50), (0.86, 0.32)),
    ]

    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", linewidth=1.2),
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_title(
        "Equivariant graph neural network for cryptic-pocket prediction"
    )

    savefig("figure_1_architecture")
    plt.close()


def ablation_figure(tables):
    """
    Search for a table containing model/arm names and a performance metric.
    """

    path, df, cols = find_table_with_columns(
        tables,
        {
            "model": ["model", "arm", "variant", "configuration"],
            "metric": ["auprc", "pr_auc", "average_precision"],
        },
    )

    if df is None:
        print("Skipping ablation figure: compatible table not found.")
        return

    model_col = cols["model"]
    metric_col = cols["metric"]

    df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
    df = df.dropna(subset=[metric_col])

    if df.empty:
        return

    grouped = (
        df.groupby(model_col)[metric_col]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        grouped.index.astype(str),
        grouped["mean"],
        yerr=grouped["std"].fillna(0),
        capsize=3,
    )

    ax.set_ylabel("PR-AUC")
    ax.set_xlabel("Model / feature configuration")
    ax.set_title("Classification performance across model configurations")

    plt.xticks(rotation=35, ha="right")

    savefig("figure_2_ablation")
    plt.close()

    print(f"  source: {path.relative_to(ROOT)}")


def localization_figure(tables):
    """
    Automatically locate DCC columns and compare model arms.
    """

    path, df, cols = find_table_with_columns(
        tables,
        {
            "model": ["arm", "model", "variant"],
            "dcc4": ["dcc4", "dcc_4"],
        },
    )

    if df is None:
        print("Skipping localization figure: compatible table not found.")
        return

    model_col = cols["model"]

    dcc_columns = {}

    for threshold in [4, 6, 8, 10]:
        col = find_column(
            df,
            [
                f"dcc{threshold}",
                f"dcc_{threshold}",
                f"dcc@{threshold}",
                f"dcc_at_{threshold}",
            ],
        )

        if col is not None:
            dcc_columns[threshold] = col

    if not dcc_columns:
        print("Skipping localization figure: no DCC columns found.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    for model, sub in df.groupby(model_col):
        values = []

        for threshold in dcc_columns:
            col = dcc_columns[threshold]
            values.append(
                pd.to_numeric(sub[col], errors="coerce").median()
            )

        ax.plot(
            list(dcc_columns.keys()),
            values,
            marker="o",
            label=str(model),
        )

    ax.set_xlabel("Distance threshold (Å)")
    ax.set_ylabel("DCC success rate")
    ax.set_title("Pocket-center localization across distance thresholds")
    ax.legend()

    savefig("figure_3_localization")
    plt.close()

    print(f"  source: {path.relative_to(ROOT)}")



def center_error_figure(tables):
    path, df, cols = find_table_with_columns(
        tables,
        {
            "model": ["arm", "model", "variant"],
            "error": [
                "center_error",
                "center_distance",
                "centroid_error",
                "distance",
            ],
        },
    )

    if df is None:
        print("Skipping center-error figure.")
        return

    model_col = cols["model"]
    error_col = cols["error"]

    df[error_col] = pd.to_numeric(df[error_col], errors="coerce")
    df = df.dropna(subset=[error_col])

    groups = []
    labels = []

    for model, sub in df.groupby(model_col):
        vals = sub[error_col].values

        if len(vals):
            groups.append(vals)
            labels.append(str(model))

    if not groups:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        groups,
        tick_labels=labels,
        showfliers=False,
    )

    ax.set_ylabel("Pocket-center error (Å)")
    ax.set_title("Distribution of pocket-center localization error")

    plt.xticks(rotation=30, ha="right")

    savefig("figure_4_center_error")
    plt.close()


def gamma_figure(tables):
    path, df, cols = find_table_with_columns(
        tables,
        {
            "gamma": ["gamma"],
            "error": [
                "center_error",
                "center_distance",
                "median_center_error",
            ],
        },
    )

    if df is None:
        print("Skipping gamma figure.")
        return

    gamma_col = cols["gamma"]
    error_col = cols["error"]

    df[gamma_col] = pd.to_numeric(df[gamma_col], errors="coerce")
    df[error_col] = pd.to_numeric(df[error_col], errors="coerce")

    df = df.dropna(subset=[gamma_col, error_col])

    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    for model, sub in df.groupby(
        find_column(df, ["arm", "model", "variant"])
        or pd.Series(["all"] * len(df), index=df.index)
    ):
        ax.plot(
            sub[gamma_col],
            sub[error_col],
            marker="o",
            label=str(model),
        )

    ax.set_xlabel("Sharpening exponent γ")
    ax.set_ylabel("Median center error (Å)")
    ax.set_title("Effect of probability sharpening on localization")

    if len(df.columns) > 0:
        ax.legend()

    savefig("figure_5_gamma_sharpening")
    plt.close()

    print(f"  source: {path.relative_to(ROOT)}")

def calibration_figure(tables):
    """
    Generate reliability diagram when prediction/label columns exist.
    """

    candidate = None

    for path, original in tables:
        df = normalize_columns(original)

        pred = find_column(
            df,
            ["probability", "prediction", "predicted_probability", "score"],
        )

        label = find_column(
            df,
            ["label", "target", "y", "true_label"],
        )

        if pred is not None and label is not None:
            candidate = (path, df, pred, label)
            break

    if candidate is None:
        print("Skipping calibration figure: predictions + labels not found.")
        return

    path, df, pred, label = candidate


    ## need to add space for addition figures to be added 

    
    p = pd.to_numeric(df[pred], errors="coerce")
    y = pd.to_numeric(df[label], errors="coerce")

    valid = p.notna() & y.notna()
    p = p[valid].clip(0, 1)
    y = y[valid]

    if len(p) < 20:
        return

    bins = np.linspace(0, 1, 11)

    predicted = []
    observed = []

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi)

        if mask.sum() == 0:
            continue

        predicted.append(p[mask].mean())
        observed.append(y[mask].mean())

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        label="Model",
    )

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Probability calibration")
    ax.legend()

    savefig("figure_6_calibration")
    plt.close()

    print(f"  source: {path.relative_to(ROOT)}")


def generalization_figure(tables):
    path, df, cols = find_table_with_columns(
        tables,
        {
            "setting": [
                "test_setting",
                "split",
                "dataset",
                "benchmark",
            ],
            "metric": [
                "roc_auc",
                "rocauc",
                "auroc",
            ],
        },
    )

    if df is None:
        print("Skipping generalization figure.")
        return

    setting = cols["setting"]
    metric = cols["metric"]

    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[metric])

    if df.empty:
        return

    grouped = df.groupby(setting)[metric].mean()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        grouped.index.astype(str),
        grouped.values,
        marker="o",
    )

    ax.set_xlabel("Evaluation setting")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Performance under increasingly challenging evaluation settings")

    plt.xticks(rotation=30, ha="right")

    savefig("figure_7_generalization")
    plt.close()



def probability_distribution(tables):
    path, df, cols = find_table_with_columns(
        tables,
        {
            "probability": [
                "probability",
                "prediction",
                "score",
            ],
        },
    )

    if df is None:
        print("Skipping probability distribution.")
        return

    probability = cols["probability"]

    p = pd.to_numeric(df[probability], errors="coerce").dropna()

    if p.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(
        p,
        bins=50,
        density=True,
    )

    ax.set_xlabel("Predicted pocket probability")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of predicted pocket probabilities")

    savefig("figure_8_probability_distribution")
    plt.close()



def main():
    configure_matplotlib()

    print("\nDiscovering experimental result files...\n")

    tables = find_tables()

    print("\nGenerating report figures...\n")

    architecture_diagram()
    ablation_figure(tables)
    localization_figure(tables)
    center_error_figure(tables)
    gamma_figure(tables)
    calibration_figure(tables)
    generalization_figure(tables)
    probability_distribution(tables)

    print("\nDone.")
    print(f"Figures are in: {OUT}")


if __name__ == "__main__":
    main()

