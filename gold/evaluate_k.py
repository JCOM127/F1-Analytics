"""K-Means k-selection: elbow curve + silhouette analysis.

Downloads silver stint_features from S3, scales features, trains SageMaker K-Means
for k in {2..6}, computes silhouette scores locally, and saves the elbow plot.

Run this BEFORE train_kmeans.py to pick the right k.

Usage:
    python gold/evaluate_k.py
    python gold/evaluate_k.py --k-range 2 8
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sagemaker
import structlog
from sagemaker import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

log = structlog.get_logger()

# Features used for clustering — all numeric, scaled before fitting
_CLUSTER_FEATURES = [
    "avg_deltadeg",
    "avg_tyrelife",
    "avg_laptime",
    "std_laptime",
    "avg_fuelload",
    "avg_tracktemp",
    "laps_soft",
    "laps_medium",
    "laps_hard",
    "lap_count",
    "avg_speed_st",
]

_PLOTS_DIR = Path(__file__).parent / "plots"
_PLOTS_DIR.mkdir(exist_ok=True)


# ── Data loading ─────────────────────────────────────────────────────────────

def load_silver_features(bucket: str, profile: str) -> pd.DataFrame:
    """Download silver stint_features parquet from S3 and return as DataFrame.

    Args:
        bucket: S3 bucket name.
        profile: AWS profile name.

    Returns:
        DataFrame with one row per driver stint.
    """
    session = boto3.Session(profile_name=profile, region_name="us-east-1")
    s3 = session.client("s3")

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name

    s3.download_file(bucket, "silver/features/stint_features.parquet", tmp_path)
    df = pd.read_parquet(tmp_path)
    Path(tmp_path).unlink(missing_ok=True)

    log.info("silver_loaded", rows=len(df), cols=list(df.columns))
    return df


def prepare_features(df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """Select, clean, and scale clustering features.

    Drops rows with any null in the feature set.

    Args:
        df: Silver stint_features DataFrame.

    Returns:
        Tuple of (scaled_array, fitted_scaler, clean_df).
    """
    available = [f for f in _CLUSTER_FEATURES if f in df.columns]
    missing = set(_CLUSTER_FEATURES) - set(available)
    if missing:
        log.warning("features_missing_skipped", missing=sorted(missing))

    sub = df[available].dropna()
    log.info("features_prepared", rows=len(sub), features=available)

    scaler = StandardScaler()
    X = scaler.fit_transform(sub.values.astype("float64"))
    return X, scaler, df.loc[sub.index].reset_index(drop=True)


# ── SageMaker K-Means training loop ──────────────────────────────────────────

def train_kmeans_sagemaker(
    X: np.ndarray,
    k: int,
    role: str,
    bucket: str,
    instance_type: str,
    sm_session: sagemaker.Session,
) -> float:
    """Train one SageMaker K-Means model and return its inertia (sum of squared distances).

    Args:
        X: Scaled feature matrix (float32).
        k: Number of clusters.
        role: SageMaker execution role ARN.
        bucket: S3 bucket for model output.
        instance_type: SageMaker instance type.
        sm_session: SageMaker session.

    Returns:
        Inertia value extracted from training output.
    """
    kmeans = KMeans(
        role=role,
        instance_count=1,
        instance_type=instance_type,
        k=k,
        output_path=f"s3://{bucket}/models/kmeans_k{k}/",
        sagemaker_session=sm_session,
    )
    X_f32 = X.astype("float32")
    kmeans.fit(kmeans.record_set(X_f32), job_name=f"f1-kmeans-k{k}-eval", logs=False)

    # SageMaker K-Means exposes cluster_sum_sq_distances in model metadata
    # We use a proxy: re-assign labels from the trained model and compute locally
    predictor = kmeans.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
    )
    result = predictor.predict(X_f32)
    labels = np.array([int(r.label["closest_cluster"].float32_tensor.values[0]) for r in result])
    predictor.delete_endpoint()

    inertia = sum(
        np.sum((X_f32[labels == c] - X_f32[labels == c].mean(axis=0)) ** 2)
        for c in range(k)
        if np.any(labels == c)
    )
    return float(inertia)


def silhouette_from_labels(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute silhouette score. Returns 0.0 if only one cluster found.

    Args:
        X: Feature matrix.
        labels: Cluster assignment array.

    Returns:
        Silhouette score in [-1, 1].
    """
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0
    return float(silhouette_score(X, labels, sample_size=min(len(X), 5000)))


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_elbow(k_values: list[int], inertias: list[float]) -> None:
    """Save elbow curve to gold/plots/elbow_curve.png.

    Args:
        k_values: List of k values tested.
        inertias: Corresponding inertia values.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_values, inertias, "bo-", linewidth=2, markersize=8)
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Inertia (sum of squared distances)")
    ax.set_title("K-Means Elbow Curve — F1 Driver Stint Profiles")
    ax.grid(True, alpha=0.3)
    path = _PLOTS_DIR / "elbow_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("elbow_plot_saved", path=str(path))


def plot_silhouette(k_values: list[int], scores: list[float]) -> None:
    """Save silhouette score bar chart to gold/plots/silhouette_scores.png.

    Args:
        k_values: List of k values tested.
        scores: Corresponding silhouette scores.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#e63946" if s == max(scores) else "#457b9d" for s in scores]
    ax.bar(k_values, scores, color=colors, edgecolor="white")
    ax.set_xlabel("k (number of clusters)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Analysis — F1 Driver Stint Profiles")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)
    path = _PLOTS_DIR / "silhouette_scores.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("silhouette_plot_saved", path=str(path))


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate(k_min: int = 2, k_max: int = 6) -> None:
    """Run elbow + silhouette evaluation for k in [k_min, k_max].

    Prints a summary table and saves plots to gold/plots/.

    Args:
        k_min: Minimum k to evaluate.
        k_max: Maximum k to evaluate (inclusive).
    """
    bucket = os.environ.get("S3_BUCKET", "f1-analytics-730335643393")
    profile = os.environ.get("AWS_PROFILE", "f1-analytics")
    role = os.environ.get("SAGEMAKER_ROLE_ARN", "arn:aws:iam::730335643393:role/LabRole")
    instance_type = os.environ.get("SAGEMAKER_INSTANCE_TYPE", "ml.m5.large")

    boto_session = boto3.Session(profile_name=profile, region_name="us-east-1")
    sm_session = sagemaker.Session(boto_session=boto_session)

    df = load_silver_features(bucket, profile)
    X, scaler, clean_df = prepare_features(df)

    k_values = list(range(k_min, k_max + 1))
    inertias: list[float] = []
    sil_scores: list[float] = []

    for k in k_values:
        log.info("evaluating_k", k=k)
        inertia = train_kmeans_sagemaker(X, k, role, bucket, instance_type, sm_session)
        inertias.append(inertia)

        # Re-train locally with sklearn just for silhouette (cheaper than another SageMaker job)
        from sklearn.cluster import KMeans as SKKMeans  # noqa: PLC0415
        sk_km = SKKMeans(n_clusters=k, random_state=42, n_init=10)
        labels = sk_km.fit_predict(X)
        sil = silhouette_from_labels(X, labels)
        sil_scores.append(sil)

        log.info("k_result", k=k, inertia=round(inertia, 2), silhouette=round(sil, 4))

    # Summary table
    print("\n" + "=" * 50)
    print(f"{'k':>4}  {'Inertia':>12}  {'Silhouette':>12}")
    print("-" * 50)
    for k, ine, sil in zip(k_values, inertias, sil_scores, strict=True):
        marker = " ← best silhouette" if sil == max(sil_scores) else ""
        print(f"{k:>4}  {ine:>12.1f}  {sil:>12.4f}{marker}")
    print("=" * 50 + "\n")

    plot_elbow(k_values, inertias)
    plot_silhouette(k_values, sil_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate K-Means k values")
    parser.add_argument("--k-range", nargs=2, type=int, default=[2, 6], metavar=("MIN", "MAX"))
    args = parser.parse_args()
    evaluate(k_min=args.k_range[0], k_max=args.k_range[1])
