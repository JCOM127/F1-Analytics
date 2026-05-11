"""Train final SageMaker K-Means model on silver stint features.

Run AFTER evaluate_k.py — pass the k value chosen from elbow/silhouette analysis.

Usage:
    python gold/train_kmeans.py --k 3
    python gold/train_kmeans.py --k 4 --instance-type ml.m5.xlarge
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import sagemaker
import structlog
from sagemaker import KMeans
from sklearn.preprocessing import StandardScaler

log = structlog.get_logger()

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

# Interpretable cluster names — set after inspecting centroids from evaluate_k.py
# Override via CLUSTER_NAMES env var as comma-separated string
_DEFAULT_CLUSTER_NAMES = {
    0: "aggressive",    # high deltadeg, soft preference, lower tyre life
    1: "conservative",  # low deltadeg, hard/medium, long stints
    2: "balanced",      # mid deltadeg, mixed strategy
}


def load_silver(bucket: str, profile: str) -> pd.DataFrame:
    """Download silver stint_features parquet from S3.

    Args:
        bucket: S3 bucket name.
        profile: AWS profile name.

    Returns:
        DataFrame of stint-level features.
    """
    session = boto3.Session(profile_name=profile, region_name="us-east-1")
    s3 = session.client("s3")
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name
    s3.download_file(bucket, "silver/features/stint_features.parquet", tmp_path)
    df = pd.read_parquet(tmp_path)
    Path(tmp_path).unlink(missing_ok=True)
    return df


def scale_features(df: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """Select, drop nulls, and StandardScale the clustering features.

    Args:
        df: Silver DataFrame.

    Returns:
        (X_scaled float32, fitted scaler, cleaned DataFrame aligned to X rows).
    """
    available = [f for f in _CLUSTER_FEATURES if f in df.columns]
    sub = df[available].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(sub.values.astype("float64")).astype("float32")
    return X, scaler, df.loc[sub.index].reset_index(drop=True)


def train(k: int, bucket: str, role: str, instance_type: str, sm_session: sagemaker.Session) -> KMeans:
    """Train SageMaker K-Means and return fitted estimator.

    Args:
        k: Number of clusters.
        bucket: S3 bucket for model artifacts.
        role: SageMaker execution role ARN.
        instance_type: SageMaker training instance type.
        sm_session: SageMaker session.

    Returns:
        Fitted KMeans estimator.
    """
    kmeans = KMeans(
        role=role,
        instance_count=1,
        instance_type=instance_type,
        k=k,
        output_path=f"s3://{bucket}/models/kmeans_final/",
        sagemaker_session=sm_session,
        job_name=f"f1-kmeans-k{k}-final",
    )
    return kmeans


def assign_cluster_names(k: int, custom_names: dict[int, str] | None = None) -> dict[int, str]:
    """Return cluster_id → cluster_name mapping.

    Args:
        k: Number of clusters.
        custom_names: Override for default names.

    Returns:
        Dict mapping int cluster_id to human-readable name.
    """
    names = custom_names or _DEFAULT_CLUSTER_NAMES
    return {i: names.get(i, f"cluster_{i}") for i in range(k)}


def run_training(k: int, instance_type: str) -> None:
    """Main entry point: train K-Means, assign cluster names, write gold parquet to S3.

    Args:
        k: Number of clusters (chosen from evaluate_k.py output).
        instance_type: SageMaker instance type.
    """
    bucket = os.environ.get("S3_BUCKET", "f1-analytics-730335643393")
    profile = os.environ.get("AWS_PROFILE", "f1-analytics")
    role = os.environ.get("SAGEMAKER_ROLE_ARN", "arn:aws:iam::730335643393:role/LabRole")

    boto_session = boto3.Session(profile_name=profile, region_name="us-east-1")
    sm_session = sagemaker.Session(boto_session=boto_session)

    log.info("training_start", k=k, instance_type=instance_type)

    df = load_silver(bucket, profile)
    X, scaler, clean_df = scale_features(df)

    kmeans_estimator = train(k, bucket, role, instance_type, sm_session)
    kmeans_estimator.fit(kmeans_estimator.record_set(X), logs=True)
    log.info("training_complete", model_artifacts=kmeans_estimator.model_data)

    # Deploy temp endpoint to get predictions, then tear down immediately
    predictor = kmeans_estimator.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
    )
    result = predictor.predict(X)
    cluster_ids = np.array(
        [int(r.label["closest_cluster"].float32_tensor.values[0]) for r in result]
    )
    predictor.delete_endpoint()
    log.info("predictions_done", unique_clusters=sorted(np.unique(cluster_ids).tolist()))

    # Degenerate cluster check
    for cid in range(k):
        frac = np.mean(cluster_ids == cid)
        if frac < 0.05:
            log.warning("degenerate_cluster", cluster_id=cid, fraction=round(frac, 4))

    # Attach predictions to the clean DataFrame
    name_map = assign_cluster_names(k)
    clean_df["cluster_id"] = cluster_ids
    clean_df["cluster_name"] = clean_df["cluster_id"].map(name_map)

    # Centroid summary (descaled for interpretability)
    centroids_scaled = np.array([
        X[cluster_ids == c].mean(axis=0) if np.any(cluster_ids == c) else np.zeros(X.shape[1])
        for c in range(k)
    ])
    centroids = scaler.inverse_transform(centroids_scaled)
    available_features = [f for f in _CLUSTER_FEATURES if f in df.columns]
    centroid_df = pd.DataFrame(centroids, columns=available_features)
    centroid_df.insert(0, "cluster_id", range(k))
    centroid_df.insert(1, "cluster_name", [name_map[i] for i in range(k)])
    log.info("centroids", centroids=centroid_df.to_dict("records"))
    print("\nCluster Centroids (original scale):")
    print(centroid_df.to_string(index=False))

    # Write gold outputs
    gold_df = clean_df[["Driver", "Team", "event", "circuit_key", "year", "Stint",
                         "compound", "lap_count", "cluster_id", "cluster_name"]].copy()

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name
    gold_df.to_parquet(tmp_path, engine="pyarrow", index=False)

    s3 = boto_session.client("s3")
    s3.upload_file(tmp_path, bucket, "gold/driver_clusters.parquet")
    Path(tmp_path).unlink(missing_ok=True)
    log.info("gold_written", rows=len(gold_df), s3_key="gold/driver_clusters.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train final K-Means model")
    parser.add_argument("--k", type=int, required=True, help="Number of clusters (from evaluate_k.py)")
    parser.add_argument("--instance-type", default="ml.m5.large")
    args = parser.parse_args()
    run_training(k=args.k, instance_type=args.instance_type)
