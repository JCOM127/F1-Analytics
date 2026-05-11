"""Re-run predictions on silver features using an existing trained model.

Useful for adding new race data to gold without retraining.
Downloads silver, applies the saved scaler, calls the trained SageMaker endpoint,
and writes updated gold/driver_clusters.parquet.

Usage:
    python gold/predict.py --model-s3-path s3://f1-analytics-730335643393/models/kmeans_final/...
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import boto3
import numpy as np
import structlog
from sagemaker.deserializers import JSONDeserializer
from sagemaker.serializers import CSVSerializer
from sagemaker.predictor import Predictor

log = structlog.get_logger()


def run_predict(endpoint_name: str) -> None:
    """Score silver features against an already-deployed SageMaker endpoint.

    Assumes the endpoint is already live (deploy separately via train_kmeans.py or console).

    Args:
        endpoint_name: SageMaker endpoint name to call.
    """
    from gold.train_kmeans import load_silver, scale_features, assign_cluster_names  # noqa: PLC0415

    bucket = os.environ.get("S3_BUCKET", "f1-analytics-730335643393")
    profile = os.environ.get("AWS_PROFILE", "f1-analytics")

    boto_session = boto3.Session(profile_name=profile, region_name="us-east-1")

    df = load_silver(bucket, profile)
    X, scaler, clean_df = scale_features(df)

    predictor = Predictor(
        endpoint_name=endpoint_name,
        sagemaker_session=__import__("sagemaker").Session(boto_session=boto_session),
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer(),
    )

    result = predictor.predict(X.astype("float32"))
    cluster_ids = np.array(
        [int(r["closest_cluster"]) for r in result["predictions"]]
    )

    k = int(cluster_ids.max()) + 1
    name_map = assign_cluster_names(k)
    clean_df["cluster_id"] = cluster_ids
    clean_df["cluster_name"] = clean_df["cluster_id"].map(name_map)

    gold_df = clean_df[["Driver", "Team", "event", "circuit_key", "year", "Stint",
                         "compound", "lap_count", "cluster_id", "cluster_name"]].copy()

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name
    gold_df.to_parquet(tmp_path, engine="pyarrow", index=False)

    s3 = boto_session.client("s3")
    s3.upload_file(tmp_path, bucket, "gold/driver_clusters.parquet")
    Path(tmp_path).unlink(missing_ok=True)
    log.info("gold_updated", rows=len(gold_df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-name", required=True, help="SageMaker endpoint name")
    args = parser.parse_args()
    run_predict(args.endpoint_name)
