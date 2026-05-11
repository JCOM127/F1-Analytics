"""Integration test: session_extractor writes valid parquet to S3 (moto mock)."""

import os
import sys
from pathlib import Path

import boto3
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "bronze"))

try:
    from moto import mock_aws
    MOTO_AVAILABLE = True
except ImportError:
    MOTO_AVAILABLE = False

pytestmark = pytest.mark.skipif(not MOTO_AVAILABLE, reason="moto not installed")


@pytest.fixture(autouse=True)
def aws_env(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("S3_BUCKET", "test-f1-bucket")
    monkeypatch.setenv("DRY_RUN", "0")


@mock_aws
def test_write_parquet_to_s3_round_trip():
    from session_extractor import write_parquet_to_s3

    s3 = boto3.client("s3", region_name="us-east-1")
    s3.create_bucket(Bucket="test-f1-bucket")

    df = pd.DataFrame({
        "Driver": ["VER", "HAM"],
        "LapNumber": [1, 1],
        "LapTime": [90.5, 91.2],
    })
    write_parquet_to_s3(df, "test-f1-bucket", "bronze/2024/bahrain/laps_raw.parquet")

    obj = s3.get_object(Bucket="test-f1-bucket", Key="bronze/2024/bahrain/laps_raw.parquet")
    import io
    result = pd.read_parquet(io.BytesIO(obj["Body"].read()))
    assert len(result) == 2
    assert list(result["Driver"]) == ["VER", "HAM"]
