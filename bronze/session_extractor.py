"""Bronze ingestion Lambda — loads one F1 race session via FastF1 and writes raw parquet to S3.

One invocation = one session (year + event). Validates schema before write.
Idempotent: re-running overwrites the same S3 key.

Typical usage (Step Functions Map input):
    {"year": 2024, "event": "Bahrain Grand Prix"}
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import boto3
import fastf1
import pandas as pd
import structlog
from pydantic import BaseModel, field_validator
from tenacity import retry, stop_after_attempt, wait_exponential

log = structlog.get_logger()

# FastF1 writes a local cache under /tmp — avoids re-downloading within the same invocation
_CACHE_DIR = Path(os.environ.get("FASTF1_CACHE", "/tmp/fastf1_cache"))
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(_CACHE_DIR))

# Required columns that must survive the DataFrame load
_REQUIRED_COLS = {
    "Driver", "DriverNumber", "LapTime", "LapNumber", "Stint",
    "PitInTime", "PitOutTime", "Compound", "TyreLife", "FreshTyre",
    "Team", "TrackStatus", "Position", "IsAccurate",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
    "FuelLoad", "TrackTemp", "AirTemp",
    "Sector1Time", "Sector2Time", "Sector3Time", "Time",
}


# ── Config ──────────────────────────────────────────────────────────────────

class SessionEvent(BaseModel):
    """Validated Step Functions Map input for one session."""

    year: int
    event: str

    @field_validator("year")
    @classmethod
    def valid_year(cls, v: int) -> int:
        if v < 2018 or v > 2030:
            raise ValueError(f"year {v} out of plausible F1 range")
        return v


# ── Core logic ───────────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=30),
    reraise=True,
)
def load_session_laps(year: int, event: str) -> pd.DataFrame:
    """Load race laps via FastF1 with retry on network failure.

    Args:
        year: Season year (e.g. 2024).
        event: Full GP event name as returned by fastf1.get_event_schedule
               (e.g. "Bahrain Grand Prix").

    Returns:
        DataFrame with all FastF1 lap columns for the race session.

    Raises:
        Exception: After 3 failed attempts.
    """
    session = fastf1.get_session(year, event, "R")
    session.load(telemetry=False, weather=True, messages=False)
    laps: pd.DataFrame = session.laps.copy()
    weather = session.weather_data

    # Merge weather cols if not already present
    if weather is not None and not weather.empty:
        if "TrackTemp" not in laps.columns or laps["TrackTemp"].isna().all():
            avg_track = weather["TrackTemp"].mean()
            avg_air = weather["AirTemp"].mean()
            laps["TrackTemp"] = avg_track
            laps["AirTemp"] = avg_air

    return laps


def validate_schema(df: pd.DataFrame, job_id: str) -> None:
    """Raise ValueError if any required column is missing from df.

    Args:
        df: Loaded laps DataFrame.
        job_id: For log context only.
    """
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"[{job_id}] Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"[{job_id}] DataFrame is empty — session may not have data")


def add_metadata(df: pd.DataFrame, year: int, event: str) -> pd.DataFrame:
    """Attach year and event as partition columns.

    Args:
        df: Raw laps DataFrame.
        year: Season year.
        event: GP event name.

    Returns:
        DataFrame with `year` and `event` columns prepended.
    """
    df = df.copy()
    df.insert(0, "year", year)
    df.insert(1, "event", event)
    # Normalize event name to a safe S3 path segment
    df.insert(2, "circuit_key", event.replace(" ", "_").lower())
    return df


def add_fuel_load(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate FuelLoad if not present or all-null (linear decay model).

    Assumes ~110kg at lap 1, burning ~1.8kg/lap (F1 regulation estimate).

    Args:
        df: Laps DataFrame (must have LapNumber column).

    Returns:
        DataFrame with FuelLoad column populated.
    """
    if "FuelLoad" not in df.columns or df["FuelLoad"].isna().all():
        df = df.copy()
        df["FuelLoad"] = 110.0 - 1.8 * (df["LapNumber"] - 1)
        df["FuelLoad"] = df["FuelLoad"].clip(lower=0.0)
    return df


def write_parquet_to_s3(df: pd.DataFrame, bucket: str, s3_key: str) -> None:
    """Write DataFrame as parquet to S3.

    Args:
        df: DataFrame to write.
        bucket: S3 bucket name.
        s3_key: Full S3 key (without bucket prefix).
    """
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        df.to_parquet(tmp_path, engine="pyarrow", index=False)
        s3 = boto3.client("s3")
        s3.upload_file(tmp_path, bucket, s3_key)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# ── Lambda handler ───────────────────────────────────────────────────────────

def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ANN401
    """Lambda entry point — extract one F1 race session and write to S3 bronze zone.

    Args:
        event: Step Functions Map input: {"year": int, "event": str}.
               Set DRY_RUN=1 env var to skip S3 write (local testing).
        context: Lambda context (unused).

    Returns:
        Dict with job_id, s3_key, row_count on success.
    """
    session_evt = SessionEvent(**event)
    year, evt_name = session_evt.year, session_evt.event
    job_id = f"{year}_{evt_name.replace(' ', '_')}"

    log.info("session_extract_start", job_id=job_id, year=year, gp_event=evt_name)

    bucket = os.environ["S3_BUCKET"]
    circuit_key = evt_name.replace(" ", "_").lower()
    s3_key = f"bronze/{year}/{circuit_key}/laps_raw.parquet"

    laps = load_session_laps(year, evt_name)
    laps = add_fuel_load(laps)
    laps = add_metadata(laps, year, evt_name)
    validate_schema(laps, job_id)

    row_count = len(laps)
    log.info("session_loaded", job_id=job_id, row_count=row_count, cols=list(laps.columns))

    dry_run = os.environ.get("DRY_RUN", "0") == "1"
    if dry_run:
        log.info("dry_run_skip_s3_write", job_id=job_id)
    else:
        write_parquet_to_s3(laps, bucket, s3_key)
        log.info("s3_write_complete", job_id=job_id, s3_key=s3_key)

    return {"job_id": job_id, "s3_key": s3_key, "row_count": row_count}
