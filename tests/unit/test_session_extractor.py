"""Unit tests for bronze/session_extractor.py."""

import pandas as pd
import pytest

# Add bronze/ to path for import
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "bronze"))

from session_extractor import (
    SessionEvent,
    add_fuel_load,
    add_metadata,
    validate_schema,
)


# ── SessionEvent validation ───────────────────────────────────────────────────

def test_session_event_valid():
    evt = SessionEvent(year=2024, event="Bahrain Grand Prix")
    assert evt.year == 2024
    assert evt.event == "Bahrain Grand Prix"


def test_session_event_invalid_year():
    with pytest.raises(ValueError, match="year"):
        SessionEvent(year=1990, event="Bahrain Grand Prix")


# ── add_fuel_load ─────────────────────────────────────────────────────────────

def test_add_fuel_load_linear_decay():
    df = pd.DataFrame({"LapNumber": [1, 2, 3, 10]})
    out = add_fuel_load(df)
    assert out["FuelLoad"].iloc[0] == pytest.approx(110.0)
    assert out["FuelLoad"].iloc[1] == pytest.approx(108.2)
    assert out["FuelLoad"].iloc[3] == pytest.approx(110.0 - 1.8 * 9)


def test_add_fuel_load_clips_at_zero():
    df = pd.DataFrame({"LapNumber": [100]})
    out = add_fuel_load(df)
    assert out["FuelLoad"].iloc[0] == 0.0


def test_add_fuel_load_preserves_existing():
    df = pd.DataFrame({"LapNumber": [1, 2], "FuelLoad": [95.0, 93.0]})
    out = add_fuel_load(df)
    assert list(out["FuelLoad"]) == [95.0, 93.0]


# ── add_metadata ──────────────────────────────────────────────────────────────

def test_add_metadata_inserts_columns():
    df = pd.DataFrame({"Driver": ["VER", "HAM"]})
    out = add_metadata(df, 2024, "Bahrain Grand Prix")
    assert out["year"].iloc[0] == 2024
    assert out["event"].iloc[0] == "Bahrain Grand Prix"
    assert out["circuit_key"].iloc[0] == "bahrain_grand_prix"


def test_add_metadata_circuit_key_normalised():
    df = pd.DataFrame({"Driver": ["VER"]})
    out = add_metadata(df, 2023, "São Paulo Grand Prix")
    assert " " not in out["circuit_key"].iloc[0]
    assert out["circuit_key"].iloc[0] == out["circuit_key"].iloc[0].lower()


# ── validate_schema ───────────────────────────────────────────────────────────

def test_validate_schema_passes_with_required_cols():
    required = {
        "Driver", "DriverNumber", "LapTime", "LapNumber", "Stint",
        "PitInTime", "PitOutTime", "Compound", "TyreLife", "FreshTyre",
        "Team", "TrackStatus", "Position", "IsAccurate",
        "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "FuelLoad", "TrackTemp", "AirTemp",
        "Sector1Time", "Sector2Time", "Sector3Time", "Time",
    }
    data = {col: [None] for col in list(required) + ["extra_col"]}
    df = pd.DataFrame(data)
    validate_schema(df, "test_job")  # should not raise


def test_validate_schema_raises_on_missing_col():
    df = pd.DataFrame(columns=["Driver", "LapTime"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(df, "test_job")


def test_validate_schema_raises_on_empty_df():
    required = {
        "Driver", "DriverNumber", "LapTime", "LapNumber", "Stint",
        "PitInTime", "PitOutTime", "Compound", "TyreLife", "FreshTyre",
        "Team", "TrackStatus", "Position", "IsAccurate",
        "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "FuelLoad", "TrackTemp", "AirTemp",
        "Sector1Time", "Sector2Time", "Sector3Time", "Time",
    }
    df = pd.DataFrame(columns=list(required))
    with pytest.raises(ValueError, match="empty"):
        validate_schema(df, "test_job")
