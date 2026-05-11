"""Unit tests for silver/run_etl.py."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "silver"))

from run_etl import load_query


def test_load_query_returns_string():
    sql = load_query("01_filter_clean.sql")
    assert isinstance(sql, str)
    assert len(sql) > 50


def test_load_query_contains_expected_table():
    sql = load_query("01_filter_clean.sql")
    assert "f1_bronze.laps_raw" in sql
    assert "f1_silver.laps_clean" in sql


def test_load_query_03_contains_window_function():
    sql = load_query("03_deltadeg_tyrelife.sql")
    assert "LAG(" in sql.upper()
    assert "PARTITION BY" in sql.upper()


def test_load_query_04_contains_having():
    sql = load_query("04_stint_agg.sql")
    assert "HAVING" in sql.upper()
    assert "GROUP BY" in sql.upper()


def test_load_query_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_query("99_nonexistent.sql")
