"""Silver ETL runner — executes the 4-query Athena CTAS chain in order.

Run after the Glue bronze crawler has cataloged all laps_raw parquet files.

Usage:
    python silver/run_etl.py
    python silver/run_etl.py --dry-run   # print SQL only, no execution
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import boto3
import structlog

log = structlog.get_logger()

_QUERY_DIR = Path(__file__).parent / "queries"
_QUERY_FILES = [
    "01_filter_clean.sql",
    "02_compound_ohe.sql",
    "03_deltadeg_tyrelife.sql",
    "04_stint_agg.sql",
    "05_gold_viz.sql",
]

_POLL_INTERVAL = 5   # seconds between status checks
_TIMEOUT = 300       # seconds before we give up on a query


def load_query(filename: str) -> str:
    """Read a SQL file from the queries/ directory.

    Args:
        filename: SQL filename (e.g. '01_filter_clean.sql').

    Returns:
        SQL string.
    """
    return (_QUERY_DIR / filename).read_text()


def start_query(client: boto3.client, sql: str, workgroup: str, results_prefix: str) -> str:
    """Submit an Athena query and return its execution ID.

    Args:
        client: boto3 Athena client.
        sql: SQL string to execute.
        workgroup: Athena workgroup name.
        results_prefix: S3 URI for query results.

    Returns:
        Athena query execution ID.
    """
    resp = client.start_query_execution(
        QueryString=sql,
        WorkGroup=workgroup,
        ResultConfiguration={"OutputLocation": results_prefix},
    )
    return resp["QueryExecutionId"]


def wait_for_query(client: boto3.client, query_id: str, label: str) -> None:
    """Poll Athena until the query succeeds or fails.

    Args:
        client: boto3 Athena client.
        query_id: Athena query execution ID.
        label: Human-readable label for log messages.

    Raises:
        RuntimeError: If query fails, is cancelled, or times out.
    """
    elapsed = 0
    while elapsed < _TIMEOUT:
        resp = client.get_query_execution(QueryExecutionId=query_id)
        state = resp["QueryExecution"]["Status"]["State"]

        if state == "SUCCEEDED":
            stats = resp["QueryExecution"].get("Statistics", {})
            scanned = stats.get("DataScannedInBytes", 0)
            log.info(
                "query_succeeded",
                label=label,
                query_id=query_id,
                scanned_mb=round(scanned / 1_048_576, 2),
            )
            return

        if state in ("FAILED", "CANCELLED"):
            reason = resp["QueryExecution"]["Status"].get("StateChangeReason", "unknown")
            raise RuntimeError(f"[{label}] Athena query {state}: {reason}")

        log.info("query_running", label=label, state=state, elapsed_s=elapsed)
        time.sleep(_POLL_INTERVAL)
        elapsed += _POLL_INTERVAL

    raise RuntimeError(f"[{label}] Query timed out after {_TIMEOUT}s")


def run_etl(dry_run: bool = False, only: str | None = None) -> None:
    """Execute the full silver ETL chain.

    Args:
        dry_run: If True, print SQL to stdout instead of executing.
        only: If set, run only this query filename (e.g. '05_gold_viz.sql').
    """
    workgroup = os.environ.get("ATHENA_WORKGROUP", "primary")
    results_prefix = os.environ.get(
        "ATHENA_RESULTS_PREFIX",
        "s3://f1-analytics-730335643393/athena-results/",
    )
    profile = os.environ.get("AWS_PROFILE", "f1-analytics")

    session = boto3.Session(profile_name=profile, region_name="us-east-1")
    client = session.client("athena")

    files_to_run = [only] if only else _QUERY_FILES
    for qfile in files_to_run:
        sql = load_query(qfile)
        label = qfile.replace(".sql", "")

        if dry_run:
            print(f"\n{'='*60}\n-- {label}\n{'='*60}")
            print(sql)
            continue

        statements = [s.strip() for s in sql.split(";") if s.strip()]
        for i, stmt in enumerate(statements):
            step_label = f"{label}[{i+1}/{len(statements)}]"
            log.info("query_start", label=step_label)
            query_id = start_query(client, stmt, workgroup, results_prefix)
            wait_for_query(client, query_id, step_label)

    if not dry_run:
        log.info("etl_complete", files_run=len(_QUERY_FILES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run F1 Silver ETL chain")
    parser.add_argument("--dry-run", action="store_true", help="Print SQL only, no execution")
    parser.add_argument("--only", metavar="FILE", help="Run a single query file only")
    args = parser.parse_args()
    run_etl(dry_run=args.dry_run, only=args.only)
