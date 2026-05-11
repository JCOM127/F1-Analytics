-- Silver step 1: filter to clean racing laps only.
-- Drops: safety car laps (TrackStatus != '1'), pit laps, inaccurate laps, nulls on key cols.
-- Idempotent: DROP + CREATE replaces on re-run.

DROP TABLE IF EXISTS f1_silver.laps_clean;

CREATE TABLE f1_silver.laps_clean
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    external_location = 's3://f1-analytics-730335643393/silver/laps_clean/'
)
AS
SELECT
    event,
    circuit_key,
    year,
    "Driver",
    "DriverNumber",
    "Team",
    CAST("LapNumber" AS INTEGER)   AS "LapNumber",
    CAST("LapTime"   AS DOUBLE)    AS "LapTime",
    CAST("Stint"     AS INTEGER)   AS "Stint",
    "Compound",
    CAST("TyreLife"  AS INTEGER)   AS "TyreLife",
    CAST("FreshTyre" AS BOOLEAN)   AS "FreshTyre",
    CAST("Position"  AS INTEGER)   AS "Position",
    CAST("SpeedI1"   AS DOUBLE)    AS "SpeedI1",
    CAST("SpeedI2"   AS DOUBLE)    AS "SpeedI2",
    CAST("SpeedFL"   AS DOUBLE)    AS "SpeedFL",
    CAST("SpeedST"   AS DOUBLE)    AS "SpeedST",
    CAST("FuelLoad"  AS DOUBLE)    AS "FuelLoad",
    CAST("TrackTemp" AS DOUBLE)    AS "TrackTemp",
    CAST("AirTemp"   AS DOUBLE)    AS "AirTemp",
    CAST("Sector1Time" AS DOUBLE)  AS "Sector1Time",
    CAST("Sector2Time" AS DOUBLE)  AS "Sector2Time",
    CAST("Sector3Time" AS DOUBLE)  AS "Sector3Time"
FROM f1_bronze.bronze
WHERE
    "TrackStatus" = '1'               -- green-flag laps only
    AND "PitInTime"  IS NULL           -- exclude in-lap
    AND "PitOutTime" IS NULL           -- exclude out-lap
    AND "IsAccurate" = true
    AND "LapTime"    IS NOT NULL
    AND CAST("LapTime" AS DOUBLE) > 0
    AND "Compound"   IS NOT NULL
    AND "Compound"   != 'UNKNOWN'
    AND "TyreLife"   IS NOT NULL
    AND "Driver"     IS NOT NULL
