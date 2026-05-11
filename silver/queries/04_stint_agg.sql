-- Silver step 4: aggregate to stint level — one row per (Driver, Team, event, year, Stint).
-- This is the K-Means input: each row = one driver stint profile.
-- Excludes stints with NULL deltadeg on all laps (first lap only stints).

DROP TABLE IF EXISTS f1_silver.stint_features;

CREATE TABLE f1_silver.stint_features
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    external_location = 's3://f1-analytics-730335643393/silver/features/'
)
AS
SELECT
    "Driver",
    "Team",
    event,
    circuit_key,
    year,
    "Stint",

    -- Lap time profile
    AVG("LapTime")              AS avg_laptime,
    MIN("LapTime")              AS min_laptime,
    MAX("LapTime")              AS max_laptime,
    STDDEV("LapTime")           AS std_laptime,

    -- Tyre degradation
    AVG(deltadeg)               AS avg_deltadeg,
    MAX(deltadeg)               AS max_deltadeg,
    STDDEV(deltadeg)            AS std_deltadeg,

    -- Tyre life
    MAX("TyreLife")             AS max_tyrelife,
    AVG("TyreLife")             AS avg_tyrelife,
    AVG(tyrelife_squared)       AS avg_tyrelife_sq,

    -- Conditions
    AVG("FuelLoad")             AS avg_fuelload,
    AVG("TrackTemp")            AS avg_tracktemp,
    AVG("AirTemp")              AS avg_airtemp,

    -- Compound usage (majority compound for the stint)
    SUM(compound_soft)          AS laps_soft,
    SUM(compound_medium)        AS laps_medium,
    SUM(compound_hard)          AS laps_hard,
    SUM(compound_wet)           AS laps_wet,

    -- Speed
    AVG("SpeedST")              AS avg_speed_st,
    AVG("SpeedFL")              AS avg_speed_fl,

    -- Sector times
    AVG("Sector1Time")          AS avg_s1,
    AVG("Sector2Time")          AS avg_s2,
    AVG("Sector3Time")          AS avg_s3,

    -- Stint length
    COUNT(*)                    AS lap_count,

    -- Dominant compound (most common in stint)
    "Compound"                  AS compound

FROM f1_silver.laps_features
WHERE deltadeg IS NOT NULL       -- drops first lap of each stint (no prior lap)
GROUP BY "Driver", "Team", event, circuit_key, year, "Stint", "Compound"
HAVING COUNT(*) >= 3             -- drop micro-stints (< 3 laps, usually safety car noise)
