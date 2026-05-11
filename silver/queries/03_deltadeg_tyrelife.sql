-- Silver step 3: compute per-lap tyre degradation (deltadeg) and TyreLife².
-- deltadeg = LapTime delta vs previous lap within same driver+stint+event.
-- Positive deltadeg = lap is slower (tyre worn). First lap of each stint = NULL (no prior).

DROP TABLE IF EXISTS f1_silver.laps_features;

CREATE TABLE f1_silver.laps_features
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    external_location = 's3://f1-analytics-730335643393/silver/laps_features/'
)
AS
SELECT
    *,
    "LapTime" - LAG("LapTime") OVER (
        PARTITION BY "Driver", event, year, "Stint"
        ORDER BY "LapNumber"
    ) AS deltadeg,
    POWER(CAST("TyreLife" AS DOUBLE), 2) AS tyrelife_squared
FROM f1_silver.laps_ohe
