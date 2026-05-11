-- Gold viz layer: join stint features + cluster assignments into one flat table.
-- One row per driver stint, ready for Grafana scatter + degradation panels.
-- Idempotent: DROP + CREATE replaces on re-run.

DROP TABLE IF EXISTS f1_gold.viz_ready;

CREATE TABLE f1_gold.viz_ready
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    external_location = 's3://f1-analytics-730335643393/gold/viz_ready/'
)
AS
SELECT
    s."Driver",
    s."Team",
    s.event,
    s.circuit_key,
    s.year,
    s."Stint",
    s.compound,
    s.lap_count,

    -- Lap time profile
    s.avg_laptime,
    s.min_laptime,
    s.max_laptime,
    s.std_laptime,

    -- Tyre degradation
    s.avg_deltadeg,
    s.max_deltadeg,
    s.std_deltadeg,

    -- Tyre life
    s.avg_tyrelife,
    s.max_tyrelife,

    -- Conditions
    s.avg_fuelload,
    s.avg_tracktemp,
    s.avg_airtemp,

    -- Speed
    s.avg_speed_st,
    s.avg_speed_fl,

    -- Compound laps
    s.laps_soft,
    s.laps_medium,
    s.laps_hard,

    -- Cluster assignments from SparkML
    c.cluster_id,
    c.cluster_name,

    -- PCA 2D projection for visualization
    c.pc1,
    c.pc2

FROM f1_silver.stint_features s
JOIN f1_silver.driver_clusters c
  ON  s."Driver"      = c."Driver"
  AND s.event         = c.event
  AND s.year          = c.year
  AND s."Stint"       = c."Stint"
