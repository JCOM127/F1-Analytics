-- Silver step 2: one-hot encode tyre compound.
-- Adds compound_soft, compound_medium, compound_hard binary columns.

DROP TABLE IF EXISTS f1_silver.laps_ohe;

CREATE TABLE f1_silver.laps_ohe
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    external_location = 's3://f1-analytics-730335643393/silver/laps_ohe/'
)
AS
SELECT
    *,
    CASE WHEN "Compound" = 'SOFT'   THEN 1 ELSE 0 END AS compound_soft,
    CASE WHEN "Compound" = 'MEDIUM' THEN 1 ELSE 0 END AS compound_medium,
    CASE WHEN "Compound" = 'HARD'   THEN 1 ELSE 0 END AS compound_hard,
    CASE WHEN "Compound" IN ('INTERMEDIATE', 'WET') THEN 1 ELSE 0 END AS compound_wet
FROM f1_silver.laps_clean
