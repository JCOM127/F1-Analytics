# F1 Analytics — AWS Batch Pipeline

Batch data pipeline for Formula 1 race analytics. Ingests full 2023–2024 season data
(46 races, ~50,000 rows) via FastF1, runs a four-step SQL feature engineering chain on
Athena, clusters driver stint profiles with SparkML K-Means (k=3) inside a Glue PySpark
job, and exposes results in a local Grafana dashboard backed by Athena.

**Stack:** Lambda (Docker/ECR) · Step Functions · S3 · Glue Catalog · Athena · Glue PySpark
(SparkML) · Grafana 13 · grafana-athena-datasource

---

## Data Flow

```mermaid
flowchart TD
    subgraph Ingest["Bronze — Lambda + Step Functions"]
        CLI[Developer CLI] -->|start-execution| SF[Step Functions Express\nMap: 46 sessions\nMaxConcurrency=5]
        SF -->|one Lambda per session| EL[Lambda: session_extractor\nDocker image on ECR]
        EL -->|laps_raw.parquet\n34 columns| BR[(S3 bronze/\nyear/event/laps_raw.parquet)]
    end

    subgraph Catalog1["Glue Catalog — Bronze"]
        BR --> GCB[Glue Crawler: f1-bronze-crawler]
        GCB --> TB[(f1_bronze.laps_raw)]
    end

    subgraph ETL["Silver — Athena CTAS chain"]
        TB -->|01 filter clean| LC[(f1_silver.laps_clean)]
        LC -->|02 compound OHE| LO[(f1_silver.laps_ohe)]
        LO -->|03 deltadeg + tyrelife^2| LF[(f1_silver.laps_features)]
        LF -->|04 stint aggregation| SF2[(f1_silver.stint_features)]
    end

    subgraph Cluster["Clustering — Glue PySpark + SparkML"]
        SF2 -->|eval mode k=2..6| EV[Glue job: cluster_stints.py\neval mode]
        EV -->|kmeans_eval.csv| S3E[(S3 gold/kmeans_eval.csv)]
        SF2 -->|train mode k=3| TR[Glue job: cluster_stints.py\ntrain mode\nKMeans + PCA 2D]
        TR -->|driver_clusters.parquet| DC[(S3 silver/driver_clusters/)]
    end

    subgraph Catalog2["Glue Catalog — Clusters + Gold"]
        DC --> GCS[Glue Crawler: f1-silver-clusters-crawler]
        GCS --> TC[(f1_silver.driver_clusters)]
        TC -->|05 gold viz JOIN| VR[(f1_gold.viz_ready)]
        VR --> GCG[Glue Crawler: f1-gold-crawler]
        GCG --> TG[(f1_gold.viz_ready)]
    end

    subgraph Viz["Visualization — Local Grafana"]
        TG & LF & SF2 --> GR[grafana-athena-datasource]
        GR --> P1[Panel: Race Position\nlap by lap]
        GR --> P2[Panel: Cluster Scatter\nPCA PC1 vs PC2\nk=3 color]
        GR --> P3[Panel: Lap Time\nlap by lap]
        GR --> P4[Panel: Tyre Deg Delta\nlap by lap]
    end
```

---

## Infrastructure

| Layer | Service | Input | Output | Trigger |
|-------|---------|-------|--------|---------|
| Bronze ingest | Lambda (Docker/ECR) + Step Functions Map | `{year, event}` × 46 | `laps_raw.parquet` per session | `make run-bronze` |
| Bronze catalog | Glue Crawler | `s3://.../bronze/` | `f1_bronze.laps_raw` | `make crawl-bronze` |
| Silver ETL | Athena CTAS × 4 | `f1_bronze.laps_raw` | `f1_silver.stint_features` | `make run-silver` |
| Clustering eval | Glue PySpark (SparkML) | `f1_silver.stint_features` | `gold/kmeans_eval.csv` | `make run-gold-eval` |
| Clustering train | Glue PySpark (SparkML + PCA) | `f1_silver.stint_features` | `silver/driver_clusters/` | `make run-gold-train K=3` |
| Cluster catalog | Glue Crawler | `s3://.../silver/driver_clusters/` | `f1_silver.driver_clusters` | `make crawl-silver-clusters` |
| Gold viz table | Athena CTAS | `f1_silver.stint_features` JOIN `f1_silver.driver_clusters` | `f1_gold.viz_ready` | `make run-gold-viz` |
| Gold catalog | Glue Crawler | `s3://.../gold/viz_ready/` | `f1_gold.viz_ready` | `make crawl-gold` |
| Visualization | Grafana 13 + grafana-athena-datasource | Athena silver + gold | 4 panels | `make grafana-start` |

**Estimated cost per full run: ~$1.00–1.80** on an AWS Learner Lab account ($30 budget).

---

## Clustering

Driver stints are clustered in a 10-dimensional normalized feature space using SparkML
K-Means. Features: `avg_laptime`, `avg_deltadeg`, `max_deltadeg`, `avg_tyrelife`,
`max_tyrelife`, `avg_fuelload`, `soft_ratio`, `medium_ratio`, `hard_ratio`, `lap_count`.

**k=3** was chosen for interpretability after evaluating k=2..6 (WSSSE + silhouette):

| k | WSSSE | Silhouette |
|---|-------|------------|
| 2 | 17249.94 | 0.3639 |
| 3 | 15786.10 | **0.3785** |
| 4 | 13317.81 | 0.3706 |
| 5 | 12375.08 | 0.4407 |
| 6 | 9847.21 | 0.4111 |

k=5 has the highest silhouette but the two extra clusters lack interpretable labels.
k=3 maps cleanly to: **conservative** (low deltadeg, hard compound, long stints),
**balanced** (mid values), **aggressive** (high deltadeg, soft compound, short stints).

For visualization, PCA(k=2) is applied after StandardScaler — the clustering itself
runs in the full 10D space. PC1 (36.3% variance) captures pace and stint length;
PC2 (14.8% variance) captures degradation pattern. Total explained: 51.2%.

---

## Grafana Dashboard

| Panel | Query source | Description |
|-------|-------------|-------------|
| Race Position | `f1_silver.laps_clean` | Position per lap for the selected driver. Y-axis inverted (1st at top). Variables: Season, Grand Prix, Driver. |
| Cluster Scatter | `f1_gold.viz_ready` | Each point = one driver stint. X=PC1, Y=PC2, color=cluster name. |
| Lap Time | `f1_silver.laps_features` | Lap time in seconds per lap for the selected driver. |
| Tyre Deg Delta | `f1_silver.laps_features` | `deltadeg` per lap — positive = tyre degrading, near zero = managed. |

Dashboard JSON: `viz/grafana-provisioning/dashboards/f1_overview.json`

---

## Prerequisites

- Python 3.11+
- Docker
- AWS SAM CLI: `brew install aws-sam-cli`
- AWS CLI configured with a `f1-analytics` profile pointing to a Learner Lab account
- Grafana 13 + Athena plugin: `brew install grafana && grafana-cli plugins install grafana-athena-datasource`
- Export your AWS account ID before running any make target:
  ```bash
  export ACCOUNT_ID=<your-12-digit-aws-account-id>
  ```

**IAM:** All resources use the pre-created `LabRole` from AWS Academy Learner Lab.

---

## Setup

```bash
# 1. Install Python dependencies
pip install -e ".[dev]"

# 2. Create .env from template and fill in your account ID
cp .env.example .env
# Edit .env: replace YOUR_ACCOUNT_ID with your 12-digit AWS account ID

# 3. Verify AWS CLI identity
aws sts get-caller-identity --profile f1-analytics

# 4. Create S3 bucket (once)
aws s3 mb s3://f1-analytics-${ACCOUNT_ID} --region us-east-1 --profile f1-analytics

# 5. Update viz/grafana-provisioning/datasources/athena.yaml
# Replace YOUR_ACCOUNT_ID with your actual account ID in outputLocation
```

---

## Running the Pipeline

```bash
# Step 1 — Build and push the Lambda Docker image to ECR
make ecr-create          # run once to create the ECR repository
make docker-push         # build + tag + push

# Step 2 — Deploy Lambda + Step Functions via SAM
ECR_IMAGE_URI=${ACCOUNT_ID}.dkr.ecr.us-east-1.amazonaws.com/f1-analytics/session-extractor:latest \
  make sam-deploy

# Step 3 — Ingest all 46 sessions (~30 min, MaxConcurrency=5)
make run-bronze

# Step 4 — Catalog bronze parquets into Glue
make crawl-bronze        # wait ~2 min for crawler to finish

# Step 5 — Run Athena ETL chain (bronze → silver, 4 CTAS queries)
make run-silver

# Step 6 — Evaluate k=2..6 to pick optimal k
make run-gold-eval       # writes gold/kmeans_eval.csv to S3
make fetch-eval          # downloads and prints the CSV

# Step 7 — Train final model (k=3 chosen for interpretability)
make run-gold-train K=3

# Step 8 — Catalog driver cluster predictions
make crawl-silver-clusters

# Step 9 — Build gold viz_ready table (JOIN stint_features + driver_clusters)
make run-gold-viz

# Step 10 — Catalog gold table
make crawl-gold

# Step 11 — Start Grafana
make grafana-start       # open http://localhost:3000
```

All CTAS queries are idempotent (DROP + CREATE). Re-running any step is safe.
Before re-running step 9, delete the existing gold prefix:
```bash
aws s3 rm s3://f1-analytics-${ACCOUNT_ID}/gold/viz_ready/ --recursive --profile f1-analytics
```

---

## Development

```bash
make lint        # ruff check
make format      # ruff format
make test-unit   # pytest tests/unit/ with coverage
make ci          # lint + unit tests (same as CI)
```

CI runs on every pull request via `.github/workflows/ci.yml`.

---

## Refreshing AWS Learner Lab Credentials

Learner Lab sessions expire (~4 hr). Before each work session:

```bash
make refresh-creds   # prints instructions
# Go to AWS Academy → Learner Lab → AWS Details → AWS CLI
# Paste the 3 credential lines into ~/.aws/credentials under [f1-analytics]
aws sts get-caller-identity --profile f1-analytics   # verify
```

---

## Failure Handling

**Bronze Lambda failure:** Step Functions retries 3x per session with exponential backoff.
Failed sessions pass through as `SessionFailed` states — the run continues. Re-invoke
Step Functions to retry only failed sessions.

**Athena query failure:** `run_etl.py` raises `RuntimeError` with the Athena error message.
Fix the SQL, then re-run `make run-silver` (CTAS is idempotent).

**Glue job failure:** Check CloudWatch Logs for the `f1-kmeans-clustering` job. Common
cause: null values in stint features. The job drops nulls in `FEATURE_COLS` before fitting.

**HIVE_PATH_ALREADY_EXISTS on gold viz:** Delete the S3 prefix before re-running step 9
(see idempotency note above).

---

## Known Limitations

- **Grafana cluster blob overlay:** Native scatter has no convex hull or density contour.
  Clusters are distinguished by color only.
- **Learner Lab temp credentials:** Must be refreshed each session (~4 hr expiry).
- **FuelLoad estimated:** Linear model (110 kg − 1.8 kg/lap). Actual consumption varies
  by engine mode and energy recovery strategy.
- **PCA explained variance:** PC1 + PC2 capture 51.2% of total variance. The remaining
  48.8% is distributed across 8 dimensions not visible in the scatter panel.
