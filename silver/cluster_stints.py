"""Glue PySpark job — SparkML KMeans clustering of F1 driver stint profiles.

Modes (set via --MODE argument):
  eval  — runs k=2..6, writes eval results to s3://.../gold/kmeans_eval.csv, no cluster output
  train — trains final model with chosen K, writes silver/driver_clusters/ parquet

Cluster interpretation (centroids after inverse-scaling):
  - aggressive:    high avg_deltadeg, low avg_tyrelife, soft preference
  - conservative:  low avg_deltadeg,  high avg_tyrelife, hard preference
  - balanced:      mid values across all features
"""

import csv
import io
import sys

import boto3
from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

# ── Glue boilerplate ──────────────────────────────────────────────────────────
args = getResolvedOptions(sys.argv, ["JOB_NAME", "S3_BUCKET", "MODE", "K"])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

S3_BUCKET = args["S3_BUCKET"]
MODE = args["MODE"]          # "eval" or "train"
K = int(args["K"])
CLUSTER_OUTPUT_PATH = f"s3://{S3_BUCKET}/silver/driver_clusters/"
EVAL_OUTPUT_KEY = "gold/kmeans_eval.csv"

FEATURE_COLS = [
    "avg_laptime",
    "avg_deltadeg",
    "max_deltadeg",
    "avg_tyrelife",
    "max_tyrelife",
    "avg_fuelload",
    "laps_soft",
    "laps_medium",
    "laps_hard",
    "lap_count",
]

# ── Load + prep ───────────────────────────────────────────────────────────────
df = spark.table("f1_silver.stint_features")
df = df.dropna(subset=FEATURE_COLS)

df = df.withColumn(
    "soft_ratio", F.col("laps_soft") / F.col("lap_count")
).withColumn(
    "medium_ratio", F.col("laps_medium") / F.col("lap_count")
).withColumn(
    "hard_ratio", F.col("laps_hard") / F.col("lap_count")
)

ratio_features = [c for c in FEATURE_COLS if c not in ("laps_soft", "laps_medium", "laps_hard")]
ratio_features += ["soft_ratio", "medium_ratio", "hard_ratio"]

assembler = VectorAssembler(inputCols=ratio_features, outputCol="features_raw")
scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                        withMean=True, withStd=True)

df_vec = assembler.transform(df)
scaler_model = scaler.fit(df_vec)
df_scaled = scaler_model.transform(df_vec)

evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")

# ── EVAL mode: loop k=2..6, write CSV to S3 ──────────────────────────────────
if MODE == "eval":
    rows = []
    print("\n=== K-Means evaluation ===")
    print(f"{'k':>4}  {'WSSSE':>14}  {'Silhouette':>12}")

    for k in range(2, 7):
        km = KMeans(featuresCol="features", k=k, seed=42, maxIter=50)
        model = km.fit(df_scaled)
        preds = model.transform(df_scaled)
        wssse = model.summary.trainingCost
        sil = evaluator.evaluate(preds)
        print(f"{k:>4}  {wssse:>14.2f}  {sil:>12.4f}")
        rows.append({"k": k, "wssse": round(wssse, 2), "silhouette": round(sil, 4)})

    # Write CSV to S3
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["k", "wssse", "silhouette"])
    writer.writeheader()
    writer.writerows(rows)

    s3 = boto3.client("s3")
    s3.put_object(Bucket=S3_BUCKET, Key=EVAL_OUTPUT_KEY, Body=buf.getvalue())
    print(f"\nEval results written to s3://{S3_BUCKET}/{EVAL_OUTPUT_KEY}")
    print("Download with: aws s3 cp s3://{bucket}/gold/kmeans_eval.csv .")

# ── TRAIN mode: fit final model, label clusters, write parquet ────────────────
elif MODE == "train":
    km_final = KMeans(featuresCol="features", k=K, seed=42, maxIter=100)
    model_final = km_final.fit(df_scaled)
    predictions = model_final.transform(df_scaled)

    wssse = model_final.summary.trainingCost
    sil = evaluator.evaluate(predictions)
    print(f"\nFinal model  k={K}  WSSSE={wssse:.2f}  Silhouette={sil:.4f}")

    # Label clusters by avg_deltadeg centroid (ascending = conservative → aggressive)
    centroids = model_final.clusterCenters()
    deltadeg_idx = ratio_features.index("avg_deltadeg")

    centroid_scores = sorted(
        [(i, centroids[i][deltadeg_idx]) for i in range(K)],
        key=lambda x: x[1]
    )

    if K == 3:
        labels = ["conservative", "balanced", "aggressive"]
        label_map = {cluster_id: labels[rank]
                     for rank, (cluster_id, _) in enumerate(centroid_scores)}
    else:
        label_map = {cluster_id: f"cluster_{cluster_id}"
                     for cluster_id, _ in centroid_scores}

    label_udf = F.udf(lambda c: label_map[c])

    # PCA projection to 2D for visualization
    pca = PCA(k=2, inputCol="features", outputCol="pca_coords")
    pca_model = pca.fit(df_scaled)
    predictions = pca_model.transform(predictions)

    evr = pca_model.explainedVariance
    print(f"PCA explained variance: PC1={evr[0]:.3f}  PC2={evr[1]:.3f}  total={sum(evr):.3f}")

    pc1_udf = F.udf(lambda v: float(v[0]), DoubleType())
    pc2_udf = F.udf(lambda v: float(v[1]), DoubleType())

    result = (
        predictions
        .withColumn("cluster_id", F.col("prediction"))
        .withColumn("cluster_name", label_udf(F.col("prediction")))
        .withColumn("pc1", pc1_udf(F.col("pca_coords")))
        .withColumn("pc2", pc2_udf(F.col("pca_coords")))
        .drop("features_raw", "features", "pca_coords", "prediction",
              "soft_ratio", "medium_ratio", "hard_ratio")
    )

    result.write.mode("overwrite").parquet(CLUSTER_OUTPUT_PATH)

    print(f"\nWrote {result.count()} rows to {CLUSTER_OUTPUT_PATH}")
    result.groupBy("cluster_name").count().orderBy("cluster_name").show()

else:
    raise ValueError(f"Unknown MODE={MODE}. Use 'eval' or 'train'.")

job.commit()
