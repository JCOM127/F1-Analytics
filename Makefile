PROFILE     = f1-analytics
REGION      = us-east-1
# Override via: export ACCOUNT_ID=<your-12-digit-aws-account-id>  or  make ACCOUNT_ID=... <target>
ACCOUNT_ID  ?= $(error ACCOUNT_ID not set. Run: export ACCOUNT_ID=<your-12-digit-aws-account-id>)
BUCKET      = f1-analytics-$(ACCOUNT_ID)
ECR_REPO    = f1-analytics/session-extractor
ECR_URI     = $(ACCOUNT_ID).dkr.ecr.$(REGION).amazonaws.com/$(ECR_REPO)
SAM_STACK   = f1-analytics

.PHONY: help install lint format test-unit test-integration ci \
        docker-build docker-push ecr-login sam-deploy \
        run-bronze run-silver run-gold crawl-bronze crawl-gold \
        refresh-creds

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ── Dev setup ────────────────────────────────────────────────────────────────

install: ## Install Python dependencies (dev extras)
	pip install -e ".[dev]"

# ── Lint & format ─────────────────────────────────────────────────────────────

lint: ## Run ruff linter
	ruff check bronze/ silver/ gold/ tests/

format: ## Auto-format with ruff
	ruff format bronze/ silver/ gold/ tests/

# ── Tests ─────────────────────────────────────────────────────────────────────

test-unit: ## Run unit tests with coverage
	pytest tests/unit/ -v --cov=bronze --cov=silver --cov-report=term-missing

test-integration: ## Run integration tests (uses moto, no real AWS calls)
	pytest tests/integration/ -v

ci: lint test-unit ## Full CI check (lint + unit tests)

# ── Docker / ECR ──────────────────────────────────────────────────────────────

ecr-login: ## Authenticate Docker to ECR
	aws ecr get-login-password --region $(REGION) --profile $(PROFILE) \
	  | docker login --username AWS --password-stdin $(ACCOUNT_ID).dkr.ecr.$(REGION).amazonaws.com

ecr-create: ## Create ECR repository (run once)
	aws ecr create-repository --repository-name $(ECR_REPO) \
	  --profile $(PROFILE) --region $(REGION)

docker-build: ## Build session_extractor Docker image
	docker build -t $(ECR_REPO):latest ./bronze/

docker-push: ecr-login docker-build ## Build + push image to ECR
	docker tag $(ECR_REPO):latest $(ECR_URI):latest
	docker push $(ECR_URI):latest
	@echo "Image URI: $(ECR_URI):latest"

docker-test: ## Run extractor locally (dry-run, no S3 write)
	docker run --rm \
	  -e DRY_RUN=1 \
	  -e S3_BUCKET=$(BUCKET) \
	  -e AWS_DEFAULT_REGION=$(REGION) \
	  $(ECR_REPO):latest \
	  session_extractor.handler '{"year": 2024, "event": "Bahrain Grand Prix"}'

# ── SAM deploy ────────────────────────────────────────────────────────────────

sam-deploy: ## Deploy Lambda + Step Functions via SAM (requires ECR image URI)
	@if [ -z "$(ECR_IMAGE_URI)" ]; then echo "Set ECR_IMAGE_URI=... first"; exit 1; fi
	sam deploy \
	  --stack-name $(SAM_STACK) \
	  --region $(REGION) \
	  --profile $(PROFILE) \
	  --capabilities CAPABILITY_IAM \
	  --parameter-overrides \
	    EcrImageUri=$(ECR_IMAGE_URI) \
	    S3Bucket=$(BUCKET) \
	    LabRoleArn=arn:aws:iam::$(ACCOUNT_ID):role/LabRole \
	  --template-file infra/template.yaml \
	  --resolve-s3 \
	  --resolve-image-repos

# ── Pipeline run ─────────────────────────────────────────────────────────────

run-bronze: ## Trigger Step Functions to ingest all 46 sessions
	aws stepfunctions start-execution \
	  --state-machine-arn arn:aws:states:$(REGION):$(ACCOUNT_ID):stateMachine:f1-analytics-bronze-ingest \
	  --input file://infra/sessions.json \
	  --profile $(PROFILE) \
	  --region $(REGION)

crawl-bronze: ## Run Glue bronze crawler (after run-bronze completes)
	aws glue start-crawler --name f1-bronze-crawler \
	  --profile $(PROFILE) --region $(REGION)

run-silver: ## Execute Athena ETL chain (bronze → silver)
	AWS_PROFILE=$(PROFILE) python silver/run_etl.py

upload-glue-script: ## Upload PySpark clustering script to S3
	aws s3 cp silver/cluster_stints.py \
	  s3://$(BUCKET)/glue-scripts/cluster_stints.py \
	  --profile $(PROFILE) --region $(REGION)

run-gold-eval: upload-glue-script ## Evaluate k=2..6, writes gold/kmeans_eval.csv to S3
	aws glue start-job-run \
	  --job-name f1-kmeans-clustering \
	  --arguments '{"--MODE":"eval","--K":"2"}' \
	  --profile $(PROFILE) --region $(REGION)

fetch-eval: ## Download kmeans_eval.csv from S3 to inspect before choosing K
	aws s3 cp s3://$(BUCKET)/gold/kmeans_eval.csv gold/kmeans_eval.csv \
	  --profile $(PROFILE) --region $(REGION)
	@echo "--- K evaluation results ---"
	@cat gold/kmeans_eval.csv

run-gold-train: upload-glue-script ## Train final KMeans (e.g. make run-gold-train K=3)
	@if [ -z "$(K)" ]; then echo "Set K=<number>  e.g. make run-gold-train K=3"; exit 1; fi
	aws glue start-job-run \
	  --job-name f1-kmeans-clustering \
	  --arguments '{"--MODE":"train","--K":"$(K)"}' \
	  --profile $(PROFILE) --region $(REGION)

crawl-silver-clusters: ## Catalog driver_clusters parquet into f1_silver
	aws glue start-crawler --name f1-silver-clusters-crawler \
	  --profile $(PROFILE) --region $(REGION)

run-gold-viz: ## Build gold viz_ready table (Athena join of silver + clusters)
	AWS_PROFILE=$(PROFILE) python silver/run_etl.py --only 05_gold_viz.sql

crawl-gold: ## Run Glue gold crawler (after run-gold-viz completes)
	aws glue start-crawler --name f1-gold-crawler \
	  --profile $(PROFILE) --region $(REGION)

# ── Grafana ───────────────────────────────────────────────────────────────────

grafana-start: ## Start local Grafana with F1 provisioning
	AWS_PROFILE=$(PROFILE) grafana-server \
	  --config /usr/local/etc/grafana/grafana.ini \
	  --homepath /usr/local/share/grafana \
	  cfg:default.paths.provisioning=$(PWD)/viz/grafana-provisioning

# ── Credentials ───────────────────────────────────────────────────────────────

refresh-creds: ## Reminder: paste fresh Learner Lab credentials into ~/.aws/credentials
	@echo "Go to AWS Academy Learner Lab → AWS Details → AWS CLI"
	@echo "Copy the 3 lines and paste into ~/.aws/credentials under [f1-analytics]"
	@echo "Then run: aws sts get-caller-identity --profile $(PROFILE)"
