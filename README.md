# Karnameh Used-Car Price Prediction — MLOps

A small end-to-end MLOps exercise that trains a used-car price model and serves predictions through one shared, versioned preprocessing-and-model pipeline.

> **Project scope:** this repository provides command-line batch inference from JSONL files. It is not an HTTP API or a long-running web service.

## Why this project exists

The original training and serving paths used separate feature-engineering code. Differences in category cleaning and missing-value handling caused the same car to receive different prices in the two paths.

This implementation puts preprocessing and the estimator in one scikit-learn `Pipeline`, fits it on the training split only, and saves the fitted pipeline as a single Joblib artifact. Serving loads that artifact and uses it for all preprocessing and prediction.

## Main capabilities

- Shared feature definition for training and serving.
- Categorical normalization: trim whitespace, lowercase values, and map missing/empty values to `unknown`.
- Numeric preprocessing: median imputation followed by `StandardScaler`.
- Categorical preprocessing: cleaning followed by dense `OneHotEncoder` with `handle_unknown="ignore"`.
- Train/test split before fitting preprocessing, preventing test-set leakage into imputation, scaling, and category discovery.
- One saved artifact containing the fitted preprocessing steps and trained model.
- Single-row and batch prediction from raw request dictionaries.
- Training/serving parity check against held-out deals.
- Docker image and Compose commands for repeatable local runs.

## Project layout

```text
.
├── configs/
│   └── train.yaml
├── data/
│   ├── deals.csv
│   └── app_requests.jsonl
├── src/
│   └── karnameh_price/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── parity.py
│       ├── serve.py
│       └── train.py
├── models/                  # generated: fitted pipeline artifact
├── reports/                 # generated: metrics and test predictions
├── outputs/                 # generated: serving responses
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── README.md
└── requirements.txt
```

## Data and features

The supplied exercise data contains 3,000 historical deals and 12 app requests. Prices are represented in **million toman**.

The feature columns are configured in `configs/train.yaml`:

| Group | Columns |
|---|---|
| Numeric | `year`, `mileage_km`, `insurance_months` |
| Categorical | `brand`, `car_model`, `gearbox`, `body_status`, `city` |
| Target | `price` |

The training configuration also controls the random seed, test split, Ridge regularization parameter, and artifact/report paths. Change those settings in the YAML file rather than hard-coding them in Python.

## Local setup

The pinned dependencies are listed in `requirements.txt`. Python 3.11 is used by the Docker image and is recommended for local runs too.

### Windows PowerShell

From the repository root, activate your virtual environment if you use one, then run:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

### macOS / Linux

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src
```

## Run the workflow locally

Run commands from the repository root.

### 1. Train

```bash
python -m karnameh_price.train --config configs/train.yaml
```

This reads the raw deals, splits them into training and test rows, fits the entire pipeline using only the training rows, and writes:

- `models/price_pipeline.joblib`
- `reports/metrics.json`
- `reports/test_predictions.csv`

### 2. Check training/serving parity

Run this after training:

```bash
python -m karnameh_price.parity --config configs/train.yaml
```

The parity checker sends the held-out raw deals through the serving module and compares those predictions with the training job's saved test predictions. The exercise allows a maximum difference of **1 toman** (equivalent to `0.000001` million toman).

### 3. Serve app requests

```bash
python -m karnameh_price.serve \
  --model models/price_pipeline.joblib \
  --input data/app_requests.jsonl \
  --output outputs/answers.jsonl
```

The input is JSON Lines: one JSON object per line. The output is also JSONL, with `listing_id` and `predicted_price` for each request. Predictions are returned as unrounded floating-point values, in the same order as the input requests.

## Run with Docker Compose

Docker Desktop (or Docker Engine with the Compose plugin) must be running. The Compose services are one-shot jobs, so use `docker compose run` rather than `docker compose up`.

### 1. Build the image

```bash
docker compose --profile jobs build
```

### 2. Train inside the container

```bash
docker compose --profile jobs run --rm train
```

The `models/` and `reports/` directories are mounted from the host, so generated artifacts remain available outside the container.

### 3. Run the parity check

```bash
docker compose --profile jobs run --rm parity
```

Run this after the training command has completed successfully.

### 4. Serve requests inside the container

```bash
docker compose --profile jobs run --rm serve
```

The resulting file is written to `outputs/answers.jsonl` on the host. The model and input data are mounted read-only for serving.

### Useful Docker commands

```bash
# Rebuild after changing requirements or source code
docker compose --profile jobs build --no-cache

# List Compose services and resolved configuration
docker compose --profile jobs config

# Remove stopped containers and the project's default network
docker compose down
```

## Result from the exercise run

With the supplied configuration (seed `42`, test size `0.2`), the recorded run used 2,400 training deals and 600 test deals. Its reported metrics were approximately:

| Metric | Value |
|---|---:|
| MAE | 28.0986 million toman |
| RMSE | 42.5813 million toman |

The parity check answered all 600 held-out deals. The largest observed training/serving gap was approximately `4.5e-13` million toman, effectively zero and well below the one-toman tolerance. The isolated-serving check also returned 12 responses matching the normal serving output.

These are results from one run of the supplied dataset and configuration, not a guarantee of performance on new vehicles or future market data.

## Reproducibility and artifact notes

- Preprocessing statistics are learned only when the pipeline is fitted on `X_train`.
- Test and serving data are transformed using the already-fitted preprocessing steps; they are never used to refit them.
- The fitted transformer and estimator are stored together in `models/price_pipeline.joblib`.
- Keep the scikit-learn and other dependency versions aligned between training and serving. This repository pins its Python dependencies in `requirements.txt`.
- **Only load Joblib artifacts from trusted sources.** Joblib uses Python serialization mechanisms that can execute code during deserialization.

## Notes on data and licensing

This project was completed as a learning exercise using the supplied course/Quera materials and dataset. Before making the repository public or redistributing its data, verify the original terms and confirm that you have permission to publish those files. A license selected for your own code should not be assumed to relicense third-party course materials or datasets.
