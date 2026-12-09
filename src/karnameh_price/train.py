"""Monthly training job of the price model: deals in, a model file and two reports out.

    python -m karnameh_price.train --config configs/train.yaml

This file still carries the training side's own copy of the feature code
(make_features); serve.py has another one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge

from karnameh_price.config import load_config
from karnameh_price.data import load_deals, split_deals

from sklearn.pipeline import Pipeline
from karnameh_price.features import build_features


def build_model(model_cfg: dict) -> TransformedTargetRegressor:
    """Ridge regression on the logarithm of the price. Ready; do not change it."""
    return TransformedTargetRegressor(regressor=Ridge(alpha=model_cfg["alpha"], solver="cholesky"),
                                      func=np.log, inverse_func=np.exp)


def compute_metrics(y_true, y_pred) -> dict:
    """MAE and RMSE in million toman, as plain floats. Ready; do not change it."""
    error = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def train(config: dict) -> dict:
    data_cfg, paths = config["data"], config["artifacts"]
    target = data_cfg["target"]

    # 1. Load raw data
    deals = load_deals(data_cfg["path"])

    # 2. Split data BEFORE fitting any transformer
    train_rows, test_rows = split_deals(
        deals,
        data_cfg["test_size"],
        config["seed"]
    )

    # 3. Select features from configuration
    feature_cfg = config["features"]
    feature_columns = (
        feature_cfg["numeric"] +
        feature_cfg["categorical"]
    )

    X_train = train_rows[feature_columns]
    y_train = train_rows[target]

    X_test = test_rows[feature_columns]
    y_test = test_rows[target]

    # 4. Build the shared pipeline
    pipeline = Pipeline(steps=[
        ("features", build_features(feature_cfg)),
        ("model", build_model(config["model"]))
    ])

    # 5. Fit only on training data
    pipeline.fit(X_train, y_train)

    # 6. Predict test data
    predicted = pipeline.predict(X_test)

    # 7. Compute metrics
    report = {
        **compute_metrics(y_test, predicted),
        "n_train": len(X_train),
        "n_test": len(X_test)
    }

    # 8. Prepare output paths
    model_path = Path(paths["model_path"])
    metrics_path = Path(paths["metrics_path"])
    predictions_path = Path(paths["predictions_path"])

    for path in (model_path, metrics_path, predictions_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    # 9. Save the complete fitted pipeline
    joblib.dump(pipeline, model_path)

    # 10. Save metrics
    metrics_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8"
    )

    # 11. Save test predictions
    pd.DataFrame({
        "listing_id": test_rows["listing_id"],
        "predicted_price": predicted
    }).to_csv(predictions_path, index=False)

    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the used-car price model.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    report = train(config)
    print(f"trained on {report['n_train']} deals, tested on {report['n_test']}")
    print(f"MAE {report['mae']:.1f} | RMSE {report['rmse']:.1f} million toman")
    print(f"saved {config['artifacts']['model_path']}")


if __name__ == "__main__":
    main()
