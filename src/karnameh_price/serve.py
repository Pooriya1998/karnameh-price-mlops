
"""Serving module: predict prices using the fitted pipeline artifact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def load_artifact(model_path: str | Path):
    """Load the fitted preprocessing and model pipeline."""
    return joblib.load(model_path)


def predict_many(pipeline, requests: list[dict]) -> list[float]:
    """Predict prices for multiple requests in their original order."""

    if not requests:
        return []

    # Get the original feature columns from the fitted pipeline.
    feature_columns = list(pipeline.feature_names_in_)

    # Missing columns become NaN; extra columns are discarded.
    frame = pd.DataFrame(requests).reindex(
        columns=feature_columns
    )

    # The pipeline handles preprocessing and prediction.
    predictions = pipeline.predict(frame)

    return [float(value) for value in predictions]


def predict_one(pipeline, request: dict) -> float:
    """Predict the price of one car."""
    return predict_many(pipeline, [request])[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Answer price requests of the app."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args(argv)

    # Load the fitted pipeline.
    pipeline = load_artifact(args.model)

    # Read JSONL requests.
    input_path = Path(args.input)
    requests = [
        json.loads(line)
        for line in input_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    # Predict all requests.
    predictions = predict_many(pipeline, requests)

    # Build output in the original request order.
    answers = [
        {
            "listing_id": request.get("listing_id"),
            "predicted_price": prediction
        }
        for request, prediction in zip(requests, predictions)
    ]

    # Write JSONL output.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        "".join(
            json.dumps(answer) + "\n"
            for answer in answers
        ),
        encoding="utf-8"
    )

    print(
        f"answered {len(answers)} requests -> {args.output}"
    )


if __name__ == "__main__":
    main()
