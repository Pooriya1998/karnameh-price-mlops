"""Do training and serving give the same price for the same car? Ready; do not change it.

    python -m karnameh_price.parity --config configs/train.yaml

It reads the test predictions that the training job wrote, sends the same deals, raw
and one per line, to ``python -m karnameh_price.serve`` in a separate process, and
counts the deals whose two prices differ by more than one toman (0.000001 million).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from karnameh_price.config import load_config
from karnameh_price.data import load_deals

TOLERANCE = 1e-6  # million toman, i.e. one toman


def as_request(deal: pd.Series, target: str) -> dict:
    """A raw deal as the app would send it: every field but the price, empty ones as null."""
    request = {}
    for key, value in deal.items():
        if key == target:
            continue
        if isinstance(value, float) and math.isnan(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()  # numpy scalar -> plain Python
        request[key] = value
    return request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare training-time and serving prices of the test deals.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--show", type=int, default=3, help="how many of the largest gaps to print")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    target, paths = config["data"]["target"], config["artifacts"]
    trained = pd.read_csv(paths["predictions_path"], dtype={"listing_id": str})
    deals = load_deals(config["data"]["path"]).set_index("listing_id", drop=False)
    test_deals = deals.loc[trained["listing_id"]]

    with tempfile.TemporaryDirectory() as tmp:
        requests, answers = Path(tmp) / "requests.jsonl", Path(tmp) / "answers.jsonl"
        requests.write_text("".join(json.dumps(as_request(deal, target)) + "\n"
                                    for _, deal in test_deals.iterrows()), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-m", "karnameh_price.serve", "--model", paths["model_path"],
                               "--input", str(requests), "--output", str(answers)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr.strip()[-1500:])
            print("serving failed; no comparison made")
            return 1
        served = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()]

    served_price = {a.get("listing_id"): a.get("predicted_price") for a in served}
    gaps = []
    for listing_id, price in zip(trained["listing_id"], trained["predicted_price"]):
        other = served_price.get(listing_id)
        gap = math.inf if other is None else abs(float(other) - float(price))
        gaps.append((gap, listing_id, float(price), other))
    differ = [g for g in gaps if not g[0] <= TOLERANCE]
    print(f"serving answered {len(served)} of the {len(trained)} test deals")
    if not differ:
        print("every test deal gets the same price from serving (largest gap "
              f"{max(g[0] for g in gaps):.1e} million toman)")
        return 0
    largest = max(g[0] for g in differ)
    print(f"different price: {len(differ)} deals ({100 * len(differ) / len(trained):.1f}%), "
          f"largest gap {largest:.1f} million toman")
    for gap, listing_id, price, other in sorted(differ, key=lambda g: g[0], reverse=True)[:args.show]:
        raw = as_request(test_deals.loc[listing_id], target)
        shown = "no answer" if other is None else f"{float(other):.1f}"
        print(f"  {listing_id}  training {price:.1f}  serving {shown}")
        print("    " + " ".join(f"{k}={raw.get(k)!r}" for k in ("brand", "car_model", "gearbox", "city")))
        print("    " + " ".join(f"{k}={raw.get(k)!r}" for k in ("year", "mileage_km", "insurance_months")))
    return 1


if __name__ == "__main__":
    sys.exit(main())
