"""Load the deals table and split it, nothing else. Ready; do not change it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_deals(path: str | Path) -> pd.DataFrame:
    """Every deal of the CSV, raw: names as they were typed, empty fields as NaN."""
    return pd.read_csv(path, dtype={"listing_id": str})


def split_deals(deals: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows and test rows of ``deals``; each row lands in exactly one of them."""
    train_rows, test_rows = train_test_split(deals, test_size=test_size, random_state=seed)
    return train_rows, test_rows
