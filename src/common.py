
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import (
    FEATURES,
    SEED,
    PROCESSED_DIR,
    MOCK_PREFERENCES_PATH,
    RESULT_COLUMNS,
    RESULTS_DIR,
)


def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_dir=PROCESSED_DIR):
    """Load track metadata, standardized features and scaler."""
    tracks = pd.read_csv(data_dir / "tracks.csv")
    X = np.load(data_dir / "features.npy")
    scaler = joblib.load(data_dir / "scaler.joblib")

    if X.shape != (len(tracks), len(FEATURES)):
        raise ValueError("Track table and feature matrix do not match.")

    return tracks, X, scaler


def load_preferences(path=MOCK_PREFERENCES_PATH):
    """Load preferences from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_preference(preference, scaler):
    """Standardize a preference and return its feature mask."""
    values = np.array([
        preference["features"].get(feature)
        if preference["features"].get(feature) is not None
        else np.nan
        for feature in FEATURES
    ], dtype=float)

    # True for features specified by the user
    mask = ~np.isnan(values)

    # Replace unspecified features with dataset means
    values = np.where(mask, values, scaler.mean_)

    # Apply the same standardization as the tracks
    standardized = scaler.transform(values.reshape(1, -1))[0]

    return standardized, mask


def save_results(results, method, output_dir=RESULTS_DIR):
    """Save recommendations using the shared CSV format."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    path = output_dir / f"recs_{method}.csv"

    df.to_csv(path, index=False)

    return path
