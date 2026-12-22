
import numpy as np
import pandas as pd

from src.common import (
    load_data,
    load_preferences,
    prepare_preference,
)

from src.config import (
    MOCK_DIR,
    N_FEATURES,
    RESULTS_DIR,
    RESULT_COLUMNS,
    TOP_K,
)


def test_load_data():
    tracks, X, scaler = load_data(MOCK_DIR)

    assert X.shape == (len(tracks), N_FEATURES)
    assert tracks["track_id"].is_unique
    assert np.isfinite(X).all()
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6)


def test_preferences():
    preferences = load_preferences()

    assert len(preferences) == 15
    assert len({p["query_id"] for p in preferences}) == 15


def test_prepare_preference():
    _, _, scaler = load_data(MOCK_DIR)

    for preference in load_preferences():
        vector, mask = prepare_preference(preference, scaler)

        assert vector.shape == (N_FEATURES,)
        assert mask.shape == (N_FEATURES,)
        assert mask.any()
        assert np.isfinite(vector).all()
        assert np.allclose(vector[~mask], 0)


def test_mock_results():
    tracks, _, _ = load_data(MOCK_DIR)
    preferences = load_preferences()

    for method in ["baseline", "masked", "pca", "ae"]:
        path = RESULTS_DIR / "mock" / f"recs_{method}.csv"
        results = pd.read_csv(path)

        assert list(results.columns) == RESULT_COLUMNS
        assert len(results) == len(preferences) * TOP_K
        assert results["track_id"].isin(tracks["track_id"]).all()
        assert results.groupby("query_id").size().eq(TOP_K).all()
