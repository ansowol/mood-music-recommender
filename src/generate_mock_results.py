
import numpy as np

from src.common import load_data, load_preferences, save_results
from src.config import MOCK_DIR, RESULTS_DIR, SEED, TOP_K


def generate_mock_results():
    rng = np.random.default_rng(SEED)

    tracks, _, _ = load_data(MOCK_DIR)
    preferences = load_preferences()

    methods = ["baseline", "masked", "pca", "ae"]

    for method in methods:
        results = []

        for preference in preferences:
            indices = rng.choice(
                len(tracks),
                size=TOP_K,
                replace=False
            )

            distances = np.sort(rng.uniform(0, 5, TOP_K))

            for rank, (idx, distance) in enumerate(
                zip(indices, distances), start=1
            ):
                results.append({
                    "query_id": preference["query_id"],
                    "rank": rank,
                    "track_id": tracks.iloc[idx]["track_id"],
                    "distance": float(distance),
                })

        path = save_results(
            results,
            method,
            output_dir=RESULTS_DIR / "mock"
        )

        print(f"Saved {len(results)} recommendations to {path.name}")


if __name__ == "__main__":
    generate_mock_results()
