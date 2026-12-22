
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, MOCK_DIR, SEED


def generate_mock_data(n_tracks=1000):
    rng = np.random.default_rng(SEED)

    # Generate synthetic tracks
    tracks = pd.DataFrame({
        "track_id": [
            f"mock_{i:04d}" for i in range(n_tracks)
        ],
        "track_name": [
            f"Mock Track {i}" for i in range(n_tracks)
        ],
        "artists": "Mock Artist",
        "track_genre": "mock",
        "danceability": rng.uniform(0, 1, n_tracks),
        "energy": rng.uniform(0, 1, n_tracks),
        "valence": rng.uniform(0, 1, n_tracks),
        "acousticness": rng.uniform(0, 1, n_tracks),
        "instrumentalness": rng.uniform(0, 1, n_tracks),
        "loudness": rng.uniform(-40, 0, n_tracks),
        "tempo": rng.uniform(50, 200, n_tracks),
    })

    # Extract features in the agreed order
    X = tracks[FEATURES].to_numpy()

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # Save files
    MOCK_DIR.mkdir(parents=True, exist_ok=True)

    tracks.to_csv(MOCK_DIR / "tracks.csv", index=False)
    np.save(MOCK_DIR / "features.npy", X_scaled)
    joblib.dump(scaler, MOCK_DIR / "scaler.joblib")

    print(f"Generated {n_tracks} mock tracks")
    print(f"Feature matrix shape: {X_scaled.shape}")


if __name__ == "__main__":
    generate_mock_data()
