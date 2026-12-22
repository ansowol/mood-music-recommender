
from pathlib import Path

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MOCK_DIR = DATA_DIR / "mock"

PREFERENCES_DIR = ROOT_DIR / "preferences"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = ROOT_DIR / "plots"

# Audio features in fixed order
FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "loudness",
    "tempo",
]

N_FEATURES = len(FEATURES)

# Experiment settings
SEED = 42
TOP_K = 5
LATENT_DIMS = [3, 4, 5]

# Processed data
TRACKS_PATH = PROCESSED_DIR / "tracks.csv"
FEATURES_PATH = PROCESSED_DIR / "features.npy"
SCALER_PATH = PROCESSED_DIR / "scaler.joblib"

# Preferences
MOCK_PREFERENCES_PATH = PREFERENCES_DIR / "preferences_mock.json"
LLM_PREFERENCES_PATH = PREFERENCES_DIR / "preferences_llm.json"

# Recommendation output format
RESULT_COLUMNS = [
    "query_id",
    "rank",
    "track_id",
    "distance",
]
