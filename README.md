# Mood-Based Music Recommender

**ID2223 – Scalable Machine Learning and Deep Learning**

## Project overview

This project investigates mood-based music recommendation using natural language preferences, classical retrieval methods and deep learning.

An LLM translates natural language requests into structured audio feature preferences. Recommendations are generated using four different methods:

- Baseline: Euclidean distance in the original standardized feature space.
- Masked baseline: Distance calculated using only specified features.
- PCA: Retrieval in a lower-dimensional linear representation.
- Autoencoder: Retrieval in a learned nonlinear representation.

The methods will be compared in terms of recommendation relevance, representation quality and computational scalability.

## Group members and responsibilities

| Member | Responsibility | Branch |
|---|---|---|
| Andrea Woldemar | Data preprocessing, baseline, masked baseline, PCA and scalability | `andrea` |
| Ayda Ghalkhanbaz | Autoencoder, retrieval and representation analysis | `ayda` |
| Bhargav Joshi | LLM interface, evaluation and demo | `bhargav` |

## Repository structure

```text
mood-music-recommender/
├── data/
│   ├── raw/
│   ├── processed/
│   └── mock/
├── preferences/
│   └── preferences_mock.json
├── src/
│   ├── classical/          # Andrea
│   ├── autoencoder/        # Ayda
│   ├── llm_evaluation/     # Bhargav
│   ├── config.py
│   ├── common.py
│   ├── generate_mock_data.py
│   └── generate_mock_results.py
├── models/
├── results/
│   └── mock/
├── plots/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ansowol/mood-music-recommender.git
cd mood-music-recommender
```

Create and activate a Python environment:

```bash
conda create -n moodmusic python=3.11 -y
conda activate moodmusic
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

NumPy, Pandas and PyTorch versions are pinned for compatibility. Additional dependencies can be added as needed after discussing them with the group.

## Getting started

Mock data and mock recommendations are provided so that all three components can be developed independently.

To regenerate the mock files:

```bash
python -m src.generate_mock_data
python -m src.generate_mock_results
```

Run the shared interface tests:

```bash
python -m pytest -v
```

Run Python modules from the root of the repository.

## Shared conventions

### Audio features

The following feature order must be maintained throughout the project:

1. Danceability
2. Energy
3. Valence
4. Acousticness
5. Instrumentalness
6. Loudness
7. Tempo

The feature order is defined in `src/config.py` and should be imported rather than redefined.

### Experiment settings

- Random seed: 42
- Number of recommendations per query: 5
- Latent dimensions: 3, 4 and 5
- Number of evaluation queries: 15
- Distance metric: Euclidean distance

### Data format

Both mock and processed data follow the same structure:

| File | Description |
|---|---|
| `tracks.csv` | Track metadata and original audio features |
| `features.npy` | Standardized feature matrix of shape (N, 7) |
| `scaler.joblib` | Fitted StandardScaler |

The rows of the feature matrix must correspond exactly to the rows of the track table.

Load mock data using:

```python
from src.common import load_data
from src.config import MOCK_DIR

tracks, X, scaler = load_data(MOCK_DIR)
```

Once the real dataset is available:

```python
tracks, X, scaler = load_data()
```

### Preference format

Preferences are stored in JSON files using the following structure:

```json
{
    "query_id": 1,
    "text": "Calm music for studying",
    "features": {
        "danceability": null,
        "energy": 0.2,
        "valence": null,
        "acousticness": 0.8,
        "instrumentalness": 0.9,
        "loudness": -18,
        "tempo": 75
    }
}
```

Feature values are expressed in their original units. Unspecified features are represented by `null`.

The mock preference file contains 15 hand-written queries and preferences. The LLM will later generate `preferences_llm.json` using the same format.

### Preference preprocessing

All methods should use the shared preprocessing function:

```python
from src.common import load_preferences, prepare_preference

preferences = load_preferences()

for preference in preferences:
    vector, mask = prepare_preference(preference, scaler)
```

The function replaces unspecified features with dataset means and standardizes the preference vector using the fitted scaler.

The masked baseline uses the returned Boolean mask to exclude unspecified features from distance calculations.

### Retrieval interface

Each retrieval method should accept a standardized preference vector and return the top-k track IDs and corresponding distances.

The masked baseline additionally requires the feature mask.

### Recommendation output

All methods must produce CSV files with the following columns:

```csv
query_id,rank,track_id,distance
```

The final result files should be saved in `results/`:

- `recs_baseline.csv`
- `recs_masked.csv`
- `recs_pca.csv`
- `recs_ae.csv`

Use the shared `save_results()` function to ensure consistent formatting.

Mock recommendations are stored separately in `results/mock/` and must not be used for final evaluation.

## Shared helper functions

The following functions are available in `src/common.py`:

| Function | Description |
|---|---|
| `set_seed()` | Set random seeds |
| `load_data()` | Load tracks, standardized features and scaler |
| `load_preferences()` | Load preferences from JSON |
| `prepare_preference()` | Standardize preferences and create a feature mask |
| `save_results()` | Save recommendations in the agreed CSV format |

## Individual development

### Andrea

Work primarily in `src/classical/`.

- Download and preprocess the Spotify dataset.
- Implement baseline, masked baseline and PCA retrieval.
- Implement the FAISS scalability benchmark.
- Share the processed data and fitted scaler with Ayda.

### Ayda

Work primarily in `src/autoencoder/`.

- Implement the autoencoder and training loop.
- Initially use the mock dataset to test the implementation.
- Train and evaluate models with latent dimensions 3, 4 and 5.
- Implement autoencoder retrieval and representation analysis.

### Bhargav

Work primarily in `src/llm_evaluation/`.

- Implement the LLM prompt and JSON validation.
- Generate LLM preferences for the 15 queries.
- Develop the blinded evaluation sheet and statistical analysis.
- Use mock recommendations to test the evaluation pipeline.
- Implement the demonstration interface.

## Git workflow

Each group member works on their own branch.

Switch to your branch:

```bash
git switch <your-branch>
```

Keep your branch updated with changes from main:

```bash
git fetch origin
git merge origin/main
```

Commit and push your work:

```bash
git add .
git commit -m "Describe your changes"
git push
```

Open a pull request when your changes are ready to be merged into `main`.

Changes to shared interfaces in `config.py` and `common.py` should be discussed with the group before merging.

## Data and model storage

Large datasets and trained model checkpoints should not be committed directly to GitHub.

Mock data, preferences, source code, relevant plots and recommendation results can be committed.

API keys must be stored locally in `.env` and must never be committed.


