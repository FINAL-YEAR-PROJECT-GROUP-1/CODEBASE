# MOCOUDPSGD v2.0

Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning for Synthetic Gene Design.

Status: core optimizer, evaluation, RNA scoring and ranking are implemented. ML, export, benchmark, history and the Streamlit UI are placeholders. See [DEVELOPMENT_CHECKLIST.md](DEVELOPMENT_CHECKLIST.md).

## Layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit UI. Presentation only; no biology, DP or ML logic. Placeholder. |
| `data/` | CSV inputs and schemas (`codon_usage`, `undesirable_motifs`, `input_sequences`, `ml_training_data`) plus `data/README.md`. |
| `core/` | Biology and optimizer: validation, codon mapping/usage, GC, motifs, DP, Pareto, backtracking, candidate pool, evaluation. Works without ML. |
| `ml/` | Feature extraction, training, scoring, model validation. Placeholders. |
| `services/` | RNA structure, ranking (implemented); exporter, benchmark, history (placeholders). |
| `models/` | Trained model and metadata, written by training. Empty until real training data exists. |
| `tests/` | Pytest suite; any synthetic/mock data lives only here. |
| `results/` | Run outputs and history. |
| `requirements.txt` | Dependencies; ViennaRNA is optional. |
| `pytest.ini` | Puts the project root on the import path for tests. |

## Setup and tests

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
```

`ViennaRNA` is optional; without it RNA scoring is skipped with a status message.
