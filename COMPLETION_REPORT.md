# MOCOUDPSGD Final Year Project — Implementation & Completion Report

**Project:** MOCOUDPSGD — *Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning for Synthetic Gene Design*  
**Repository:** `/Users/souvik/Desktop/MY_CODES/Projects/FYP/MOCOUDPSGD`  
**Report Date:** 14 December 2026  

---

## 1. Executive Summary

Starting from the initial repository (`cce9e99`), all missing core, service, machine learning, benchmarking, persistence, and UI layers have been implemented, integrated into a single end-to-end pipeline, tested, documented, and verified:

- **Unified End-to-End Pipeline (`services/pipeline.py`)**: Coordinates protein validation, host codon table lookup, multi-objective DP, backtracking reconstruction, translation & hard-constraint verification, DNA→RNA transcription, ViennaRNA folding & 5' structure scoring, optional ML inference, final Pareto ranking, and run history persistence.
- **Conflicting Multi-Objective DP Upgrade (`core/dp_optimizer.py`)**: Integrated 5' mRNA folding (`five_prime_mfe`, opening ~30 nt) directly inside DP alongside codon usage (`log_score`) and `-rare_codons`, producing genuine Pareto trade-offs while preserving incomplete 5' prefixes before position $k^*$.
- **ViennaRNA Integration (`services/rna_structure.py`)**: Installed `ViennaRNA==2.8.0` and enabled full MFE, MFE/nt, dot-bracket structure, 5' MFE (`five_prime_mfe`), 5' paired fraction, and optional partition-function metrics.
- **Real Experimental ML Pipeline (`ml/`)**: Prepared 6,348 experimentally measured *E. coli* expression constructs from **Boël et al. (2016)** (*Nature* 529:358–363, `doi:10.1038/nature16509`) and trained `RandomForestRegressor` via leakage-free grouped CV (`MAE = 1.678`, `RMSE = 1.923`, `R² = 0.1096`), with tree-disagreement confidence (`ml_std`, `ml_confidence`) and honest disclosure that biological validation is incomplete.
- **Run History & Benchmarking (`services/history.py`, `services/benchmark.py`)**: Implemented JSON run history persistence/comparison and Greedy vs Exhaustive vs DP benchmarking (runtime, `tracemalloc` peak memory, states explored/pruned, exactness verification).
- **Interactive Streamlit + Plotly UI (`app.py`)**: Built an 8-section presentation-only web application calling `run_pipeline()`.
- **Multi-Host Support (`data/hosts/saccharomyces_cerevisiae.csv`)**: Added verified Kazusa *Saccharomyces cerevisiae* codon usage (species ID `4932`) alongside *Escherichia coli K-12*.
- **Smooth Launcher & IDE Setup (`run.sh`, `pyrightconfig.json`, `.vscode/settings.json`)**: Added a one-command launcher for app, tests, demo, benchmark, setup, and training, and resolved all static type diagnostics on created/updated modules.

---

## 2. Files Added and Modified

### New Files Created
| File | Purpose |
|---|---|
| `services/pipeline.py` | Central `run_pipeline(protein, host, settings)` orchestrating validation through ranking and history saving (`PipelineSettings`, `PipelineResult`, `available_hosts`). |
| `ml/prepare_dataset.py` | Downloads/converts Boël et al. (2016) `41586_2016_BFnature16509_MOESM292_ESM.xlsx` (`E6348.csv`) into validated `data/ml_training_data.csv`. |
| `data/hosts/saccharomyces_cerevisiae.csv` | Verified Kazusa codon usage table for *Saccharomyces cerevisiae* (species ID 4932; 14,411 CDS, 6,534,504 codons). |
| `models/model_metadata.json` | Complete metadata, feature schema, training domain, SHA-256 hash, and held-out/CV metrics for the locally trained Boël (2016) Random Forest model. |
| `run.sh` | Executable launcher (`app`, `test`, `demo`, `benchmark`, `setup`, `train`, `help`) managing `.venv` automatically. |
| `pyrightconfig.json` & `.vscode/settings.json` | Static type-checking and Python interpreter configuration pointing to `.venv`. *(Also added at parent `/Users/souvik/Desktop/MY_CODES/Projects/FYP/`.)* |
| `tests/test_five_prime_dp.py` | Unit/regression tests for 5' MFE DP exactness vs exhaustive, incomplete-prefix non-pruning, trade-offs, constraints, and missing ViennaRNA error handling. |
| `tests/test_pipeline.py` | Integration tests for `run_pipeline` on `MKTAYIAKQR`, ML hard-constraint isolation, ViennaRNA fallback, *S. cerevisiae* support, and CSV/FASTA export verification. |
| `tests/test_history_and_benchmark.py` | Tests for JSON history save/load/list/compare and Greedy vs Exhaustive vs DP benchmark execution, memory tracking, safety limits, and Plotly outputs. |
| `tests/test_app_smoke.py` | Streamlit `AppTest` smoke and navigation tests running live optimization across all 8 UI sections. |
| `results/demo_MKTAYIAKQR.csv`, `results/demo_MKTAYIAKQR.fasta`, `results/run_20261214T161409Z_b24e90ba.json`, `results/benchmark_results.csv` | Generated demo and benchmark outputs from actual pipeline executions. |

### Existing Files Modified
| File | Changes Made |
|---|---|
| `app.py` | Replaced placeholder with full 8-section Streamlit + Plotly UI (Dashboard, Optimize Input & Settings, Optimization Results, Candidate Comparison, ML Status, Benchmarking, History, Export). |
| `core/dp_optimizer.py` | Added `"five_prime_mfe"` objective, `five_prime_prefix` in `StateKey`, `five_prime_nt` & `five_prime_prefix_limit` in `DPSettings`, `_cap_five_prime_layer`, and exact post-`k*` folding. |
| `core/backtracking.py` | Added `five_prime_mfe: Optional[float] = None` slot to `ParetoRecord`. |
| `core/candidate_manager.py` | Stored `dp_five_prime_mfe` / `five_prime_mfe` on reconstructed `Candidate` objects and included it in pool diversity selection when present. |
| `core/codon_usage.py` | Added `load_project_hosts()` to merge `data/codon_usage.csv` with additional host tables under `data/hosts/`. |
| `services/rna_structure.py` | Added cached `five_prime_mfe()`, `five_prime_mfe` candidate annotation, and strict `Optional` type narrowing. |
| `services/ranking.py` | Added `"five_prime_mfe"` to `KNOWN_OBJECTIVES` while preserving `DEFAULT_OBJECTIVES`. |
| `services/history.py` | Replaced placeholder with JSON serialization (`build_run_record`, `save_run`, `load_run`, `list_runs`, `compare_runs`). |
| `services/benchmark.py` | Replaced placeholder with Greedy vs Exhaustive vs DP benchmarking (`run_benchmark`, `export_benchmark_csv`, `build_benchmark_figures`) and `tracemalloc` peak memory tracking. |
| `ml/train_model.py` | Added `rna_window` option in `TrainingSettings` and `--rna-window` CLI flag. |
| `ml/ml_scorer.py` | Added Random Forest tree-disagreement uncertainty (`ml_std`, `ml_confidence` on `MLPrediction` and `Candidate.scores`). |
| `tests/test_exporter.py` | Switched floating-point round-trip equality checks to `pytest.approx(..., rel=1e-12)` and updated pandas/Pyright assertions. |
| `tests/test_ml.py` & `tests/test_csv_schemas.py` | Added skip guards when `data/ml_training_data.csv` holds real data, plus explicit temp-file tests ensuring empty-template paths remain tested. |
| `tests/test_ml_scorer.py` | Added unit test `test_random_forest_scorer_populates_tree_disagreement_confidence`. |
| `requirements.txt`, `.gitignore` | Enabled `ViennaRNA>=2.6` and added `openpyxl>=3.1`; ignored `models/*.joblib` and `data/.cache/`. |
| `README.md`, `DEVELOPMENT_CHECKLIST.md`, `data/README.md` | Updated architecture, algorithm explanation, ML provenance & honest metrics, `./run.sh` usage, limitations, and requirement traceability matrix. |

### Local-Only Generated Artifacts (Not Committed to Git)
- `data/ml_training_data.csv` (9.2 MB): 6,348 cleaned constructs from Boël et al. (2016) (*Nature* ESM copyright; reproducible via `python -m ml.prepare_dataset`).
- `models/codon_ml_model.joblib` (68 MB): Fitted `RandomForestRegressor` pipeline (excluded via `.gitignore` due to binary size; reproducible via `python -m ml.train_model --use-rna --rna-window 48`).

---

## 3. Experimental & Benchmark Results Observed

### A. Demo Pipeline (`MKTAYIAKQR`, *E. coli* K-12)
- **Command:** `./run.sh demo`
- **Outcome:** `200` valid candidates (`14` on Pareto front) in `2.538s`, exporting `200` CSV rows (`results/demo_MKTAYIAKQR.csv`) and `200` FASTA records (`results/demo_MKTAYIAKQR.fasta`), all verified to translate back to `MKTAYIAKQR`.
- **Observed 5' Trade-Off Front (`MKTAYIAKQR`, GC 40–65%):**
  `log_score` ranges from `-5.993` (`five_prime_mfe = -4.00` kcal/mol) to `-7.180` (`five_prime_mfe = 0.00` kcal/mol), demonstrating a genuine conflict between codon usage maximization and 5' mRNA openness.

### B. Benchmark Comparison (Greedy vs Exhaustive vs Exact DP)
From `services/benchmark.py` (`results/benchmark_results.csv`):

| Protein | Length | Search Space | Method | Status | Time (s) | Peak Mem (KB) | States Explored | Pruned | Front Size | Matches Exhaustive |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `MKTAYI` | 6 aa | 192 | Greedy | `infeasible` | 0.0002 | 2.34 | 6 | 0 | 0 | — |
| `MKTAYI` | 6 aa | 192 | Exhaustive | `ok` | 0.0021 | 11.76 | 192 | 164 | 1 | `True` |
| `MKTAYI` | 6 aa | 192 | DP | `ok` | 0.0020 | 27.20 | 46 | 54 | 1 | `True` |
| `MKTAYIAK` | 8 aa | 1,536 | Greedy | `infeasible` | 0.0002 | 2.27 | 8 | 0 | 0 | — |
| `MKTAYIAK` | 8 aa | 1,536 | Exhaustive | `ok` | 0.0743 | 347.36 | 1,536 | 848 | 5 | `True` |
| `MKTAYIAK` | 8 aa | 1,536 | DP | `ok` | 0.0516 | 404.27 | 716 | 404 | 5 | `True` |
| `MKTAYIAKQR` | 10 aa | 18,432 | Greedy | `ok` | 0.0002 | 2.48 | 10 | 0 | 1 | `False` |
| `MKTAYIAKQR` | 10 aa | 18,432 | Exhaustive | `ok` | 1.2294 | 5,777.58 | 18,432 | 3,112 | 6 | `True` |
| `MKTAYIAKQR` | 10 aa | 18,432 | DP | `ok` | 0.8161 | 3,303.53 | 5,524 | 2,416 | 6 | `True` |

### C. Machine Learning Evaluation (Boël et al., 2016 `E6348`)
- **Dataset:** 6,348 constructs (`measured_expression` $E \in \{0,\dots,5\}$), 0 rows dropped in cleaning, split by unique `protein_sequence` (`5,078` train / `1,270` held-out test).
- **Features:** 81 features (`basic`, `gc`, `usage`, `host`, `codon_frequency`, and 48-nt 5' `rna`).
- **Held-Out Test Metrics:**
  - `RandomForestRegressor` (selected by 5-fold grouped CV, `cv_rmse = 1.897`): **MAE = 1.678, RMSE = 1.923, R² = 0.1096**
  - `GradientBoostingRegressor` (`cv_rmse = 1.900`): MAE = 1.682, RMSE = 1.941, R² = 0.0931
  - `HistGradientBoostingRegressor` (`cv_rmse = 1.906`): MAE = 1.664, RMSE = 1.945, R² = 0.0892
  - `DummyRegressor` (mean baseline): MAE = 1.807, RMSE = 2.039, R² = -0.0010
- **Validation Status:** Biological validation is incomplete (held-out dataset fit only; no wet-lab experimental validation of designed sequences).

---

## 4. Verification & Git History

- **Test Suite (`./run.sh test`):** **682 passed, 0 failed, 5 skipped** (the 5 skipped tests guard empty-template / missing-model checks when real data and the trained model exist locally; equivalent temp-file tests verify those paths).
- **Static Type Check (`pyright`):** **0 errors, 0 warnings** across `app.py`, `ml/prepare_dataset.py`, `ml/ml_scorer.py`, `services/benchmark.py`, `services/history.py`, `services/pipeline.py`, `services/rna_structure.py`, `tests/test_exporter.py`, `tests/test_five_prime_dp.py`, `tests/test_pipeline.py`, `tests/test_history_and_benchmark.py`, and `tests/test_app_smoke.py`.
- **Streamlit UI Launch:** Verified headless launch and `AppTest` navigation across all 8 sections without errors.
- **Git Commits on `main`:**
  - `fa91750` — Fix exporter float tolerances, enable ViennaRNA, and add S. cerevisiae host
  - `180e1f5` — Add 5-prime mRNA MFE objective to multi-objective DP and ranking
  - `4c78895` — Implement end-to-end pipeline, history, and benchmarking services
  - `a425e73` — Add Boel 2016 dataset prep script, RF confidence, and model metadata
  - `cddf8e4` — Implement full Streamlit + Plotly UI and update documentation
  - `9623f6b` — Fix static type diagnostics across modules and add run.sh launcher
  - `220cb93` — Pass DEFAULT_RESULTS_DIR from app.py so UI tests isolate history outputs
  - `3dcc6b7` — Isolate Streamlit AppTest results directory via pipeline/history services
  - `81eafaf` — Fix Pyright diagnostics in test_exporter.py and configure VS Code interpreter
