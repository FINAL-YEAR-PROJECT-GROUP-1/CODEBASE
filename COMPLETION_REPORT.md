# MOCOUDPSGD v2.0 — Implementation & Completion Report

**Project:** MOCOUDPSGD — *Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning for Synthetic Gene Design*  
**Revision Date:** 17 December 2026

---

## 1. Executive Summary

Following the baseline MOCOUDPSGD v1 release (`682 passed, 5 skipped`), all 13 engineering enhancements (**I-01 through I-13**) for **MOCOUDPSGD v2.0** have been implemented incrementally, verified against scientific correctness and translation invariants, benchmarked with real execution timings, documented in `LIMITATIONS.md`, and verified across the full automated test suite with **704 passed, 0 failed, 0 skipped**.

Key v2.0 capabilities:
- **Complete 5' MFE & Dual-Host CSV Export (`services/exporter.py`)**: Export and round-trip restore `five_prime_mfe`, `dp_five_prime_mfe`, `second_host`, `log_score_host2`, `usage_suitability_host2`, and `cai_host2`.
- **Genuine Second-Host Optimization Objective (`core/dp_optimizer.py`, `core/backtracking.py`, `core/candidate_manager.py`, `services/ranking.py`, `services/pipeline.py`, `app.py`)**: Optional `second_host` (disabled by default) optimizes an independent additive objective (`log_score_host2`) alongside primary host usage, producing real Pareto trade-offs (verified between *Escherichia coli K-12* and *Saccharomyces cerevisiae*).
- **Exact, Balanced & Fast Presets (`services/pipeline.py`, `services/ranking.py`, `app.py`)**: Length-based preset suggestion (`Exact` for `<=15` aa with safe `>25` aa fallback, `Balanced`, `Fast`) plus manual override and strict disclosure separating uncapped exact runs (verified equal to exhaustive enumeration on `MKTAYIAKQR`) from bounded runs.
- **Parallel & Cached RNA Folding (`services/rna_structure.py`)**: Sequence-and-settings memoization, `ProcessPoolExecutor` parallel full-sequence folding with automatic serial fallback, configurable `rna_top_n`, and Streamlit progress callbacks (**5.27x speedup** on 238-aa GFP: `59.788 s` serial -> `11.347 s` parallel, `0.0` MFE difference).
- **Upstream 5' Leader Support (`five_prime_leader`)**: Validated ACGT-only (`<=60` nt, empty default) leader prepended to `coding[0:five_prime_nt]` for 5' RNA folding in both DP and post-DP annotation while preserving PRD prefix exactness.
- **Nucleotide Input & Protein-Length Guards (`core/validator.py`, `services/pipeline.py`, `app.py`)**: Rejects DNA/RNA-only sequences by default with an explicit UI confirmation checkbox before unlocking Run, adds configurable `max_protein_length=1500` aa early rejection, and surfaces calibrated runtime estimates (`30 aa ~ 3s`, `60 aa ~ 11s`, `238 aa ~ 108s` serial baseline anchors).
- **Batch Optimization (`services/batch.py`, `app.py`)**: Reads `input_sequences.csv`-compatible CSVs and multi-record FASTAs, validates each sequence with per-row host and genetic code, continues past failures, displays results + failure tables, and exports combined CSVs with `sequence_id` and `candidate_id`.
- **Transparent Pre-Run ML Applicability & Portable Metadata (`ml/ml_scorer.py`, `ml/model_validator.py`, `ml/train_model.py`, `ml/prepare_dataset.py`, `models/model_metadata.json`)**: Pre-run `check_ml_applicability()` displays model presence, host support, `[57, 940]` aa training domain, and execution/skip reason; download failures display the exact Boël et al. (2016) URL, filename, and manual CLI command; personal `/Users/...` paths are replaced with project-relative paths (`data/ml_training_data.csv`).
- **Cross-Process Deterministic Runs & `reproduce_run()` (`core/dp_optimizer.py`, `services/history.py`, `app.py`)**: Fixed set-iteration hash nondeterminism in `_cap_five_prime_layer()`, recorded Git commit + Python/ViennaRNA/Biopython/sklearn/pandas/NumPy versions + SHA-256 dataset/motif hashes, and added `reproduce_run()` + History UI verification (verified `200/200` identical DNAs and `0.00e+00` max objective delta across distinct `PYTHONHASHSEED` processes).
- **CI Workflow & Scientific Limitations (`/.github/workflows/tests.yml`, `LIMITATIONS.md`)**: Automated pytest CI across Python 3.11/3.12 with zero large downloads, all 5 environment skips eliminated (`704 passed, 0 skipped`), and centralized `LIMITATIONS.md` linked from `README.md` and Streamlit Dashboard.

---

## 2. Measured Performance & Verification Results

### A. 238-aa GFP RNA Folding Benchmark (`200 x 714 nt`, `services/rna_structure.py`)
- DP + backtracking (238 aa, 200 candidates): `0.660 s`
- Serial ViennaRNA folding (cold): `59.788 s`
- Parallel `ProcessPoolExecutor` folding (cold): `11.347 s` (**5.27x speedup**)
- Parallel `rna_top_n=30` folding (cold): `1.987 s`
- Warm cache folding (`200` candidates): `0.00322 s`
- Numerical agreement (`max |MFE_serial - MFE_parallel|`): `0.0` kcal/mol

### B. Latest Full Verification Suite
- **Pytest (`./run.sh test`)**: **`704 passed, 0 failed, 0 skipped`**
- **Demo (`./run.sh demo`)**: `MKTAYIAKQR` -> `200` candidates (`14` Pareto front) in `2.798 s`; `results/demo_MKTAYIAKQR.csv` (`five_prime_mfe` & `dp_five_prime_mfe` populated, `200/200` exact translation); `reproduce_run()` across distinct `PYTHONHASHSEED` processes matched `200/200` DNAs with `max_diff = 0.00e+00`.
- **Benchmark (`./run.sh benchmark`)**: Exact DP matched Exhaustive Pareto front (`matches_exhaustive = True`) across `MKTAYI` (`0.0022 s`), `MKTAYIAK` (`0.0576 s`), and `MKTAYIAKQR` (`0.9837 s` vs `2.1246 s` Exhaustive), exploring fewer states (`5,524` vs `18,432`) and less peak memory (`3,343 KB` vs `8,495 KB`).
- **Static Type Check (`pyright` on touched application/service/ML modules)**: `0 errors, 0 warnings`.
