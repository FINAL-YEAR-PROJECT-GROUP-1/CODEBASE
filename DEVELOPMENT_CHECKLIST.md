# Development Checklist & Traceability Matrix

Items use IDs **F** (functional), **M** (machine learning), **N** (non-functional), and **V2** (MOCOUDPSGD v2.0 engineering upgrades I-01 through I-13).
Latest test suite run: **704 passed, 0 failed, 0 skipped** (`./run.sh test` / `pytest -q`, with isolated `tmp_path` mocks ensuring empty-template and missing-model checks run unconditionally locally and in CI).

---

## Functional Requirements (F01–F28)

| ID | Requirement | Implementation File(s) | Test File(s) | Status |
|---|---|---|---|---|
| F01 | Normalize case, whitespace, FASTA headers | `core/validator.py` | `tests/test_validator.py` | Implemented & Tested |
| F02 | Validate amino acids | `core/validator.py` | `tests/test_validator.py` | Implemented & Tested |
| F03 | Validate NCBI genetic code table | `core/validator.py` | `tests/test_validator.py` | Implemented & Tested |
| F04 | Explicit stop-codon handling | `core/validator.py`, `core/codon_mapper.py` | `tests/test_validator.py`, `tests/test_translation.py` | Implemented & Tested |
| F05 | Synonymous codons via Biopython | `core/codon_mapper.py` | `tests/test_codon_mapper.py` | Implemented & Tested |
| F06 | Translation verification | `core/codon_mapper.py`, `core/sequence_evaluator.py`, `services/pipeline.py` | `tests/test_translation.py`, `tests/test_sequence_evaluator.py`, `tests/test_pipeline.py` | Implemented & Tested |
| F07 | Host codon usage CSV, no unguarded `log(0)`, multi-host support | `core/codon_usage.py`, `data/codon_usage.csv`, `data/hosts/saccharomyces_cerevisiae.csv` | `tests/test_codon_usage.py`, `tests/test_pipeline.py` | Implemented & Tested (E. coli K-12 + S. cerevisiae) |
| F08 | Global GC% and `[GCmin, GCmax]` | `core/gc_analyzer.py` | `tests/test_gc_analyzer.py` | Implemented & Tested |
| F09 | Optional sliding-window GC | `core/gc_analyzer.py`, `core/dp_optimizer.py` | `tests/test_gc_analyzer.py`, `tests/test_dp_optimizer.py` | Implemented & Tested |
| F10 | GC feasibility pruning (`Gc`, `Gc+3r`, exact suffix bounds) | `core/gc_analyzer.py`, `core/dp_optimizer.py` | `tests/test_gc_analyzer.py`, `tests/test_dp_candidate_space.py` | Implemented & Tested |
| F11 | Aho-Corasick motif rejection (CSV + custom + revcomp) | `core/motif_detector.py` | `tests/test_motifs.py` | Implemented & Tested |
| F12 | DP with state key `(i, g, q, m[, five_prime_prefix])` | `core/dp_optimizer.py` | `tests/test_dp_state.py`, `tests/test_five_prime_dp.py` | Implemented & Tested |
| F13 | Log-score accumulation, predecessor pointers, in-DP 5' RNA MFE objective | `core/dp_optimizer.py`, `core/backtracking.py`, `services/rna_structure.py` | `tests/test_dp_optimizer.py`, `tests/test_five_prime_dp.py`, `tests/test_backtracking.py` | Implemented & Tested |
| F14 | Per-state Pareto, archive limit, approximation flag | `core/pareto_optimizer.py`, `core/dp_optimizer.py` | `tests/test_pareto.py`, `tests/test_dp_optimizer.py`, `tests/test_five_prime_dp.py` | Implemented & Tested |
| F15 | Backtracking reconstruction | `core/backtracking.py` | `tests/test_backtracking.py` | Implemented & Tested |
| F16 | Candidate pool management & diversity | `core/candidate_manager.py` | `tests/test_candidate_manager.py` | Implemented & Tested |
| F17 | Re-verify translation, GC, motifs per candidate | `core/sequence_evaluator.py` | `tests/test_sequence_evaluator.py`, `tests/test_evaluation.py` | Implemented & Tested |
| F18 | RNA MFE, structure & 5' metrics via ViennaRNA 2.8.0 | `services/rna_structure.py` | `tests/test_rna_structure.py`, `tests/test_evaluation.py`, `tests/test_five_prime_dp.py` | Implemented & Tested (real ViennaRNA running) |
| F19 | Unified end-to-end pipeline `run_pipeline()` | `services/pipeline.py` | `tests/test_pipeline.py` | Implemented & Tested |
| F20 | Final Pareto ranking, weighted ranking, diversity filter | `services/ranking.py` | `tests/test_ranking.py` | Implemented & Tested |
| F21 | CSV export (full precision, formula-injection safe) | `services/exporter.py` | `tests/test_exporter.py`, `tests/test_pipeline.py` | Implemented & Tested |
| F22 | FASTA export (validated sequences only) | `services/exporter.py` | `tests/test_exporter.py`, `tests/test_pipeline.py` | Implemented & Tested |
| F23 | Reproducibility metadata (versions, datasets, hashes, params, ML metadata) | `services/history.py`, `services/pipeline.py` | `tests/test_history_and_benchmark.py`, `tests/test_pipeline.py` | Implemented & Tested |
| F24 | Benchmark DP vs greedy vs exhaustive (time, memory, states, exactness) | `services/benchmark.py` | `tests/test_history_and_benchmark.py` | Implemented & Tested |
| F25 | Run history persistence & comparison (`results/`) | `services/history.py` | `tests/test_history_and_benchmark.py` | Implemented & Tested |
| F26 | Complete interactive Streamlit + Plotly UI (sections A–H) | `app.py` | `tests/test_app_smoke.py` | Implemented & Tested |
| F27 | `app.py` is presentation only (delegates to `run_pipeline` & services) | `app.py`, `services/pipeline.py` | `tests/test_app_smoke.py` | Implemented & Tested |
| F28 | Graceful degradation without ViennaRNA or ML model | `services/rna_structure.py`, `ml/ml_scorer.py`, `services/pipeline.py` | `tests/test_rna_structure.py`, `tests/test_ml_scorer.py`, `tests/test_pipeline.py` | Implemented & Tested |

---

## Machine Learning Requirements (M01–M11)

| ID | Requirement | Implementation File(s) | Test File(s) | Status |
|---|---|---|---|---|
| M01 | Shared train/inference feature pipeline | `ml/feature_extractor.py` | `tests/test_feature_extractor.py` | Implemented & Tested |
| M02 | Features: GC%, GC3%, CAI, usage, rare share, length, 64 codons, 48-nt 5' RNA, host | `ml/feature_extractor.py` | `tests/test_feature_extractor.py` | Implemented & Tested |
| M03 | Feature-schema & metadata validation | `ml/model_validator.py`, `ml/feature_extractor.py` | `tests/test_model_validator.py` | Implemented & Tested |
| M04 | Out-of-domain host/feature checks & tree-disagreement confidence | `ml/model_validator.py`, `ml/ml_scorer.py` | `tests/test_model_validator.py`, `tests/test_ml_scorer.py` | Implemented & Tested |
| M05 | `RandomForestRegressor` training | `ml/train_model.py`, `ml/prepare_dataset.py` | `tests/test_ml.py` | Implemented, Tested & Trained on Boël et al. (2016) |
| M06 | `GradientBoostingRegressor` & `HistGradientBoostingRegressor` CV comparison | `ml/train_model.py` | `tests/test_ml.py` | Implemented, Tested & Evaluated |
| M07 | Grouped, non-leaking train/test split (`GroupShuffleSplit` by protein) | `ml/train_model.py` | `tests/test_ml.py` | Implemented & Tested |
| M08 | Honest MAE, RMSE, R² reporting vs dummy mean baseline | `ml/train_model.py` | `tests/test_ml.py` | Implemented & Tested (`MAE=1.678, RMSE=1.923, R²=0.1096`) |
| M09 | Save `models/codon_ml_model.joblib` + `models/model_metadata.json` | `ml/train_model.py`, `ml/model_validator.py` | `tests/test_ml.py`, `tests/test_model_validator.py` | Implemented & Trained locally |
| M10 | Explicit target semantics (`measured_expression` vs `sequence_quality`) | `ml/train_model.py`, `core/csv_schemas.py` | `tests/test_ml.py`, `tests/test_csv_schemas.py` | Implemented & Tested |
| M11 | Clean degradation without a validated model & incomplete biological validation disclosure | `ml/ml_scorer.py`, `services/pipeline.py`, `app.py` | `tests/test_ml_scorer.py`, `tests/test_pipeline.py` | Implemented & Tested (biological validation incomplete — no wet-lab assay) |

---

## Non-Functional Requirements (N01–N10)

| ID | Requirement | Implementation File(s) | Test File(s) | Status |
|---|---|---|---|---|
| N01 | Core DP independent of ML (`core/` never imports `ml/`) | `core/` | `tests/test_ml_scorer.py` | Implemented & Tested |
| N02 | No fake biological labels; mocks confined to `tests/` | `data/`, `ml/prepare_dataset.py` | `tests/test_ml.py`, `tests/test_csv_schemas.py` | Implemented & Tested |
| N03 | Modular layered architecture (`core/`, `services/`, `ml/`, `app.py`) | all | `tests/test_pipeline.py`, `tests/test_app_smoke.py` | Implemented & Tested |
| N04 | Comprehensive pytest coverage | `tests/` | All 29 test modules | Implemented & Verified (`704 passed, 0 skipped`) |
| N05 | Dependencies declared and installed (`ViennaRNA`, `streamlit`, `plotly`, etc.) | `requirements.txt` | `tests/test_rna_structure.py`, `tests/test_app_smoke.py` | Implemented & Verified |
| N06 | Reproducibility metadata, JSON run history & `reproduce_run()` | `services/history.py` | `tests/test_history_and_benchmark.py` | Implemented & Tested |
| N07 | Runtime & `tracemalloc` peak memory measurement | `services/benchmark.py` | `tests/test_history_and_benchmark.py` | Implemented & Tested |
| N08 | Clear status, warnings, approximation flags, and errors | `core/`, `services/`, `ml/`, `app.py` | `tests/test_pipeline.py`, `tests/test_ranking.py` | Implemented & Tested |
| N09 | Consistent documentation, limitations disclosure & traceability | `README.md`, `DEVELOPMENT_CHECKLIST.md`, `LIMITATIONS.md`, `COMPLETION_REPORT.md` | Manual + automated link checks | Complete |
| N10 | Safe CSV formula handling & FASTA upload size limits | `services/exporter.py`, `app.py`, `core/validator.py` | `tests/test_exporter.py` | Implemented & Tested |

---

## MOCOUDPSGD v2.0 Engineering Issues (I-01 to I-13)

| ID | Issue | Implementation File(s) | Test File(s) | Status |
|---|---|---|---|---|
| I-01 | Export `five_prime_mfe` and `dp_five_prime_mfe` in CSV with full precision | `services/exporter.py` | `tests/test_exporter.py` | Implemented & Tested |
| I-02 | Optional second-host (`second_host`, `log_score_host2`) dual-objective optimization | `core/dp_optimizer.py`, `core/backtracking.py`, `core/candidate_manager.py`, `services/ranking.py`, `services/pipeline.py`, `services/exporter.py`, `app.py` | `tests/test_dp_optimizer.py`, `tests/test_pipeline.py` | Implemented & Tested |
| I-03 | `Exact`, `Balanced`, `Fast` presets, auto-suggestion, exact vs bounded disclosure | `services/pipeline.py`, `services/ranking.py`, `app.py` | `tests/test_pipeline.py`, `tests/test_ranking.py` | Implemented & Tested |
| I-04 | Parallel (`ProcessPoolExecutor`) + cached ViennaRNA folding, `rna_top_n`, progress callback | `services/rna_structure.py`, `core/sequence_evaluator.py`, `services/pipeline.py`, `app.py` | `tests/test_rna_structure.py` | Implemented & Tested (5.27x speedup on 238-aa GFP) |
| I-05 | Optional upstream 5' leader sequence (`five_prime_leader`, `<=60` nt ACGT) | `services/rna_structure.py`, `core/dp_optimizer.py`, `services/pipeline.py`, `services/history.py`, `app.py` | `tests/test_rna_structure.py`, `tests/test_pipeline.py` | Implemented & Tested |
| I-06 | Reject ambiguous nucleotide-only input by default with confirmation override | `core/validator.py`, `services/pipeline.py`, `app.py` | `tests/test_validator.py`, `tests/test_app_smoke.py` | Implemented & Tested |
| I-07 | Configurable `max_protein_length` (`1500` aa default) & calibrated `estimate_runtime()` | `core/validator.py`, `services/pipeline.py`, `app.py` | `tests/test_pipeline.py` | Implemented & Tested |
| I-08 | Batch optimization service (`input_sequences` CSV & multi-FASTA) + UI + combined CSV | `services/batch.py`, `app.py` | `tests/test_batch.py`, `tests/test_app_smoke.py` | Implemented & Tested |
| I-09 | Pre-run `check_ml_applicability()` & resilient dataset download instructions | `ml/ml_scorer.py`, `ml/prepare_dataset.py`, `app.py` | `tests/test_ml_scorer.py`, `tests/test_ml.py` | Implemented & Tested |
| I-10 | Project-relative paths in `model_metadata.json` & run metadata (no `/Users/` paths) | `ml/model_validator.py`, `ml/train_model.py`, `models/model_metadata.json`, `services/pipeline.py`, `services/history.py` | `tests/test_model_validator.py` | Implemented & Tested |
| I-11 | Deterministic DP + full environment/SHA-256 history + `reproduce_run()` + History button | `core/dp_optimizer.py`, `services/history.py`, `services/pipeline.py`, `app.py` | `tests/test_history_and_benchmark.py` | Implemented & Tested |
| I-12 | Automated GitHub Actions CI (`tests.yml`) & elimination of environment skips | `.github/workflows/tests.yml`, `tests/test_csv_schemas.py`, `tests/test_ml.py`, `tests/test_ml_scorer.py`, `tests/test_model_validator.py`, `README.md` | Full suite (`704 passed, 0 skipped`) | Implemented & Tested |
| I-13 | Centralized `LIMITATIONS.md` linked from README and Streamlit Dashboard | `LIMITATIONS.md`, `README.md`, `app.py` | Verified on Dashboard & docs | Documented & Linked |
