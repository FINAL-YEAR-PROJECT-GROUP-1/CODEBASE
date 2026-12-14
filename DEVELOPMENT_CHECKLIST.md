# Development checklist

Items use the IDs F (functional), M (machine learning) and N (non-functional), derived from the project specification.

Status: Done / Partial / Not started. "Done" means implemented and covered by passing tests (85 passed, 1 skipped).

## Functional

| ID | Requirement | File(s) | Status |
|---|---|---|---|
| F01 | Normalize case, whitespace, FASTA headers | core/validator.py | Done |
| F02 | Validate amino acids | core/validator.py | Done |
| F03 | Validate NCBI genetic code table | core/validator.py | Done |
| F04 | Explicit stop-codon handling | core/validator.py, core/codon_mapper.py | Done |
| F05 | Synonymous codons via Biopython | core/codon_mapper.py | Done |
| F06 | Translation verification | core/codon_mapper.py, core/sequence_evaluator.py | Done |
| F07 | Host codon usage CSV, no unguarded log(0) | core/codon_usage.py, data/codon_usage.csv | Done (one host only) |
| F08 | Global GC% and [GCmin, GCmax] | core/gc_analyzer.py | Done |
| F09 | Optional sliding-window GC | core/gc_analyzer.py, core/dp_optimizer.py | Done |
| F10 | GC feasibility pruning (Gc, Gc+3r) | core/gc_analyzer.py, core/dp_optimizer.py | Done |
| F11 | Aho-Corasick motif rejection (CSV + custom) | core/motif_detector.py | Done |
| F12 | DP with state key (i, g, q, m) | core/dp_optimizer.py | Done |
| F13 | Log-score accumulation, predecessor pointers | core/dp_optimizer.py, core/backtracking.py | Done |
| F14 | Per-state Pareto, archive limit, approximation flag | core/pareto_optimizer.py, core/dp_optimizer.py | Done |
| F15 | Backtracking reconstruction | core/backtracking.py | Done |
| F16 | Candidate pool management | core/candidate_manager.py | Done |
| F17 | Re-verify translation, GC, motifs per candidate | core/sequence_evaluator.py | Done |
| F18 | RNA MFE/structure via ViennaRNA, configurable objective | services/rna_structure.py | Partial: code and fake-backend tests done; ViennaRNA not installed, real-fold test skipped |
| F19 | Pipeline DP -> Backtrack -> Evaluate -> ML -> Final Pareto | core/, services/ | Partial: ML step missing |
| F20 | Final Pareto, weighted ranking, diversity filter | services/ranking.py | Done |
| F21 | CSV export | services/exporter.py | Done |
| F22 | FASTA export | services/exporter.py | Done |
| F23 | Reproducibility metadata (versions, datasets, parameters, ML metadata) | services/exporter.py, services/history.py | Not started |
| F24 | Benchmark DP vs greedy vs exhaustive (states, pruned, runtime, memory) | services/benchmark.py | Not started (DP stats exist; memory not measured) |
| F25 | Run history | services/history.py | Not started |
| F26 | 7-page Streamlit UI | app.py | Not started |
| F27 | app.py is presentation only | app.py | Not started |
| F28 | Graceful degradation (no ViennaRNA / no model) | services/rna_structure.py, ml/ml_scorer.py | Partial: RNA done, ML missing |

## Machine learning

| ID | Requirement | File(s) | Status |
|---|---|---|---|
| M01 | Shared train/inference feature pipeline | ml/feature_extractor.py | Done |
| M02 | Features: GC%, CAI, host stats, rare-codon share, length, RNA, host | ml/feature_extractor.py | Done (codon-pair features need a user-supplied reference) |
| M03 | Feature-schema validation | ml/model_validator.py, ml/feature_extractor.py | Done |
| M04 | Out-of-domain host/feature warnings | ml/model_validator.py, ml/ml_scorer.py | Done |
| M05 | RandomForestRegressor | ml/train_model.py | Done; not yet run on real data |
| M06 | GradientBoosting / HistGradientBoosting comparison | ml/train_model.py | Done; not yet run on real data |
| M07 | Grouped, non-leaking train/test split | ml/train_model.py | Done |
| M08 | MAE, RMSE, R2 reporting | ml/train_model.py | Done |
| M09 | Save models/codon_ml_model.joblib + model_metadata.json | ml/train_model.py, ml/model_validator.py | Done; no model exists until real data is supplied |
| M10 | Label target semantics (expression vs quality) | ml/train_model.py, data/ml_training_data.csv | Done |
| M11 | Scoring degrades cleanly without a validated model | ml/ml_scorer.py | Done |

## Non-functional

| ID | Requirement | File(s) | Status |
|---|---|---|---|
| N01 | Core DP works independently of ML | core/ | Done |
| N02 | No fake labels in data; mocks only in tests/ | data/, tests/ | Done (training CSV is header-only) |
| N03 | Modular layers; UI has no logic | all | Partial |
| N04 | Pytest coverage | tests/ | Partial: 669 pass; no tests for the UI, benchmark or history yet |
| N05 | Dependencies declared and installed | requirements.txt | Partial: biopython, pandas, numpy, pytest, scikit-learn, joblib, ViennaRNA installed; plotly and streamlit not yet |
| N06 | Reproducibility | services/ | Not started |
| N07 | Performance and memory measurement | services/benchmark.py | Not started |
| N08 | Clear status and error messages | core/, services/ | Partial |
| N09 | Documentation | README.md, data/README.md | Partial |
| N10 | Safe handling of uploaded CSV/FASTA | app.py, core/validator.py | Partial: parsing validated; no size limits or UI |
