# MOCOUDPSGD v2.0

[![Tests](https://github.com/FINAL-YEAR-PROJECT-GROUP-1/CODEBASE/actions/workflows/tests.yml/badge.svg)](https://github.com/FINAL-YEAR-PROJECT-GROUP-1/CODEBASE/actions/workflows/tests.yml)

**Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning for Synthetic Gene Design**

MOCOUDPSGD designs synonymous DNA coding sequences for a target protein and host organism by combining exact/bounded multi-objective dynamic programming (DP), Aho-Corasick forbidden-motif filtering, global and sliding-window GC constraints, ViennaRNA secondary-structure folding (with in-DP 5' mRNA folding, optional 5' upstream leader, and parallel/cached full folding), optional Random Forest expression scoring, dual-host optimization, batch processing, reproducible JSON run verification, benchmarking, and an interactive 9-section Streamlit + Plotly web application.

See [LIMITATIONS.md](LIMITATIONS.md) for the complete scientific scope, ML domain bounds, and biological assumptions.

---

## 1. Key Capabilities & End-to-End Flow

```text
Protein Sequence (raw / FASTA)
   │
   ▼
[1] Input Validation & Host Table Lookup (core/validator.py, core/codon_usage.py)
   │
   ▼
[2] Multi-Objective DP (core/dp_optimizer.py)
    • Objectives: log_score (max), -rare_codons (max), five_prime_mfe (max, ~30 nt)
    • Hard pruning: Aho-Corasick motifs, global GC bounds, optional sliding-window GC
   │
   ▼
[3] Backtracking & Diverse Pool Selection (core/backtracking.py, core/candidate_manager.py)
   │
   ▼
[4] Independent Hard-Constraint Verification (core/sequence_evaluator.py)
    • Translation equivalence, stop policy, GC range/windows, motifs, allowed codons
   │
   ▼
[5] DNA → mRNA Transcription & ViennaRNA Folding (services/rna_structure.py)
   │
   ▼
[6] Optional Post-DP ML Expression Scoring (ml/ml_scorer.py)
    • Random Forest prediction + tree-disagreement confidence (never overrides hard rules)
   │
   ▼
[7] Final Pareto Ranking, History & Export (services/ranking.py, history.py, exporter.py)
    • CSV (full precision, formula-safe), FASTA (validated sequences), JSON run record
```

- **Multi-Host & Dual-Host Objective Support**: *Escherichia coli* K-12 (`data/codon_usage.csv`, Kazusa ID `316407`) and *Saccharomyces cerevisiae* (`data/hosts/saccharomyces_cerevisiae.csv`, Kazusa ID `4932`), loaded via `load_project_hosts()`, with optional `second_host` (`log_score_host2`) optimization.
- **Optimization Presets & Safety Guards**: Length-suggested `Exact` (`<=25` aa uncapped), `Balanced`, and `Fast` presets; nucleotide-like DNA/RNA input rejection with explicit UI override confirmation; and configurable `max_protein_length` (`1500` aa default) with runtime estimation.
- **9-Section Interactive UI (`app.py`)**: Dashboard (with `LIMITATIONS.md` panel), Optimize (Input & Settings, presets, 5' leader, pre-run ML applicability), Batch Optimization, Optimization Results, Candidate Comparison (Plotly Pareto & Host-1 vs Host-2 plots), ML Status, Benchmarking, History (with diffing & **Reproduce This Run**), and Export (FASTA / CSV / JSON / Benchmark CSV).

---

## 2. Repository Layout & Implementation Status

| Path | Purpose | Status |
|---|---|---|
| `app.py` | 8-section Streamlit + Plotly UI (presentation layer only; delegates to `services/pipeline.py` and services). | Implemented & tested |
| `run.sh` | One-command launcher (`app`, `test`, `demo`, `benchmark`, `setup`, `train`, `help`) managing `.venv`. | Implemented & verified |
| `core/validator.py` | Sequence normalization, FASTA parsing, NCBI genetic code & amino acid validation, stop-codon policies. | Implemented & tested |
| `core/codon_mapper.py` | Biopython-backed genetic code lookups, synonymous codons, DNA/RNA conversion, translation verification. | Implemented & tested |
| `core/codon_usage.py` | Host codon-usage loading (`load_codon_usage`, `load_all_hosts`, `load_project_hosts`), log scoring, CAI, usage suitability. | Implemented & tested |
| `core/gc_analyzer.py` | Global GC%, exact `GCConstraint` feasibility pruning (`[Gc, Gc + 3r]`), sliding-window GC checks. | Implemented & tested |
| `core/motif_detector.py` | Aho-Corasick DFA over `ACGT` for $O(1)$/nt prohibited motif rejection (including optional reverse complement). | Implemented & tested |
| `core/pareto_optimizer.py` | Strict Pareto dominance, non-dominated sorting, NSGA-II crowding distance, bounded `ParetoArchive` / `ArchiveMap`. | Implemented & tested |
| `core/backtracking.py` | $O(1)$-per-record `ParetoRecord` predecessor pointers and DNA reconstruction (`reconstruct_dna`). | Implemented & tested |
| `core/dp_optimizer.py` | Multi-objective DP (`StateKey(i, g, q, m, five_prime_prefix)`) optimizing codon usage, rare codons, and 5' mRNA MFE. | Implemented & tested |
| `core/candidate_manager.py` | Deduplication, crowding-distance pool management, and diversity filtering (`codon_distance`). | Implemented & tested |
| `core/sequence_evaluator.py` | Independent post-DP hard-constraint & translation verification (hard constraints never overridden by ML). | Implemented & tested |
| `core/csv_schemas.py` | Schema definitions and validation for all project CSV files. | Implemented & tested |
| `services/pipeline.py` | Unified `run_pipeline()`, optimization presets (`Exact`, `Balanced`, `Fast`), `estimate_runtime()`, and dual-host coordination. | Implemented & tested |
| `services/batch.py` | Batch CSV (`input_sequences` schema) & multi-FASTA optimization with independent failure handling and combined CSV export. | Implemented & tested |
| `services/rna_structure.py` | Parallel + cached ViennaRNA wrapper supporting `five_prime_leader`, `five_prime_mfe`, `top_n`, and progress callbacks. | Implemented & tested |
| `services/ranking.py` | Final Pareto ranking, optional weighted preference ordering, exact vs bounded disclosure, and diversity filtering. | Implemented & tested |
| `services/exporter.py` | Full-precision CSV export (including `five_prime_mfe`, `dp_five_prime_mfe`, second-host metrics), validated FASTA export, block formatting. | Implemented & tested |
| `services/history.py` | Portable JSON run persistence under `results/` (versions, git commit, SHA-256 hashes), `compare_runs()`, and `reproduce_run()`. | Implemented & tested |
| `services/benchmark.py` | Greedy vs Exhaustive vs DP benchmark (runtime, `tracemalloc` peak memory, states explored/pruned, exactness check, Plotly charts). | Implemented & tested |
| `ml/feature_extractor.py` | Shared train/inference feature pipeline (basic, GC/GC3, usage, host one-hot, 64 codon frequencies, optional RNA & codon-pair). | Implemented & tested |
| `ml/prepare_dataset.py` | Downloads and validates Boël et al. (2016) `E6348` *E. coli* expression data with manual fallback instructions on failure. | Implemented & tested |
| `ml/train_model.py` | Grouped, leakage-free CV & hold-out training (`RandomForestRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`). | Implemented & tested |
| `ml/model_validator.py` | SHA-256 verified model loading, feature schema matching, portable relative path helpers, and training-domain checks. | Implemented & tested |
| `ml/ml_scorer.py` | Post-DP ML scoring, pre-run `check_ml_applicability()`, Random Forest confidence (`ml_std`, `ml_confidence`), & graceful degradation. | Implemented & tested |
| `LIMITATIONS.md` | Centralized scientific scope, bounded search disclosure, 5' RNA/leader assumptions, ML R²/domain bounds, and runtime limits. | Documented & linked |
| `.github/workflows/tests.yml` | GitHub Actions CI running `pytest -q` on Python 3.11 and 3.12 with zero large-model download requirement. | Configured |
| `data/` | *E. coli* K-12 (`codon_usage.csv`), *S. cerevisiae* (`hosts/saccharomyces_cerevisiae.csv`), motifs, sample inputs, ML dataset. | Populated locally |
| `models/` | Trained model (`codon_ml_model.joblib`, gitignored due to 68 MB size) and portable `model_metadata.json`. | Trained locally |
| `results/` | Reproducible run JSONs, demo CSV/FASTA exports, and `benchmark_results.csv`. | Populated on run |
| `tests/` | Pytest suite (`704 passed, 0 failed, 0 skipped` across 29 test modules). | Verified |

See [DEVELOPMENT_CHECKLIST.md](DEVELOPMENT_CHECKLIST.md) for the full requirement traceability matrix, [COMPLETION_REPORT.md](COMPLETION_REPORT.md) for the engineering summary, and [LIMITATIONS.md](LIMITATIONS.md) for documented scientific constraints.

---

## 3. Multi-Objective Algorithm & 5' mRNA Structure Objective

MOCOUDPSGD models codon design as a staged dynamic program over amino acid positions $i = 0, \dots, n-1$:

- **State Key**: `StateKey(position, gc_count, window_context, motif_state, five_prime_prefix)`
  - Before the opening ~30 nt region is complete ($i < k^* = \min(n, \lceil \text{five\_prime\_nt}/3 \rceil)$), `five_prime_prefix` keeps distinct prefixes separated so partial sequences are **never** merged or pruned based on an incomplete 5' structure.
  - At position $k^*$, ViennaRNA folds the opening `five_prime_nt` (default `30` nt) mRNA prefix once to compute `five_prime_mfe` (kcal/mol), resets `five_prime_prefix = ""`, and carries `five_prime_mfe` forward unchanged for $i > k^*$.
- **Conflicting Objectives (all maximized inside DP archives)**:
  1. `log_score`: $\sum \log(\max(f_{\text{codon}}, \epsilon))$ — favors frequent host codons (which in *E. coli* are often GC-rich at wobble positions).
  2. `-rare_codons`: negated count of codons with relative adaptiveness $w < 0.2$.
  3. `five_prime_mfe`: MFE (kcal/mol) of the opening ~30 nt mRNA. Because MFE $\le 0$, higher values (closer to `0.0` kcal/mol) mean weaker 5' secondary structure and better translation initiation accessibility (Kudla et al., 2009; Boël et al., 2016). This genuinely competes with `log_score`, producing a multi-point Pareto front of real trade-offs (e.g., on `MKTAYIAKQR`, `log_score` trades off from `-5.993` at `five_prime_mfe = -4.00` to `-7.180` at `five_prime_mfe = 0.00`).
- **Exact vs Approximate Reporting**: When `archive_limit=None` (and `five_prime_prefix_limit` is disabled), DP matches exhaustive enumeration exactly on short proteins. When `archive_limit` or `five_prime_prefix_limit` caps per-layer/per-state storage, `DPResult.approximate` and `RankingResult.notes` explicitly flag the result as approximate.
- **Hard Constraints Never Overridden**: Translation equivalence, stop-codon policy, global GC range, sliding-window GC, prohibited motifs, and allowed codons are re-verified from scratch on every candidate before ranking. ML predictions can never rescue a candidate that fails a hard constraint.

---

## 4. Benchmark Methodology & Results

`services/benchmark.py` compares three optimization strategies on short proteins (`6–10` amino acids) using wall-clock runtime (`perf_counter`), peak Python memory (`tracemalloc`), states explored/pruned, Pareto front size, and exact Pareto-front equality against exhaustive enumeration (with a configurable `max_exhaustive_space = 50,000` safety limit):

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

---

## 5. ML Dataset Provenance & Honest Validation Status

- **Dataset**: Boël et al. (2016), *"Codon influence on protein expression in E. coli correlates with mRNA levels"*, *Nature* 529(7586):358–363 (`doi:10.1038/nature16509`), Supplementary Data `41586_2016_BFnature16509_MOESM292_ESM.xlsx` (`E6348.csv`: 6,348 *E. coli* expression constructs with experimental expression score $E \in \{0, 1, 2, 3, 4, 5\}$). See [data/README.md](data/README.md) for full schema and provenance notes.
- **Leakage Control**: Cleaned via `ml/train_model.py` (6,348 kept, 0 dropped) and split using `GroupShuffleSplit(test_size=0.2)` grouped by unique `protein_sequence` (`group_id`), yielding 5,078 training constructs and 1,270 held-out test constructs with zero protein overlap.
- **Features**: 81 features (`basic`, `gc`, `usage`, `host`, `codon_frequency`, and 48-nt 5' `rna` features via `rna_window=48`).
- **Measured Performance (Boël et al., 2016 held-out split)**:
  - `RandomForestRegressor` (selected by 5-fold grouped CV, `cv_rmse = 1.897`): **MAE = 1.678, RMSE = 1.923, R² = 0.1096**
  - `GradientBoostingRegressor` (`cv_rmse = 1.900`): MAE = 1.682, RMSE = 1.941, R² = 0.0931
  - `HistGradientBoostingRegressor` (`cv_rmse = 1.906`): MAE = 1.664, RMSE = 1.945, R² = 0.0892
  - `DummyRegressor` (mean baseline): MAE = 1.807, RMSE = 2.039, R² = -0.0010
- **Validation Status**: **Biological validation is incomplete.** The modest $R^2 \approx 0.11$ reflects real cross-gene expression variance across 6,348 distinct proteins and has not been wet-lab tested on newly optimized constructs. Predictions outside the training feature domain or trained host (*E. coli K-12*) are flagged by `ml/model_validator.py` and excluded from ranking by default (`ml_usable=False`).

---

## 6. Installation, Execution & Testing

### Quick Launcher (`./run.sh`)
Run any workflow directly from the repository root (`MOCOUDPSGD/`):

```bash
./run.sh setup      # Create/verify .venv and install requirements.txt
./run.sh test       # Run the full pytest suite
./run.sh demo       # Run end-to-end optimization on MKTAYIAKQR and export CSV/FASTA/JSON
./run.sh benchmark  # Run Greedy vs Exhaustive vs DP benchmark and save results/benchmark_results.csv
./run.sh train      # Download/prepare Boël (2016) dataset (if empty) and train ML model
./run.sh            # Launch the Streamlit web application (default)
```

### Manual Commands

#### Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import RNA; print(RNA.__version__)"
```

#### Prepare Dataset & Train ML Model (Optional; pre-trained locally if present)
```bash
python -m ml.prepare_dataset
python -m ml.train_model --use-rna --rna-window 48
```

#### Run Tests
```bash
python -m pytest -rs -q
```

#### Run Demo Pipeline, Export FASTA/CSV & Generate Benchmarks
```bash
python -c "
from pathlib import Path
from services.pipeline import run_pipeline, PipelineSettings
from services.exporter import export_all
from services.benchmark import run_benchmark, export_benchmark_csv

res = run_pipeline('MKTAYIAKQR', 'Escherichia coli K-12', PipelineSettings(record_id='demo_MKTAYIAKQR'))
export_all(res.candidates, Path('results'), basename='demo_MKTAYIAKQR', host=res.host, genetic_code_table=res.genetic_code_table)
bm = run_benchmark()
export_benchmark_csv(bm)
print('Candidates:', len(res.candidates), 'Front:', len(res.pareto_front))
"
```

#### Launch Streamlit Application
```bash
streamlit run app.py
```

---

## 7. Limitations

See [LIMITATIONS.md](LIMITATIONS.md) for the full scientific and technical disclosure. Key points:

1. **In-silico design only**: No wet-lab expression assays have been performed on generated candidates; sequences are never claimed to be experimentally validated.
2. **Bounded approximate search on long proteins**: `Balanced` and `Fast` presets cap DP archives and prefix states; results are explicitly flagged approximate when truncated, while `Exact` is limited to `<= 25` aa.
3. **ML applicability**: The trained ML model supports *Escherichia coli* K-12 only (`57–940` codons / `171–2820` nt training domain, held-out $R^2 \approx 0.11$); short peptides (`MKTAYIAKQR`) and *S. cerevisiae* are flagged out-of-domain and skipped before execution (`check_ml_applicability()`).
4. **Nested RNA folding only**: ViennaRNA `RNA.fold` evaluates thermodynamic nested MFE over `(five_prime_leader + coding[0:five_prime_nt])` and coding RNA without pseudoknots or co-transcriptional kinetics.
