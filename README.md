# MOCOUDPSGD v2.0

**Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning for Synthetic Gene Design.**

MOCOUDPSGD designs synonymous DNA sequences for a target protein and host organism using exact/bounded multi-objective dynamic programming (DP), Aho-Corasick forbidden-motif filtering, global and sliding-window GC constraints, ViennaRNA secondary-structure evaluation (including an in-DP 5' mRNA folding objective), optional Random Forest expression scoring, run history persistence, benchmarking, and an interactive Streamlit + Plotly web interface.

---

## 1. Architecture & Repository Layout

| Path | Purpose | Status |
|---|---|---|
| `app.py` | 8-section Streamlit + Plotly UI (presentation layer only; delegates to `services/pipeline.py` and services). | Implemented & tested |
| `core/validator.py` | Sequence normalization, FASTA parsing, NCBI genetic code & amino acid validation, stop-codon policies. | Implemented & tested |
| `core/codon_mapper.py` | Biopython-backed genetic code lookups, synonymous codons, DNA/RNA conversion, translation verification. | Implemented & tested |
| `core/codon_usage.py` | Host codon-usage loading (`load_codon_usage`, `load_all_hosts`, `load_project_hosts`), log scoring, CAI, usage suitability. | Implemented & tested |
| `core/gc_analyzer.py` | Global GC%, exact `GCConstraint` feasibility pruning (`[Gc, Gc + 3r]`), sliding-window GC checks. | Implemented & tested |
| `core/motif_detector.py` | Aho-Corasick DFA over ACGT for O(1)/nt prohibited motif rejection (including optional reverse complement). | Implemented & tested |
| `core/pareto_optimizer.py` | Strict Pareto dominance, non-dominated sorting, NSGA-II crowding distance, bounded `ParetoArchive` / `ArchiveMap`. | Implemented & tested |
| `core/backtracking.py` | O(1)-per-record `ParetoRecord` predecessor pointers and DNA reconstruction (`reconstruct_dna`). | Implemented & tested |
| `core/dp_optimizer.py` | Multi-objective DP (`StateKey(i, g, q, m, five_prime_prefix)`) optimizing codon usage, rare codons, and 5' mRNA MFE. | Implemented & tested |
| `core/candidate_manager.py` | Deduplication, crowding-distance pool management, diversity filtering (`codon_distance`). | Implemented & tested |
| `core/sequence_evaluator.py` | Independent post-DP hard-constraint & translation verification (hard constraints never overridden by ML). | Implemented & tested |
| `core/csv_schemas.py` | Schema definitions and validation for all project CSVs. | Implemented & tested |
| `services/pipeline.py` | Unified end-to-end `run_pipeline(protein, host, settings)` orchestrating every stage and timing. | Implemented & tested |
| `services/rna_structure.py` | ViennaRNA (`RNA.fold`) wrapper: DNA→RNA transcription, MFE, MFE/nt, dot-bracket, 5' MFE & paired fraction, ensemble metrics. | Implemented & tested |
| `services/ranking.py` | Final Pareto ranking, optional weighted preference ordering, diversity filtering, approximation disclosure. | Implemented & tested |
| `services/exporter.py` | Full-precision CSV export (with formula-injection neutralization), validated FASTA export, display formatting. | Implemented & tested |
| `services/history.py` | JSON run history persistence under `results/` with versions, settings, search stats, candidates, and run comparison. | Implemented & tested |
| `services/benchmark.py` | Greedy vs Exhaustive vs DP benchmark (runtime, `tracemalloc` peak memory, states explored/pruned, exactness check, Plotly charts). | Implemented & tested |
| `ml/feature_extractor.py` | Shared train/inference feature pipeline (basic, GC/GC3, usage, host one-hot, 64 codon frequencies, optional RNA & codon-pair). | Implemented & tested |
| `ml/prepare_dataset.py` | Downloads/validates Boël et al. (2016) `E6348` *E. coli* expression data into `data/ml_training_data.csv`. | Implemented |
| `ml/train_model.py` | Grouped, leakage-free CV & hold-out training (`RandomForestRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`). | Implemented & tested |
| `ml/model_validator.py` | SHA-256 verified model loading, feature schema matching, training-domain checks. | Implemented & tested |
| `ml/ml_scorer.py` | Post-DP sequence scoring with Random Forest tree-disagreement confidence (`ml_std`, `ml_confidence`) & graceful degradation. | Implemented & tested |
| `data/` | *E. coli* K-12 table (`codon_usage.csv`), *S. cerevisiae* (`hosts/saccharomyces_cerevisiae.csv`), motifs, sample inputs, ML dataset. | Populated locally |
| `models/` | Trained model (`codon_ml_model.joblib`, gitignored due to 45 MB size) and `model_metadata.json`. | Trained locally |
| `results/` | Reproducible run JSONs, demo CSV/FASTA exports, and `benchmark_results.csv`. | Populated on run |
| `tests/` | Pytest suite (`682 passed, 5 skipped` when real ML data/model are present). | Verified |

---

## 2. Multi-Objective Algorithm & 5' mRNA Structure Objective

MOCOUDPSGD models codon design as a staged dynamic program over amino acid positions $i = 0, \dots, n-1$:

- **State Key**: `StateKey(position, gc_count, window_context, motif_state, five_prime_prefix)`
  - Before the opening ~30 nt region is complete ($i < k^* = \min(n, \lceil \text{five\_prime\_nt}/3 \rceil)$), `five_prime_prefix` keeps distinct prefixes separated so partial sequences are **never** merged or pruned based on an incomplete 5' structure.
  - At position $k^*$, ViennaRNA folds the opening `five_prime_nt` (default 30 nt) mRNA prefix once to compute `five_prime_mfe` (kcal/mol), resets `five_prime_prefix = ""`, and carries `five_prime_mfe` forward unchanged for $i > k^*$.
- **Conflicting Objectives (all maximized inside DP archives)**:
  1. `log_score`: $\sum \log(\max(f_{\text{codon}}, \epsilon))$ — favors frequent host codons (which in *E. coli* are often GC-rich at wobble positions).
  2. `-rare_codons`: negated count of codons with relative adaptiveness $w < 0.2$.
  3. `five_prime_mfe`: MFE (kcal/mol) of the opening ~30 nt mRNA. Because MFE $\le 0$, higher values (closer to `0.0` kcal/mol) mean weaker 5' secondary structure and better translation initiation accessibility (Kudla et al., 2009; Boël et al., 2016). This genuinely competes with `log_score`, producing a multi-point Pareto front of real trade-offs.
- **Exact vs Approximate Reporting**: When `archive_limit=None` (and `five_prime_prefix_limit` is disabled), DP matches exhaustive enumeration exactly on short proteins. When `archive_limit` or `five_prime_prefix_limit` caps per-layer/per-state storage, `DPResult.approximate` and `RankingResult.notes` explicitly flag the result as approximate.
- **Hard Constraints Never Overridden**: Translation equivalence, stop-codon policy, global GC range, sliding-window GC, prohibited motifs, and allowed codons are re-verified from scratch on every candidate before ranking. ML predictions can never rescue a candidate that fails a hard constraint.

---

## 3. ML Dataset Provenance & Honest Validation Status

- **Dataset**: Boël et al. (2016), *"Codon influence on protein expression in E. coli correlates with mRNA levels"*, *Nature* 529(7586):358–363 (`doi:10.1038/nature16509`), Supplementary Data `MOESM292_ESM.xlsx` (`E6348.csv`: 6,348 *E. coli* expression constructs with experimental expression score $E \in \{0, 1, 2, 3, 4, 5\}$).
- **Leakage Control**: Cleaned via `ml/train_model.py` (6,348 kept, 0 dropped) and split using `GroupShuffleSplit(test_size=0.2)` grouped by unique `protein_sequence` (`group_id`), yielding 5,078 training constructs and 1,270 held-out test constructs with zero protein overlap.
- **Features**: 81 features (`basic`, `gc`, `usage`, `host`, `codon_frequency`, and 48-nt 5' `rna` features via `rna_window=48`).
- **Measured Performance (Boël et al., 2016 held-out split)**:
  - `RandomForestRegressor` (selected by 5-fold grouped CV, `cv_rmse = 1.897`): **MAE = 1.678, RMSE = 1.923, R² = 0.1096**
  - `GradientBoostingRegressor` (`cv_rmse = 1.900`): MAE = 1.682, RMSE = 1.941, R² = 0.0931
  - `HistGradientBoostingRegressor` (`cv_rmse = 1.906`): MAE = 1.664, RMSE = 1.945, R² = 0.0892
  - `DummyRegressor` (mean baseline): MAE = 1.807, RMSE = 2.039, R² = -0.0010
- **Validation Status**: **Biological validation is incomplete.** The modest $R^2 \approx 0.11$ reflects genuine across-gene expression variance across 6,348 distinct proteins and has not been wet-lab tested on newly optimized constructs. Predictions outside the training feature domain or trained host (*E. coli K-12*) are flagged by `ml/model_validator.py` and excluded from ranking by default (`ml_usable=False`).

---

## 4. Installation, Execution & Testing

### Quick Launcher (`./run.sh`)
Use the bundled launcher script from the repository root:
```bash
./run.sh setup      # Create/verify .venv and install dependencies
./run.sh test       # Run the full pytest suite
./run.sh demo       # Run end-to-end optimization on MKTAYIAKQR and export CSV/FASTA
./run.sh benchmark  # Run Greedy vs Exhaustive vs DP benchmark and save results/benchmark_results.csv
./run.sh            # Launch the Streamlit web UI
```

### Manual Commands

### Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
Verify ViennaRNA:
```bash
python -c "import RNA; print(RNA.__version__)"
```

### Prepare Dataset & Train ML Model (Optional; already trained locally if present)
```bash
python -m ml.prepare_dataset
python -m ml.train_model --use-rna --rna-window 48
```

### Run Tests
```bash
python -m pytest -rs -q
```

### Run Demo Pipeline, Export FASTA/CSV & Generate Benchmarks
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

### Launch Streamlit Application
```bash
streamlit run app.py
```

---

## 5. Limitations

1. **In-silico design only**: No wet-lab expression measurements have been performed on generated candidates; sequences are not claimed to be "proven" to express better.
2. **Bounded approximate search on long proteins**: `archive_limit` and `five_prime_prefix_limit` bound memory/runtime for long proteins, making the returned front approximate relative to the full exponential sequence space.
3. **ML applicability**: The trained ML model supports *Escherichia coli K-12* only (`171–3000` nt training range); short peptides (e.g., `MKTAYIAKQR`, 30 nt) and *S. cerevisiae* are flagged out-of-domain, and biological validation remains incomplete.
4. **No RNA pseudoknot folding**: ViennaRNA `RNA.fold` computes standard nested MFE secondary structures.
