# Limitations & Scientific Scope of MOCOUDPSGD v2.0

This document states the exact algorithmic, biophysical, machine-learning, and runtime limitations of **MOCOUDPSGD v2.0** so computational predictions are never confused with experimentally proven biological performance.

---

## 1. Bounded vs. Exact Optimization Search

- Only the **`Exact`** preset (`archive_limit=None`, `five_prime_prefix_limit=None`, `pool_limit=10000`) is guaranteed to retain the full non-dominated Pareto front across feasible DP states, and only for short sequences (`<= 25 aa` coding limit before safe fallback).
- For **`Balanced`** (`archive_limit=50`, `five_prime_prefix_limit=2000`, `pool_limit=200`) and **`Fast`** (`archive_limit=15`, `five_prime_prefix_limit=400`, `pool_limit=60`), search is bounded. Any discarded non-dominated record or pool truncation triggers an explicit approximation flag and warning, and bounded results are **never** labeled `Exact`.
- Exhaustive verification against brute-force enumeration is only computationally feasible on short constructs (typically `6–10` aa, e.g., `MKTAYI`, `MKTAYIAK`, `MKTAYIAKQR`).

## 2. Pareto-Front Limitations

- A non-dominated (Pareto rank 0) candidate only guarantees that no *other retained candidate in the pool* outperforms it simultaneously on every active objective (`usage_suitability`, `gc_suitability`, `five_prime_mfe`, optional `log_score_host2`, optional `rna_suitability`, optional `ml_score`).
- Dynamic programming optimizes additive log-codon-frequency (`log_score`), rare-codon count, optional second-host `log_score_host2`, and 5' opening MFE (`five_prime_mfe`); **full-length MFE** and **ML expression scores** are nonlinear whole-sequence properties computed only after sequence reconstruction and cannot be embedded inside DP transitions without breaking optimal substructure.
- Choosing a single sequence from the Pareto front requires domain judgement or user-specified weights (`weighted_score` is min-max normalized relative to the current pool only).

## 3. 5' mRNA Secondary-Structure Folding Assumptions

- In-DP 5' folding calls ViennaRNA (`RNA.fold`) at thermodynamic MFE ($37\,^\circ\text{C}$, Turner nearest-neighbor parameters) on the opening `five_prime_nt` coding nucleotides (default `30` nt) plus any user-supplied `five_prime_leader`.
- It does **not** model co-transcriptional folding kinetics, magnesium/salt concentration differences from standard assumptions, RNA-binding proteins, ribosomal footprint dynamics, or trans-acting small RNAs.
- Maximizing `five_prime_mfe` (bringing MFE closer to `0.0` kcal/mol) reduces predicted 5' hairpin stability around the translation start region, which is a statistical correlate in bacteria (e.g., Kudla et al., 2009; Boël et al., 2016) rather than a deterministic guarantee of high initiation rate.

## 4. Upstream 5' Leader Sequence (`five_prime_leader`) Assumptions

- When provided (`A/C/G/T` only, up to `60` nt), `five_prime_leader` is prepended directly upstream of coding position 1, and ViennaRNA folds `(five_prime_leader + coding[0:five_prime_nt])` transcribed to RNA (`U`).
- Full-length candidate MFE (`rna_mfe`) and dot-bracket `rna_structure` still summarize the coding sequence itself so exported coding RNA metrics remain comparable across leader experiments.
- The optimizer does **not** design or mutate the leader sequence, nor does it predict promoter strength, transcription factor binding, or Shine-Dalgarno spacer thermodynamics independently of local MFE folding.

## 5. ML Model Metrics & Limitations

- Current saved Random Forest regressor (`models/codon_ml_model.joblib`, trained with leakage-free `GroupShuffleSplit` on `data/ml_training_data.csv`, 6,348 E6348 *E. coli* constructs from Boël et al., 2016, Nature 529:358–363) achieves held-out metrics:
  - **MAE:** `1.6781`
  - **RMSE:** `1.9234`
  - **Held-out R²:** `0.1096` (5-fold grouped CV RMSE: `1.8929`)
  - **Mean baseline:** MAE `1.8256`, RMSE `2.0383`
- An $R^2 \approx 0.11$ shows that codon and coarse sequence features alone explain only a modest fraction of experimental *E. coli* expression variance; experimental noise, promoter/vector effects, protein toxicity, solubility, and post-translational degradation are not captured.
- ML **never** selects codons during DP and **never** overrides any biological hard constraint (translation identity, stop-codon policy, GC bounds/windows, forbidden motifs).

## 6. ML Training Domain

- The trained Random Forest model supports **`Escherichia coli K-12` only** and was trained strictly within the empirical coding length range **`57–940` codons (`171–2,820` nt)** observed in Boël et al. (2016).
- Predictions for unsupported hosts (e.g., *Saccharomyces cerevisiae*) are skipped cleanly.
- Predictions outside `[57, 940]` amino acids (including short demo peptides like 10-aa `MKTAYIAKQR`) are flagged `out_of_domain` (`ml_usable=False`) and excluded from ranking unless explicitly overridden by the user (`allow_out_of_domain=True`).

## 7. Supported Host Organisms

- Currently shipped verified codon-usage tables cover two hosts:
  1. `Escherichia coli K-12` (`data/codon_usage.csv`, 64 codons)
  2. `Saccharomyces cerevisiae` (`data/hosts/saccharomyces_cerevisiae.csv`, 64 codons)
- Codon tables use static whole-genome / reference relative frequencies; condition-specific tRNA pool shifts, rare tRNA starvation, and tissue-specific codon preferences are not modeled.

## 8. Absence of Wet-Lab Experimental Validation

- **No candidate sequence generated by MOCOUDPSGD has been synthesized or assayed in wet-lab experiments.**
- `biological_validation_complete` is explicitly `false` in `models/model_metadata.json`, run history JSONs, and the UI (`ML Status` and `Dashboard`). All computational metrics (`usage_suitability`, `CAI`, `five_prime_mfe`, `rna_mfe`, `ml_score`) are purely in-silico scores.

## 9. Runtime & Length Limits

- Default maximum protein length is guarded at **1,500 amino acids** (configurable via `max_protein_length`) and Streamlit file uploads at **1 MB** (`MAX_UPLOAD_BYTES`) to prevent unbounded memory/CPU usage.
- ViennaRNA full-sequence folding scales super-linearly with length (`~O(N^2.2–N^2.5)`), dominating runtime on long constructs (e.g., 238-aa GFP x 200 candidates = `59.788 s` serial vs `11.347 s` parallel vs `1.987 s` with `rna_top_n=30` on an Apple Silicon dev host).
- All pre-run runtime estimates in the UI are approximate, machine-dependent projections — never guaranteed wall-clock bounds.

## 10. Unsupported Biological Assumptions

- Assumes monocistronic ORFs without programmed ribosomal frameshifting, selenocysteine/pyrrolysine recoding beyond standard NCBI genetic tables, internal ribosome entry sites, splice sites, mRNA subcellular localization tags, or cotranslational folding pause signatures outside simple codon frequency/rare-codon counts.
- Does not model GC asymmetry/CpG methylation or innate immune motifs unless explicitly added as custom forbidden DNA motifs.
