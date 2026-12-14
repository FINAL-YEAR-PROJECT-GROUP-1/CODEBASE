# Data files

All four files are plain UTF-8 CSV with a header row. Lines starting with `#` are ignored. Column names are matched case-insensitively and surrounding spaces are trimmed. Row numbers in error messages count data rows from 1.

Validation lives in `core/csv_schemas.py` (`validate_csv`, `validate_data_dir`); the rules below are what it enforces. Errors make a file invalid; warnings do not.

## `codon_usage.csv`
Codon usage per host organism.

| Column | Type | Required | Rule |
|---|---|---|---|
| `host` | text | yes | Non-empty; matched case-insensitively |
| `amino_acid` | text | yes | One character; `*` for stop; must match the codon under the genetic code |
| `codon` | text | yes | Three of `ACGT` (`U` is converted to `T`); valid for the genetic code |
| `usage_frequency` | number | yes | Finite and `>= 0`; any scale (per-thousand, counts, fractions) |

Rules: no duplicate `(host, codon)`. Warnings for codons missing from a host, and for an amino acid whose codons are all zero. Frequencies are normalised per amino acid on load, and zero frequencies are floored by a small epsilon in log-scores.

**Bundled data.** The `Escherichia coli K-12` rows in `data/codon_usage.csv` are the per-thousand frequencies from the Kazusa Codon Usage Database table for *E. coli* W3110 (a K-12 derivative; 4,332 CDS, 1,372,057 codons, species id 316407), copied programmatically from https://www.kazusa.or.jp/codon/ on 2026-11-26. Cite the database when you publish.

An additional host table `data/hosts/saccharomyces_cerevisiae.csv` contains the per-thousand frequencies from the Kazusa Codon Usage Database for *Saccharomyces cerevisiae* (14,411 CDS, 6,534,504 codons, species id 4932), copied programmatically from https://www.kazusa.or.jp/codon/ on 2026-12-14. Keeping extra hosts in `data/hosts/` preserves the single-host schema of `data/codon_usage.csv` while enabling multi-host optimization via `load_project_hosts`.

## `undesirable_motifs.csv`
Sequences the optimizer must not produce.

| Column | Type | Required | Rule |
|---|---|---|---|
| `motif` | text | yes | Non-empty, `ACGT` only (`U` converted) |
| `name` | text | no | Label |
| `category` | text | no | Used for UI presets |
| `both_strands` | boolean | no | `true/false/1/0/yes/no/t/f/y/n`; if true the reverse complement is forbidden too |

Warnings for duplicate motifs or names and for single-nucleotide motifs.

## `input_sequences.csv`
Proteins to optimise (inputs, not training labels).

| Column | Type | Required | Rule |
|---|---|---|---|
| `id` | text | yes | Non-empty, unique |
| `protein_sequence` | text | yes | Passes `core/validator.py`: standard amino acids, optional terminal `*`, no internal stop |
| `host` | text | no | Must exist in `codon_usage.csv` to be optimised |
| `genetic_code_table` | integer | no | Valid NCBI table id; default 1 |
| `description` | text | no | Free text |

## `ml_training_data.csv`
Measured data for training the ML scorer. **No expression values are invented.**

Populated locally via `python -m ml.prepare_dataset` from the published experimental dataset of Boël et al. (2016), *"Codon influence on protein expression in E. coli correlates with mRNA levels"*, *Nature* 529(7586):358–363 (`doi:10.1038/nature16509`, Supplementary Data `41586_2016_BFnature16509_MOESM292_ESM.xlsx`, sheet `E6348.csv`, 6,348 *E. coli* expression constructs scored $E \in \{0,\dots,5\}$). Note: because the supplementary Excel file is copyright Springer Nature Limited, the 9.3 MB CSV and 45 MB `.joblib` model binary can be regenerated locally with `ml/prepare_dataset.py` and `ml/train_model.py`.

| Column | Type | Required | Rule |
|---|---|---|---|
| `sequence_id` | text | yes | Non-empty, unique |
| `group_id` | text | yes | Rows sharing it (e.g. same protein) stay on one side of the train/test split |
| `host` | text | yes | Non-empty |
| `dna_sequence` | text | yes | `ACGT` only, length a multiple of 3 |
| `protein_sequence` | text | yes | Valid protein; `dna_sequence` must translate to it exactly |
| `target_value` | number | yes | Finite |
| `target_semantics` | text | yes | `measured_expression` or `sequence_quality` |
| `source` | text | yes | Provenance of the measurement |
| `reference` | text | no | Citation, accession or DOI |
| `genetic_code_table` | integer | no | Valid NCBI table id; default 1 |

Warning when fewer than two distinct `group_id` values exist (a grouped split is impossible).

## Where real data must come from
- **Codon usage:** a published codon usage database (e.g. Kazusa) or counts from your host's annotated coding sequences (NCBI RefSeq/GenBank).
- **Motifs:** restriction enzyme databases such as REBASE, your cloning/synthesis vendor's constraints, and the literature.
- **Proteins:** UniProt, NCBI Protein, or your own constructs.
- **ML training data:** real measurements from your experiments or published datasets, with `source` and `reference` filled in. Do not use generated or estimated values; synthetic data belongs only in `tests/`.
