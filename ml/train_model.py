"""Training pipeline for the ML scorer.

Input: `data/ml_training_data.csv` (columns and rules: data/README.md) and `data/codon_usage.csv`. Only real,
labelled measurements are used. Nothing is generated, imputed into labels or simulated: if the file has no
rows the pipeline reports that and trains nothing, so biological validation remains incomplete.

Cleaning rules (applied in this order; a row is removed for the first rule it breaks; the report counts each)
    missing_value          a required column is empty
    invalid_target         target_value is not a finite number
    invalid_semantics      target_semantics is not measured_expression or sequence_quality
    genetic_code_mismatch  the row's genetic_code_table differs from the one configured for training
    invalid_dna            empty, not A/C/G/T, length not a multiple of 3, or an internal stop codon
    invalid_protein        protein_sequence has invalid amino acids
    translation_mismatch   dna_sequence does not translate to protein_sequence (a terminal stop codon on the
                           DNA is accepted when the protein omits '*')
    unsupported_host       the host has no entry in the codon usage table
    other_semantics        only when target_semantics is chosen: rows with a different semantics
    duplicate_sequence_id  a repeated sequence_id (the first is kept)
    duplicate_record       the same (host, DNA) with the same target (the first is kept)
    conflicting_labels     the same (host, DNA) with different targets: ambiguous, all removed
                           (conflict_policy="mean" averages them instead)
One model has one target, so mixed target semantics must be resolved by choosing one.

Leakage control: the split is grouped by `group_id` (GroupShuffleSplit), so no group is in both train and
test, and exact duplicates are removed beforehand. Model choice uses grouped cross-validation on the training
split only; the held-out test split is used once, for reporting MAE, RMSE and R-squared. Missing feature values
are filled with medians learned from the training split inside the saved pipeline.

Random Forest is always trained. Gradient Boosting and HistGradientBoosting are compared only when the
training split has at least `comparison_min_records` rows, since they are unreliable on tiny datasets.
`random_state` seeds splitting and models only; it never produces data.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np
import pandas as pd

from core.codon_mapper import split_codons, stop_codons, to_dna, translate
from core.codon_usage import load_all_hosts
from core.csv_schemas import SCHEMAS, TARGET_SEMANTICS
from core.validator import validate_protein
from ml import model_validator as mv
from ml.feature_extractor import DEFAULT_GROUPS, FeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ml_training_data.csv"
DEFAULT_USAGE_PATH = PROJECT_ROOT / "data" / "codon_usage.csv"
REQUIRED_COLUMNS = SCHEMAS["ml_training_data"].required_names
SMALL_DATASET = 200  # below this the report adds a caution; not a hard limit

REASONS = (
    "missing_value", "invalid_target", "invalid_semantics", "genetic_code_mismatch", "invalid_dna",
    "invalid_protein", "translation_mismatch", "unsupported_host", "other_semantics", "duplicate_sequence_id",
    "duplicate_record", "conflicting_labels",
)
MODEL_NAMES = ("RandomForestRegressor", "GradientBoostingRegressor", "HistGradientBoostingRegressor")

NO_VALIDATION = (
    "Biological validation is incomplete: the metrics are a held-out estimate on the supplied dataset only and "
    "do not show that predictions hold for new constructs, hosts or experiments."
)


class TrainingDataError(ValueError):
    """The training file is missing or unusable (not merely empty)."""


# ---------------------------------------------------------------- cleaning

@dataclass
class CleaningReport:
    n_raw: int = 0
    n_kept: int = 0
    removed: dict[str, int] = field(default_factory=dict)
    examples: dict[str, list[str]] = field(default_factory=dict)  # a few sequence_ids per reason
    notes: list[str] = field(default_factory=list)

    def remove(self, reason: str, ident: str) -> None:
        self.removed[reason] = self.removed.get(reason, 0) + 1
        shown = self.examples.setdefault(reason, [])
        if len(shown) < 3:
            shown.append(ident)

    @property
    def n_removed(self) -> int:
        return sum(self.removed.values())

    def to_dict(self) -> dict:
        return {"n_raw": self.n_raw, "n_kept": self.n_kept, "removed": dict(self.removed), "notes": list(self.notes)}


def _row_problem(row: dict, hosts: Mapping[str, str], table_id: int, stops: frozenset[str]) -> Optional[str]:
    if any(row[c] == "" for c in REQUIRED_COLUMNS):
        return "missing_value"
    try:
        if not math.isfinite(float(row["target_value"])):
            return "invalid_target"
    except ValueError:
        return "invalid_target"
    if row["target_semantics"] not in TARGET_SEMANTICS:
        return "invalid_semantics"
    code = row.get("genetic_code_table", "")
    if code:
        try:
            if int(code) != table_id:
                return "genetic_code_mismatch"
        except ValueError:
            return "genetic_code_mismatch"
    try:
        codons = split_codons(row["dna_sequence"])
        dna = to_dna(row["dna_sequence"])
    except ValueError:
        return "invalid_dna"
    if not codons or any(c in stops for c in codons[:-1]):
        return "invalid_dna"
    prot = validate_protein(row["protein_sequence"], table_id)
    if prot.errors:
        return "invalid_protein"
    translated = translate(dna, table_id)
    if translated not in (prot.protein, prot.protein + "*"):
        return "translation_mismatch"
    if row["host"].strip().lower() not in hosts:
        return "unsupported_host"
    return None


def _check_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise TrainingDataError(f"training data is missing required column(s): {missing}")
    return df


def clean_training_data(
    df: pd.DataFrame,
    hosts: Mapping[str, str],
    table_id: int = 1,
    target_semantics: Optional[str] = None,
    conflict_policy: str = "drop",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the documented rules. `hosts` maps lower-case host name to its canonical name."""
    if conflict_policy not in ("drop", "mean"):
        raise ValueError("conflict_policy must be 'drop' or 'mean'")
    if target_semantics is not None and target_semantics not in TARGET_SEMANTICS:
        raise ValueError(f"target_semantics must be one of {list(TARGET_SEMANTICS)}")
    df = _check_columns(df).fillna("").astype(str).apply(lambda c: c.str.strip())
    report = CleaningReport(n_raw=len(df))
    stops = frozenset(stop_codons(table_id))

    rows = []
    for n, row in enumerate(df.to_dict("records"), 1):
        ident = row["sequence_id"] or f"row {n}"
        reason = _row_problem(row, hosts, table_id, stops)
        if reason:
            report.remove(reason, ident)
            continue
        row["dna_sequence"] = to_dna(row["dna_sequence"])
        row["protein_sequence"] = validate_protein(row["protein_sequence"], table_id).protein
        row["host"] = hosts[row["host"].lower()]
        row["target_value"] = float(row["target_value"])
        rows.append(row)

    present = sorted({r["target_semantics"] for r in rows})
    if target_semantics is None:
        if len(present) > 1:
            raise TrainingDataError(
                f"the data mixes target semantics {present}; choose one with target_semantics=..."
            )
    else:
        kept = []
        for r in rows:
            if r["target_semantics"] == target_semantics:
                kept.append(r)
            else:
                report.remove("other_semantics", r["sequence_id"])
        rows = kept

    seen_ids: set[str] = set()
    unique = []
    for r in rows:
        if r["sequence_id"] in seen_ids:
            report.remove("duplicate_sequence_id", r["sequence_id"])
        else:
            seen_ids.add(r["sequence_id"])
            unique.append(r)

    by_sequence: dict[tuple[str, str], list[dict]] = {}
    for r in unique:
        by_sequence.setdefault((r["host"], r["dna_sequence"]), []).append(r)
    final = []
    averaged = 0
    for group in by_sequence.values():
        first = group[0]
        if len(group) == 1:
            final.append(first)
            continue
        targets = [g["target_value"] for g in group]
        if all(math.isclose(t, targets[0], rel_tol=1e-9, abs_tol=1e-12) for t in targets):
            for g in group[1:]:
                report.remove("duplicate_record", g["sequence_id"])
            final.append(first)
        elif conflict_policy == "mean":
            first = dict(first, target_value=sum(targets) / len(targets))
            for g in group[1:]:
                report.remove("duplicate_record", g["sequence_id"])
            final.append(first)
            averaged += 1
        else:
            for g in group:
                report.remove("conflicting_labels", g["sequence_id"])
    if averaged:
        report.notes.append(f"{averaged} sequence(s) with differing replicate targets were averaged")

    columns = list(REQUIRED_COLUMNS) + [c for c in ("reference", "genetic_code_table") if c in df.columns]
    cleaned = pd.DataFrame(final, columns=columns).reset_index(drop=True)
    report.n_kept = len(cleaned)
    return cleaned, report


# ---------------------------------------------------------------- models and metrics

def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and R-squared. R-squared is NaN with fewer than two samples or a constant target."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.ptp(y_true) > 0 else float("nan")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": math.sqrt(float(mean_squared_error(y_true, y_pred))),
        "r2": r2,
    }


def candidate_models(
    random_state: int, rf_estimators: int = 300, boosting_iterations: int = 200
) -> dict[str, Callable[[], object]]:
    """Factories for the compared models; each is a pipeline with a training-fitted median imputer."""
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    def pipe(regressor):
        return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", regressor)])

    return {
        "RandomForestRegressor": lambda: pipe(
            RandomForestRegressor(n_estimators=rf_estimators, random_state=random_state)),
        "GradientBoostingRegressor": lambda: pipe(GradientBoostingRegressor(
            n_estimators=boosting_iterations, learning_rate=0.05, max_depth=3, random_state=random_state)),
        "HistGradientBoostingRegressor": lambda: pipe(HistGradientBoostingRegressor(
            max_iter=boosting_iterations, learning_rate=0.05, random_state=random_state)),
    }


# ---------------------------------------------------------------- orchestration

@dataclass(frozen=True)
class TrainingSettings:
    data_path: Optional[Path] = None
    codon_usage_path: Optional[Path] = None
    models_dir: Optional[Path] = None
    genetic_code_table: int = 1
    target_semantics: Optional[str] = None
    conflict_policy: str = "drop"
    higher_is_better: bool = True  # whether a larger target_value is better, for ranking
    test_size: float = 0.2
    random_state: int = 42
    min_records: int = 30  # fewer cleaned records than this: no model is trained
    min_groups: int = 10  # fewer distinct group_id values than this: no model is trained
    comparison_min_records: int = 50  # compare boosting models only with at least this many training rows
    cv_folds: int = 5
    use_rna: bool = False  # add ViennaRNA features (needs ViennaRNA at training AND inference)
    rna_window: Optional[int] = None  # optional 5' window (nt) for RNA features during training & inference
    rare_threshold: float = 0.2
    dataset_version: Optional[str] = None
    rf_estimators: int = 300  # trees in the Random Forest
    boosting_iterations: int = 200  # boosting stages for Gradient Boosting and HistGradientBoosting


@dataclass
class TrainingOutcome:
    status: str  # "trained", "insufficient_data" or "no_data"
    message: str
    cleaning: Optional[CleaningReport] = None
    metrics: dict = field(default_factory=dict)
    selected_model: Optional[str] = None
    model_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    notes: list[str] = field(default_factory=list)
    biological_validation_complete: bool = False  # never set to True by this pipeline

    @property
    def trained(self) -> bool:
        return self.status == "trained"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_params(params: dict) -> dict:
    return {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in params.items()}


def train(settings: Optional[TrainingSettings] = None) -> TrainingOutcome:
    """Run the whole pipeline. Writes model files only when a model was actually trained."""
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score

    s = settings or TrainingSettings()
    data_path = Path(s.data_path) if s.data_path else DEFAULT_DATA_PATH
    usage_path = Path(s.codon_usage_path) if s.codon_usage_path else DEFAULT_USAGE_PATH
    models_dir = Path(s.models_dir) if s.models_dir else mv.DEFAULT_MODELS_DIR
    if not data_path.is_file():
        raise TrainingDataError(f"training data not found: {data_path}")
    try:
        raw = pd.read_csv(data_path, dtype=str, keep_default_na=False, comment="#", skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise TrainingDataError(f"training data file is empty (no header row): {data_path}") from None
    raw = _check_columns(raw)
    if raw.empty:
        return TrainingOutcome(
            "no_data",
            f"No labelled training data in {data_path.name}: no model was trained and no model files were written. "
            + NO_VALIDATION,
            notes=[NO_VALIDATION],
        )

    tables = load_all_hosts(usage_path, table_id=s.genetic_code_table)
    cleaned, report = clean_training_data(
        raw, {h.lower(): h for h in tables}, s.genetic_code_table, s.target_semantics, s.conflict_policy
    )
    n_groups = cleaned["group_id"].nunique() if len(cleaned) else 0
    if report.n_kept < s.min_records or n_groups < s.min_groups:
        return TrainingOutcome(
            "insufficient_data",
            f"Only {report.n_kept} usable record(s) in {n_groups} group(s) remain after cleaning "
            f"({report.n_raw} read; need at least {s.min_records} records and {s.min_groups} groups). No model was "
            "trained. " + NO_VALIDATION,
            cleaning=report, notes=[NO_VALIDATION],
        )

    groups_used = DEFAULT_GROUPS + (("rna",) if s.use_rna else ())
    extractor = FeatureExtractor(
        tables, groups=groups_used, rare_threshold=s.rare_threshold, rna_window=s.rna_window
    )
    X = extractor.extract_frame(cleaned)
    y = cleaned["target_value"].to_numpy(dtype=float)
    groups = cleaned["group_id"].to_numpy()

    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=s.test_size, random_state=s.random_state).split(X, y, groups)
    )
    if set(groups[train_idx]) & set(groups[test_idx]):
        raise RuntimeError("group leakage between the train and test splits")
    train_dna = set(cleaned.loc[train_idx, "dna_sequence"])
    if train_dna & set(cleaned.loc[test_idx, "dna_sequence"]):
        raise RuntimeError("identical sequences in the train and test splits")
    X_tr, y_tr, g_tr = X.iloc[train_idx], y[train_idx], groups[train_idx]
    X_te, y_te = X.iloc[test_idx], y[test_idx]

    notes = [NO_VALIDATION]
    factories = candidate_models(s.random_state, s.rf_estimators, s.boosting_iterations)
    names = list(MODEL_NAMES) if len(train_idx) >= s.comparison_min_records else [MODEL_NAMES[0]]
    if len(names) == 1:
        notes.append(f"only Random Forest was trained: fewer than {s.comparison_min_records} training records "
                     "for a fair comparison with boosting models")

    folds = min(s.cv_folds, len(set(g_tr)))
    cv: dict[str, Optional[float]] = {n: None for n in names}
    if len(names) > 1 and folds >= 3:
        for n in names:
            scores = cross_val_score(factories[n](), X_tr, y_tr, groups=g_tr, cv=GroupKFold(n_splits=folds),
                                     scoring="neg_root_mean_squared_error")
            cv[n] = float(-scores.mean())
        selected_name = min(names, key=lambda n: (cv[n], names.index(n)))
    else:
        selected_name = names[0]
        if len(names) > 1:
            notes.append("too few training groups for cross-validated model selection; Random Forest was used")

    fitted, candidates = {}, {}
    for n in names:
        fitted[n] = factories[n]().fit(X_tr, y_tr)
        candidates[n] = {**regression_metrics(y_te, fitted[n].predict(X_te)), "cv_rmse": cv[n]}
    baseline = regression_metrics(y_te, DummyRegressor(strategy="mean").fit(X_tr, y_tr).predict(X_te))
    selected_metrics = {k: candidates[selected_name][k] for k in ("mae", "rmse", "r2")}
    if len(y_te) < 2:
        notes.append("the test split has fewer than two records: R-squared is undefined")

    sem = cleaned["target_semantics"].iloc[0]
    if sem == "sequence_quality":
        notes.append("the target is a sequence-quality measure, not measured expression")
    host_counts = cleaned.iloc[train_idx]["host"].value_counts().to_dict()
    if len(host_counts) == 1:
        notes.append(f"all training records are from one host ({next(iter(host_counts))}); the model does not "
                     "support other hosts")
    if report.n_kept < SMALL_DATASET:
        notes.append(f"small dataset ({report.n_kept} records): treat the metrics as rough estimates")

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sha = _file_sha256(data_path)
    model_path, metadata_path = models_dir / mv.MODEL_FILENAME, models_dir / mv.METADATA_FILENAME
    try:
        previous = mv.load_metadata(metadata_path)
    except mv.ModelError:
        previous = None

    import joblib
    import sklearn

    regressor = fitted[selected_name].named_steps["model"]
    finite = X_tr.replace([np.inf, -np.inf], np.nan)
    ranges = {c: [float(finite[c].min()), float(finite[c].max())] for c in finite.columns if finite[c].notna().any()}
    metadata = mv.ModelMetadata(
        metadata_version=mv.METADATA_VERSION,
        model_version=mv.next_model_version(previous),
        model_type=type(regressor).__name__,
        model_file=mv.MODEL_FILENAME,
        model_sha256="0" * 64,
        created_utc=created,
        dataset={
            "path": mv.to_project_relative_path(data_path, PROJECT_ROOT),
            "sha256": sha,
            "version": s.dataset_version or f"sha256-{sha[:12]}",
            "sources": sorted(set(cleaned["source"])),
            "references": sorted({r for r in cleaned.get("reference", pd.Series(dtype=str)) if r}),
            "n_records_raw": report.n_raw, "n_records_used": report.n_kept, "cleaning": report.to_dict(),
        },
        target={"name": "target_value", "semantics": sem, "higher_is_better": s.higher_is_better},
        features={"names": list(extractor.feature_names), "schema": extractor.schema.to_dict()},
        host_applicability={
            "hosts": {h: int(n) for h, n in host_counts.items()}, "genetic_code_table": s.genetic_code_table,
            "min_records_per_host": mv.DEFAULT_MIN_RECORDS_PER_HOST,
        },
        training_domain={"feature_ranges": ranges},
        training={
            "date": created, "random_state": s.random_state,
            "split": {"method": "GroupShuffleSplit by group_id", "test_size": s.test_size,
                      "n_train": len(train_idx), "n_test": len(test_idx),
                      "n_train_groups": int(len(set(g_tr))), "n_test_groups": int(len(set(groups[test_idx])))},
            "selection": {"method": "grouped cross-validation RMSE on the training split" if cv[selected_name] is not None
                          else "default (Random Forest)", "cv_folds": folds if cv[selected_name] is not None else None},
            "imputation": "median of the training split, inside the saved pipeline",
            "hyperparameters": _json_params(regressor.get_params()),
            "cleaning_rules": [r for r in REASONS],
        },
        metrics={"selected_model": selected_name, "selected": selected_metrics, "candidates": candidates,
                 "baseline_mean_predictor": baseline},
        validation={"scheme": "grouped hold-out split of the supplied dataset",
                    "biological_validation_complete": False, "notes": notes},
        library_versions={"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                          "joblib": joblib.__version__, "python": platform.python_version()},
    )
    mv.save_model(fitted[selected_name], metadata, model_path, metadata_path)
    return TrainingOutcome(
        "trained",
        f"Trained {selected_name} on {len(train_idx)} records ({len(test_idx)} held out): "
        f"MAE {selected_metrics['mae']:.4g}, RMSE {selected_metrics['rmse']:.4g}, R2 {selected_metrics['r2']:.4g}. "
        + NO_VALIDATION,
        cleaning=report, metrics={"selected": selected_metrics, "candidates": candidates, "baseline": baseline},
        selected_model=selected_name, model_path=model_path, metadata_path=metadata_path, notes=notes,
    )


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Train the codon ML scorer from real labelled data.")
    p.add_argument("--data", type=Path, default=None, help="training CSV (default: data/ml_training_data.csv)")
    p.add_argument("--codon-usage", type=Path, default=None, help="codon usage CSV (default: data/codon_usage.csv)")
    p.add_argument("--models-dir", type=Path, default=None, help="output folder (default: models/)")
    p.add_argument("--target-semantics", choices=TARGET_SEMANTICS, default=None)
    p.add_argument("--use-rna", action="store_true", help="include ViennaRNA features")
    p.add_argument("--rna-window", type=int, default=None, help="optional 5' window (nt) for RNA features")
    a = p.parse_args(argv)
    try:
        outcome = train(TrainingSettings(a.data, a.codon_usage, a.models_dir, target_semantics=a.target_semantics,
                                         use_rna=a.use_rna, rna_window=a.rna_window))
    except (TrainingDataError, FileNotFoundError, ValueError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 2
    print(outcome.message)
    if outcome.cleaning:
        print(f"Cleaning: {outcome.cleaning.n_raw} read, {outcome.cleaning.n_kept} kept, removed {outcome.cleaning.removed}")
    for note in outcome.notes[1:]:
        print(f"Note: {note}")
    return 0 if outcome.trained else 1


if __name__ == "__main__":
    sys.exit(main())
