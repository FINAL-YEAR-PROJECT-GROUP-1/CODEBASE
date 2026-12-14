"""Synthetic data and tiny models for the ML tests ONLY.

Everything here is invented for testing the plumbing (cleaning, splitting, saving, validating, scoring).
It is never written to data/ or models/ and must not be mistaken for biological measurements: the rows say
so in their `source` column.
"""
import random

import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from core.codon_mapper import codon_options
from core.codon_usage import load_all_hosts
from core.gc_analyzer import gc_percent
from ml import model_validator as mv
from ml.feature_extractor import DEFAULT_GROUPS, FeatureExtractor
from tests.conftest import DATA, HOST

SOURCE = "synthetic test data (tests only)"
HOST_B = "Synthetic Host B"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
COLUMNS = ["sequence_id", "group_id", "host", "dna_sequence", "protein_sequence", "target_value",
           "target_semantics", "source", "reference"]


def make_rows(n_groups=24, per_group=3, seed=0, host=HOST, prefix="s", length=(8, 14)):
    """Random proteins, random synonymous codons, and a made-up target that depends on GC (tests only)."""
    rng = random.Random(seed)
    rows = []
    for g in range(n_groups):
        protein = "M" + "".join(rng.choice(AMINO) for _ in range(rng.randint(*length)))
        options = codon_options(protein)
        offset = rng.uniform(-0.2, 0.2)
        for k in range(per_group):
            dna = "".join(rng.choice(o) for o in options)
            rows.append({
                "sequence_id": f"{prefix}{g}_{k}", "group_id": f"{prefix}g{g}", "host": host, "dna_sequence": dna,
                "protein_sequence": protein, "target_value": f"{5 * gc_percent(dna) / 100 + offset:.6f}",
                "target_semantics": "sequence_quality", "source": SOURCE, "reference": "",
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def write_csv(df, path):
    df.to_csv(path, index=False)
    return path


def two_host_tables():
    a = pd.read_csv(DATA / "codon_usage.csv", dtype=str)
    b = a.copy()
    b["host"] = HOST_B
    f = b.set_index("codon")["usage_frequency"]
    b.loc[b.codon == "AAA", "usage_frequency"] = f["AAG"]
    b.loc[b.codon == "AAG", "usage_frequency"] = f["AAA"]
    return load_all_hosts(pd.concat([a, b], ignore_index=True))


def fitted_pipeline(frame, y):
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("model", LinearRegression())]).fit(frame, y)


def build_metadata(extractor, frame, host_counts=None, semantics="sequence_quality", higher=True, version="1.0"):
    ranges = {c: [float(frame[c].min()), float(frame[c].max())] for c in frame.columns if frame[c].notna().any()}
    return mv.ModelMetadata(
        metadata_version=mv.METADATA_VERSION, model_version=version, model_type="LinearRegression",
        model_file=mv.MODEL_FILENAME, model_sha256="0" * 64, created_utc="2026-11-30T00:00:00+00:00",
        dataset={"path": "synthetic", "sha256": "a" * 64, "version": "test-1", "sources": [SOURCE],
                 "n_records_raw": len(frame), "n_records_used": len(frame)},
        target={"name": "target_value", "semantics": semantics, "higher_is_better": higher},
        features={"names": list(extractor.feature_names), "schema": extractor.schema.to_dict()},
        host_applicability={"hosts": host_counts or {HOST: len(frame)}, "genetic_code_table": extractor.table_id,
                            "min_records_per_host": 10},
        training_domain={"feature_ranges": ranges},
        training={"date": "2026-11-30T00:00:00+00:00", "random_state": 0},
        metrics={"selected_model": "LinearRegression", "selected": {"mae": 0.1, "rmse": 0.2, "r2": 0.5},
                 "candidates": {}},
        validation={"scheme": "test", "biological_validation_complete": False, "notes": ["synthetic"]},
        library_versions={"scikit-learn": sklearn.__version__},
    )


def make_extractor(tables=None, groups=DEFAULT_GROUPS):
    return FeatureExtractor(tables if tables is not None else load_all_hosts(DATA / "codon_usage.csv"), groups=groups)


def save_test_model(directory, extractor=None, host_counts=None, higher=True, n_groups=20, y_scale=0.01, host=HOST):
    """Fit a tiny linear model on synthetic rows and save it with valid metadata. Returns paths and the frame."""
    extractor = extractor or make_extractor()
    rows = make_rows(n_groups=n_groups, host=host)
    frame = extractor.extract_frame(rows)
    y = frame["gc_percent"] * y_scale  # an exactly learnable relation, so column order mistakes show up
    model = fitted_pipeline(frame, y)
    metadata = build_metadata(extractor, frame, host_counts or {host: len(frame)}, higher=higher)
    model_path, metadata_path = mv.save_model(model, metadata, directory / mv.MODEL_FILENAME,
                                              directory / mv.METADATA_FILENAME)
    return model_path, metadata_path, frame, extractor
