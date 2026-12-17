import copy
import json

import joblib
import pytest
import sklearn

from core.codon_usage import load_all_hosts
from ml import model_validator as mv
from ml.feature_extractor import FeatureExtractor
from tests.conftest import DATA, HOST
from tests.ml_testdata import (
    HOST_B,
    build_metadata,
    fitted_pipeline,
    make_extractor,
    make_rows,
    save_test_model,
    two_host_tables,
)


@pytest.fixture
def saved(tmp_path):
    model_path, metadata_path, frame, extractor = save_test_model(tmp_path)
    return model_path, metadata_path, frame, extractor


def metadata_dict(saved):
    return json.loads(saved[1].read_text())


def write(saved, data):
    saved[1].write_text(json.dumps(data))


# ---------------------------------------------------------------- saved files and their content

def test_default_locations_are_the_models_folder():
    assert mv.DEFAULT_MODEL_PATH.parent.name == "models" and mv.DEFAULT_MODEL_PATH.name == "codon_ml_model.joblib"
    assert mv.DEFAULT_METADATA_PATH.name == "model_metadata.json" and mv.DEFAULT_METADATA_PATH.parent.name == "models"


def test_metadata_contains_everything_required(saved):
    data = metadata_dict(saved)
    assert data["model_type"] == "LinearRegression" and data["model_version"] == "1.0"
    assert data["dataset"]["sources"] and data["dataset"]["version"] == "test-1"
    assert data["target"] == {"name": "target_value", "semantics": "sequence_quality", "higher_is_better": True}
    assert data["features"]["names"] == list(saved[3].feature_names)  # names in the extractor's order
    assert data["features"]["schema"]["hosts"] == [HOST] and list(data["host_applicability"]["hosts"]) == [HOST]
    assert data["created_utc"].startswith("2026-11-30")
    assert data["metrics"]["selected"] == {"mae": 0.1, "rmse": 0.2, "r2": 0.5}
    assert data["validation"]["biological_validation_complete"] is False
    assert data["model_file"] == "codon_ml_model.joblib" and len(data["model_sha256"]) == 64
    assert data["library_versions"]["scikit-learn"] == sklearn.__version__


def test_round_trip_restores_model_and_metadata(saved):
    loaded = mv.load_model(saved[0], saved[1])
    assert loaded.metadata.feature_names == saved[3].feature_names and loaded.warnings == []
    assert loaded.metadata.trained_hosts == {HOST: len(saved[2])}
    assert (loaded.metadata.target_semantics, loaded.metadata.higher_is_better) == ("sequence_quality", True)
    assert loaded.metadata.schema == saved[3].schema
    assert list(loaded.model.predict(saved[2][:2])) == pytest.approx(list(saved[2]["gc_percent"][:2] * 0.01))


def test_non_finite_metrics_are_stored_as_null(saved, tmp_path):
    loaded = mv.load_metadata(saved[1])
    loaded.metrics["selected"]["r2"] = float("nan")
    mv.write_metadata(loaded, tmp_path / "m2.json")
    assert json.loads((tmp_path / "m2.json").read_text())["metrics"]["selected"]["r2"] is None
    assert mv.load_metadata(tmp_path / "m2.json").metrics["selected"]["r2"] is None


def test_model_versions_increment():
    assert mv.next_model_version(None) == "1.0"
    meta = build_metadata(make_extractor(), make_extractor().extract_frame(make_rows(2)), version="2.7")
    assert mv.next_model_version(meta) == "2.8"
    meta.model_version = "weird"
    assert mv.next_model_version(meta) == "1.0"


# ---------------------------------------------------------------- missing models

def test_missing_model_file(saved):
    saved[0].unlink()
    with pytest.raises(mv.ModelNotFoundError, match="model file not found"):
        mv.load_model(saved[0], saved[1])


def test_missing_metadata_file(saved):
    saved[1].unlink()
    with pytest.raises(mv.ModelNotFoundError, match="model metadata not found"):
        mv.load_model(saved[0], saved[1])


def test_nothing_saved_at_all(tmp_path):
    with pytest.raises(mv.ModelNotFoundError):
        mv.load_model(tmp_path / "x.joblib", tmp_path / "x.json")


def test_the_default_models_folder_has_no_model_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "DEFAULT_MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(mv, "DEFAULT_METADATA_PATH", tmp_path / "missing.json")
    with pytest.raises(mv.ModelNotFoundError):
        mv.load_model()


# ---------------------------------------------------------------- invalid metadata

def test_metadata_that_is_not_json(saved):
    saved[1].write_text("{not json")
    with pytest.raises(mv.ModelValidationError, match="not valid JSON"):
        mv.load_model(saved[0], saved[1])


def test_metadata_that_is_not_an_object(saved):
    saved[1].write_text("[1, 2, 3]")
    with pytest.raises(mv.ModelValidationError, match="must be a JSON object"):
        mv.load_metadata(saved[1])


@pytest.mark.parametrize("key", list(mv._REQUIRED_KEYS))
def test_every_required_key_is_enforced(saved, key):
    data = metadata_dict(saved)
    del data[key]
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match=f"missing key '{key}'"):
        mv.load_metadata(saved[1])


@pytest.mark.parametrize("path, value, message", [
    (("metadata_version",), 99, "unsupported metadata_version"),
    (("model_version",), "", "model_version"),
    (("created_utc",), "yesterday", "created_utc"),
    (("dataset", "sources"), [], "dataset.sources"),
    (("dataset", "version"), "", "dataset.version"),
    (("dataset", "n_records_used"), 0, "n_records_used"),
    (("target", "semantics"), "guess", "target.semantics"),
    (("target", "higher_is_better"), "yes", "higher_is_better"),
    (("features", "names"), [], "features.names"),
    (("host_applicability", "hosts"), {}, "host_applicability.hosts"),
    (("host_applicability", "hosts"), {"H": 0}, "host_applicability.hosts"),
    (("host_applicability", "genetic_code_table"), 2, "genetic_code_table"),
    (("training_domain", "feature_ranges"), {"gc_percent": [5, 1]}, "feature_ranges"),
    (("training_domain", "feature_ranges"), {"not_a_feature": [0, 1]}, "feature_ranges"),
    (("metrics", "selected"), {"mae": 1}, "metrics.selected"),
    (("metrics", "selected"), {"mae": "x", "rmse": 1, "r2": 1}, "numbers or null"),
    (("validation", "biological_validation_complete"), "no", "biological_validation_complete"),
])
def test_invalid_metadata_values_are_rejected_with_the_reason(saved, path, value, message):
    data = metadata_dict(saved)
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match=message):
        mv.load_metadata(saved[1])


def test_duplicate_feature_names_and_a_schema_that_disagrees(saved):
    data = metadata_dict(saved)
    data["features"]["names"] = data["features"]["names"][:-1] + [data["features"]["names"][0]]
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match="duplicates"):
        mv.load_metadata(saved[1])
    data = metadata_dict(saved)
    data["features"]["names"] = list(reversed(metadata_dict(saved)["features"]["names"]))
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match="does not match features.schema"):
        mv.load_metadata(saved[1])


def test_a_broken_feature_schema_is_reported(saved):
    data = metadata_dict(saved)
    del data["features"]["schema"]["groups"]
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match="features.schema is invalid"):
        mv.load_metadata(saved[1])


def test_all_problems_are_listed_together(saved):
    data = metadata_dict(saved)
    data["model_version"], data["model_type"] = "", ""
    problems = mv.validate_metadata_dict(data)
    assert len(problems) == 2 and mv.validate_metadata_dict("nope") == ["metadata must be a JSON object"]


def test_invalid_metadata_is_never_written_and_leaves_no_model_file(tmp_path):
    ex = make_extractor()
    frame = ex.extract_frame(make_rows(3))
    meta = build_metadata(ex, frame)
    meta.target["semantics"] = "guess"
    with pytest.raises(mv.ModelValidationError, match="refusing to save"):
        mv.save_model(fitted_pipeline(frame, frame["gc_percent"]), meta, tmp_path / "m.joblib", tmp_path / "m.json")
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(mv.ModelValidationError, match="refusing to write"):
        mv.write_metadata(meta, tmp_path / "m.json")


# ---------------------------------------------------------------- tampered or unusable model files

def test_a_changed_model_file_is_not_loaded(saved):
    saved[0].write_bytes(saved[0].read_bytes() + b"x")
    with pytest.raises(mv.ModelValidationError, match="does not match the hash"):
        mv.load_model(saved[0], saved[1])


def test_a_corrupt_model_with_a_matching_hash_is_reported(saved):
    saved[0].write_bytes(b"this is not a pickle")
    data = metadata_dict(saved)
    data["model_sha256"] = mv.sha256_file(saved[0])
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match="could not be loaded"):
        mv.load_model(saved[0], saved[1])


def test_an_object_without_predict_is_rejected(saved):
    joblib.dump({"a": 1}, saved[0])
    data = metadata_dict(saved)
    data["model_sha256"] = mv.sha256_file(saved[0])
    write(saved, data)
    with pytest.raises(mv.ModelValidationError, match="no predict"):
        mv.load_model(saved[0], saved[1])


def test_a_library_version_difference_is_a_warning(saved):
    data = metadata_dict(saved)
    data["library_versions"]["scikit-learn"] = "0.0.1"
    write(saved, data)
    loaded = mv.load_model(saved[0], saved[1])
    assert any("0.0.1" in w for w in loaded.warnings)


# ---------------------------------------------------------------- the model must match the feature extractor

def test_matching_extractor_is_accepted(saved):
    loaded = mv.load_model(saved[0], saved[1])
    mv.require_compatible(loaded.metadata, saved[3], loaded.model)
    assert mv.feature_mismatches(loaded.metadata, saved[3], loaded.model) == []


@pytest.mark.parametrize("make, expected", [
    (lambda: make_extractor(groups=["basic", "gc", "usage", "host"]), "groups"),
    (lambda: FeatureExtractor(two_host_tables(), groups=("basic", "gc", "usage", "host", "codon_frequency")), "hosts"),
    (lambda: FeatureExtractor(load_all_hosts(DATA / "codon_usage.csv"),
                              groups=("basic", "gc", "usage", "host", "codon_frequency"), rare_threshold=0.1),
     "rare_threshold"),
])
def test_an_extractor_built_differently_is_rejected(saved, make, expected):
    loaded = mv.load_model(saved[0], saved[1])
    other = make()
    with pytest.raises(mv.FeatureMismatchError, match=expected):
        mv.require_compatible(loaded.metadata, other, loaded.model)
    assert any(expected in p for p in mv.feature_mismatches(loaded.metadata, other))


def test_a_different_feature_order_is_a_mismatch(saved):
    loaded = mv.load_model(saved[0], saved[1])
    reordered = copy.deepcopy(loaded.metadata)
    names = list(reversed(reordered.features["names"]))
    reordered.features["names"] = names
    reordered.features["schema"]["names"] = names
    problems = mv.feature_mismatches(reordered, saved[3])
    assert any("different order" in p for p in problems)


def test_a_model_trained_on_a_different_number_of_features_is_a_mismatch(saved):
    loaded = mv.load_model(saved[0], saved[1])
    short = saved[2].iloc[:, :10]
    small_model = fitted_pipeline(short, saved[2]["gc_percent"])
    problems = mv.feature_mismatches(loaded.metadata, saved[3], small_model)
    assert any("expects 10 features" in p for p in problems)
    with pytest.raises(mv.FeatureMismatchError):
        mv.require_compatible(loaded.metadata, saved[3], small_model)


def test_model_feature_names_must_agree_with_the_metadata(saved):
    loaded = mv.load_model(saved[0], saved[1])
    renamed = saved[2].rename(columns={"gc_percent": "gc_pct"})
    model = fitted_pipeline(renamed, saved[2]["gc_percent"])
    assert any("model's own feature names differ" in p for p in mv.feature_mismatches(loaded.metadata, saved[3], model))


# ---------------------------------------------------------------- predictions outside the supported domain

def metadata_for_domain(counts=None):
    ex = make_extractor()
    frame = ex.extract_frame(make_rows(10))
    return build_metadata(ex, frame, counts or {HOST: 50}), ex, frame


def test_a_trained_host_inside_the_training_range_is_in_domain():
    meta, ex, frame = metadata_for_domain()
    rep = mv.check_domain(meta, HOST, frame.iloc[0].to_dict())
    assert rep.host_supported and rep.in_domain and rep.out_of_range == () and rep.warnings == ()
    assert rep.host_records == 50 and not rep.low_host_support


def test_an_untrained_host_is_flagged():
    meta, ex, frame = metadata_for_domain()
    rep = mv.check_domain(meta, "Pichia pastoris", frame.iloc[0].to_dict())
    assert not rep.host_supported and not rep.in_domain
    assert any("not in the training data" in w for w in rep.warnings)


def test_host_matching_ignores_case_and_spaces():
    meta, _, frame = metadata_for_domain()
    assert mv.check_domain(meta, f"  {HOST.upper()} ", frame.iloc[0].to_dict()).host_supported


def test_a_host_with_few_training_records_is_flagged_but_supported():
    meta, _, frame = metadata_for_domain({HOST: 3})
    rep = mv.check_domain(meta, HOST, frame.iloc[0].to_dict())
    assert rep.host_supported and rep.low_host_support and rep.in_domain
    assert any("only 3 training record" in w for w in rep.warnings)


def test_features_outside_the_training_range_are_listed():
    meta, _, frame = metadata_for_domain()
    feats = frame.iloc[0].to_dict()
    feats["length_nt"] = feats["length_nt"] * 100
    feats["gc_percent"] = -5.0
    rep = mv.check_domain(meta, HOST, feats)
    assert set(rep.out_of_range) == {"length_nt", "gc_percent"} and not rep.in_domain and rep.host_supported
    assert any("2 feature(s) outside the training range" in w for w in rep.warnings)


def test_values_at_the_edge_of_the_range_are_inside_it():
    meta, _, frame = metadata_for_domain()
    lo, hi = meta.training_domain["feature_ranges"]["gc_percent"]
    feats = frame.iloc[0].to_dict()
    for edge in (lo, hi):
        feats["gc_percent"] = edge
        assert mv.check_domain(meta, HOST, feats).in_domain


def test_missing_nan_and_host_columns_do_not_count_as_out_of_range():
    meta, _, frame = metadata_for_domain()
    feats = frame.iloc[0].to_dict()
    feats["cai"] = float("nan")
    feats["host_escherichia_coli_k_12"] = 7.0  # host columns are checked through the host rule instead
    del feats["length_nt"]
    assert mv.check_domain(meta, HOST, feats).in_domain


def test_metadata_contains_no_personal_absolute_paths_and_resolves_cleanly(tmp_path):
    from pathlib import Path
    from tests.ml_testdata import make_rows

    # Newly generated metadata never writes personal home directory prefixes like /Users/ or /home/
    rows = make_rows(n_groups=16)
    data_csv = tmp_path / "train.csv"
    rows.to_csv(data_csv, index=False)
    from ml.train_model import TrainingSettings, train

    out = train(TrainingSettings(data_path=data_csv, models_dir=tmp_path / "m"))
    raw_text = out.metadata_path.read_text(encoding="utf-8")
    assert "/Users/" not in raw_text and "/home/" not in raw_text
    assert not Path(mv.load_metadata(out.metadata_path).dataset["path"]).is_absolute()

    # Checked-in models/model_metadata.json (when present) has project-relative dataset path and intact metrics/hashes
    if mv.DEFAULT_METADATA_PATH.is_file():
        checked = mv.DEFAULT_METADATA_PATH.read_text(encoding="utf-8")
        assert "/Users/" not in checked and "/home/" not in checked
        meta = mv.load_metadata()
        assert meta.dataset["path"] == "data/ml_training_data.csv"
        resolved = mv.resolve_project_path(meta.dataset["path"])
        assert resolved == (mv.PROJECT_ROOT / "data" / "ml_training_data.csv").resolve()
        # Legacy personal path fallback also resolves inside PROJECT_ROOT cleanly
        assert mv.resolve_project_path("/Users/example/work/MOCOUDPSGD/data/ml_training_data.csv") == resolved
