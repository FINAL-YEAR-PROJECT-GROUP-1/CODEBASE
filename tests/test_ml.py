import hashlib
import math

import pandas as pd
import pytest

from ml import model_validator as mv
from ml import train_model as tm
from ml.train_model import (
    MODEL_NAMES,
    NO_VALIDATION,
    TrainingDataError,
    clean_training_data,
    regression_metrics,
    train,
)
from ml.train_model import TrainingSettings as _TrainingSettings
from tests.conftest import DATA, HOST
from tests.ml_testdata import COLUMNS, SOURCE, make_rows, write_csv

HOSTS = {HOST.lower(): HOST}


def TrainingSettings(**kw):
    """Small models keep the tests fast; the pipeline logic is identical."""
    return _TrainingSettings(**{"rf_estimators": 40, "boosting_iterations": 40, **kw})


def row(rid, dna="ATGAAAACC", protein="MKT", host=HOST, target="1.0", sem="sequence_quality", group=None,
        source="s", code="", **kw):
    r = {"sequence_id": rid, "group_id": group or f"g_{rid}", "host": host, "dna_sequence": dna,
         "protein_sequence": protein, "target_value": target, "target_semantics": sem, "source": source,
         "reference": "", "genetic_code_table": code}
    r.update(kw)
    return r


def frame(*rows):
    return pd.DataFrame(list(rows))


# ---------------------------------------------------------------- no real data: report, do not invent

def test_the_shipped_training_file_is_empty_so_nothing_is_trained(tmp_path):
    empty_tpl = tmp_path / "ml_training_data.csv"
    empty_tpl.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    out = train(TrainingSettings(data_path=empty_tpl, models_dir=tmp_path / "models"))
    assert out.status == "no_data" and not out.trained and out.model_path is None
    assert "No labelled training data" in out.message and NO_VALIDATION in out.message
    assert out.biological_validation_complete is False
    assert not (tmp_path / "models").exists()  # no model, no metadata


def test_header_only_training_file_trains_nothing(tmp_path):
    header_only = tmp_path / "header_only.csv"
    header_only.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    out = train(TrainingSettings(data_path=header_only, models_dir=tmp_path / "m"))
    assert out.status == "no_data" and not out.trained and out.model_path is None
    assert "No labelled training data" in out.message and NO_VALIDATION in out.message
    assert not (tmp_path / "m").exists()


def test_default_settings_never_touch_the_models_folder_when_there_is_no_data(tmp_path, monkeypatch):
    empty_tpl = tmp_path / "ml_training_data.csv"
    empty_tpl.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    isolated_models = tmp_path / "models"
    isolated_models.mkdir()
    monkeypatch.setattr(tm, "DEFAULT_DATA_PATH", empty_tpl)
    monkeypatch.setattr(mv, "DEFAULT_MODELS_DIR", isolated_models)
    assert train().status == "no_data"
    assert sorted(p.name for p in isolated_models.iterdir()) == []


def test_missing_empty_and_malformed_files_are_errors(tmp_path):
    with pytest.raises(TrainingDataError, match="not found"):
        train(TrainingSettings(data_path=tmp_path / "nope.csv", models_dir=tmp_path))
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(TrainingDataError, match="no header"):
        train(TrainingSettings(data_path=empty, models_dir=tmp_path))
    bad = tmp_path / "bad.csv"
    bad.write_text("sequence_id,dna_sequence\nx,ATG\n")
    with pytest.raises(TrainingDataError, match="missing required column"):
        train(TrainingSettings(data_path=bad, models_dir=tmp_path))


def test_too_little_data_trains_nothing(tmp_path):
    path = write_csv(make_rows(n_groups=3, per_group=3), tmp_path / "small.csv")
    out = train(TrainingSettings(data_path=path, models_dir=tmp_path / "m"))
    assert out.status == "insufficient_data" and "No model was trained" in out.message and NO_VALIDATION in out.message
    assert out.cleaning.n_kept == 9 and not (tmp_path / "m").exists()


def test_enough_records_but_too_few_groups_trains_nothing(tmp_path):
    rows = make_rows(n_groups=4, per_group=10)
    out = train(TrainingSettings(data_path=write_csv(rows, tmp_path / "g.csv"), models_dir=tmp_path / "m"))
    assert out.status == "insufficient_data" and "4 group(s)" in out.message


# ---------------------------------------------------------------- cleaning rules

def test_every_cleaning_rule_removes_what_it_documents():
    rows = frame(
        row("ok1"),
        row("ok2", dna="ATGAAGTAA", protein="MK"),  # a terminal stop codon is fine when the protein omits '*'
        row("ok3", dna="atgaaaaag", protein="mkk", host="escherichia coli k-12"),
        row("m1", protein=""),
        row("t1", target="abc"), row("t2", target="nan"),
        row("s1", sem="guess"),
        row("c1", code="2"),
        row("d1", dna="ATGNNN"), row("d2", dna="ATGA"), row("d3", dna="ATGTAAAAA", protein="M*K"),
        row("p1", protein="MKX"),
        row("x1", protein="MR"),
        row("h1", host="Unknown host"),
        row("ok1", dna="ATGAAGACC"),  # repeated sequence_id
        row("u1", target="1.0"),  # same host and DNA as ok1, same target
        row("k1", dna="GGTGGCGGA", protein="GGG", target="4.0"),
        row("k2", dna="GGTGGCGGA", protein="GGG", target="5.0"),  # same sequence, different target
    )
    cleaned, report = clean_training_data(rows, HOSTS)
    assert report.removed == {
        "missing_value": 1, "invalid_target": 2, "invalid_semantics": 1, "genetic_code_mismatch": 1,
        "invalid_dna": 3, "invalid_protein": 1, "translation_mismatch": 1, "unsupported_host": 1,
        "duplicate_sequence_id": 1, "duplicate_record": 1, "conflicting_labels": 2,
    }
    assert report.n_raw == len(rows) == 18 and report.n_kept == 3 and report.n_removed == 15
    assert list(cleaned["sequence_id"]) == ["ok1", "ok2", "ok3"]
    assert set(report.removed) <= set(tm.REASONS)
    assert report.examples["conflicting_labels"] == ["k1", "k2"]


def test_values_are_normalised(): 
    cleaned, _ = clean_training_data(
        frame(row("a", dna="atgaaaaag", protein="mkk", host="escherichia coli k-12", target="2.5")), HOSTS)
    r = cleaned.iloc[0]
    assert (r.dna_sequence, r.protein_sequence, r.host, r.target_value) == ("ATGAAAAAG", "MKK", HOST, 2.5)


def test_conflicting_replicates_can_be_averaged_instead_of_dropped():
    rows = frame(row("k1", dna="GGTGGCGGA", protein="GGG", target="4.0"),
                 row("k2", dna="GGTGGCGGA", protein="GGG", target="5.0"))
    cleaned, report = clean_training_data(rows, HOSTS, conflict_policy="mean")
    assert len(cleaned) == 1 and cleaned.iloc[0].target_value == pytest.approx(4.5)
    assert report.removed == {"duplicate_record": 1} and any("averaged" in n for n in report.notes)
    with pytest.raises(ValueError, match="conflict_policy"):
        clean_training_data(rows, HOSTS, conflict_policy="max")


def test_identical_sequences_in_different_hosts_are_not_duplicates():
    hosts = {HOST.lower(): HOST, "other": "Other"}
    cleaned, report = clean_training_data(frame(row("a"), row("b", host="Other")), hosts)
    assert len(cleaned) == 2 and report.removed == {}


def test_mixed_target_semantics_must_be_resolved():
    rows = frame(row("a", sem="sequence_quality"), row("b", dna="ATGAAG", protein="MK", sem="measured_expression"))
    with pytest.raises(TrainingDataError, match="mixes target semantics"):
        clean_training_data(rows, HOSTS)
    cleaned, report = clean_training_data(rows, HOSTS, target_semantics="measured_expression")
    assert list(cleaned.sequence_id) == ["b"] and report.removed == {"other_semantics": 1}
    with pytest.raises(ValueError, match="target_semantics"):
        clean_training_data(rows, HOSTS, target_semantics="guess")


def test_missing_required_columns_are_reported():
    with pytest.raises(TrainingDataError, match=r"missing required column\(s\): \['source'\]"):
        clean_training_data(frame(row("a")).drop(columns=["source"]), HOSTS)


def test_whitespace_and_case_in_headers_are_tolerated():
    df = frame(row("a")).rename(columns=lambda c: f" {c.upper()} ")
    assert len(clean_training_data(df, HOSTS)[0]) == 1


def test_an_empty_table_cleans_to_nothing():
    cleaned, report = clean_training_data(pd.DataFrame(columns=COLUMNS), HOSTS)
    assert cleaned.empty and report.n_raw == 0 and report.n_kept == 0


# ---------------------------------------------------------------- metrics

def test_regression_metrics_on_known_values():
    m = regression_metrics([1, 2, 3], [1, 2, 4])
    assert m["mae"] == pytest.approx(1 / 3) and m["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert m["r2"] == pytest.approx(0.5)  # 1 - SSres(1) / SStot(2)
    perfect = regression_metrics([1, 2, 3], [1, 2, 3])
    assert (perfect["mae"], perfect["rmse"], perfect["r2"]) == (0.0, 0.0, 1.0)


def test_r_squared_is_undefined_for_one_sample_or_a_constant_target():
    assert math.isnan(regression_metrics([1.0], [2.0])["r2"])
    assert math.isnan(regression_metrics([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])["r2"])


# ---------------------------------------------------------------- training on synthetic data (tests only)

def synthetic_with_nan_features():
    rows = make_rows(n_groups=24, per_group=3)
    extra = []
    for i, dna in enumerate(["ATGTGGATGTGG", "ATGTGGTGGATG", "ATGATGTGGTGG", "ATGTGGATGATGTGG"]):
        extra.append({"sequence_id": f"mw{i}", "group_id": f"mwg{i}", "host": HOST, "dna_sequence": dna,
                      "protein_sequence": "".join({"ATG": "M", "TGG": "W"}[dna[j:j + 3]] for j in range(0, len(dna), 3)),
                      "target_value": "1.0", "target_semantics": "sequence_quality", "source": SOURCE, "reference": ""})
    return pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)  # Met/Trp-only: CAI is undefined


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("trained")
    data = write_csv(synthetic_with_nan_features(), d / "train.csv")
    out = train(TrainingSettings(data_path=data, models_dir=d / "models", dataset_version="synthetic-v1"))
    return out, d, data


def test_training_produces_a_model_and_metadata(trained):
    out, d, data = trained
    assert out.trained and out.selected_model in MODEL_NAMES
    assert out.model_path == d / "models" / "codon_ml_model.joblib" and out.model_path.is_file()
    assert out.metadata_path == d / "models" / "model_metadata.json" and out.metadata_path.is_file()
    assert out.cleaning.n_raw == 76 and out.cleaning.n_kept == 76 and NO_VALIDATION in out.message


def test_mae_rmse_and_r2_are_reported_for_every_compared_model(trained):
    out, *_ = trained
    assert set(out.metrics["candidates"]) == set(MODEL_NAMES)  # boosting models were compared: enough records
    for m in out.metrics["candidates"].values():
        assert all(math.isfinite(m[k]) for k in ("mae", "rmse")) and m["cv_rmse"] > 0
    sel = out.metrics["selected"]
    assert set(sel) == {"mae", "rmse", "r2"} and sel["rmse"] >= sel["mae"] > 0
    assert out.metrics["candidates"][out.selected_model]["rmse"] == pytest.approx(sel["rmse"])


def test_the_selected_model_is_chosen_by_cross_validation_not_by_the_test_set(trained):
    out, *_ = trained
    cvs = {n: m["cv_rmse"] for n, m in out.metrics["candidates"].items()}
    assert out.selected_model == min(MODEL_NAMES, key=lambda n: (cvs[n], MODEL_NAMES.index(n)))


def test_the_model_beats_a_mean_baseline_on_learnable_synthetic_data(trained):
    out, *_ = trained
    assert out.metrics["selected"]["rmse"] < out.metrics["baseline"]["rmse"]


def test_saved_metadata_is_complete(trained):
    out, d, data = trained
    meta = mv.load_metadata(out.metadata_path)
    assert meta.model_type == out.selected_model and meta.model_version == "1.0"
    assert meta.dataset["version"] == "synthetic-v1" and meta.dataset["sources"] == [SOURCE]
    assert meta.dataset["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert meta.dataset["n_records_used"] == 76 and meta.dataset["n_records_raw"] == 76
    assert meta.target["name"] == "target_value" and meta.target_semantics == "sequence_quality"
    assert meta.feature_names[0] == "length_nt" and len(meta.feature_names) == 75 and meta.schema.groups[-1] == "codon_frequency"
    assert meta.trained_hosts == {HOST: meta.training["split"]["n_train"]}
    assert meta.created_utc.startswith("20") and meta.training["date"] == meta.created_utc
    assert meta.metrics["selected_model"] == out.selected_model and "baseline_mean_predictor" in meta.metrics
    assert meta.validation["biological_validation_complete"] is False and NO_VALIDATION in meta.validation["notes"]
    assert meta.library_versions["scikit-learn"] and meta.training["cleaning_rules"] == list(tm.REASONS)


def test_the_split_is_grouped_so_no_group_is_in_both_sets(trained):
    out, d, data = trained
    split = mv.load_metadata(out.metadata_path).training["split"]
    n_groups = pd.read_csv(data)["group_id"].nunique()
    assert split["n_train"] + split["n_test"] == 76
    assert split["n_train_groups"] + split["n_test_groups"] == n_groups  # disjoint groups
    assert split["n_test"] > 0 and split["method"].startswith("GroupShuffleSplit")


def test_the_saved_model_loads_and_predicts_with_missing_features(trained):
    out, *_ = trained
    loaded = mv.load_model(out.model_path, out.metadata_path)
    from tests.ml_testdata import make_extractor
    ex = make_extractor()
    frame_ = ex.extract_frame(pd.DataFrame({"dna_sequence": ["ATGTGGATGTGG", "ATGAAACCCGGG"], "host": [HOST] * 2}))
    assert frame_["cai"].isna().iloc[0]  # undefined CAI: the pipeline's imputer handles it
    preds = loaded.model.predict(frame_)
    assert len(preds) == 2 and all(math.isfinite(p) for p in preds)


def test_training_is_reproducible_with_the_same_seed(tmp_path):
    data = write_csv(make_rows(n_groups=24), tmp_path / "d.csv")
    a = train(TrainingSettings(data_path=data, models_dir=tmp_path / "a", random_state=7))
    b = train(TrainingSettings(data_path=data, models_dir=tmp_path / "b", random_state=7))
    assert a.metrics["selected"] == b.metrics["selected"] and a.selected_model == b.selected_model


def test_retraining_in_the_same_folder_increments_the_version(tmp_path):
    data = write_csv(make_rows(n_groups=24), tmp_path / "d.csv")
    for expected in ("1.0", "1.1", "1.2"):
        out = train(TrainingSettings(data_path=data, models_dir=tmp_path / "m"))
        assert mv.load_metadata(out.metadata_path).model_version == expected


def test_a_small_dataset_trains_only_a_random_forest_and_says_so(tmp_path):
    data = write_csv(make_rows(n_groups=12, per_group=3), tmp_path / "s.csv")  # about 29 training rows
    out = train(TrainingSettings(data_path=data, models_dir=tmp_path / "m"))
    assert out.trained and out.selected_model == "RandomForestRegressor"
    assert list(out.metrics["candidates"]) == ["RandomForestRegressor"]
    assert any("only Random Forest" in n for n in out.notes) and any("small dataset" in n for n in out.notes)


def test_notes_flag_single_host_and_proxy_targets(trained):
    out, *_ = trained
    assert any("one host" in n for n in out.notes) and any("sequence-quality" in n for n in out.notes)


def test_target_orientation_is_stored(tmp_path):
    data = write_csv(make_rows(n_groups=24), tmp_path / "d.csv")
    out = train(TrainingSettings(data_path=data, models_dir=tmp_path / "m", higher_is_better=False))
    assert mv.load_metadata(out.metadata_path).higher_is_better is False


def test_rna_features_can_be_included_when_viennarna_is_installed(tmp_path):
    pytest.importorskip("RNA")
    data = write_csv(make_rows(n_groups=24), tmp_path / "d.csv")
    out = train(TrainingSettings(data_path=data, models_dir=tmp_path / "m", use_rna=True))
    meta = mv.load_metadata(out.metadata_path)
    assert "rna" in meta.schema.groups and "rna_mfe" in meta.feature_names


def test_mixed_semantics_in_a_file_stop_training_until_one_is_chosen(tmp_path):
    rows = make_rows(n_groups=24)
    rows.loc[rows.index[:5], "target_semantics"] = "measured_expression"
    path = write_csv(rows, tmp_path / "mixed.csv")
    with pytest.raises(TrainingDataError, match="mixes target semantics"):
        train(TrainingSettings(data_path=path, models_dir=tmp_path / "m"))
    out = train(TrainingSettings(data_path=path, models_dir=tmp_path / "m", target_semantics="sequence_quality"))
    assert out.trained and out.cleaning.removed == {"other_semantics": 5}


# ---------------------------------------------------------------- command line

def test_command_line_reports_missing_data_with_a_nonzero_exit(capsys, tmp_path):
    empty_csv = tmp_path / "empty_data.csv"
    empty_csv.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    code = tm.main(["--data", str(empty_csv), "--models-dir", str(tmp_path)])
    assert code == 1 and "No labelled training data" in capsys.readouterr().out
    assert tm.main(["--data", str(tmp_path / "missing.csv")]) == 2


def test_command_line_trains_when_data_exists(capsys, tmp_path):
    data = write_csv(make_rows(n_groups=24), tmp_path / "d.csv")
    assert tm.main(["--data", str(data), "--models-dir", str(tmp_path / "m")]) == 0
    assert "Trained" in capsys.readouterr().out and (tmp_path / "m" / "codon_ml_model.joblib").is_file()


def test_no_biological_data_is_built_into_the_package():
    source = (tm.PROJECT_ROOT / "ml" / "train_model.py").read_text()
    assert "random.uniform" not in source and "np.random" not in source and "default_rng" not in source


def test_prepare_dataset_download_error_surfaces_url_filename_and_manual_steps(tmp_path, monkeypatch):
    import urllib.request
    from ml import prepare_dataset as pd_mod

    def _fail_urlretrieve(url, dest):
        raise OSError("network disabled")

    monkeypatch.setattr(urllib.request, "urlretrieve", _fail_urlretrieve)
    with pytest.raises(pd_mod.DatasetDownloadError) as exc_info:
        pd_mod.prepare_boel2016(output_path=tmp_path / "out.csv", download_dir=tmp_path / "cache")
    msg = str(exc_info.value)
    assert pd_mod.BOEL_2016_ESM_URL in msg
    assert pd_mod.BOEL_2016_FILENAME in msg
    assert "--xlsx" in msg
