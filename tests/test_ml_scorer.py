import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.backtracking import root_record, ParetoRecord
from core.candidate_manager import Candidate
from ml import model_validator as mv
from ml.feature_extractor import FeatureExtractor
from ml.ml_scorer import MLPrediction, MLScorer, annotate_with_ml, load_scorer, model_status
from services.ranking import RankingSettings, rank_candidates
from tests.conftest import HOST
from tests.ml_testdata import HOST_B, make_extractor, make_rows, save_test_model, two_host_tables

CORE = Path(__file__).resolve().parents[1] / "core"
# Candidates taken from the synthetic training distribution (same seed as save_test_model), so they are in-domain.
ROWS = make_rows(n_groups=20)
DNA, PROTEIN = ROWS.iloc[0]["dna_sequence"], ROWS.iloc[0]["protein_sequence"]
GC_DNA = lambda dna: 100 * sum(c in "GC" for c in dna) / len(dna)
LOW_I = min(range(len(ROWS)), key=lambda i: GC_DNA(ROWS.iloc[i]["dna_sequence"]))
HIGH_I = max(range(len(ROWS)), key=lambda i: GC_DNA(ROWS.iloc[i]["dna_sequence"]))


def row_cand(cid, i, **flags):
    r = ROWS.iloc[i]
    return Candidate(cid, r["dna_sequence"], r["protein_sequence"], 0, 0.0, 0.0, 0, flags=dict(flags))


def cand(cid, dna=DNA, protein=PROTEIN, **flags):
    return Candidate(cid, dna, protein, 0, 0.0, 0.0, 0, flags=dict(flags))


@pytest.fixture
def model_dir(tmp_path):
    return tmp_path


@pytest.fixture
def scorer(model_dir):
    model_path, metadata_path, frame, extractor = save_test_model(model_dir, host_counts={HOST: 40})
    return MLScorer.load(extractor, model_path, metadata_path)


# ---------------------------------------------------------------- loading, and missing models handled gracefully

def test_load_scorer_reports_a_missing_model_instead_of_raising(tmp_path):
    scorer, status = load_scorer(make_extractor(), tmp_path / "none.joblib", tmp_path / "none.json")
    assert scorer is None and not status.available
    assert "not found" in status.message and "optimizer works without it" in status.message


def test_the_default_models_folder_without_a_model_is_handled(tmp_path, monkeypatch):
    monkeypatch.setattr(mv, "DEFAULT_MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(mv, "DEFAULT_METADATA_PATH", tmp_path / "missing.json")
    scorer, status = load_scorer(make_extractor())
    assert scorer is None and not status.available
    assert not model_status().available


def test_missing_model_file_with_metadata_present(model_dir):
    model_path, metadata_path, *_ = save_test_model(model_dir)
    model_path.unlink()
    scorer, status = load_scorer(make_extractor(), model_path, metadata_path)
    assert scorer is None and "model file not found" in status.message
    assert "model file not found" in model_status(model_path, metadata_path).message


def test_invalid_metadata_is_reported_as_unusable(model_dir):
    model_path, metadata_path, *_ = save_test_model(model_dir)
    metadata_path.write_text("{}")
    scorer, status = load_scorer(make_extractor(), model_path, metadata_path)
    assert scorer is None and not status.available and "cannot be used" in status.message
    assert not model_status(model_path, metadata_path).available


def test_a_tampered_model_is_not_loaded_and_status_says_so(model_dir):
    model_path, metadata_path, *_ = save_test_model(model_dir)
    model_path.write_bytes(model_path.read_bytes() + b"0")
    scorer, status = load_scorer(make_extractor(), model_path, metadata_path)
    assert scorer is None and "hash" in status.message
    assert "hash" in model_status(model_path, metadata_path).message


def test_an_incompatible_feature_extractor_is_reported(model_dir):
    model_path, metadata_path, *_ = save_test_model(model_dir)
    other = make_extractor(groups=["basic", "gc"])
    scorer, status = load_scorer(other, model_path, metadata_path)
    assert scorer is None and "incompatible" in status.message
    with pytest.raises(mv.FeatureMismatchError):
        MLScorer.load(other, model_path, metadata_path)


def test_a_valid_model_reports_its_status(model_dir):
    model_path, metadata_path, frame, extractor = save_test_model(model_dir)
    scorer, status = load_scorer(extractor, model_path, metadata_path)
    assert scorer is not None and status.available and status.model_version == "1.0"
    assert status.target_semantics == "sequence_quality" and status.trained_hosts == (HOST,)
    assert status.biological_validation_complete is False
    assert any("biological validation is incomplete" in w for w in status.warnings)
    on_disk = model_status(model_path, metadata_path)
    assert on_disk.available and on_disk.model_type == "LinearRegression"


# ---------------------------------------------------------------- scoring complete candidates

def test_predictions_carry_the_candidate_id_and_score(scorer):
    preds = scorer.score_candidates([cand("c1"), row_cand("c2", 1)], HOST)
    assert [p.candidate_id for p in preds] == ["c1", "c2"] and all(isinstance(p, MLPrediction) for p in preds)
    assert all(p.score is not None and math.isfinite(p.score) for p in preds)
    assert preds[0].host == HOST and preds[0].model_version == "1.0" and preds[0].target_semantics == "sequence_quality"


def test_the_prediction_matches_the_model_applied_to_the_extracted_features(scorer):
    # The test model learned score = 0.01 * GC%, so a wrong feature order would show up here.
    (p,) = scorer.score_candidates([row_cand("c1", LOW_I)], HOST)
    assert p.score == pytest.approx(0.01 * GC_DNA(ROWS.iloc[LOW_I]["dna_sequence"]), abs=1e-3)
    (q,) = scorer.score_candidates([row_cand("c2", HIGH_I)], HOST)
    assert q.score == pytest.approx(0.01 * GC_DNA(ROWS.iloc[HIGH_I]["dna_sequence"]), abs=1e-3) and q.score > p.score


def test_order_is_preserved_and_empty_input_is_fine(scorer):
    cands = [cand("a", "ATGAAA", "MK"), cand("b", DNA), cand("c", "ATGGGC", "MG")]
    assert [p.candidate_id for p in scorer.score_candidates(cands, HOST)] == ["a", "b", "c"]
    assert scorer.score_candidates([], HOST) == []


def test_supported_in_range_predictions_are_usable_and_written_for_ranking(scorer):
    c = cand("c1")
    (p,) = scorer.annotate_candidates([c], HOST)
    assert p.supported_host and p.in_domain and p.usable and p.warnings == ()
    assert c.scores["ml_score"] == pytest.approx(p.score) == pytest.approx(c.scores["ml_score_raw"])
    assert c.flags["ml_usable"] is True and c.flags["ml_model_version"] == "1.0" and c.flags["ml_warnings"] == []


def test_ml_scores_feed_the_ranking_objective(scorer):
    low, high = row_cand("low", LOW_I), row_cand("high", HIGH_I)
    scorer.annotate_candidates([low, high], HOST)
    res = rank_candidates([low, high], RankingSettings(objectives=("ml_score",), require_evaluation=False))
    assert res.ranked[0] is high and "ml_score" in res.active_objectives


def test_target_orientation_decides_the_ranking_score(model_dir):
    model_path, metadata_path, frame, extractor = save_test_model(model_dir, higher=False)
    scorer = MLScorer.load(extractor, model_path, metadata_path)
    c = cand("c1")
    (p,) = scorer.annotate_candidates([c], HOST)
    assert p.higher_is_better is False and p.ranking_score == pytest.approx(-p.score)
    assert c.scores["ml_score"] == pytest.approx(-p.score) and c.scores["ml_score_raw"] == pytest.approx(p.score)


# ---------------------------------------------------------------- complete candidates only

def test_partial_dp_records_cannot_be_scored(scorer):
    with pytest.raises(TypeError, match="complete Candidate objects only"):
        scorer.score_candidates([root_record()], HOST)
    with pytest.raises(TypeError):
        scorer.score_candidates([ParetoRecord("ATG", root_record(), 1, 1, 0.0, 0)], HOST)
    with pytest.raises(TypeError):
        scorer.score_candidates(["ATGAAA"], HOST)


def test_a_candidate_that_does_not_encode_its_protein_is_not_scored(scorer):
    (p,) = scorer.score_candidates([cand("bad", "ATGAAGACC", "MKR")], HOST)
    assert p.score is None and not p.usable and "does not translate" in p.warnings[0]


def test_an_incomplete_sequence_is_not_scored(scorer):
    (p,) = scorer.score_candidates([cand("partial", "ATGAA", "M")], HOST)
    assert p.score is None and "not scored" in p.warnings[0]


def test_candidates_that_failed_a_hard_constraint_are_skipped(scorer):
    bad, good = cand("bad", valid=False), cand("good", valid=True)
    p_bad, p_good = scorer.annotate_candidates([bad, good], HOST)
    assert p_bad.score is None and "failed a hard constraint" in p_bad.warnings[0]
    assert "ml_score" not in bad.scores and "ml_score_raw" not in bad.scores and bad.flags["ml_usable"] is False
    assert p_good.usable and "ml_score" in good.scores


def test_the_dp_and_the_core_never_import_the_ml_package():
    for path in CORE.glob("*.py"):
        tree = ast.parse(path.read_text())
        imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not [m for m in imported if m == "ml" or m.startswith("ml.") or "ml_scorer" in m], path.name


# ---------------------------------------------------------------- unsupported hosts and the training domain

@pytest.fixture
def two_host_scorer(model_dir):
    ex = FeatureExtractor(two_host_tables(), groups=("basic", "gc", "usage", "host", "codon_frequency"))
    # trained only on host A, although the extractor can compute features for both hosts
    model_path, metadata_path, frame, ex = save_test_model(model_dir, extractor=ex, host_counts={HOST: 40})
    return MLScorer.load(ex, model_path, metadata_path)


def test_a_host_outside_the_training_data_is_flagged_and_kept_out_of_ranking(two_host_scorer):
    c = cand("c1")
    (p,) = two_host_scorer.annotate_candidates([c], HOST_B)
    assert p.score is not None and not p.supported_host and not p.usable and not p.in_domain
    assert any("not in the training data" in w for w in p.warnings)
    assert "ml_score" not in c.scores and "ml_score_raw" in c.scores  # visible, but never an objective
    assert c.flags["ml_supported_host"] is False and c.flags["ml_usable"] is False
    (q,) = two_host_scorer.annotate_candidates([cand("c2")], HOST)
    assert q.supported_host and q.usable


def test_allowing_out_of_domain_does_not_make_an_untrained_host_usable(two_host_scorer):
    (p,) = two_host_scorer.score_candidates([cand("c1")], HOST_B, allow_out_of_domain=True)
    assert not p.supported_host and not p.usable


def test_a_host_the_extractor_does_not_know_cannot_be_scored(scorer):
    (p,) = scorer.score_candidates([cand("c1")], "Pichia pastoris")
    assert p.score is None and not p.usable and "unsupported host" in p.warnings[0]


def test_candidates_outside_the_training_range_are_flagged(scorer):
    long_dna = "ATGAAAACCGCG" * 40
    long_protein = "MKTA" * 40
    c = cand("long", long_dna, long_protein)
    (p,) = scorer.annotate_candidates([c], HOST)
    assert p.supported_host and not p.in_domain and not p.usable and p.score is not None
    assert any("outside the training range" in w for w in p.warnings)
    assert "ml_score" not in c.scores and "ml_score_raw" in c.scores


def test_out_of_domain_predictions_can_be_allowed_explicitly(scorer):
    c = cand("long", "ATGAAAACCGCG" * 40, "MKTA" * 40)
    (p,) = scorer.annotate_candidates([c], HOST, allow_out_of_domain=True)
    assert not p.in_domain and p.usable and "ml_score" in c.scores


def test_a_non_finite_prediction_is_not_used(scorer):
    scorer.model = SimpleNamespace(predict=lambda X: np.full(len(X), np.nan))
    (p,) = scorer.score_candidates([cand("c1")], HOST)
    assert p.score is None and not p.usable and any("non-finite" in w for w in p.warnings)


def test_features_are_checked_for_compatibility_before_predicting(scorer, monkeypatch):
    # A frame missing a feature must fail loudly instead of being predicted from a shifted column set.
    from ml import ml_scorer as module
    from ml.feature_extractor import FeatureError

    original = module.align_frame
    monkeypatch.setattr(module, "align_frame", lambda df, schema: original(df.drop(columns=["gc_percent"]), schema))
    with pytest.raises(FeatureError, match="missing feature"):
        scorer.score_candidates([cand("c1")], HOST)


# ---------------------------------------------------------------- the pipeline without a model

def test_annotating_without_a_scorer_leaves_candidates_untouched():
    c = cand("c1")
    predictions, message = annotate_with_ml(None, [c], HOST)
    assert predictions == [] and "skipped" in message and c.scores == {} and "ml_usable" not in c.flags


def test_annotating_with_a_scorer_returns_no_message(scorer):
    predictions, message = annotate_with_ml(scorer, [cand("c1")], HOST)
    assert message is None and len(predictions) == 1


def test_random_forest_scorer_populates_tree_disagreement_confidence(tmp_path):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    ex = make_extractor()
    rows = make_rows(n_groups=15, per_group=3)
    X = ex.extract_frame(rows)
    y = rows["target_value"].astype(float).to_numpy()
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", RandomForestRegressor(n_estimators=20, random_state=0))])
    pipe.fit(X, y)

    meta = mv.load_metadata(save_test_model(tmp_path / "base", extractor=ex, host_counts={HOST: len(rows)})[1])
    meta.model_type = "RandomForestRegressor"
    m_path, meta_path = mv.save_model(pipe, meta, tmp_path / "rf.joblib", tmp_path / "rf.json")
    rf_scorer = MLScorer.load(ex, m_path, meta_path)

    c = cand("rf1")
    (pred,) = rf_scorer.annotate_candidates([c], HOST)
    assert pred.std is not None and pred.std >= 0.0
    assert pred.confidence is not None and 0.0 < pred.confidence <= 1.0
    assert c.scores["ml_std"] == pytest.approx(pred.std)
    assert c.scores["ml_confidence"] == pytest.approx(pred.confidence)


def test_check_ml_applicability_reports_missing_host_domain_and_reasons(tmp_path):
    from ml.ml_scorer import check_ml_applicability

    # Missing model
    missing = check_ml_applicability(
        "MKTAYIAKQR", HOST, model_path=tmp_path / "missing.joblib", metadata_path=tmp_path / "missing.json"
    )
    assert not missing.model_exists and not missing.will_execute and missing.action == "skip"
    assert missing.reason

    # Against real models/ if present, verify domain [57, 940] aa, unsupported host, and override behavior
    if mv.DEFAULT_MODEL_PATH.is_file() and mv.DEFAULT_METADATA_PATH.is_file():
        short_rep = check_ml_applicability(10, "Escherichia coli K-12")
        assert short_rep.model_exists and short_rep.host_supported
        assert short_rep.domain_min_aa == 57 and short_rep.domain_max_aa == 940
        assert short_rep.length_in_domain is False
        assert short_rep.will_execute is True and short_rep.will_affect_ranking is False
        assert short_rep.action == "execute_raw_only_out_of_domain"
        assert "[57, 940]" in short_rep.reason

        in_dom = check_ml_applicability(238, "Escherichia coli K-12")
        assert in_dom.length_in_domain is True and in_dom.will_affect_ranking is True and in_dom.action == "execute"

        unsup = check_ml_applicability(238, "Saccharomyces cerevisiae")
        assert unsup.host_supported is False and unsup.will_execute is False and unsup.action == "skip"
        assert "Saccharomyces cerevisiae" in unsup.reason

        disabled = check_ml_applicability(238, "Escherichia coli K-12", ml_enabled=False)
        assert disabled.will_execute is False and disabled.action == "skip"
