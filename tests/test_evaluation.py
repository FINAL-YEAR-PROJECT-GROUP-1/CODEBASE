import math

import pytest

from core.candidate_manager import Candidate
from core.codon_mapper import codon_options
from core.dp_optimizer import DPSettings, optimize
from core.candidate_manager import CandidateManager
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.sequence_evaluator import EvaluationSettings, evaluate_candidates, evaluate_sequence
from services import rna_structure
from services.ranking import RankingSettings, codon_distance, rank_candidates
from services.rna_structure import RNASettings, annotate_candidates, fold_dna, get_status, rna_suitability

PROTEIN = "MKTAYIAK"
GOOD = "ATGAAAACCGCGTATATTGCGAAA"  # all best codons; GC 37.5%


def settings(**kw):
    return EvaluationSettings(**{"gc_min": 35, "gc_max": 60, **kw})


def cand(dna, **scores):
    return Candidate(id=dna, dna=dna, protein="MK", gc_count=0, gc_percent=0.0,
                     log_score=0.0, rare_codons=0, scores=dict(scores), flags={"valid": True})


# ---------------------------------------------------------------- evaluator

def test_valid_sequence_passes_everything(usage, detector):
    ev = evaluate_sequence(GOOD, PROTEIN, usage, detector, settings())
    assert ev.valid and not ev.problems and ev.window_ok is None
    assert ev.cai == pytest.approx(1.0) and 0 < ev.gc_suitability < 1
    assert ev.log_score == pytest.approx(usage.score_dna(GOOD))


def test_translation_mismatch_is_caught(usage, detector):
    bad = GOOD[:-3] + "CGT"  # Lys -> Arg
    ev = evaluate_sequence(bad, PROTEIN, usage, detector, settings())
    assert not ev.translation_ok and not ev.valid and "translation mismatch" in ev.problems[0]


def test_gc_out_of_range(usage, detector):
    ev = evaluate_sequence(GOOD, PROTEIN, usage, detector, settings(gc_min=60, gc_max=70))
    assert not ev.gc_in_range and ev.gc_deviation > 0 and ev.gc_suitability == 0


def test_motif_detected(usage):
    det = MotifDetector(parse_custom_motifs("AAAACC"))
    ev = evaluate_sequence(GOOD, PROTEIN, usage, det, settings())
    assert ev.motif_hits == ["AAAACC@3"] and not ev.valid


def test_window_checked_only_when_sequence_is_long_enough(usage, detector):
    long_ev = evaluate_sequence(GOOD, PROTEIN, usage, detector, settings(window_size=12, window_gc_min=45, window_gc_max=60))
    assert long_ev.window_ok is False and long_ev.window_violation_count > 0 and not long_ev.valid
    short_ev = evaluate_sequence(GOOD, PROTEIN, usage, detector, settings(window_size=100))
    assert short_ev.window_ok is None and short_ev.valid


def test_malformed_dna_does_not_raise(usage, detector):
    assert not evaluate_sequence("ATGNNN", "MK", usage, detector, settings()).valid
    assert not evaluate_sequence("ATGA", "M", usage, detector, settings()).valid


def test_evaluate_candidates_splits_and_annotates(usage, detector):
    good = Candidate("g", GOOD, PROTEIN, 0, 0.0, 0.0, 0)
    bad = Candidate("b", GOOD[:-3] + "CGT", PROTEIN, 0, 0.0, 0.0, 0)
    valid, rejected = evaluate_candidates([good, bad], usage, detector, settings())
    assert valid == [good] and rejected[0][0] is bad and rejected[0][1]
    assert good.flags["valid"] and not bad.flags["valid"]
    assert {"cai", "gc_suitability", "gc_percent"} <= set(good.scores)


def test_evaluator_confirms_every_dp_candidate(usage, detector):
    dp = DPSettings(gc_min=45, gc_max=60, window_size=12, window_gc_min=30, window_gc_max=75, archive_limit=20)
    res = optimize(PROTEIN, usage, detector, dp)
    mgr = CandidateManager(PROTEIN)
    mgr.add_labels(res.labels)
    cands = mgr.select()
    valid, rejected = evaluate_candidates(cands, usage, detector, EvaluationSettings.from_dp(dp))
    assert cands and not rejected and len(valid) == len(cands)


# ---------------------------------------------------------------- RNA

class FakeRNA:
    __version__ = "fake-1.0"
    seen = []

    @staticmethod
    def fold(seq):
        FakeRNA.seen.append(seq)
        k = len(seq) // 4  # balanced dot-bracket: k pairs, half the bases paired
        return "(" * k + "." * (len(seq) - 2 * k) + ")" * k, -0.4 * len(seq)


def test_rna_unavailable_degrades_cleanly(monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    c = cand(GOOD)
    status = annotate_candidates([c], RNASettings())
    assert not status.available and "not installed" in status.message
    assert "mfe" not in c.scores and fold_dna(GOOD) is None and not get_status().available


def test_rna_fake_backend_annotates(monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeRNA)
    FakeRNA.seen.clear()
    c = cand(GOOD)
    status = annotate_candidates([c], RNASettings(window=12, mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3))
    assert status.available and status.version == "fake-1.0"
    assert FakeRNA.seen == [GOOD[:12].replace("T", "U")]  # transcribed and windowed
    assert c.scores["mfe"] == pytest.approx(-4.8) and c.scores["mfe_per_nt"] == pytest.approx(-0.4)
    assert c.scores["paired_fraction"] == 0.5 and c.scores["rna_suitability"] == 1.0
    assert len(c.flags["rna_structure"]) == 12


def test_rna_suitability_interval():
    s = RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3, softness=0.1)
    assert rna_suitability(-0.4, s) == 1.0
    assert rna_suitability(-0.1, s) == pytest.approx(math.exp(-2.0))
    assert rna_suitability(-0.9, s) == pytest.approx(math.exp(-4.0))  # too stable is penalised too
    assert rna_suitability(-0.4, RNASettings()) is None


def test_rna_settings_validation_and_disabled(monkeypatch):
    with pytest.raises(ValueError):
        RNASettings(mfe_per_nt_min=-0.5)
    with pytest.raises(ValueError):
        RNASettings(mfe_per_nt_min=0, mfe_per_nt_max=-1)
    monkeypatch.setattr(rna_structure, "_RNA", FakeRNA)
    c = cand(GOOD)
    assert "disabled" in annotate_candidates([c], RNASettings(enabled=False)).message
    assert "mfe" not in c.scores


def test_rna_fold_error_is_isolated(monkeypatch):
    class Broken:
        @staticmethod
        def fold(seq):
            raise RuntimeError("boom")

    monkeypatch.setattr(rna_structure, "_RNA", Broken)
    c = cand(GOOD)
    status = annotate_candidates([c], RNASettings())
    assert "failed" in status.message and c.flags["rna_error"] == "boom"


def test_real_viennarna_if_installed():
    pytest.importorskip("RNA")
    res = fold_dna("GGGGAAAACCCC")
    assert res is not None and len(res.structure) == 12 and res.mfe <= 0


# ---------------------------------------------------------------- ranking

def test_pareto_ranks_and_front():
    a = cand("AAA" * 2, cai=0.9, gc_suitability=0.5)
    b = cand("AAG" * 2, cai=0.8, gc_suitability=0.9)
    c = cand("AAC" * 2, cai=0.7, gc_suitability=0.4)  # dominated by a and b
    res = rank_candidates([a, b, c], RankingSettings(objectives=("cai", "gc_suitability")))
    assert {x.dna for x in res.front} == {a.dna, b.dna}
    assert c.flags["pareto_rank"] == 1 and [x.flags["rank"] for x in res.ranked] == [1, 2, 3]
    assert res.ranked[-1] is c


def test_weighted_sort_prefers_heavier_objective():
    a = cand("AAAAAA", cai=0.9, gc_suitability=0.1)
    b = cand("AAGAAG", cai=0.5, gc_suitability=0.9)
    cfg = RankingSettings(objectives=("cai", "gc_suitability"), weights={"gc_suitability": 5}, sort_by="weighted")
    assert rank_candidates([a, b], cfg).ranked[0] is b
    cfg = RankingSettings(objectives=("cai", "gc_suitability"), weights={"cai": 5}, sort_by="weighted")
    assert rank_candidates([a, b], cfg).ranked[0] is a
    assert 0 <= a.scores["weighted_score"] <= 1


def test_unavailable_objectives_are_skipped_and_reported():
    a = cand("AAAAAA", cai=0.9, gc_suitability=0.5, rna_suitability=0.8)
    b = cand("AAGAAG", cai=0.8, gc_suitability=0.9)  # no RNA score
    res = rank_candidates([a, b], RankingSettings(objectives=("cai", "gc_suitability", "rna_suitability", "ml_score")))
    assert res.active_objectives == ("cai", "gc_suitability")
    assert set(res.skipped_objectives) == {"rna_suitability", "ml_score"} and res.messages


def test_nan_objective_is_skipped():
    a = cand("AAAAAA", cai=float("nan"), gc_suitability=0.5)
    res = rank_candidates([a], RankingSettings(objectives=("cai", "gc_suitability")))
    assert res.active_objectives == ("gc_suitability",)


def test_diversity_filter_and_top_k():
    a = cand("AAAAAAAAA", cai=0.9, gc_suitability=0.9)
    near = cand("AAAAAAAAG", cai=0.8, gc_suitability=0.8)  # 1 codon from a
    far = cand("GGGGGGGGG", cai=0.7, gc_suitability=0.7)
    cfg = RankingSettings(objectives=("cai", "gc_suitability"), min_codon_distance=2)
    res = rank_candidates([a, near, far], cfg)
    assert [x.dna for x in res.ranked] == [a.dna, far.dna] and res.removed_by_diversity == 1
    assert len(rank_candidates([a, near, far], RankingSettings(objectives=("cai",), top_k=1)).ranked) == 1
    assert codon_distance("AAAAAAAAA", "AAAAAAAAG") == 1


def test_ranking_errors_and_empty():
    assert rank_candidates([]).ranked == []
    with pytest.raises(ValueError, match="none of the requested"):
        rank_candidates([cand("AAA")])
    with pytest.raises(ValueError):
        RankingSettings(objectives=("bogus",))
    with pytest.raises(ValueError):
        RankingSettings(weights={"cai": -1})
    with pytest.raises(ValueError):
        rank_candidates([cand("AAA", cai=1.0)], RankingSettings(objectives=("cai",), weights={"cai": 0}))


def test_full_pipeline_dp_to_ranking(usage, detector, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeRNA)
    dp = DPSettings(gc_min=45, gc_max=60, archive_limit=20)
    res = optimize(PROTEIN, usage, detector, dp)
    mgr = CandidateManager(PROTEIN, "p", pool_limit=30, gc_target=(45, 60))
    mgr.add_labels(res.labels)
    valid, rejected = evaluate_candidates(mgr.select(), usage, detector, EvaluationSettings.from_dp(dp))
    annotate_candidates(valid, RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3))
    ranking = rank_candidates(valid, RankingSettings(min_codon_distance=1, top_k=5))
    assert not rejected and ranking.ranked and len(ranking.ranked) <= 5
    assert set(ranking.active_objectives) == {"usage_suitability", "gc_suitability", "rna_suitability"}
    assert [c.flags["rank"] for c in ranking.ranked] == list(range(1, len(ranking.ranked) + 1))
