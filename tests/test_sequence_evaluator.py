import math

import pytest

from core.candidate_manager import Candidate, CandidateManager
from core.codon_mapper import codon_options
from core.dp_optimizer import DPSettings, optimize
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.sequence_evaluator import (
    HARD_CONSTRAINTS,
    EvaluationSettings,
    evaluate_candidates,
    evaluate_sequence,
    valid_candidates,
)
from services import rna_structure
from services.ranking import RankingSettings, rank_candidates
from services.rna_structure import RNASettings

PROTEIN = "MKTAYIAK"


def best_dna(usage, protein):
    return "".join(usage.best_codon(aa) for aa in protein)


def settings(**kw):
    return EvaluationSettings(**{"gc_min": 0, "gc_max": 100, **kw})


def cand(dna, protein, **kw):
    return Candidate(id=dna, dna=dna, protein=protein, gc_count=0, gc_percent=0.0, log_score=0.0, rare_codons=0, **kw)


class FakeVienna:
    @staticmethod
    def fold(seq):
        k = len(seq) // 4
        return "(" * k + "." * (len(seq) - 2 * k) + ")" * k, -0.4 * len(seq)


# ---------------------------------------------------------------- what is computed for every candidate

def test_a_valid_candidate_reports_every_metric(usage, detector):
    dna = best_dna(usage, PROTEIN)
    ev = evaluate_sequence(dna, PROTEIN, usage, detector, EvaluationSettings(gc_min=30, gc_max=70))
    assert ev.valid and not ev.problems and ev.failed_constraints == []
    assert set(ev.constraints) == set(HARD_CONSTRAINTS)
    assert ev.constraints["gc_windows"] is None and ev.constraints["allowed_codons"] is None  # not configured
    assert ev.log_score == pytest.approx(usage.score_dna(dna)) and ev.cai == pytest.approx(1.0)
    assert ev.usage_suitability == pytest.approx(1.0)
    assert ev.gc_percent == pytest.approx(100 * sum(c in "GC" for c in dna) / len(dna))
    assert ev.rare_codons == 0 and ev.rare_fraction == 0 and ev.motif_hits == [] and ev.genetic_code_table == 1


def test_cai_is_unavailable_when_no_codon_qualifies(usage, detector):
    ev = evaluate_sequence("ATGTGG", "MW", usage, detector, settings())
    assert ev.valid and math.isnan(ev.cai) and any("CAI not available" in n for n in ev.notes)


def test_sliding_window_results_are_reported(usage, detector):
    dna = best_dna(usage, PROTEIN)
    ev = evaluate_sequence(dna, PROTEIN, usage, detector, settings(window_size=9, window_gc_min=0, window_gc_max=100))
    assert ev.window_ok is True and ev.window_violations == [] and ev.window_violation_count == 0
    assert ev.window_gc_min is not None and 0 <= ev.window_gc_min <= ev.window_gc_max <= 100
    tight = evaluate_sequence(dna, PROTEIN, usage, detector, settings(window_size=9, window_gc_min=45, window_gc_max=55))
    assert tight.window_ok is False and tight.window_violation_count == len(tight.window_violations) > 0
    v = tight.window_violations[0]
    assert v.end - v.start == 9 and v.kind in ("below", "above")
    assert "gc_windows" in tight.failed_constraints and not tight.valid


def test_window_longer_than_the_sequence_does_not_apply(usage, detector):
    ev = evaluate_sequence("ATGAAA", "MK", usage, detector, settings(window_size=100))
    assert ev.window_ok is None and ev.valid and ev.window_gc_min is None


def test_motif_status_names_positions_and_strands(usage):
    det = MotifDetector(parse_custom_motifs("AAAACC"))
    ev = evaluate_sequence("ATGAAAACC", "MKT", usage, det, settings())
    assert ev.motif_hits == ["AAAACC@3"] and not ev.motifs_ok and "motifs" in ev.failed_constraints
    assert [(m.name, m.start, m.end, m.strand) for m in ev.motif_matches] == [("AAAACC", 3, 9, "+")]


def test_gc_range_failure(usage, detector):
    ev = evaluate_sequence(best_dna(usage, PROTEIN), PROTEIN, usage, detector, EvaluationSettings(gc_min=80, gc_max=90))
    assert not ev.gc_in_range and ev.gc_deviation > 0 and ev.gc_suitability == 0 and "gc_range" in ev.failed_constraints


def test_host_codon_restriction(usage, detector):
    s = settings(min_relative_adaptiveness=0.5)  # only codons at least half as frequent as the best synonym
    assert evaluate_sequence("CTGCTG", "LL", usage, detector, s).allowed_codons_ok is True
    ev = evaluate_sequence("CTGCTA", "LL", usage, detector, s)
    assert ev.allowed_codons_ok is False and not ev.valid and any("CTA@2" in p for p in ev.problems)
    assert evaluate_sequence("CTGCTA", "LL", usage, detector, settings()).allowed_codons_ok is None  # off by default


# ---------------------------------------------------------------- a high score never compensates for a failed constraint

@pytest.mark.parametrize("failure", ["translation", "gc", "motif", "window", "codons", "stop"])
def test_each_hard_constraint_alone_rejects_a_candidate(usage, failure):
    dna, protein, det, kw = best_dna(usage, PROTEIN), PROTEIN, MotifDetector(), dict(gc_min=0, gc_max=100)
    if failure == "translation":
        dna = dna[:-3] + "CGT"
    elif failure == "gc":
        kw = dict(gc_min=90, gc_max=100)
    elif failure == "motif":
        det = MotifDetector(parse_custom_motifs(dna[3:9]))
    elif failure == "window":
        kw.update(window_size=6, window_gc_min=99, window_gc_max=100)
    elif failure == "codons":
        dna = dna[:-1]
    elif failure == "stop":
        dna += "TAA"
    ev = evaluate_sequence(dna, protein, usage, det, EvaluationSettings(**kw))
    assert not ev.valid and ev.problems


def test_perfect_scores_do_not_rescue_a_failed_constraint(usage, detector):
    dna = best_dna(usage, PROTEIN)  # best codon everywhere: CAI 1, suitability 1
    ev = evaluate_sequence(dna, PROTEIN, usage, detector, EvaluationSettings(gc_min=80, gc_max=90))
    assert ev.cai == pytest.approx(1.0) and ev.usage_suitability == pytest.approx(1.0)
    assert not ev.valid and ev.failed_constraints == ["gc_range"]


def test_poor_scores_do_not_invalidate_a_candidate(usage):
    worst = "".join(min(c, key=usage.frequency) for c in codon_options(PROTEIN))
    ev = evaluate_sequence(worst, PROTEIN, usage, MotifDetector(), settings())
    assert ev.valid and ev.cai < 0.6 and ev.usage_suitability == pytest.approx(0.0)  # soft metrics only


def test_the_evaluator_ignores_what_the_candidate_claims_about_itself(usage, detector):
    liar = cand(best_dna(usage, PROTEIN)[:-3] + "CGT", PROTEIN)
    liar.gc_percent, liar.log_score, liar.rare_codons = 50.0, 999.0, 0  # bookkeeping that would pass any check
    valid, rejected = evaluate_candidates([liar], usage, detector, settings())
    assert valid == [] and rejected[0][0] is liar and liar.flags["valid"] is False
    assert liar.scores["log_score"] != 999.0  # overwritten by an independent calculation


def test_rejected_candidates_are_excluded_from_ranking_whatever_their_scores(usage, detector):
    good = cand(best_dna(usage, PROTEIN), PROTEIN)
    bad = cand(best_dna(usage, PROTEIN)[:-3] + "CGT", PROTEIN)
    valid, rejected = evaluate_candidates([good, bad], usage, detector, settings())
    assert valid == [good] and rejected[0][0] is bad
    bad.scores.update(cai=10.0, gc_suitability=10.0)  # an enormous score cannot readmit it
    good.scores.update(cai=0.1, gc_suitability=0.1)
    for weights in (None, {"cai": 1000.0}, {"gc_suitability": 1000.0}):
        res = rank_candidates([good, bad], RankingSettings(objectives=("cai", "gc_suitability"), weights=weights))
        assert res.ranked == [good] and res.rejected == [bad] and "excluded" in res.messages[0]
        assert bad.flags.get("rank") is None


def test_ranking_requires_evaluated_candidates_by_default():
    unevaluated = cand("AAA", "K", scores={"cai": 1.0})
    res = rank_candidates([unevaluated], RankingSettings(objectives=("cai",)))
    assert res.ranked == [] and res.rejected == [unevaluated]
    lenient = rank_candidates([unevaluated], RankingSettings(objectives=("cai",), require_evaluation=False))
    assert lenient.ranked == [unevaluated]


def test_valid_candidates_helper_drops_failed_and_unevaluated(usage, detector):
    good = cand(best_dna(usage, PROTEIN), PROTEIN)
    bad = cand("ATG", PROTEIN)
    fresh = cand("AAA", "K")
    evaluate_candidates([good, bad], usage, detector, settings())
    assert valid_candidates([good, bad, fresh]) == [good]


# ---------------------------------------------------------------- RNA data is added, never decisive

def test_rna_mfe_and_structure_for_a_single_sequence(usage, detector, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeVienna)
    dna = best_dna(usage, PROTEIN)
    ev = evaluate_sequence(dna, PROTEIN, usage, detector, settings(), RNASettings())
    assert ev.rna_available is True and ev.rna_mfe == pytest.approx(-0.4 * len(dna))
    assert ev.rna_mfe_per_nt == pytest.approx(-0.4) and len(ev.rna_structure) == len(dna)


def test_missing_viennarna_leaves_a_note_and_does_not_affect_validity(usage, detector, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    ev = evaluate_sequence(best_dna(usage, PROTEIN), PROTEIN, usage, detector, settings(), RNASettings())
    assert ev.rna_available is False and ev.rna_mfe is None and ev.valid
    assert any("ViennaRNA" in n for n in ev.notes)
    assert evaluate_sequence(best_dna(usage, PROTEIN), PROTEIN, usage, detector, settings()).rna_available is None


def test_a_failing_fold_does_not_decide_validity(usage, detector, monkeypatch):
    class Broken:
        @staticmethod
        def fold(seq):
            raise RuntimeError("boom")

    monkeypatch.setattr(rna_structure, "_RNA", Broken)
    ev = evaluate_sequence(best_dna(usage, PROTEIN), PROTEIN, usage, detector, settings(), RNASettings())
    assert ev.valid and ev.rna_mfe is None and any("RNA folding failed" in n for n in ev.notes)


def test_rna_runs_only_for_candidates_that_passed(usage, detector, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeVienna)
    good = cand(best_dna(usage, PROTEIN), PROTEIN)
    bad = cand(best_dna(usage, PROTEIN)[:-3] + "CGT", PROTEIN)
    valid, _ = evaluate_candidates([good, bad], usage, detector, settings(), RNASettings())
    assert valid == [good] and "mfe" in good.scores and "mfe" not in bad.scores
    assert good.flags["rna_structure"] and good.flags["rna_status"] == "ViennaRNA available"


def test_real_viennarna_when_installed(usage, detector):
    pytest.importorskip("RNA")
    dna = best_dna(usage, PROTEIN)
    ev = evaluate_sequence(dna, PROTEIN, usage, detector, settings(), RNASettings())
    assert ev.rna_available and ev.rna_mfe <= 0 and len(ev.rna_structure) == len(dna)


# ---------------------------------------------------------------- candidates and settings

def test_candidate_flags_and_scores_are_written(usage, detector):
    c = cand(best_dna(usage, PROTEIN), PROTEIN)
    evaluate_candidates([c], usage, detector, settings())
    assert c.flags["valid"] is True and c.flags["failed_constraints"] == [] and c.flags["constraints"]["translation"]
    assert {"cai", "log_score", "usage_suitability", "gc_percent", "gc_suitability", "rare_fraction"} <= set(c.scores)
    bad = cand("ATGAAATAA", "MK")
    evaluate_candidates([bad], usage, detector, settings())
    assert set(bad.flags["failed_constraints"]) == {"translation", "stop_policy"}


def test_from_dp_copies_the_dp_constraints():
    dp = DPSettings(gc_min=45, gc_max=58, window_size=12, window_gc_min=30, window_gc_max=75,
                    min_relative_adaptiveness=0.3, rare_threshold=0.1)
    s = EvaluationSettings.from_dp(dp, stop_policy="require")
    assert (s.gc_min, s.gc_max, s.window_size, s.window_bounds) == (45, 58, 12, (30, 75))
    assert s.min_relative_adaptiveness == 0.3 and s.rare_threshold == 0.1 and s.stop_policy == "require"


def test_settings_validation():
    for kw in ({"gc_min": 60, "gc_max": 40}, {"gc_max": 101}, {"min_relative_adaptiveness": 2}):
        with pytest.raises(ValueError):
            EvaluationSettings(**kw)


def test_every_dp_candidate_passes_independent_validation(usage, detector):
    dp = DPSettings(gc_min=45, gc_max=60, window_size=12, window_gc_min=30, window_gc_max=75,
                    min_relative_adaptiveness=0.2, archive_limit=20)
    res = optimize("MKTAYIAKQR*", usage, detector, dp)
    mgr = CandidateManager("MKTAYIAKQR*")
    mgr.add_labels(res.labels)
    cands = mgr.select()
    valid, rejected = evaluate_candidates(cands, usage, detector, EvaluationSettings.from_dp(dp))
    assert cands and not rejected and len(valid) == len(cands)
    assert all(c.flags["constraints"]["gc_windows"] is True for c in valid)
