import math

import pytest

from core.candidate_manager import Candidate, CandidateManager
from core.dp_optimizer import DPSettings, optimize
from core.motif_detector import MotifDetector
from core.sequence_evaluator import HARD_CONSTRAINTS, EvaluationSettings
from ml.ml_scorer import MLScorer
from services import ranking as ranking_module
from services import rna_structure
from services.ranking import (
    APPROXIMATION_NOTE,
    DEFAULT_OBJECTIVES,
    KNOWN_OBJECTIVES,
    RankingSettings,
    SearchLimits,
    finalize_ranking,
    rank_candidates,
)
from services.rna_structure import RNASettings
from tests.conftest import HOST
from tests.ml_testdata import make_extractor, make_rows, save_test_model

FOUR = ("usage_suitability", "gc_suitability", "rna_suitability", "ml_score")


def dna_for(i):
    """A distinct 6-codon DNA per index (tests only), so candidates differ and can be tie-broken."""
    codons = ("AAA", "AAG", "AAC", "AAT")
    return "".join(codons[(i // 4 ** k) % 4] for k in range(6))


def c(i, valid=True, **scores):
    flags = {} if valid is None else {"valid": valid}
    return Candidate(f"c{i}", dna_for(i), "KKKKKK", 0, 0.0, 0.0, 0, scores=dict(scores), flags=flags)


def four(i, u, g, r, m, **kw):
    return c(i, usage_suitability=u, gc_suitability=g, rna_suitability=r, ml_score=m, **kw)


class FakeRNA:
    @staticmethod
    def fold(seq):
        k = len(seq) // 4
        return "(" * k + "." * (len(seq) - 2 * k) + ")" * k, -0.4 * len(seq)


# ---------------------------------------------------------------- the objectives

def test_default_objectives_are_usage_gc_rna_and_ml():
    assert DEFAULT_OBJECTIVES == FOUR and RankingSettings().objectives == FOUR
    assert "cai" in KNOWN_OBJECTIVES and "cai" not in DEFAULT_OBJECTIVES  # optional, strongly tied to usage


def test_all_four_objectives_take_part_in_the_pareto_analysis():
    a, b, cc, d = four(1, .9, .5, .5, .5), four(2, .5, .9, .5, .5), four(3, .5, .5, .9, .5), four(4, .5, .5, .5, .9)
    dominated = four(5, .4, .4, .4, .4)
    res = rank_candidates([a, b, cc, d, dominated])
    assert res.active_objectives == FOUR and res.n_candidates == 5 and res.n_non_dominated == 4
    assert {x.id for x in res.front} == {"c1", "c2", "c3", "c4"}  # each is the strongest on a different objective
    assert dominated.flags["pareto_front"] is False and dominated.flags["dominated_by_count"] == 4


@pytest.mark.parametrize("objective, expected_front", [
    ("usage_suitability", {"c1"}), ("gc_suitability", {"c2"}), ("rna_suitability", {"c3"}), ("ml_score", {"c4"}),
])
def test_each_objective_alone_changes_who_is_non_dominated(objective, expected_front):
    cands = [four(1, .9, .5, .5, .5), four(2, .5, .9, .5, .5), four(3, .5, .5, .9, .5), four(4, .5, .5, .5, .9)]
    res = rank_candidates(cands, RankingSettings(objectives=(objective,)))
    assert {x.id for x in res.front} == expected_front


def test_equal_score_vectors_do_not_dominate_each_other():
    a, twin = four(1, .9, .5, .5, .5), four(2, .9, .5, .5, .5)
    res = rank_candidates([a, twin])
    assert res.n_non_dominated == 2 and a.flags["dominated_by_count"] == 0 == twin.flags["dominated_by_count"]


def test_optional_cai_objective():
    a, b = c(1, cai=0.9, usage_suitability=0.5), c(2, cai=0.7, usage_suitability=0.9)
    assert [x.id for x in rank_candidates([a, b], RankingSettings(objectives=("cai",))).front] == ["c1"]
    assert [x.id for x in rank_candidates([a, b], RankingSettings(objectives=("usage_suitability",))).front] == ["c2"]


def test_unavailable_or_non_finite_objectives_are_skipped_and_reported():
    a, b = four(1, .9, .5, .5, .5), four(2, .5, .9, .5, math.nan)
    b.scores.pop("rna_suitability")
    res = rank_candidates([a, b])
    assert res.active_objectives == ("usage_suitability", "gc_suitability")
    assert set(res.skipped_objectives) == {"rna_suitability", "ml_score"}
    assert any("'ml_score' skipped" in m for m in res.messages)


def test_no_available_objective_is_an_error():
    with pytest.raises(ValueError, match="none of the requested"):
        rank_candidates([c(1)])


# ---------------------------------------------------------------- hard constraints stay separate

@pytest.mark.parametrize("name", HARD_CONSTRAINTS)
def test_a_hard_constraint_cannot_be_an_objective(name):
    with pytest.raises(ValueError, match="hard constraint, not an objective"):
        RankingSettings(objectives=(name,))


def test_invalid_candidates_are_removed_before_any_objective_is_used():
    good = four(1, .5, .5, .5, .5)
    failed = four(2, 1.0, 1.0, 1.0, 1.0, valid=False)  # the strongest scores in the pool, but a hard constraint failed
    res = rank_candidates([good, failed])
    assert res.ranked == [good] and res.rejected == [failed] and res.n_candidates == 1
    assert "pareto_front" not in failed.flags and "rank" not in failed.flags and "weighted_score" not in failed.scores


def test_a_rejected_candidate_does_not_change_the_others_analysis():
    pool = [four(1, .9, .4, .5, .5), four(2, .4, .9, .5, .5), four(3, .3, .3, .5, .5)]
    alone = rank_candidates(pool)
    snapshot = {x.id: (x.flags["pareto_rank"], x.scores["weighted_score"]) for x in pool}
    extreme = four(9, 1.0, 1.0, 1.0, 1.0, valid=False)
    again = rank_candidates(pool + [extreme])
    assert {x.id: (x.flags["pareto_rank"], x.scores["weighted_score"]) for x in pool} == snapshot
    assert [x.id for x in again.ranked] == [x.id for x in alone.ranked]


def test_a_soft_zero_is_not_a_failure():
    zero_gc = four(1, .9, 0.0, .5, .5)  # gc_suitability 0, but every hard constraint passed
    res = rank_candidates([zero_gc, four(2, .5, .5, .5, .5)])
    assert zero_gc in res.ranked and zero_gc.flags["valid"] is True


def test_ranking_never_alters_validity():
    cands = [four(1, .9, .9, .9, .9), four(2, .1, .1, .1, .1)]
    rank_candidates(cands)
    assert all(x.flags["valid"] is True for x in cands)


def test_unevaluated_candidates_are_not_ranked_by_default():
    fresh = c(1, valid=None, usage_suitability=1.0)
    res = rank_candidates([fresh], RankingSettings(objectives=("usage_suitability",)))
    assert res.ranked == [] and res.rejected == [fresh]
    lenient = rank_candidates([fresh], RankingSettings(objectives=("usage_suitability",), require_evaluation=False))
    assert lenient.ranked == [fresh]
    failed = c(2, valid=False, usage_suitability=1.0)
    assert rank_candidates([failed], RankingSettings(objectives=("usage_suitability",), require_evaluation=False)).ranked == []


# ---------------------------------------------------------------- non-dominated identification

def test_pareto_ranks_flags_and_dominator_counts():
    a, b, cc, d = (c(i, usage_suitability=u, gc_suitability=g) for i, (u, g) in enumerate(
        [(.9, .9), (.8, .8), (.7, .95), (.1, .1)], 1))
    res = rank_candidates([a, b, cc, d], RankingSettings(objectives=("usage_suitability", "gc_suitability")))
    assert [x.flags["pareto_rank"] for x in (a, b, cc, d)] == [0, 1, 0, 2]
    assert [x.flags["pareto_front"] for x in (a, b, cc, d)] == [True, False, True, False]
    assert [x.flags["dominated_by_count"] for x in (a, b, cc, d)] == [0, 1, 0, 3]
    assert {x.id for x in res.front} == {"c1", "c3"} and res.n_non_dominated == 2


def test_trimming_the_list_does_not_hide_how_many_are_non_dominated():
    cands = [four(i, .1 * i, 1 - .1 * i, .5, .5) for i in range(1, 6)]  # five mutually non-dominated trade-offs
    res = rank_candidates(cands, RankingSettings(top_k=2))
    assert len(res.ranked) == 2 and len(res.front) == 2 and res.n_non_dominated == 5


def test_diversity_filter_and_ranks():
    a, near, far = c(0, usage_suitability=.9), c(1, usage_suitability=.8), c(255, usage_suitability=.7)
    res = rank_candidates([a, near, far], RankingSettings(objectives=("usage_suitability",), min_codon_distance=3))
    assert [x.id for x in res.ranked] == ["c0", "c255"] and res.removed_by_diversity == 1
    assert [x.flags["rank"] for x in res.ranked] == [1, 2]


# ---------------------------------------------------------------- optional user preferences

def test_weights_change_the_order_but_not_who_is_non_dominated():
    a, b = four(1, .9, .1, .5, .5), four(2, .1, .9, .5, .5)
    usage_first = rank_candidates([a, b], RankingSettings(weights={"usage_suitability": 10}, sort_by="weighted"))
    gc_first = rank_candidates([a, b], RankingSettings(weights={"gc_suitability": 10}, sort_by="weighted"))
    assert usage_first.ranked[0] is a and gc_first.ranked[0] is b
    assert {x.id for x in usage_first.front} == {x.id for x in gc_first.front} == {"c1", "c2"}


def test_pareto_mode_puts_the_front_first_then_applies_preferences():
    front_low, front_high, dominated = four(1, .9, .1, .5, .5), four(2, .1, .9, .5, .5), four(3, .05, .05, .5, .5)
    res = rank_candidates([dominated, front_low, front_high], RankingSettings(weights={"gc_suitability": 5}))
    assert [x.id for x in res.ranked] == ["c2", "c1", "c3"]


def test_weighted_scores_are_relative_to_the_pool():
    a, b = four(1, .9, .9, .9, .9), four(2, .1, .1, .1, .1)
    rank_candidates([a, b])
    assert a.scores["weighted_score"] == pytest.approx(1.0) and b.scores["weighted_score"] == pytest.approx(0.0)
    only = four(3, .3, .3, .3, .3)
    rank_candidates([only])
    assert only.scores["weighted_score"] == 1.0  # a lone candidate has nothing to be compared with


def test_zero_weight_removes_an_objectives_influence_on_the_order():
    a, b = four(1, .9, .1, .5, .5), four(2, .1, .9, .5, .5)
    res = rank_candidates([a, b], RankingSettings(weights={"gc_suitability": 0}, sort_by="weighted"))
    assert res.ranked[0] is a


def test_invalid_preference_settings():
    for kw in ({"weights": {"usage_suitability": -1}}, {"weights": {"usage_suitability": math.nan}},
               {"weights": {"nope": 1}}, {"objectives": ("usage_suitability", "usage_suitability")},
               {"objectives": ("bogus",)}, {"sort_by": "best"}, {"top_k": 0}, {"min_codon_distance": -1}):
        with pytest.raises(ValueError):
            RankingSettings(**kw)
    with pytest.raises(ValueError, match="sum to zero"):
        rank_candidates([four(1, .5, .5, .5, .5)], RankingSettings(weights={n: 0 for n in FOUR}))


# ---------------------------------------------------------------- no claim of a universally best candidate

def test_the_result_never_calls_a_candidate_universally_best():
    res = rank_candidates([four(1, .9, .1, .5, .5), four(2, .1, .9, .5, .5)])
    assert "no single candidate is universally best" in res.statement
    assert "2 of 2 candidates are non-dominated" in res.statement
    assert res.statement.count("best") == res.statement.count("universally best")  # only ever in the negation


def test_a_single_non_dominated_candidate_is_still_not_called_best():
    res = rank_candidates([four(1, .9, .9, .9, .9), four(2, .1, .1, .1, .1)])
    assert res.n_non_dominated == 1 and "does not make it the universally best" in res.statement
    assert res.statement.count("best") == res.statement.count("universally best")


def test_no_result_field_or_flag_is_named_best():
    res = rank_candidates([four(1, .9, .1, .5, .5), four(2, .1, .9, .5, .5)])
    assert not [f for f in vars(res) if "best" in f]
    assert not [k for x in res.ranked for k in list(x.flags) + list(x.scores) if "best" in k]
    assert rank_candidates([]).statement == "No candidates were ranked."


# ---------------------------------------------------------------- the search is approximate

def test_the_approximation_is_always_stated():
    res = rank_candidates([four(1, .5, .5, .5, .5)])
    assert APPROXIMATION_NOTE in res.notes and "approximate" in APPROXIMATION_NOTE
    assert "archive limits" in APPROXIMATION_NOTE and "candidate-pool limit" in APPROXIMATION_NOTE
    assert "approximate" in ranking_module.__doc__ and "candidate pool" in ranking_module.__doc__


def test_truncation_is_reported_with_the_limits_involved():
    limits = SearchLimits(archive_limit=50, archive_truncated=True, pool_limit=200, pool_truncated=True,
                          near_duplicates_skipped=7)
    res = rank_candidates([four(1, .5, .5, .5, .5)], search_limits=limits)
    text = " ".join(res.notes)
    assert "archive limit (50)" in text and "pool limit (200)" in text and "7 near-identical" in text
    assert res.search_limits is limits
    assert len(rank_candidates([four(1, .5, .5, .5, .5)], search_limits=SearchLimits()).notes) == 1


def test_limits_are_read_from_a_real_dp_run_and_pool(usage, detector):
    dp = optimize("MKTAYIAKQR", usage, detector, DPSettings(gc_min=40, gc_max=65, archive_limit=1))
    mgr = CandidateManager("MKTAYIAKQR", pool_limit=2)
    mgr.add_labels(dp.labels)
    mgr.select()
    limits = SearchLimits.from_runs(dp, mgr)
    assert limits.archive_limit == 1 and limits.pool_limit == 2
    assert limits.archive_truncated == dp.approximate and limits.pool_truncated == mgr.truncated
    assert SearchLimits.from_runs() == SearchLimits()


# ---------------------------------------------------------------- the final stages run in order

class FakeScorer:
    """Records what it was given: it must run after hard constraints and RNA, on valid candidates only."""

    def __init__(self):
        self.seen = []

    def annotate_candidates(self, candidates, host, allow_out_of_domain=False):
        for cand in candidates:
            self.seen.append((cand.id, cand.flags.get("valid"), "mfe" in cand.scores))
            cand.scores["ml_score"] = cand.scores["gc_percent"] / 100
        return []


@pytest.fixture
def evaluated_pool(usage, detector):
    dp = DPSettings(gc_min=45, gc_max=60, archive_limit=20)
    res = optimize("MKTAYIAKQR*", usage, detector, dp)
    mgr = CandidateManager("MKTAYIAKQR*", "p", pool_limit=8)
    mgr.add_labels(res.labels)
    cands = mgr.select()
    bad = Candidate("bad", cands[0].dna[:-3] + "CGT", cands[0].protein, 0, 0.0, 0.0, 0)  # stop codon -> Arg
    return dp, res, mgr, cands, bad


def test_final_ranking_runs_constraints_then_rna_then_ml_then_pareto(usage, detector, evaluated_pool, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeRNA)
    dp, res, mgr, cands, bad = evaluated_pool
    scorer = FakeScorer()
    final = finalize_ranking(
        cands + [bad], usage, detector, EvaluationSettings.from_dp(dp),
        RankingSettings(), RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3), scorer, HOST,
        SearchLimits.from_runs(res, mgr),
    )
    assert [r[0].id for r in final.rejected] == ["bad"] and len(final.valid) == len(cands)
    assert scorer.seen and all(valid is True and has_rna for _, valid, has_rna in scorer.seen)  # after both
    assert "bad" not in [cid for cid, *_ in scorer.seen]  # invalid candidates are never scored
    assert set(final.result.active_objectives) == set(FOUR)
    assert final.result.ranked and all("pareto_front" in x.flags for x in final.result.ranked)
    assert APPROXIMATION_NOTE in final.result.notes and "rejected by hard constraints" in " ".join(final.messages)


def test_final_ranking_without_a_model_skips_the_ml_objective(usage, detector, evaluated_pool, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeRNA)
    dp, res, mgr, cands, bad = evaluated_pool
    final = finalize_ranking(cands, usage, detector, EvaluationSettings.from_dp(dp),
                             rna_settings=RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3))
    assert "ml_score" in final.result.skipped_objectives and "ml_score" not in final.result.active_objectives
    assert any("ML scoring skipped" in m for m in final.messages)
    assert final.result.ranked


def test_final_ranking_without_rna_skips_the_rna_objective(usage, detector, evaluated_pool):
    dp, res, mgr, cands, bad = evaluated_pool
    final = finalize_ranking(cands, usage, detector, EvaluationSettings.from_dp(dp))
    assert set(final.result.skipped_objectives) == {"rna_suitability", "ml_score"}
    assert set(final.result.active_objectives) == {"usage_suitability", "gc_suitability"}


def test_final_ranking_with_a_real_trained_model(usage, tmp_path):
    model_path, metadata_path, frame, extractor = save_test_model(tmp_path, host_counts={HOST: 40})
    scorer = MLScorer.load(extractor, model_path, metadata_path)
    rows = make_rows(n_groups=20).iloc[:8]  # in-domain sequences with their proteins
    cands = [Candidate(f"r{i}", r.dna_sequence, r.protein_sequence, 0, 0.0, 0.0, 0) for i, r in enumerate(rows.itertuples())]
    final = finalize_ranking(cands, usage, MotifDetector(), EvaluationSettings(gc_min=0, gc_max=100),
                             RankingSettings(objectives=("usage_suitability", "gc_suitability", "ml_score")),
                             ml_scorer=scorer, host=HOST)
    assert not final.rejected and final.result.active_objectives == ("usage_suitability", "gc_suitability", "ml_score")
    assert all("ml_score" in x.scores and x.flags["ml_usable"] for x in final.result.ranked)
    assert final.result.n_non_dominated >= 1 and "universally best" in final.result.statement
