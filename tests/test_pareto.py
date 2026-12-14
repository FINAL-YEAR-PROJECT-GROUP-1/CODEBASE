import itertools
import math
import random

import pandas as pd
import pytest

from core.codon_usage import build_codon_usage
from core.dp_optimizer import DPSettings, StateKey, optimize
from core.motif_detector import MotifDetector
from core.backtracking import reconstruct_dna
from core.pareto_optimizer import (
    ArchiveMap,
    ParetoArchive,
    check_senses,
    crowding_distances,
    dominates,
    equivalent,
    non_dominated_sort,
    pareto_front,
    select_diverse,
    to_max_form,
    weakly_dominates,
)
from tests.conftest import DATA, HOST

IDENT = lambda p: p
MAX_MIN = ("max", "min")


# ---------------------------------------------------------------- dominating candidates

def test_dominating_candidates():
    assert dominates((2, 2), (1, 1))
    assert dominates((2, 2), (1, 2))  # better in one, equal in the other
    assert dominates((2, 2), (2, 1))
    assert not dominates((1, 1), (2, 2))
    assert not dominates((2, 2), (2, 2))  # irreflexive


def test_dominance_is_a_strict_partial_order():
    rng = random.Random(0)
    pts = [tuple(rng.randint(0, 3) for _ in range(3)) for _ in range(40)]
    for a, b in itertools.product(pts, repeat=2):
        assert not (dominates(a, b) and dominates(b, a))  # antisymmetric
    for a, b, c in itertools.product(pts[:12], repeat=3):
        if dominates(a, b) and dominates(b, c):
            assert dominates(a, c)  # transitive


def test_dominated_items_are_removed_from_the_front():
    pts = [(1, 1), (2, 2), (3, 3), (2, 1)]
    assert pareto_front(pts, IDENT) == [(3, 3)]


# ---------------------------------------------------------------- non-dominated candidates

def test_trade_offs_do_not_dominate_each_other():
    assert not dominates((2, 1), (1, 2)) and not dominates((1, 2), (2, 1))
    trade = [(1, 5), (2, 4), (3, 3), (4, 2), (5, 1)]
    assert sorted(pareto_front(trade, IDENT)) == trade


def test_front_mixes_dominated_and_non_dominated():
    pts = [(1, 5), (2, 4), (3, 3), (2, 2), (0, 0)]
    assert sorted(pareto_front(pts, IDENT)) == [(1, 5), (2, 4), (3, 3)]


def test_non_dominated_sort_ranks():
    assert non_dominated_sort([(3, 3), (2, 2), (1, 1)], IDENT) == [[(3, 3)], [(2, 2)], [(1, 1)]]
    fronts = non_dominated_sort([(1, 3), (3, 1), (2, 2), (1, 1), (0, 2)], IDENT)
    assert sorted(fronts[0]) == [(1, 3), (2, 2), (3, 1)] and sorted(fronts[1]) == [(0, 2), (1, 1)]


# ---------------------------------------------------------------- equal objective vectors

def test_equal_vectors_do_not_dominate_each_other():
    assert not dominates((1, 2), (1, 2))
    assert weakly_dominates((1, 2), (1, 2)) and equivalent((1, 2), (1, 2))
    assert equivalent((1.0, 2.0), (1.0 + 1e-13, 2.0))  # within tolerance
    assert not equivalent((1.0, 2.0), (1.0 + 1e-6, 2.0))


def test_equal_vectors_keep_one_representative_by_default():
    assert pareto_front([("a", (1, 2)), ("b", (1, 2))], lambda p: p[1]) == [("a", (1, 2))]
    arch = ParetoArchive()
    assert arch.add((1, 2), "a") and not arch.add((1, 2), "b")
    assert [x for _, x in arch.entries] == ["a"]


def test_keep_equal_preserves_alternatives_that_tie():
    items = [("a", (1, 2)), ("b", (1, 2)), ("c", (0, 0))]
    assert [x for x, _ in pareto_front(items, lambda p: p[1], keep_equal=True)] == ["a", "b"]
    arch = ParetoArchive(keep_equal=True)
    assert arch.add((1, 2), "a") and arch.add((1, 2), "b") and not arch.add((0, 0), "c")
    assert sorted(x for _, x in arch.entries) == ["a", "b"]
    assert arch.add((2, 3), "d")  # a strictly better vector still evicts the tied pair
    assert [x for _, x in arch.entries] == ["d"]


def test_equal_vectors_are_dropped_first_when_a_limit_applies():
    arch = ParetoArchive(limit=3, keep_equal=True)
    for name, obj in (("t1", (2, 2)), ("t2", (2, 2)), ("t3", (2, 2)), ("lo", (1, 3)), ("hi", (3, 1))):
        arch.add(obj, name)
    kept = {x for _, x in arch.entries}
    assert {"lo", "hi"} <= kept and len(kept) == 3 and arch.truncated


def test_dp_can_keep_distinct_sequences_with_identical_objectives():
    # Synthetic host (tests only): AAA and AAG equally frequent, so AAAAAG and AAGAAA tie exactly.
    df = pd.read_csv(DATA / "codon_usage.csv", dtype=str)
    df.loc[df.codon.isin(["AAA", "AAG"]), "usage_frequency"] = "10"
    usage = build_codon_usage(df, HOST)
    kw = dict(gc_min=0, gc_max=100, archive_limit=None)
    one = optimize("KK", usage, MotifDetector(), DPSettings(**kw))
    both = optimize("KK", usage, MotifDetector(), DPSettings(keep_equal_objectives=True, **kw))
    assert {reconstruct_dna(r) for r in one.labels} & {"AAAAAG", "AAGAAA"} in ({"AAAAAG"}, {"AAGAAA"})
    assert {"AAAAAG", "AAGAAA"} <= {reconstruct_dna(r) for r in both.labels}


# ---------------------------------------------------------------- mixed maximisation and minimisation

def test_mixed_senses_dominance():
    # first objective maximised, second minimised
    assert dominates((5, 1), (4, 2), MAX_MIN)
    assert dominates((5, 2), (5, 3), MAX_MIN)  # equal on the maximised one, lower on the minimised one
    assert not dominates((5, 3), (4, 1), MAX_MIN)  # better on one, worse on the other
    assert not dominates((4, 2), (5, 1), MAX_MIN)
    assert not dominates((5, 3), (4, 1), MAX_MIN) and not dominates((4, 1), (5, 3), MAX_MIN)


def test_all_minimised_is_the_mirror_of_all_maximised():
    rng = random.Random(1)
    for _ in range(200):
        a = tuple(rng.randint(0, 4) for _ in range(3))
        b = tuple(rng.randint(0, 4) for _ in range(3))
        assert dominates(a, b, ("min",) * 3) == dominates(tuple(-x for x in a), tuple(-x for x in b))
        assert dominates(a, b, ("min",) * 3) == dominates(b, a)


def test_to_max_form_negates_only_minimised_objectives():
    assert to_max_form((3, 4, 5), ("max", "min", "max")) == (3, -4, 5)
    assert to_max_form((3, 4)) == (3, 4)


def test_front_with_mixed_senses():
    # (quality up, cost down): the cheap-but-poor and the costly-but-good options both survive.
    items = [(5, 9), (3, 2), (4, 6), (2, 5), (5, 3)]
    front = pareto_front(items, IDENT, MAX_MIN)
    assert sorted(front) == [(3, 2), (5, 3)]  # (5,3) beats (5,9) and (4,6); (3,2) is cheapest
    fronts = non_dominated_sort(items, IDENT, MAX_MIN)
    assert len(fronts) == 2 and sorted(fronts[0]) == [(3, 2), (5, 3)]
    assert sorted(fronts[1]) == [(2, 5), (4, 6), (5, 9)]  # mutually non-dominated, each beaten by a first-front item


def test_archive_stores_values_as_given_and_compares_by_sense():
    arch = ParetoArchive(senses=MAX_MIN)
    assert arch.add((5, 1), "good")
    assert not arch.add((4, 2), "worse on both")
    assert arch.add((6, 4), "better quality, costlier")
    assert arch.add((3, 0), "cheaper, lower quality")
    assert sorted(o for o, _ in arch.entries) == [(3, 0), (5, 1), (6, 4)]


def test_select_diverse_respects_senses():
    items = [(i, i) for i in range(1, 9)]  # one front: more of the first objective costs more of the second
    chosen, truncated = select_diverse(items, 3, IDENT, MAX_MIN)
    assert truncated and (1, 1) in chosen and (8, 8) in chosen
    assert select_diverse([(1, 1), (2, 2)], 5, IDENT, MAX_MIN) == ([(1, 1), (2, 2)], False)


def test_invalid_senses_and_vectors_are_rejected():
    with pytest.raises(ValueError, match="'max' or 'min'"):
        check_senses(("max", "maximise"))
    with pytest.raises(ValueError, match="expected 2"):
        dominates((1, 2, 3), (1, 2, 3), MAX_MIN)
    with pytest.raises(ValueError, match="differ in length"):
        dominates((1, 2), (1, 2, 3))
    with pytest.raises(ValueError, match="NaN"):
        dominates((1, math.nan), (1, 2))
    arch = ParetoArchive(senses=MAX_MIN)
    with pytest.raises(ValueError, match="NaN"):
        arch.add((math.nan, 1), "x")
    with pytest.raises(ValueError, match="expected 2"):
        arch.add((1, 2, 3), "x")
    with pytest.raises(ValueError, match="NaN"):
        pareto_front([(math.nan, 1)], IDENT)


# ---------------------------------------------------------------- archive limit behaviour

def test_unlimited_archive_is_exact_and_not_truncated():
    a = ParetoArchive()
    assert a.add((1, 1), "a") and a.add((2, 0), "b")
    assert not a.add((0, 0), "dominated")
    assert a.add((3, 3), "best")  # evicts everything it dominates
    assert [x for _, x in a.entries] == ["best"]
    assert not a.truncated and not a.approximate and a.truncated_count == 0 and a.dominated_discarded == 3


def test_limit_flags_truncation_and_counts_what_was_dropped():
    a = ParetoArchive(limit=3)
    for i in range(8):
        a.add((i, 7 - i), i)
    assert len(a) == 3 and a.truncated and a.approximate
    assert a.truncated_count == 5  # eight front members were offered, three kept
    assert {0, 7} <= {x for _, x in a.entries}  # extremes survive


def test_within_the_limit_nothing_is_flagged():
    a = ParetoArchive(limit=5)
    for i in range(5):
        a.add((i, 4 - i), i)
    assert len(a) == 5 and not a.truncated and a.truncated_count == 0


def test_evicting_dominated_entries_is_not_truncation():
    a = ParetoArchive(limit=2)
    a.add((1, 1), "a")
    a.add((2, 2), "b")  # dominates a: evicted, not truncated
    a.add((3, 3), "c")
    assert len(a) == 1 and not a.truncated


def test_limit_one_keeps_a_single_entry_and_is_deterministic():
    runs = []
    for order in ([(1, 3), (2, 2), (3, 1)], [(3, 1), (1, 3), (2, 2)]):
        a = ParetoArchive(limit=1)
        for o in order:
            a.add(o, o)
        runs.append([x for _, x in a.entries])
        assert len(a) == 1 and a.truncated
    assert runs[0] == runs[1]


def test_limit_keeps_the_front_spread_out():
    a = ParetoArchive(limit=5)
    for i in range(11):
        a.add((i, 10 - i), i)
    kept = sorted(x for _, x in a.entries)
    assert len(kept) == 5 and kept[0] == 0 and kept[-1] == 10
    assert max(b - a_ for a_, b in zip(kept, kept[1:])) <= 4  # not just the first five points
    assert a.truncated


def test_limit_with_a_minimised_objective_keeps_both_extremes():
    a = ParetoArchive(limit=2, senses=MAX_MIN)
    for i in range(1, 6):
        a.add((i, i), i)
    assert sorted(x for _, x in a.entries) == [1, 5]


def test_prune_dominated_false_keeps_everything_up_to_the_limit():
    a = ParetoArchive(prune_dominated=False)
    for o in ((1, 1), (2, 2), (2, 2)):
        a.add(o, o)
    assert len(a) == 3
    b = ParetoArchive(limit=2, prune_dominated=False)
    for o in ((1, 1), (2, 2), (3, 0)):
        b.add(o, o)
    assert len(b) == 2 and b.truncated


def test_limit_validation():
    with pytest.raises(ValueError):
        ParetoArchive(limit=0)
    with pytest.raises(ValueError):
        select_diverse([(1, 1)], 0, IDENT)


def test_crowding_distance_marks_extremes():
    d = crowding_distances([(0, 3), (1, 2), (2, 1), (3, 0)])
    assert d[0] == d[3] == math.inf and 0 < d[1] < math.inf
    assert crowding_distances([(1, 1)]) == [math.inf]


def test_select_diverse_keeps_extremes_and_flags_truncation():
    pts = [(i, 10 - i) for i in range(11)]
    chosen, truncated = select_diverse(pts, 3, IDENT)
    assert truncated and len(chosen) == 3 and (0, 10) in chosen and (10, 0) in chosen
    assert select_diverse(pts, 20, IDENT) == (pts, False)


# ---------------------------------------------------------------- candidates that share a DP state key

def test_non_dominated_candidates_sharing_a_key_are_all_retained():
    m = ArchiveMap()
    key = StateKey(2, 3, "", 0)
    for name, obj in (("a", (3, 1)), ("b", (1, 3)), ("c", (2, 2))):
        assert m.add(key, obj, name)
    assert not m.add(key, (0, 0), "dominated")
    assert sorted(m.records()) == ["a", "b", "c"] and len(m) == 1


def test_equal_state_keys_share_one_archive_and_different_keys_do_not_compete():
    m = ArchiveMap()
    a, created = m.get_or_create(StateKey(1, 2, "AC", 3))
    b, created_again = m.get_or_create(StateKey(1, 2, "AC", 3))  # an equal but distinct key object
    assert a is b and created and not created_again and len(m) == 1
    m.add(StateKey(1, 2, "AC", 3), (1, 1), "weak")
    m.add(StateKey(1, 3, "AC", 3), (9, 9), "strong, different gc")  # other state: no dominance between them
    assert sorted(m.records()) == ["strong, different gc", "weak"]
    m.add(StateKey(1, 2, "AC", 3), (2, 2), "stronger, same state")  # same state: evicts "weak"
    assert sorted(m.records()) == ["strong, different gc", "stronger, same state"]
    assert StateKey(1, 2, "AC", 3) in m and m[StateKey(1, 2, "AC", 3)] is a


def test_map_reports_discards_and_approximation():
    m = ArchiveMap(limit=2)
    for i in range(5):
        m.add("k1", (i, 4 - i), i)  # overflows the limit
    m.add("k2", (1, 1), "x")
    m.add("k2", (0, 0), "dominated")
    assert m.truncated_states == 1 and m.approximate
    assert m.dominated_discarded == 1 and len(m.records()) == 3
    assert not ArchiveMap(limit=5).approximate


def test_map_passes_senses_and_keep_equal_to_its_archives():
    m = ArchiveMap(senses=MAX_MIN, keep_equal=True)
    m.add("k", (5, 1), "a")
    m.add("k", (5, 1), "b")
    assert not m.add("k", (4, 2), "dominated under max/min")
    assert sorted(m.records()) == ["a", "b"]


def test_dp_reports_truncation_as_approximation():
    usage = build_codon_usage(pd.read_csv(DATA / "codon_usage.csv", dtype=str), HOST)
    exact = optimize("MKTAYIAKQR", usage, MotifDetector(), DPSettings(gc_min=40, gc_max=65, archive_limit=None))
    cut = optimize("MKTAYIAKQR", usage, MotifDetector(), DPSettings(gc_min=40, gc_max=65, archive_limit=1))
    assert not exact.approximate and exact.stats.archive_truncations == 0
    assert cut.approximate == (cut.stats.archive_truncations > 0)
    assert any("approximate" in m for m in cut.messages) == cut.approximate
