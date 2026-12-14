import pytest

from core.gc_analyzer import (
    GCConstraint,
    WindowViolation,
    analyze_gc,
    codon_gc_count,
    dp_gc_bounds,
    find_window_violations,
    gc_count,
    gc_percent,
    interval_distance,
    partial_gc_status,
    sliding_window_gc,
    suffix_gc_bounds,
    validate_gc_interval,
    window_context,
    window_violations,
    windows_ok_after_codon,
)


# ---------------------------------------------------------------- global GC and deviation

@pytest.mark.parametrize("seq, expected", [
    ("ATGC", 50.0),
    ("GGGG", 100.0),
    ("AAAA", 0.0),
    ("ATAT", 0.0),
    ("atgc", 50.0),
    ("ATGAAAACC", 100 * 3 / 9),
    ("GCGCAT", 100 * 4 / 6),
    ("", 0.0),
])
def test_known_gc_percentages(seq, expected):
    assert gc_percent(seq) == pytest.approx(expected)


def test_gc_counts():
    assert gc_count("ATGCgc") == 4
    assert gc_count("") == 0
    assert codon_gc_count("GCA") == 2


def test_interval_validation_and_distance():
    for bad in ((60, 40), (-1, 50), (0, 101), (float("nan"), 50)):
        with pytest.raises(ValueError):
            validate_gc_interval(*bad)
    validate_gc_interval(0, 100)
    validate_gc_interval(50, 50)
    assert interval_distance(50, 40, 60) == 0
    assert interval_distance(40, 40, 60) == 0 and interval_distance(60, 40, 60) == 0
    assert interval_distance(35, 40, 60) == 5
    assert interval_distance(65, 40, 60) == 5


def test_deviation_from_target_interval():
    assert analyze_gc("GCGCAT", 40, 60).deviation == pytest.approx(100 * 4 / 6 - 60)
    assert analyze_gc("ATATAT", 40, 60).deviation == pytest.approx(40)
    r = analyze_gc("ATGC", 40, 60)
    assert r.in_range and r.deviation == 0 and r.gc_percent == 50


def test_analyze_gc_report_with_windows():
    r = analyze_gc("GGGGAAAA", 40, 60, window=4)
    assert r.gc_percent == 50 and r.in_range and r.deviation == 0
    assert r.window_min == 0 and r.window_max == 100 and not r.windows_ok
    assert r.window_violation_count == 4  # windows at 0 (100%), 1 (75%), 3 (25%) and 4 (0%)
    assert analyze_gc("ATGC", 40, 60, window=4).windows_ok
    assert analyze_gc("ATGC", 40, 60).window_min is None


# ---------------------------------------------------------------- count bounds and DP bounds

def test_count_bounds_are_exact_at_boundaries():
    c = GCConstraint(45, 55, 40)
    assert (c.min_count, c.max_count) == (18, 22)
    assert c.satisfied(18) and c.satisfied(22) and not c.satisfied(17) and not c.satisfied(23)
    assert (GCConstraint(40, 40, 10).min_count, GCConstraint(40, 40, 10).max_count) == (4, 4)
    assert (GCConstraint(0, 100, 7).min_count, GCConstraint(0, 100, 7).max_count) == (0, 7)
    assert not GCConstraint(50, 50, 3).satisfiable  # no integer count equals 1.5
    with pytest.raises(ValueError):
        GCConstraint(40, 60, 0)


def test_prd_dp_bounds():
    assert dp_gc_bounds(5, 4) == (5, 17)  # (Gc, Gc + 3r)
    assert dp_gc_bounds(0, 0) == (0, 0)
    with pytest.raises(ValueError):
        dp_gc_bounds(-1, 2)
    with pytest.raises(ValueError):
        dp_gc_bounds(1, -2)


def test_feasibility_pruning():
    c = GCConstraint(45, 55, 40)  # counts 18..22
    assert c.is_feasible(20, 2)
    assert c.is_feasible(22, 0) and c.is_feasible(18, 0)
    assert not c.is_feasible(23, 2)  # already above the maximum
    assert not c.is_feasible(0, 1)  # cannot reach 18 with 3 more
    assert c.is_feasible(10, 3)  # 10 + 3*3 = 19 >= 18
    assert not c.is_feasible(10, 3, remaining_min=0, remaining_max=6)  # exact bounds prune more
    assert not c.is_feasible(17, 3, remaining_min=6, remaining_max=9)  # lower bound pushes past the maximum


def test_suffix_gc_bounds():
    lo, hi = suffix_gc_bounds([("GCC", "GCA"), ("AAA", "AAG")])
    assert lo == [2, 0, 0] and hi == [4, 1, 0]
    assert suffix_gc_bounds([]) == ([0], [0])


# ---------------------------------------------------------------- partial-state feasibility

def test_partial_status_feasible_with_prd_bounds():
    s = partial_gc_status("ATGAAA", 2, 40, 60)  # 12 nt -> counts 5..7, 1 GC so far
    assert s.feasible and s.reason == ""
    assert (s.gc_so_far, s.min_possible, s.max_possible) == (1, 1, 7)
    assert (s.min_allowed, s.max_allowed) == (5, 7)


def test_partial_status_already_too_high():
    s = partial_gc_status("GCGCGC", 2, 30, 40)  # 12 nt -> exactly 4 GC allowed, already 6
    assert not s.feasible and "exceeds the maximum of 4" in s.reason


def test_partial_status_cannot_reach_minimum():
    s = partial_gc_status("AAAAAA", 1, 50, 60)  # 9 nt -> 5 GC needed, at most 3 reachable
    assert not s.feasible and "below the minimum of 5" in s.reason and s.max_possible == 3


def test_partial_status_with_exact_codon_options_is_tighter():
    prefix, options = "ATGAAA", [("AAA", "AAT"), ("AAA", "AAT")]
    assert partial_gc_status(prefix, 2, 40, 60).feasible  # PRD bound is optimistic
    exact = partial_gc_status(prefix, options, 40, 60)  # no remaining option adds any GC
    assert not exact.feasible and exact.max_possible == 1
    rich = partial_gc_status(prefix, [("GCC", "GGG"), ("GCC", "GGG")], 40, 60)
    assert rich.feasible and (rich.min_possible, rich.max_possible) == (7, 7)


def test_partial_status_interval_unreachable_at_length():
    s = partial_gc_status("", 1, 50, 50)
    assert not s.feasible and "no integer GC count" in s.reason


def test_partial_status_agrees_with_constraint_for_every_split_point():
    full = "ATGGCCAAAGGGCTGTAA"  # 18 nt, 9 GC
    for cut in range(0, len(full) + 1, 3):
        s = partial_gc_status(full[:cut], (len(full) - cut) // 3, 45, 55)
        assert s.feasible, cut  # a prefix of a sequence that satisfies the limits is always feasible
    assert GCConstraint(45, 55, 18).satisfied(gc_count(full))


# ---------------------------------------------------------------- sliding windows

def test_sliding_window_values():
    assert sliding_window_gc("GGGGAAAA", 4).tolist() == [100, 75, 50, 25, 0]
    assert sliding_window_gc("GGGGAAAA", 4, step=2).tolist() == [100, 50, 0]
    assert sliding_window_gc("ggggaaaa", 4).tolist() == [100, 75, 50, 25, 0]
    assert sliding_window_gc("GGAA", 10).tolist() == [50.0]  # shorter than window: whole sequence
    assert sliding_window_gc("GGAA", 4).tolist() == [50.0]
    assert sliding_window_gc("", 4).size == 0


def test_sliding_window_argument_validation():
    with pytest.raises(ValueError):
        sliding_window_gc("GGAA", 0)
    with pytest.raises(ValueError):
        sliding_window_gc("GGAA", 2, step=0)


def test_window_violations_tuples():
    assert window_violations("GGGGAAAA", 4, 40, 80) == [(0, 100.0), (3, 25.0), (4, 0.0)]
    assert window_violations("GGGGAAAA", 4, 40, 80, step=2) == [(0, 100.0), (4, 0.0)]
    assert window_violations("ATGCATGC", 4, 40, 60) == []
    with pytest.raises(ValueError):
        window_violations("GGGG", 2, 60, 40)


def test_structured_window_violations_report_span_and_direction():
    v = find_window_violations("GGGGAAAA", 4, 40, 80)
    assert v == [
        WindowViolation(0, 4, 100.0, "above"),
        WindowViolation(3, 7, 25.0, "below"),
        WindowViolation(4, 8, 0.0, "below"),
    ]
    assert find_window_violations("GGAA", 10, 60, 100) == [WindowViolation(0, 4, 50.0, "below")]
    assert find_window_violations("ATGCATGC", 4, 40, 60) == []


def test_boundary_values_are_inside_the_limits():
    assert window_violations("GGAA", 4, 50, 50) == []  # exactly 50% is allowed


# ---------------------------------------------------------------- incremental window checks (DP)

def test_window_context_keeps_last_window_minus_one_nucleotides():
    assert window_context("ACGTA", "GCA", 6) == "TAGCA"
    assert window_context("", "GCA", 6) == "GCA"
    assert window_context("AC", "GCA", 6) == "ACGCA"


def test_windows_ok_after_codon_cases():
    c = GCConstraint(30, 70, 6)  # 2..4 GC in a 6-nt window
    assert windows_ok_after_codon("", "GGG", 6, c)  # no full window yet
    assert not windows_ok_after_codon("GGG", "GGG", 6, c)  # window GGGGGG has 6 GC
    assert windows_ok_after_codon("ACGTA", "GCA", 6, c)
    assert not windows_ok_after_codon("AAAAA", "AAA", 6, c)  # AAAAAA has no GC


def incremental_ok(seq, window, lo, hi):
    c, ctx = GCConstraint(lo, hi, window), ""
    for i in range(0, len(seq), 3):
        codon = seq[i : i + 3]
        if not windows_ok_after_codon(ctx, codon, window, c):
            return False
        ctx = window_context(ctx, codon, window)
    return True


@pytest.mark.parametrize("seq", [
    "ATGAAAACCGCGTATATTGCGAAACAGCGT",
    "GGGGGGGGGAAAAAAAAAGGGGGGGGGAAA",
    "ATGCATGCATGCATGCATGCATGCATGCAT",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "GCGCGCGCGCGCGCGCGCGCGCGCGCGCGC",
    "ATGGCCAAAGGGCTGTAA",
])
@pytest.mark.parametrize("window", [6, 9, 12])
def test_incremental_check_matches_full_sequence_check(seq, window):
    assert incremental_ok(seq, window, 30, 70) == (not window_violations(seq, window, 30, 70))
