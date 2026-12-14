import pytest

from core.backtracking import ParetoRecord, path_ids, reconstruct_path, root_record
from core.candidate_manager import Candidate, CandidateManager, SelectionReport, codon_distance
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import gc_count
from core.motif_detector import MotifDetector


def codons(dna):
    return [dna[i : i + 3] for i in range(0, len(dna), 3)]


def rec(dna, log_score=0.0, rare=0, cid=1):
    """A DP record whose path spells `dna` (running totals are only meaningful on the last record)."""
    node, cs = root_record(), codons(dna)
    for i, c in enumerate(cs, 1):
        last = i == len(cs)
        node = ParetoRecord(c, node, i, gc_count("".join(cs[:i])), log_score if last else 0.0,
                            rare if last else 0, candidate_id=cid * 100 + i)
    return node


def manager(records, **kw):
    m = CandidateManager("PROTEIN", **kw)
    m.add_labels(records)
    return m


# ---------------------------------------------------------------- identifiers and metrics

def test_candidates_store_identifiers_and_metrics():
    m = manager([rec("AAAAAG", -1.5, 2, cid=3), rec("GGGGGG", -3.0, 0, cid=4)], record_id="p1")
    first, second = m.select()
    assert (first.id, second.id) == ("p1_c001", "p1_c002")  # best log score first
    assert first.dna == "AAAAAG" and first.protein == "PROTEIN"
    assert first.gc_count == 1 and first.gc_percent == pytest.approx(100 / 6)
    assert (first.log_score, first.rare_codons) == (-1.5, 2)
    assert second.gc_percent == 100.0
    assert first.scores == {} and first.flags["dp_record_id"] == 302  # later stages fill scores/flags


def test_candidates_do_not_share_mutable_defaults():
    a, b = Candidate("a", "AAA", "K", 0, 0.0, 0.0, 0), Candidate("b", "AAG", "K", 1, 33.3, 0.0, 0)
    a.scores["x"] = 1.0
    a.provenance["y"] = 1
    assert b.scores == {} and b.provenance == {}


def test_ids_are_stable_across_repeated_selection():
    m = manager([rec("AAAAAA", -1.0), rec("AAAAAG", -2.0, cid=2)])
    assert [c.id for c in m.select()] == [c.id for c in m.select()] == ["seq_c001", "seq_c002"]


# ---------------------------------------------------------------- exact duplicate removal

def test_exact_duplicate_dna_is_removed():
    m = manager([rec("AAAAAG", -1.0, cid=1), rec("AAAAAG", -1.0, cid=2), rec("AAGAAG", -2.0, cid=3)])
    assert len(m) == 2 and m.duplicates_removed == 1
    assert sorted(c.dna for c in m.select()) == ["AAAAAG", "AAGAAG"]


def test_duplicates_across_separate_additions_and_records_are_merged():
    m = CandidateManager("P")
    assert m.add_labels([rec("AAAAAG", cid=1), rec("AAGAAG", cid=2)]) == 2
    assert m.add_labels([rec("AAAAAG", cid=9)]) == 0  # same sequence from another record
    assert m.add_labels([rec("AAAAAA", cid=5), rec("AAAAAA", cid=6)]) == 1  # duplicate inside one batch
    assert len(m) == 3 and m.duplicates_removed == 2


def test_the_first_record_is_kept_and_merges_are_counted_in_provenance():
    m = manager([rec("AAAAAG", cid=1), rec("AAAAAG", cid=2), rec("AAAAAG", cid=3)])
    (c,) = m.select()
    assert c.provenance["dp_record_id"] == 102 and c.provenance["duplicates_merged"] == 2
    assert c.provenance["dp_path_ids"] == (101, 102)  # the first record's path


def test_dp_labels_added_twice_are_all_duplicates(usage):
    res = optimize("KK", usage, MotifDetector(),
                   DPSettings(gc_min=0, gc_max=100, archive_limit=None, prune_dominated=False))
    m = CandidateManager("KK")
    assert m.add_labels(res.labels) == 4
    assert m.add_labels(res.labels) == 0 and m.duplicates_removed == 4 and len(m.select()) == 4


# ---------------------------------------------------------------- pool limits

def test_pool_limit_caps_the_selection_and_reports_truncation():
    recs = [rec(f"AAA{c}", -float(i), cid=i + 1) for i, c in enumerate(["AAA", "AAG", "AAC", "AAT", "ACA"])]
    m = manager(recs, pool_limit=3)
    chosen = m.select()
    assert len(chosen) == 3 and m.truncated and m.report.truncated
    assert (m.report.pool_size, m.report.selected, m.report.near_duplicates_skipped) == (5, 3, 0)


def test_pool_below_the_limit_is_returned_whole():
    m = manager([rec("AAAAAA", cid=1), rec("AAAAAG", -1.0, cid=2)], pool_limit=10)
    assert len(m.select()) == 2 and not m.truncated and isinstance(m.report, SelectionReport)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="pool_limit"):
        CandidateManager("P", pool_limit=0)
    with pytest.raises(ValueError, match="min_codon_distance"):
        CandidateManager("P", min_codon_distance=-1)


# ---------------------------------------------------------------- preserving useful alternatives

def test_limited_pool_keeps_the_trade_off_front_not_just_the_top_scores():
    front = [rec("AAAAAA", -1.0, rare=3, cid=1), rec("AAAAAG", -2.0, rare=1, cid=2), rec("AAGAAA", -3.0, rare=0, cid=3)]
    dominated = [rec("AAGAAG", -2.5, rare=4, cid=4), rec("AACAAA", -2.6, rare=4, cid=5), rec("AATAAA", -2.7, rare=4, cid=6)]
    chosen = manager(front + dominated, pool_limit=3).select()
    assert {c.dna for c in chosen} == {"AAAAAA", "AAAAAG", "AAGAAA"}
    # Ranking by score alone would have taken the dominated -2.5 candidate and lost the zero-rare one.
    top_by_score = sorted(front + dominated, key=lambda r: -r.log_score)[:3]
    assert {r.rare_codons for r in top_by_score} == {3, 1, 4}


def test_gc_target_prefers_candidates_nearer_the_interval_midpoint():
    near, far = rec("AAGAAG", -1.0, cid=1), rec("AAAAAA", -1.0, cid=2)  # 33% vs 0% GC, equal otherwise
    (chosen,) = manager([far, near], pool_limit=1, gc_target=(30, 36)).select()
    assert chosen.dna == "AAGAAG"


# ---------------------------------------------------------------- avoiding near-identical candidates

BASE = "AAA" * 6


def variant(i, score):
    cs = codons(BASE)
    cs[i] = "AAG"
    return rec("".join(cs), score, cid=10 + i)


def near_identical_pool():
    base = rec(BASE, -1.0, cid=1)
    variants = [variant(i, -1.1 - 0.1 * i) for i in range(5)]  # one codon away from BASE
    far1 = rec("AAG" * 6, -4.0, cid=20)  # six codons from BASE
    far2 = rec("AAAAAGAAAAAGAAAAAG", -4.5, cid=21)  # three codons from BASE and from far1
    return base, variants, far1, far2


def test_codon_distance():
    assert codon_distance("AAAAAG", "AAAAAG") == 0
    assert codon_distance("AAAAAG", "AAGAAG") == 1
    assert codon_distance(BASE, "AAG" * 6) == 6
    with pytest.raises(ValueError, match="equal length"):
        codon_distance("AAA", "AAAAAA")


def test_near_identical_candidates_are_skipped_when_alternatives_exist():
    base, variants, far1, far2 = near_identical_pool()
    m = manager([base, *variants, far1, far2], pool_limit=3, min_codon_distance=3)
    chosen = m.select()
    assert {c.dna for c in chosen} == {BASE, "AAG" * 6, "AAAAAGAAAAAGAAAAAG"}
    assert m.report.backfilled == 0 and m.report.near_duplicates_skipped == 5
    dnas = [c.dna for c in chosen]
    assert all(codon_distance(a, b) >= 3 for i, a in enumerate(dnas) for b in dnas[i + 1:])


def test_near_duplicates_are_backfilled_only_when_no_alternatives_remain():
    base, variants, far1, _ = near_identical_pool()
    m = manager([base, *variants, far1], pool_limit=3, min_codon_distance=3)
    chosen = m.select()
    assert len(chosen) == 3 and BASE in {c.dna for c in chosen} and "AAG" * 6 in {c.dna for c in chosen}
    assert m.report.backfilled == 1 and m.report.near_duplicates_skipped == 4
    assert not m.truncated  # nothing was dropped by the limit; the filter only reordered the choice


def test_strict_mode_does_not_backfill():
    base, variants, far1, _ = near_identical_pool()
    m = manager([base, *variants, far1], pool_limit=3, min_codon_distance=3, backfill=False)
    assert {c.dna for c in m.select()} == {BASE, "AAG" * 6}
    assert m.report.backfilled == 0 and m.report.near_duplicates_skipped == 5


def test_without_a_distance_requirement_near_identical_candidates_are_kept():
    base, variants, *_ = near_identical_pool()
    m = manager([base, *variants], pool_limit=10)
    assert len(m.select()) == 6 and m.report.near_duplicates_skipped == 0


def test_distance_one_removes_only_exact_matches_so_it_changes_nothing():
    base, variants, *_ = near_identical_pool()
    m = manager([base, *variants], pool_limit=10, min_codon_distance=1)
    assert len(m.select()) == 6


# ---------------------------------------------------------------- provenance and DP path information

def test_provenance_records_the_dp_path(usage):
    res = optimize("MKLS", usage, MotifDetector(), DPSettings(gc_min=40, gc_max=60, archive_limit=None))
    by_id = {r.candidate_id: r for r in res.labels}
    m = CandidateManager("MKLS", source="dp-run-1")
    m.add_labels(res.labels)
    for c in m.select():
        p = c.provenance
        record = by_id[p["dp_record_id"]]
        assert p["source"] == "dp-run-1" and c.flags["dp_record_id"] == p["dp_record_id"]
        assert p["dp_path_ids"] == path_ids(record) and len(p["dp_path_ids"]) == 4
        assert p["dp_path_ids"][-1] == p["dp_record_id"]
        assert p["dp_objectives"] == record.objectives
        assert [n.codon for n in reconstruct_path(record)] == codons(c.dna)
        assert c.log_score == record.log_score and c.rare_codons == record.rare_codons and c.gc_count == record.gc


def test_default_source_is_dp():
    (c,) = manager([rec("AAAAAG")]).select()
    assert c.provenance["source"] == "dp"
