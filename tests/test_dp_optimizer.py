import itertools
import math

import pytest

from core.backtracking import reconstruct_dna
from core.candidate_manager import CandidateManager
from core.codon_mapper import codon_options, translate, verify_translation
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import gc_percent, window_violations
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.pareto_optimizer import pareto_front

PROTEIN = "MKTAYIAK"  # 1536 sequences: small enough to enumerate exhaustively


def brute_force(protein, usage, detector, gc_min, gc_max, window=None, w_bounds=None, rare_threshold=0.2):
    """Reference implementation: enumerate everything, filter, score."""
    rows = []
    for combo in itertools.product(*codon_options(protein)):
        dna = "".join(combo)
        if not gc_min <= gc_percent(dna) <= gc_max or detector.find(dna):
            continue
        if window and window_violations(dna, window, *w_bounds):
            continue
        log_score = sum(usage.log_frequency(c) for c in combo)
        rare = sum(usage.relative_adaptiveness(c) < rare_threshold for c in combo)
        rows.append((dna, log_score, rare))
    return rows


def vectors(rows):
    return {(round(s, 9), -r) for _, s, r in rows}


def test_matches_exhaustive_search_single_objective(usage, detector):
    s = DPSettings(gc_min=45, gc_max=60, archive_limit=None, objectives=("log_score",))
    res = optimize(PROTEIN, usage, detector, s)
    ref = brute_force(PROTEIN, usage, detector, 45, 60)
    assert ref and res.ok
    assert max(l.log_score for l in res.labels) == pytest.approx(max(r[1] for r in ref))


def test_pareto_front_matches_exhaustive_search(usage):
    det = MotifDetector(parse_custom_motifs("AAAACC,GCGATT,TATATT"))
    s = DPSettings(gc_min=45, gc_max=60, archive_limit=None)
    res = optimize(PROTEIN, usage, det, s)
    ref = brute_force(PROTEIN, usage, det, 45, 60)
    dp_front = {(round(l.log_score, 9), -l.rare_codons) for l in res.labels}
    ref_front = vectors([r for r in pareto_front(ref, key=lambda r: (r[1], -r[2]))])
    global_dp = {v for v in pareto_front(sorted(dp_front), key=lambda v: v)}
    assert not res.approximate
    assert global_dp == ref_front


def test_sliding_window_matches_exhaustive_search(usage, detector):
    s = DPSettings(gc_min=40, gc_max=65, window_size=12, window_gc_min=30, window_gc_max=75,
                   archive_limit=None, objectives=("log_score",))
    res = optimize(PROTEIN, usage, detector, s)
    ref = brute_force(PROTEIN, usage, detector, 40, 65, window=12, w_bounds=(30, 75))
    assert ref and res.ok
    assert max(l.log_score for l in res.labels) == pytest.approx(max(r[1] for r in ref))
    for lab in res.labels:
        assert not window_violations(reconstruct_dna(lab), 12, 30, 75)


def test_candidates_satisfy_all_constraints(usage, detector):
    s = DPSettings(gc_min=45, gc_max=60, archive_limit=None)
    res = optimize("MKTAYIAKQR*", usage, detector, s)
    mgr = CandidateManager("MKTAYIAKQR*", pool_limit=50, gc_target=(45, 60))
    mgr.add_labels(res.labels)
    cands = mgr.select()
    assert cands
    for c in cands:
        assert verify_translation(c.dna, "MKTAYIAKQR*")
        assert 45 <= c.gc_percent <= 60
        assert detector.is_clean(c.dna)
        assert c.log_score == pytest.approx(sum(usage.log_frequency(x) for x in [c.dna[i:i+3] for i in range(0, len(c.dna), 3)]))


def test_stop_stage_is_explicit(usage):
    res = optimize("MK*", usage, MotifDetector(), DPSettings(gc_min=0, gc_max=100))
    assert {reconstruct_dna(l)[-3:] for l in res.labels} <= {"TAA", "TAG", "TGA"}
    assert all(translate(reconstruct_dna(l)).endswith("*") for l in res.labels)


def test_motif_pruning_forces_alternative_codon(usage):
    det = MotifDetector(parse_custom_motifs("AAAAAA"))
    res = optimize("KK", usage, det, DPSettings(gc_min=0, gc_max=100))
    assert res.stats.pruned_motif > 0
    assert "AAAAAA" not in {reconstruct_dna(l) for l in res.labels}
    assert res.ok


def test_unreachable_gc_reports_message(usage):
    res = optimize(PROTEIN, usage, MotifDetector(), DPSettings(gc_min=0, gc_max=1))
    assert not res.ok and any("unreachable" in m for m in res.messages)


def test_all_transitions_pruned_reports_position(usage):
    # Every Lys codon is forbidden, so the DP dies at the second residue.
    det = MotifDetector(parse_custom_motifs("AAA,AAG"))
    res = optimize("MKT", usage, det, DPSettings(gc_min=0, gc_max=100))
    assert not res.ok and any("position 2" in m for m in res.messages)


def test_archive_limit_flags_approximation_and_never_beats_exact(usage, detector):
    exact = optimize("MKTAYIAKQR", usage, detector, DPSettings(gc_min=40, gc_max=65, archive_limit=None))
    limited = optimize("MKTAYIAKQR", usage, detector, DPSettings(gc_min=40, gc_max=65, archive_limit=1))
    assert limited.approximate == (limited.stats.archive_truncations > 0)
    assert max(l.log_score for l in limited.labels) <= max(l.log_score for l in exact.labels) + 1e-9


def test_min_relative_adaptiveness_restricts_codons(usage, detector):
    s = DPSettings(gc_min=0, gc_max=100, min_relative_adaptiveness=0.5, archive_limit=None)
    res = optimize("LL", usage, detector, s)
    assert {reconstruct_dna(l) for l in res.labels} == {"CTGCTG"}


def test_invalid_inputs(usage):
    with pytest.raises(ValueError):
        optimize("", usage)
    with pytest.raises(ValueError):
        optimize("MK*T", usage)
    with pytest.raises(ValueError):
        optimize("MKX", usage)
    with pytest.raises(ValueError):
        DPSettings(objectives=("rare_codons",))
    with pytest.raises(ValueError):
        DPSettings(window_size=2)


def test_stats_are_populated(usage, detector):
    res = optimize(PROTEIN, usage, detector, DPSettings(gc_min=45, gc_max=60))
    st = res.stats
    assert st.states_explored > 0 and st.transitions_evaluated > 0 and st.runtime_s >= 0
    assert res.search_space == 1536
    assert math.isfinite(max(l.log_score for l in res.labels))


def test_second_host_objective_in_dp_produces_genuine_tradeoffs(usage, detector):
    from core.codon_usage import load_project_hosts

    tables = load_project_hosts("data/codon_usage.csv")
    yeast = tables["Saccharomyces cerevisiae"]

    base = optimize("MKTAYIAKQR", usage, detector, DPSettings(gc_min=35, gc_max=65, archive_limit=None))
    dual = optimize(
        "MKTAYIAKQR",
        usage,
        detector,
        DPSettings(gc_min=35, gc_max=65, second_host="Saccharomyces cerevisiae", archive_limit=None),
        second_usage=yeast,
    )
    assert dual.ok
    assert "log_score_host2" not in base.settings.objectives
    assert all(l.log_score_host2 is None for l in base.labels)
    assert all(l.log_score_host2 is not None and math.isfinite(l.log_score_host2) for l in dual.labels)
    # Every candidate's log_score_host2 matches direct scoring against yeast codon table.
    for lbl in dual.labels:
        dna = reconstruct_dna(lbl)
        assert lbl.log_score_host2 == pytest.approx(yeast.score_dna(dna), rel=1e-12)
    # Dual-host DP reveals trade-offs: strictly more than 1 point on host1 vs host2.
    pairs = {(round(l.log_score, 6), round(float(l.log_score_host2), 6)) for l in dual.labels}
    assert len(pairs) >= 2
    assert len({round(l.log_score, 6) for l in dual.labels}) >= 2
    assert len({round(float(l.log_score_host2), 6) for l in dual.labels}) >= 2


def test_second_host_validation_errors(usage):
    with pytest.raises(ValueError):
        DPSettings(second_host="   ")
    with pytest.raises(ValueError):
        optimize("MK", usage, settings=DPSettings(second_host="Saccharomyces cerevisiae"))
