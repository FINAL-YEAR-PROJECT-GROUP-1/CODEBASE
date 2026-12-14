import ast
import itertools
import re
from pathlib import Path

import pytest

from core.backtracking import reconstruct_dna
from core.codon_mapper import codon_options, translate
from core.dp_optimizer import CodonChoice, DPSettings, build_stages, optimize
from core.gc_analyzer import gc_count, window_violations
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.pareto_optimizer import pareto_front

NO_MOTIFS = MotifDetector()


def space(protein):
    """Every DNA sequence that encodes `protein`, by direct enumeration."""
    return ["".join(c) for c in itertools.product(*codon_options(protein))]


def exhaustive(protein, usage, detector=NO_MOTIFS, **kw):
    """DP configured to keep every constraint-satisfying sequence (no dominance pruning)."""
    return optimize(protein, usage, detector, DPSettings(archive_limit=None, prune_dominated=False, **kw))


def dnas(result):
    return {reconstruct_dna(r) for r in result.labels}


def gc_pct(dna):
    return 100 * gc_count(dna) / len(dna)


def codons(dna):
    return [dna[i : i + 3] for i in range(0, len(dna), 3)]


# ---------------------------------------------------------------- expected candidate space

@pytest.mark.parametrize("protein, expected", [
    ("M", 1), ("MW", 1), ("K", 2), ("KK", 4), ("LL", 36), ("SR", 36), ("MKLS", 72), ("M*", 3), ("MK*", 6),
])
def test_unconstrained_search_space_size(usage, protein, expected):
    assert len(space(protein)) == expected
    assert optimize(protein, usage, NO_MOTIFS, DPSettings(gc_min=0, gc_max=100)).search_space == expected


@pytest.mark.parametrize("protein", ["M", "K", "KK", "LL", "MKLS", "M*", "MK*", "MW"])
def test_without_constraints_the_dp_reaches_every_sequence_exactly_once(usage, protein):
    res = exhaustive(protein, usage, gc_min=0, gc_max=100)
    found = [reconstruct_dna(r) for r in res.labels]
    assert len(found) == len(set(found)) == len(space(protein))
    assert set(found) == set(space(protein))
    assert all(translate(d) == protein for d in found)


@pytest.mark.parametrize("lo, hi", [(0, 30), (30, 45), (40, 60), (50, 100), (60, 70), (100, 100)])
def test_gc_constrained_space_matches_brute_force(usage, lo, hi):
    protein = "MKLS"
    expected = {d for d in space(protein) if lo <= gc_pct(d) <= hi}
    res = exhaustive(protein, usage, gc_min=lo, gc_max=hi)
    assert dnas(res) == expected
    if expected and len(expected) < len(space(protein)):
        assert res.stats.pruned_gc > 0  # the constraint really did cut branches


def test_gc_interval_that_no_sequence_meets_gives_an_empty_space(usage):
    res = exhaustive("KK", usage, gc_min=60, gc_max=100)  # AAA/AAG cannot exceed 33% GC
    assert not res.ok and dnas(res) == set() and any("unreachable" in m for m in res.messages)
    assert res.stats.transitions_evaluated == 0


MOTIFS = ["AAAAAA", "AACT", "CTGCTG"]


def test_motif_constrained_space_matches_naive_substring_search(usage):
    protein = "KKLL"
    det = MotifDetector(parse_custom_motifs(",".join(MOTIFS)))
    expected = {d for d in space(protein) if not any(m in d for m in MOTIFS)}
    res = exhaustive(protein, usage, det, gc_min=0, gc_max=100)
    assert dnas(res) == expected
    assert 0 < len(expected) < len(space(protein))
    assert res.stats.pruned_motif > 0


def test_motifs_spanning_codon_boundaries_are_excluded(usage):
    det = MotifDetector(parse_custom_motifs("AACT"))  # AAA|CTN spans the K|L boundary
    res = exhaustive("KL", usage, det, gc_min=0, gc_max=100)
    assert dnas(res) == {d for d in space("KL") if "AACT" not in d}
    assert "AAACTG" not in dnas(res) and "AAGCTG" in dnas(res)


def test_window_constrained_space_matches_brute_force(usage):
    protein = "MKTAYIAK"
    expected = {d for d in space(protein) if not window_violations(d, 9, 30, 70)}
    res = exhaustive(protein, usage, gc_min=0, gc_max=100, window_size=9, window_gc_min=30, window_gc_max=70)
    assert dnas(res) == expected
    assert 0 < len(expected) < len(space(protein)) and res.stats.pruned_window > 0


def test_all_constraints_together_match_brute_force(usage):
    protein = "MKTAYIAK*"
    det = MotifDetector(parse_custom_motifs("AAAGCG,TATATT,GCGAAA"))
    expected = {
        d for d in space(protein)
        if 35 <= gc_pct(d) <= 60 and not any(m in d for m in ("AAAGCG", "TATATT", "GCGAAA"))
        and not window_violations(d, 12, 25, 75)
    }
    res = exhaustive(protein, usage, det, gc_min=35, gc_max=60, window_size=12, window_gc_min=25, window_gc_max=75)
    assert expected and dnas(res) == expected


def test_min_relative_adaptiveness_shrinks_the_space(usage):
    res = exhaustive("LL", usage, gc_min=0, gc_max=100, min_relative_adaptiveness=0.5)
    assert res.search_space == 36 and dnas(res) == {"CTGCTG"}
    kept = [c for c in space("L") if usage.relative_adaptiveness(c) >= 0.2]
    assert len(dnas(exhaustive("L", usage, gc_min=0, gc_max=100, min_relative_adaptiveness=0.2))) == len(kept)


# ---------------------------------------------------------------- scores and records

def test_every_record_carries_the_correct_cumulative_scores(usage):
    res = exhaustive("MKLS*", usage, gc_min=0, gc_max=100)
    assert res.ok
    for rec in res.labels:
        dna = reconstruct_dna(rec)
        assert rec.log_score == pytest.approx(sum(usage.log_frequency(c) for c in codons(dna)))
        assert rec.log_score == pytest.approx(usage.score_dna(dna))
        assert rec.rare_codons == sum(usage.relative_adaptiveness(c) < 0.2 for c in codons(dna))
        assert rec.gc == gc_count(dna) and rec.position == 5
        assert rec.objectives == (rec.log_score, -float(rec.rare_codons))


def test_best_unconstrained_sequence_uses_the_best_codon_everywhere(usage):
    protein = "MKLSR"
    res = optimize(protein, usage, NO_MOTIFS, DPSettings(gc_min=0, gc_max=100, archive_limit=None))
    best = max(res.labels, key=lambda r: r.log_score)
    assert reconstruct_dna(best) == "".join(usage.best_codon(aa) for aa in protein)


def test_pareto_pruned_run_is_a_subset_of_the_full_space_with_the_same_front(usage):
    protein = "MKLSR"
    full = exhaustive(protein, usage, gc_min=40, gc_max=65)
    pruned = optimize(protein, usage, NO_MOTIFS, DPSettings(gc_min=40, gc_max=65, archive_limit=None))
    assert dnas(pruned) <= dnas(full) and len(pruned.labels) < len(full.labels)
    front = lambda res: {tuple(round(v, 9) for v in p) for p in pareto_front([r.objectives for r in res.labels], lambda o: o)}
    assert front(pruned) == front(full)


def test_single_objective_mode(usage):
    res = optimize("KK", usage, NO_MOTIFS, DPSettings(gc_min=0, gc_max=100, objectives=("log_score",), archive_limit=None))
    assert all(r.objectives == (r.log_score,) for r in res.labels)


# ---------------------------------------------------------------- tracking explored, pruned and reused states

def test_exact_counters_for_a_motif_that_forbids_one_transition(usage):
    det = MotifDetector(parse_custom_motifs("AAAAAA"))  # forbids AAA followed by AAA
    res = exhaustive("KK", usage, det, gc_min=0, gc_max=100)
    s = res.stats
    assert dnas(res) == {"AAAAAG", "AAGAAA", "AAGAAG"}
    assert (s.transitions_evaluated, s.pruned_motif, s.pruned_gc, s.pruned_window) == (6, 1, 0, 0)
    assert (s.states_explored, s.states_created, s.states_reused, s.dead_end_states) == (3, 5, 0, 0)
    assert s.records_created == 5 and res.layer_sizes == [2, 3]


def test_exact_counters_for_gc_pruning_and_state_reuse(usage):
    # 6 nt with 16-34% GC means 1 or 2 GC: AAAAAA is out; AAAAAG and AAGAAA both end in the same state.
    res = exhaustive("KK", usage, gc_min=16, gc_max=34)
    s = res.stats
    assert dnas(res) == {"AAAAAG", "AAGAAA", "AAGAAG"}
    assert (s.transitions_evaluated, s.pruned_gc, s.pruned_motif) == (6, 1, 0)
    assert (s.states_explored, s.states_created, s.states_reused) == (3, 4, 1)
    assert s.records_created == 5  # AAAAAG and AAGAAA share one state, both records kept


@pytest.mark.parametrize("protein, kw", [
    ("MKLS", dict(gc_min=40, gc_max=60)),
    ("KKLL", dict(gc_min=0, gc_max=100)),
    ("MKTAYIAK", dict(gc_min=40, gc_max=65, window_size=9, window_gc_min=30, window_gc_max=70)),
])
def test_every_surviving_transition_creates_or_reuses_a_state(usage, protein, kw):
    det = MotifDetector(parse_custom_motifs("AAAAAA,CTGCTG,AACT"))
    s = optimize(protein, usage, det, DPSettings(archive_limit=None, **kw)).stats
    assert s.transitions_survived == s.states_created + s.states_reused
    assert s.pruned_total == s.pruned_motif + s.pruned_gc + s.pruned_window
    assert s.states_explored >= 1 and s.runtime_s >= 0


def test_states_are_reused_so_layers_stay_small_but_no_sequence_is_lost(usage):
    n = 4
    res = exhaustive("LLLL", usage, gc_min=0, gc_max=100)  # 1296 sequences
    assert len(res.labels) == 6 ** n == res.search_space
    # Without motifs or windows a state is (position, GC): at most 3*i + 1 states after i codons.
    assert all(size <= 3 * (k + 1) + 1 for k, size in enumerate(res.layer_sizes))
    assert res.stats.states_reused > 0 and res.stats.max_layer_states == max(res.layer_sizes)
    assert res.stats.states_created < res.search_space  # far fewer states than sequences


def test_dead_end_states_are_counted(usage):
    # After CGC (the best Arg codon) every Ser codon is forbidden, so that state cannot be extended.
    det = MotifDetector(parse_custom_motifs("CGCT,AGT,AGC"))
    res = exhaustive("RS", usage, det, gc_min=0, gc_max=100)
    assert res.stats.dead_end_states == 1 and res.ok
    assert not any(d.startswith("CGC") for d in dnas(res))


def test_failure_message_names_the_position_where_everything_is_pruned(usage):
    det = MotifDetector(parse_custom_motifs("AAA,AAG"))  # no Lys codon survives
    res = optimize("MKT", usage, det, DPSettings(gc_min=0, gc_max=100))
    assert not res.ok and any("position 2" in m for m in res.messages)
    assert res.stats.dead_end_states >= 1 and res.layer_sizes == [1]


def test_runs_are_deterministic(usage, detector):
    kw = dict(gc_min=40, gc_max=60, archive_limit=20)
    a = optimize("MKTAYIAK", usage, detector, DPSettings(**kw))
    b = optimize("MKTAYIAK", usage, detector, DPSettings(**kw))
    assert [reconstruct_dna(r) for r in a.labels] == [reconstruct_dna(r) for r in b.labels]
    assert [r.candidate_id for r in a.labels] == [r.candidate_id for r in b.labels]


# ---------------------------------------------------------------- stages

def test_build_stages_precomputes_transition_data(usage):
    stages, space_size = build_stages("MR", usage, DPSettings())
    assert space_size == 6 and [len(s) for s in stages] == [1, 6]
    met = stages[0][0]
    assert met == CodonChoice("ATG", 1, usage.log_frequency("ATG"), 0) and met.log_freq == 0.0
    for choice in stages[1]:
        assert choice.gc == gc_count(choice.codon) and choice.log_freq == usage.log_frequency(choice.codon)
        assert choice.is_rare == int(usage.relative_adaptiveness(choice.codon) < 0.2)
    assert any(c.is_rare for c in stages[1])  # AGG/AGA are rare Arg codons in this host


def test_build_stages_rejects_unencodable_amino_acids(usage):
    with pytest.raises(ValueError, match="not encoded"):
        build_stages("MX", usage, DPSettings())


# ---------------------------------------------------------------- ML is not part of the DP

def test_dp_module_does_not_import_machine_learning():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "core" / "dp_optimizer.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    banned = re.compile(r"(^|\.)ml($|\.)|ml_scorer|feature_extractor|sklearn|joblib|torch")
    assert imported and not [m for m in imported if banned.search(m)]
