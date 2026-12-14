import itertools

import pytest

from core.backtracking import reconstruct_dna
from core.codon_mapper import codon_options, verify_translation
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import gc_percent, window_violations
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.pareto_optimizer import pareto_front
from services import rna_structure
from services.rna_structure import five_prime_mfe


def test_five_prime_dp_matches_exhaustive_search(usage, detector):
    protein = "MKTAYIAK"
    s = DPSettings(
        gc_min=40,
        gc_max=65,
        archive_limit=None,
        objectives=("log_score", "rare_codons", "five_prime_mfe"),
        five_prime_nt=30,
    )
    res = optimize(protein, usage, detector, s)
    assert res.ok and not res.approximate

    dp_vecs = {
        (round(l.log_score, 9), -l.rare_codons, round(l.five_prime_mfe, 6))
        for l in res.labels
        if l.five_prime_mfe is not None
    }
    dp_front = set(pareto_front(sorted(dp_vecs), key=lambda v: v))

    rows = []
    for combo in itertools.product(*codon_options(protein)):
        dna = "".join(combo)
        if not 40 <= gc_percent(dna) <= 65 or detector.find(dna):
            continue
        ls = sum(usage.log_frequency(c) for c in combo)
        rare = sum(usage.relative_adaptiveness(c) < 0.2 for c in combo)
        fp = five_prime_mfe(dna, 30)
        assert fp is not None
        rows.append((round(ls, 9), -rare, round(fp, 6)))
    ref_front = set(pareto_front(sorted(rows), key=lambda v: v))
    assert dp_front == ref_front


def test_five_prime_objective_creates_genuine_tradeoff_front(usage, detector):
    s = DPSettings(
        gc_min=40,
        gc_max=65,
        archive_limit=50,
        objectives=("log_score", "rare_codons", "five_prime_mfe"),
    )
    res = optimize("MKTAYIAKQR", usage, detector, s)
    front = pareto_front(res.labels, key=lambda r: r.objectives)
    assert len(front) >= 3
    log_scores = [r.log_score for r in front]
    mfes = [r.five_prime_mfe for r in front if r.five_prime_mfe is not None]
    assert max(log_scores) > min(log_scores)
    assert len(mfes) == len(front) and max(mfes) > min(mfes)
    for r in front:
        dna = reconstruct_dna(r)
        assert verify_translation(dna, "MKTAYIAKQR")
        assert 40 <= gc_percent(dna) <= 65
        assert detector.is_clean(dna)


def test_incomplete_opening_region_is_not_prematurely_pruned(usage):
    # First 2 codons (G and K) have equal GC options; ensure the lower-log-score prefix at pos < k*
    # survives when its complete 3-codon opening window has a better (less negative) 5' MFE.
    def fake_5p_mfe(prefix_dna: str, window_nt: int = 30) -> float:
        # Reward sequences starting with 'GGAAAA' (which uses lower-usage GGA) over 'GGCAAA' (higher-usage GGC)
        return -0.5 if prefix_dna.startswith("GGAAAA") else -8.0

    s = DPSettings(
        gc_min=0,
        gc_max=100,
        archive_limit=None,
        objectives=("log_score", "five_prime_mfe"),
        five_prime_nt=9,  # k* = 3 codons
    )
    res = optimize("GKM", usage, MotifDetector(), s, five_prime_mfe_fn=fake_5p_mfe)
    dnas = {reconstruct_dna(r) for r in res.labels}
    assert any(d.startswith("GGAAAA") for d in dnas)
    assert any(r.five_prime_mfe == -0.5 for r in res.labels)


def test_five_prime_dp_preserves_window_and_motif_constraints(usage):
    det = MotifDetector(parse_custom_motifs("AAAACC,GCCGCG"))
    s = DPSettings(
        gc_min=40,
        gc_max=65,
        window_size=12,
        window_gc_min=25,
        window_gc_max=75,
        archive_limit=20,
        objectives=("log_score", "rare_codons", "five_prime_mfe"),
    )
    res = optimize("MKTAYIAKQR", usage, det, s)
    assert res.ok
    for lab in res.labels:
        dna = reconstruct_dna(lab)
        assert det.is_clean(dna)
        assert not window_violations(dna, 12, 25, 75)


def test_five_prime_prefix_limit_flags_approximate(usage, detector):
    s = DPSettings(
        gc_min=0,
        gc_max=100,
        archive_limit=10,
        five_prime_prefix_limit=4,
        objectives=("log_score", "rare_codons", "five_prime_mfe"),
    )
    res = optimize("MKTAYIAKQR", usage, detector, s)
    assert res.ok and res.approximate
    assert any("5' prefix state cap" in m for m in res.messages)


def test_five_prime_objective_requires_viennarna_when_no_custom_fn(usage, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    s = DPSettings(objectives=("log_score", "five_prime_mfe"))
    with pytest.raises(RuntimeError, match="ViennaRNA is required"):
        optimize("MKTAYIAKQR", usage, MotifDetector(), s)
