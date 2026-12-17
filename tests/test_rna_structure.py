import math

import pytest

from core.candidate_manager import Candidate
from services import rna_structure
from services.rna_structure import (
    RNASettings,
    annotate_candidates,
    dna_to_rna,
    fold_dna,
    get_status,
    rna_suitability,
    structure_metrics,
)

# Structures and MFEs below are real ViennaRNA 2.8 results for these sequences, reused as mocked answers.
KNOWN = {
    "GGGGAAAACCCC": ("((((....))))", -5.4),
    "GGGGGGAAAACCCCCC": ("((((((....))))))", -12.0),
    "AAAAAAAAAAAA": ("............", 0.0),
}


class FakeFoldCompound:
    def __init__(self, seq):
        self.seq = seq
        self.rescaled_with = None

    def mfe(self):
        return KNOWN[self.seq]

    def exp_params_rescale(self, mfe):
        self.rescaled_with = mfe

    def pf(self):
        return ("", -5.507)

    def pr_structure(self, structure):
        return 0.84

    def mean_bp_distance(self):
        return 1.624


class FakeVienna:
    __version__ = "fake-2.8"
    seen: list[str] = []

    @staticmethod
    def fold(seq):
        FakeVienna.seen.append(seq)
        return KNOWN[seq]

    fold_compound = FakeFoldCompound


@pytest.fixture
def fake(monkeypatch):
    FakeVienna.seen = []
    monkeypatch.setattr(rna_structure, "_RNA", FakeVienna)
    return FakeVienna


def cand(dna):
    return Candidate(id=dna, dna=dna, protein="X", gc_count=0, gc_percent=0.0, log_score=0.0, rare_codons=0)


# ---------------------------------------------------------------- DNA -> RNA

def test_dna_to_rna_conversion():
    assert dna_to_rna("ATGCTT") == "AUGCUU"
    assert dna_to_rna("atgctt") == "AUGCUU"
    assert dna_to_rna("AUGCUU") == "AUGCUU"  # already RNA


def test_dna_to_rna_rejects_invalid_characters():
    with pytest.raises(ValueError, match="invalid nucleotide"):
        dna_to_rna("ATGN")


def test_fold_transcribes_before_folding(monkeypatch):
    class Recorder:
        seen = []

        @staticmethod
        def fold(seq):
            Recorder.seen.append(seq)
            return "." * len(seq), 0.0

    monkeypatch.setattr(rna_structure, "_RNA", Recorder)
    fold_dna("GGGGTTTTCCCC")
    assert Recorder.seen == ["GGGGUUUUCCCC"]


# ---------------------------------------------------------------- metrics from a structure

def test_structure_metrics_known_structures():
    m = structure_metrics("((((....))))")
    assert m == {"pair_count": 4, "paired_fraction": pytest.approx(8 / 12),
                 "five_prime_paired_fraction": pytest.approx(8 / 12), "max_stem_length": 4}
    flat = structure_metrics("............")
    assert flat["pair_count"] == 0 and flat["paired_fraction"] == 0 and flat["max_stem_length"] == 0


def test_five_prime_region_metric():
    assert structure_metrics("((((....))))", five_prime_nt=4)["five_prime_paired_fraction"] == 1.0
    assert structure_metrics("....((((....))))", five_prime_nt=4)["five_prime_paired_fraction"] == 0.0
    assert structure_metrics("((((....))))", five_prime_nt=100)["five_prime_paired_fraction"] == pytest.approx(8 / 12)


def test_max_stem_length_counts_consecutive_pairs():
    assert structure_metrics("((..((..))..))")["max_stem_length"] == 2
    assert structure_metrics("(((.(...)..)))")["max_stem_length"] == 3


def test_structure_metrics_validation():
    with pytest.raises(ValueError, match="empty"):
        structure_metrics("")
    with pytest.raises(ValueError, match="unbalanced"):
        structure_metrics("(((..)")


# ---------------------------------------------------------------- folding with mocked ViennaRNA

def test_fold_returns_mfe_structure_and_metrics(fake):
    r = fold_dna("GGGGAAAACCCC")
    assert (r.mfe, r.structure, r.length_folded) == (-5.4, "((((....))))", 12)
    assert r.mfe_per_nt == pytest.approx(-0.45)
    assert r.paired_fraction == pytest.approx(8 / 12) and r.pair_count == 4 and r.max_stem_length == 4
    assert r.ensemble_free_energy is None and r.mfe_probability is None  # not requested


def test_fold_window_uses_only_the_5_prime_region(fake):
    KNOWN["GGGGAAAA"] = ("((....))", -1.0)
    try:
        r = fold_dna("GGGGAAAACCCC", window=8)
    finally:
        del KNOWN["GGGGAAAA"]
    assert fake.seen == ["GGGGAAAA"] and r.length_folded == 8
    with pytest.raises(ValueError, match="empty"):
        fold_dna("", None)


def test_ensemble_metrics_when_requested(fake):
    r = fold_dna("GGGGAAAACCCC", ensemble=True)
    assert r.ensemble_free_energy == pytest.approx(-5.507)
    assert r.mfe_probability == pytest.approx(0.84)
    assert r.ensemble_diversity == pytest.approx(1.624)
    assert r.ensemble_free_energy <= r.mfe  # the ensemble is never less stable than its best structure


def test_ensemble_metrics_degrade_without_changing_the_mfe(monkeypatch):
    class NoCompound:
        fold = staticmethod(lambda seq: KNOWN[seq])

    class Broken(FakeFoldCompound):
        def pf(self):
            raise RuntimeError("partition function failed")

    monkeypatch.setattr(rna_structure, "_RNA", NoCompound)
    r = fold_dna("GGGGAAAACCCC", ensemble=True)
    assert r.mfe == -5.4 and r.ensemble_free_energy is None

    class BrokenVienna(NoCompound):
        fold_compound = Broken

    monkeypatch.setattr(rna_structure, "_RNA", BrokenVienna)
    r = fold_dna("GGGGAAAACCCC", ensemble=True)
    assert r.mfe == -5.4 and r.ensemble_diversity is None


# ---------------------------------------------------------------- missing ViennaRNA

def test_missing_viennarna_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    monkeypatch.setattr(rna_structure, "_IMPORT_ERROR", "ModuleNotFoundError: No module named 'RNA'")
    status = get_status()
    assert not status.available and "not installed" in status.message and "pip install ViennaRNA" in status.message
    assert fold_dna("GGGGAAAACCCC") is None
    c = cand("GGGGAAAACCCC")
    assert annotate_candidates([c], RNASettings()) == status
    assert c.scores == {} and c.flags == {}


def test_unloadable_binary_is_distinguished_from_missing(monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    monkeypatch.setattr(rna_structure, "_IMPORT_ERROR", "ImportError: DLL load failed")
    status = get_status()
    assert not status.available and "could not be loaded" in status.message and "DLL load failed" in status.message


def test_available_status_reports_version(fake):
    s = get_status()
    assert s.available and s.version == "fake-2.8"


# ---------------------------------------------------------------- the objective: not "lowest MFE wins"

def test_lowest_mfe_is_not_automatically_best():
    s = RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3, softness=0.1)
    target = rna_suitability(-0.4, s)
    too_stable = rna_suitability(-1.2, s)  # a much lower MFE per nt
    too_open = rna_suitability(0.0, s)
    assert target == 1.0 and too_stable < 0.01 and too_open < target
    assert rna_suitability(-0.5, s) == 1.0 and rna_suitability(-0.3, s) == 1.0  # interval edges are inside
    assert rna_suitability(-0.6, s) == pytest.approx(math.exp(-1.0))


def test_no_interval_means_no_objective_score(fake):
    assert rna_suitability(-0.4, RNASettings()) is None
    c = cand("GGGGAAAACCCC")
    annotate_candidates([c], RNASettings())
    assert "mfe" in c.scores and "rna_suitability" not in c.scores  # metrics reported, objective absent


def test_settings_validation():
    for kwargs in ({"mfe_per_nt_min": -0.5}, {"mfe_per_nt_min": 0, "mfe_per_nt_max": -1}, {"softness": 0},
                   {"window": 0}, {"five_prime_nt": 0}):
        with pytest.raises(ValueError):
            RNASettings(**kwargs)


# ---------------------------------------------------------------- annotating candidates

def test_annotate_adds_all_metrics_and_suitability(fake):
    c = cand("GGGGAAAACCCC")
    status = annotate_candidates([c], RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.4, ensemble=True))
    assert status.available
    assert c.scores["mfe"] == -5.4 and c.scores["mfe_per_nt"] == pytest.approx(-0.45)
    assert c.scores["paired_fraction"] == pytest.approx(8 / 12) and c.scores["max_stem_length"] == 4
    assert c.scores["ensemble_free_energy"] == pytest.approx(-5.507) and c.scores["rna_suitability"] == 1.0
    assert c.flags["rna_structure"] == "((((....))))"


def test_annotate_skips_when_disabled_and_isolates_failures(fake, monkeypatch):
    c = cand("GGGGAAAACCCC")
    assert "disabled" in annotate_candidates([c], RNASettings(enabled=False)).message and c.scores == {}
    good, bad = cand("GGGGAAAACCCC"), cand("CCCCCCCCCCCC")  # second sequence is unknown to the mock
    status = annotate_candidates([bad, good], RNASettings())
    assert "failed for 1" in status.message and "rna_error" in bad.flags and "mfe" in good.scores


# ---------------------------------------------------------------- real ViennaRNA (skipped if not installed)

@pytest.fixture
def real():
    pytest.importorskip("RNA")
    if rna_structure._RNA is None:
        pytest.skip("ViennaRNA bindings could not be loaded")


def test_real_hairpin(real):
    r = fold_dna("GGGGAAAACCCC")
    assert r.structure == "((((....))))" and r.length_folded == 12
    assert -7.0 < r.mfe < -4.0  # about -5.4 kcal/mol with current Turner parameters
    assert r.pair_count == 4 and r.paired_fraction == pytest.approx(8 / 12)


def test_real_unstructured_sequence(real):
    r = fold_dna("AAAAAAAAAAAA")
    assert r.structure == "." * 12 and r.mfe == pytest.approx(0.0) and r.paired_fraction == 0


def test_real_longer_stem_is_more_stable_and_dna_equals_rna_input(real):
    short, long_ = fold_dna("GGGGAAAACCCC"), fold_dna("GGGGGGAAAACCCCCC")
    assert long_.mfe < short.mfe < 0
    assert fold_dna("GGGGAAAACCCC").structure == fold_dna("GGGGAAAACCCC".replace("T", "U")).structure
    assert fold_dna("GGGGAAAACCCC", window=8).length_folded == 8


def test_real_ensemble_metrics_are_consistent(real):
    r = fold_dna("GGGGAAAACCCC", ensemble=True)
    assert r.ensemble_free_energy <= r.mfe + 1e-6
    assert 0 < r.mfe_probability <= 1 and r.ensemble_diversity >= 0


def test_real_status(real):
    s = get_status()
    assert s.available and s.version


def test_parallel_and_serial_rna_folding_match_numerically_on_gfp(real):
    from core.candidate_manager import CandidateManager
    from core.codon_usage import load_codon_usage
    from core.dp_optimizer import DPSettings, optimize
    from core.motif_detector import MotifDetector, load_motifs
    from services.rna_structure import clear_fold_cache

    gfp_238 = (
        "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHM"
        "KQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADK"
        "QKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK"
    )
    assert len(gfp_238) == 238
    usage = load_codon_usage("data/codon_usage.csv", host="Escherichia coli K-12")
    detector = MotifDetector(load_motifs("data/undesirable_motifs.csv"))
    dp = optimize(
        gfp_238,
        usage,
        detector,
        DPSettings(gc_min=45.0, gc_max=60.0, archive_limit=10, objectives=("log_score", "rare_codons")),
    )
    assert dp.ok
    mgr = CandidateManager(gfp_238, pool_limit=12)
    mgr.add_labels(dp.labels)
    serial_cands = mgr.select()
    parallel_cands = [
        Candidate(c.id, c.dna, c.protein, c.gc_count, c.gc_percent, c.log_score, c.rare_codons)
        for c in serial_cands
    ]
    progress_calls = []

    clear_fold_cache()
    s_stat = annotate_candidates(
        serial_cands,
        RNASettings(parallel=False, mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.1),
        progress_callback=lambda done, total: progress_calls.append((done, total)),
    )
    assert progress_calls and progress_calls[-1] == (len(serial_cands), len(serial_cands))

    clear_fold_cache()
    p_stat = annotate_candidates(
        parallel_cands,
        RNASettings(parallel=True, max_workers=2, mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.1),
    )
    assert s_stat.available and p_stat.available
    for cs, cp in zip(serial_cands, parallel_cands):
        assert cs.scores["mfe"] == pytest.approx(cp.scores["mfe"], abs=1e-12)
        assert cs.scores["five_prime_mfe"] == pytest.approx(cp.scores["five_prime_mfe"], abs=1e-12)
        assert cs.scores["paired_fraction"] == pytest.approx(cp.scores["paired_fraction"], abs=1e-12)
        assert cs.scores["five_prime_paired_fraction"] == pytest.approx(
            cp.scores["five_prime_paired_fraction"], abs=1e-12
        )
        assert cs.scores["rna_suitability"] == pytest.approx(cp.scores["rna_suitability"], abs=1e-12)
        assert cs.flags["rna_structure"] == cp.flags["rna_structure"]


def test_top_n_and_pool_failure_serial_fallback(real, monkeypatch):
    from services import rna_structure as rs

    cands = [cand("GGGGAAAACCCC"), cand("GGGGGGAAAACCCCCC"), cand("AAAAAAAAAAAA"), cand("GGGGAAAACCCCTTTT")]
    rs.clear_fold_cache()

    def _broken_pool(*args, **kwargs):
        raise PermissionError("process pool disabled")

    monkeypatch.setattr(rs, "ProcessPoolExecutor", _broken_pool)
    status = annotate_candidates(cands, RNASettings(parallel=True, top_n=2))
    assert status.available
    assert "mfe" in cands[0].scores and "mfe" in cands[1].scores
    assert "mfe" not in cands[2].scores and cands[2].flags.get("rna_skipped_top_n") is True


def test_five_prime_leader_validation_and_folding(real):
    from services.rna_structure import five_prime_mfe, validate_five_prime_leader

    assert validate_five_prime_leader("") == ""
    assert validate_five_prime_leader(" acgt ") == "ACGT"
    with pytest.raises(ValueError, match="A, C, G, and T only"):
        validate_five_prime_leader("AUGC")
    with pytest.raises(ValueError, match="A, C, G, and T only"):
        RNASettings(five_prime_leader="ACGTN")
    with pytest.raises(ValueError, match="exceeds maximum 60"):
        validate_five_prime_leader("A" * 61)

    coding = "CCCCCCCCGGGGGGGGAAAATTTT"
    base_mfe = five_prime_mfe(coding, 12)
    assert base_mfe == five_prime_mfe(coding, 12, "")
    # Upstream 'GGGG' pairs with opening 'CCCC' in coding[0:12], forming a strong hairpin compared to leaderless coding.
    leader_mfe = five_prime_mfe(coding, 12, "GGGGGGGG")
    assert leader_mfe is not None and base_mfe is not None and leader_mfe < base_mfe
