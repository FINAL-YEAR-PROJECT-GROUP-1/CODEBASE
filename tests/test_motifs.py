import random

import pandas as pd
import pytest

from core.motif_detector import (
    AhoCorasick,
    Motif,
    MotifDetector,
    MotifMatch,
    list_categories,
    load_motifs,
    parse_custom_motifs,
    reverse_complement,
)
from tests.conftest import DATA

CSV = DATA / "undesirable_motifs.csv"


def spans(hits):
    return [(h.start, h.end, h.label) for h in hits]


# ---------------------------------------------------------------- overlapping motifs

def test_overlapping_occurrences_of_one_motif():
    ac = AhoCorasick([("AAA", "a3")])
    assert [(h.start, h.end) for h in ac.find_all("AAAA")] == [(0, 3), (1, 4)]
    ac = AhoCorasick([("ATAT", "at")])
    assert [(h.start, h.end) for h in ac.find_all("ATATAT")] == [(0, 4), (2, 6)]


def test_suffix_and_nested_motifs_are_all_reported():
    # "CG" is a suffix of "ACG": reported through the fail link, not only the longest match.
    ac = AhoCorasick([("ACGT", "long"), ("CG", "short")])
    assert {(h.start, h.end, h.label) for h in ac.find_all("ACGT")} == {(0, 4, "long"), (1, 3, "short")}
    d = MotifDetector([Motif("BamHI", "GGATCC"), Motif("MboI", "GATC")])
    assert {(m.name, m.start) for m in d.report("AGGATCCA")} == {("BamHI", 1), ("MboI", 2)}


def test_matches_naive_search_on_random_sequences():
    patterns = ["ACG", "CGT", "GG", "TTAC", "ACGT", "CCCC"]
    ac = AhoCorasick([(p, p) for p in patterns])
    rng = random.Random(0)
    for _ in range(200):
        seq = "".join(rng.choice("ACGT") for _ in range(60))
        naive = {(i, i + len(p), p) for p in patterns for i in range(len(seq)) if seq.startswith(p, i)}
        assert {(h.start, h.end, h.label) for h in ac.find_all(seq)} == naive


# ---------------------------------------------------------------- multiple motifs

def test_multiple_different_motifs_in_one_sequence():
    d = MotifDetector(parse_custom_motifs("GAATTC,GGATCC"))
    hits = d.report("GAATTCGGATCCGAATTC")
    assert [(m.name, m.start, m.end) for m in hits] == [("GAATTC", 0, 6), ("GGATCC", 6, 12), ("GAATTC", 12, 18)]


def test_report_has_names_positions_and_strands():
    d = MotifDetector([Motif("BsaI", "GGTCTC", "golden_gate", both_strands=True)])
    fwd, rev = d.report("AAGGTCTCAAGAGACCAA")
    assert isinstance(fwd, MotifMatch)
    assert (fwd.name, fwd.category, fwd.strand, fwd.start, fwd.end, fwd.position) == ("BsaI", "golden_gate", "+", 2, 8, 3)
    assert (fwd.sequence, fwd.matched) == ("GGTCTC", "GGTCTC")
    assert (rev.name, rev.strand, rev.start, rev.end, rev.position) == ("BsaI", "-", 10, 16, 11)
    assert (rev.sequence, rev.matched) == ("GGTCTC", "GAGACC")


def test_report_accepts_rna_and_lowercase():
    d = MotifDetector(parse_custom_motifs("GAATTC"))
    assert [m.start for m in d.report("aagaauucaa")] == [2]


def test_reverse_complement_matching():
    assert reverse_complement("GGTCTC") == "GAGACC"
    d = MotifDetector([Motif("BsaI", "GGTCTC", both_strands=True)])
    assert [h.label for h in d.find("AAGGTCTCAA")] == ["BsaI"]
    assert [h.label for h in d.find("GAGACC")] == ["BsaI (rc)"]
    assert MotifDetector([Motif("BsaI", "GGTCTC")]).is_clean("GAGACC")


def test_palindromic_motif_not_duplicated():
    d = MotifDetector([Motif("EcoRI", "GAATTC", both_strands=True)])
    assert len(d.find("GAATTC")) == 1


def test_duplicate_motifs_are_collapsed():
    d = MotifDetector(parse_custom_motifs("GAATTC, gaattc") + [Motif("EcoRI", "GAATTC")])
    assert len(d.motifs) == 1 and len(d.find("GAATTC")) == 1


# ---------------------------------------------------------------- codon boundaries

def test_motif_spanning_two_codons():
    d = MotifDetector([Motif("m", "GGTC")])
    assert [(h.start, h.end) for h in d.find("ATGGTC")] == [(2, 6)]  # ATG | GTC
    s = d.advance_codon(d.start_state, "ATG")
    assert s is not None and d.advance_codon(s, "GTC") is None
    assert d.advance_codon(s, "GTA") is not None


def test_motif_spanning_three_codons_is_rejected_at_the_codon_that_completes_it():
    d = MotifDetector([Motif("m", "TGAAAC")])  # ATG | AAA | CCC -> motif at 1..7
    s1 = d.advance_codon(d.start_state, "ATG")
    s2 = d.advance_codon(s1, "AAA")
    assert s1 is not None and s2 is not None
    assert d.advance_codon(s2, "CCC") is None
    assert d.advance_codons(d.start_state, ["ATG", "AAA", "CCC"]) is None
    assert d.advance_codons(d.start_state, ["ATG", "AAA", "GGG"]) is not None


def test_motif_ending_inside_a_codon_not_only_at_its_end():
    d = MotifDetector([Motif("m", "GA")])
    assert d.advance_codon(d.start_state, "AGA") is None  # ends at the codon's last base
    assert d.advance_codon(d.start_state, "GAT") is None  # ends in the middle
    assert d.advance_codon(d.start_state, "GTA") is not None


# ---------------------------------------------------------------- incremental transitions

def test_blocking_motifs_name_the_reason_for_rejection():
    d = MotifDetector([Motif("m", "GGTC"), Motif("BsaI", "GGTCTC", both_strands=True)])
    s = d.advance_codon(d.start_state, "AGG")
    assert d.blocking_motifs(s, "TCA") == ("m",)
    assert d.blocking_motifs(s, "TCT") == ("m",)
    assert d.blocking_motifs(d.start_state, "GAG") == ()
    s_rc = d.advance_codon(d.start_state, "GAG")
    assert d.blocking_motifs(s_rc, "ACC") == ("BsaI (rc)",)


def test_several_motifs_ending_in_the_same_codon_are_all_listed():
    d = MotifDetector(parse_custom_motifs("GAC,AC"))
    assert set(d.blocking_motifs(d.start_state, "GAC")) == {"GAC", "AC"}


def test_incremental_state_equals_nucleotide_by_nucleotide_state():
    d = MotifDetector(parse_custom_motifs("GGTC,TTAGG"))
    seq = "ATGAAACCCTTAGAA"
    state = d.start_state
    for ch in seq:
        state = d.automaton.step(state, ch)
    codons = [seq[i : i + 3] for i in range(0, len(seq), 3)]
    assert d.advance_codons(d.start_state, codons) == state


def test_rejection_agrees_with_full_sequence_detection():
    d = MotifDetector(parse_custom_motifs("GGTC,TTAGG,CCCC"))
    rng = random.Random(1)
    for _ in range(300):
        codons = ["".join(rng.choice("ACGT") for _ in range(3)) for _ in range(8)]
        assert (d.advance_codons(d.start_state, codons) is None) == bool(d.find("".join(codons)))


def test_equivalent_contexts_share_a_state_and_different_ones_do_not():
    d = MotifDetector([Motif("m", "GGTC")])
    a, b = d.advance_codon(0, "AGG"), d.advance_codon(0, "TGG")
    assert a == b  # both end in "GG": the same prefix of the motif is pending
    assert d.advance_codon(0, "AGA") != a
    assert isinstance(a, int) and 0 <= a < d.automaton.num_states


def test_empty_detector_never_matches():
    d = MotifDetector()
    assert d.is_clean("GGTCTCGAATTC") and d.advance_codon(0, "GGT") == 0 and d.report("GGTC") == []
    assert d.advance_codons(0, ["GGT", "CTC"]) == 0


# ---------------------------------------------------------------- user-defined motifs

def test_parse_custom_motifs():
    ms = parse_custom_motifs("gaattc, ggatcc\nAUG;ccc")
    assert [m.sequence for m in ms] == ["GAATTC", "GGATCC", "ATG", "CCC"]
    assert all(m.category == "custom" and not m.both_strands for m in ms)
    assert parse_custom_motifs("GGTCTC", both_strands=True)[0].both_strands
    assert parse_custom_motifs("  ") == []


def test_invalid_user_motifs_and_input():
    for bad in ("GATN", "GA-TC", "123"):
        with pytest.raises(ValueError, match="non-ACGT"):
            parse_custom_motifs(bad)
    with pytest.raises(ValueError, match="invalid nucleotide"):
        MotifDetector().find("GATN")


def test_csv_and_user_motifs_combine():
    d = MotifDetector(load_motifs(CSV) + parse_custom_motifs("ATGAAA"))
    names = {m.name for m in d.report("ATGAAAGAATTC")}
    assert names == {"ATGAAA", "EcoRI"}


# ---------------------------------------------------------------- CSV loading

def test_load_shipped_csv():
    ms = load_motifs(CSV)
    assert len(ms) == 19
    assert {m.name for m in load_motifs(CSV, ["golden_gate"])} == {"BsaI", "BsmBI"}
    assert {m.name for m in load_motifs(CSV, ["GOLDEN_GATE"])} == {"BsaI", "BsmBI"}  # case-insensitive
    assert "restriction_site" in list_categories(CSV)


def test_every_shipped_motif_is_detected_on_the_right_strands():
    for m in load_motifs(CSV):
        d = MotifDetector([m])
        assert d.find(m.sequence), m.name
        if m.both_strands:
            assert d.find(reverse_complement(m.sequence)), m.name
        elif reverse_complement(m.sequence) != m.sequence:
            assert d.is_clean(reverse_complement(m.sequence)), m.name


def test_csv_flags_and_defaults_from_dataframe():
    df = pd.DataFrame({"motif": ["gaattc", "AUGAAA", "GGTCTC"], "both_strands": ["yes", "0", "TRUE"]})
    a, b, c = load_motifs(df)
    assert (a.name, a.sequence, a.both_strands, a.category) == ("GAATTC", "GAATTC", True, "custom")
    assert b.sequence == "ATGAAA" and not b.both_strands and c.both_strands


def test_csv_errors_name_the_row():
    df = pd.DataFrame({"motif": ["GAATTC", "GAXTC"]})
    with pytest.raises(ValueError, match="motif row 2"):
        load_motifs(df)
    with pytest.raises(ValueError, match="missing the 'motif' column"):
        load_motifs(pd.DataFrame({"name": ["x"]}))


def test_header_only_csv_gives_no_motifs(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("name,motif,category,both_strands\n")
    assert load_motifs(p) == []
    assert MotifDetector(load_motifs(p)).is_clean("GGTCTC")
