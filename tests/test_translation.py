import pandas as pd
import pytest

from core.codon_mapper import (
    codon_options,
    codon_to_amino_acid,
    get_table,
    split_codons,
    synonymous_map,
    to_dna,
    translate,
    verify_translation,
)
from core.codon_usage import build_codon_usage
from core.motif_detector import MotifDetector
from core.sequence_evaluator import EvaluationSettings, evaluate_sequence

HOST_T = "Test host"
NO_MOTIFS = MotifDetector()


def uniform_usage(table_id):
    """Synthetic uniform host (tests only) for any genetic code, so code-specific translation can be exercised."""
    rows = [(HOST_T, aa, c, "1") for aa, cs in synonymous_map(table_id).items() for c in cs]
    df = pd.DataFrame(rows, columns=["host", "amino_acid", "codon", "usage_frequency"])
    return build_codon_usage(df, HOST_T, table_id)


def evaluate(dna, protein, usage, **kw):
    return evaluate_sequence(dna, protein, usage, NO_MOTIFS, EvaluationSettings(gc_min=0, gc_max=100, **kw))


# ---------------------------------------------------------------- translation primitives

def test_translate_basic_and_rna():
    assert translate("ATGAAAACC") == "MKT"
    assert translate("AUGAAA") == "MK"
    assert translate("ATGAAATAAGGG") == "MK*G"
    assert translate("ATGAAATAAGGG", to_stop=True) == "MK"


def test_bad_lengths_and_characters():
    with pytest.raises(ValueError):
        translate("ATGA")
    with pytest.raises(ValueError):
        to_dna("ATGN")
    with pytest.raises(ValueError):
        split_codons("AT")


def test_every_codon_matches_biopython_table():
    table = get_table(1)
    for codon, aa in table.forward_table.items():
        assert translate(codon) == aa == codon_to_amino_acid(codon)
    for stop in table.stop_codons:
        assert translate(stop) == "*"


def test_verify_translation():
    assert verify_translation("ATGAAATAA", "MK*")
    assert not verify_translation("ATGAAATAA", "MK")  # trailing stop must match
    assert not verify_translation("ATGAAG", "MR")
    assert not verify_translation("ATGA", "M")  # invalid length is a failure, not an exception


def test_round_trip_for_all_choices():
    protein = "ACDEFGHIKLMNPQRSTVWY*"
    opts = codon_options(protein)
    dna = "".join(o[0] for o in opts)
    assert translate(dna) == protein
    dna = "".join(o[-1] for o in opts)
    assert translate(dna) == protein


# ---------------------------------------------------------------- the evaluator translates with the selected code

def test_matching_translation_passes(usage):
    ev = evaluate("ATGAAAACC", "MKT", usage)
    assert ev.translation_ok and ev.translated_protein == "MKT" == ev.expected_protein and ev.valid


def test_every_synonymous_choice_translates_back_to_the_protein(usage):
    protein = "ACDEFGHIKLMNPQRSTVWY*"
    for pick in (0, -1):
        dna = "".join(o[pick] for o in codon_options(protein))
        ev = evaluate(dna, protein, usage)
        assert ev.translation_ok and ev.stop_policy_ok, pick


def test_a_different_amino_acid_is_a_mismatch(usage):
    ev = evaluate("ATGAAGCGT", "MKK", usage)  # last codon encodes Arg
    assert not ev.translation_ok and not ev.valid and "translation" in ev.failed_constraints
    assert ev.problems[0] == "translation mismatch: got 'MKR', expected 'MKK'"


def test_protein_is_normalised_before_comparison(usage):
    assert evaluate("ATGAAA", " mk\n", usage).translation_ok


def test_genetic_code_table_decides_the_translation():
    mito, standard = uniform_usage(2), uniform_usage(1)
    # ATA is Met in the vertebrate mitochondrial code and Ile in the standard code.
    assert evaluate("ATAAAA", "MK", mito).translation_ok
    ev = evaluate("ATAAAA", "MK", standard)
    assert not ev.translation_ok and ev.translated_protein == "IK"
    assert evaluate("ATAAAA", "MK", mito).genetic_code_table == 2
    # TGA is Trp in code 2 but a stop codon in code 1.
    assert evaluate("ATGTGA", "MW", mito).translation_ok
    assert not evaluate("ATGTGA", "MW", standard).translation_ok


# ---------------------------------------------------------------- valid codons

@pytest.mark.parametrize("dna", ["", "ATGA", "ATGAA", "ATGNNN", "ATG-AA", "ATG AAA!"])
def test_invalid_codons_are_rejected_without_raising(usage, dna):
    ev = evaluate(dna, "MK", usage)
    assert not ev.codons_valid and not ev.valid and "valid_codons" in ev.failed_constraints
    assert ev.problems and ev.problems[0].startswith("invalid codons")


def test_lowercase_rna_and_whitespace_are_normalised(usage):
    for dna in ("atgaaa", "AUGAAA", " ATG\nAAA "):
        assert evaluate(dna, "MK", usage).valid, dna


# ---------------------------------------------------------------- the configured stop-codon policy

def test_as_protein_follows_the_protein(usage):
    assert evaluate("ATGAAATAA", "MK*", usage).valid
    assert evaluate("ATGAAA", "MK", usage).valid
    ev = evaluate("ATGAAATAA", "MK", usage)  # an unexpected stop codon
    assert not ev.valid and "stop_policy" in ev.failed_constraints
    ev = evaluate("ATGAAA", "MK*", usage)  # the required stop codon is missing
    assert not ev.valid and "translation" in ev.failed_constraints


def test_require_demands_a_terminal_stop_codon(usage):
    assert evaluate("ATGAAATAA", "MK", usage, stop_policy="require").valid
    assert evaluate("ATGAAATGA", "MK*", usage, stop_policy="require").valid
    ev = evaluate("ATGAAA", "MK", usage, stop_policy="require")
    assert not ev.valid and any("terminal stop codon required" in p for p in ev.problems)
    assert ev.expected_protein == "MK*"


def test_forbid_allows_no_stop_codon_at_all(usage):
    assert evaluate("ATGAAA", "MK", usage, stop_policy="forbid").valid
    ev = evaluate("ATGAAATAA", "MK", usage, stop_policy="forbid")
    assert not ev.valid and "stop_policy" in ev.failed_constraints
    ev = evaluate("ATGAAA", "MK*", usage, stop_policy="forbid")  # the protein's own '*' is dropped, with a note
    assert ev.valid and any("stop_policy='forbid'" in n for n in ev.notes)


@pytest.mark.parametrize("policy", ["as_protein", "require", "forbid"])
def test_an_internal_stop_codon_is_never_acceptable(usage, policy):
    ev = evaluate("ATGTAAAAA", "M*K", usage, stop_policy=policy)
    assert not ev.valid and any("internal stop codon at codon position(s) [2]" in p for p in ev.problems)


def test_every_stop_codon_of_the_table_is_recognised(usage):
    for stop in get_table(1).stop_codons:
        assert evaluate("ATG" + stop, "M*", usage).valid


def test_a_table_without_a_dedicated_stop_codon_cannot_satisfy_require():
    usage27 = uniform_usage(27)  # every stop codon also encodes an amino acid
    ev = evaluate("ATGAAA", "MK", usage27, stop_policy="require")
    assert not ev.valid and not ev.stop_policy_ok


def test_unknown_stop_policy_is_a_configuration_error():
    with pytest.raises(ValueError, match="stop_policy"):
        EvaluationSettings(stop_policy="sometimes")
