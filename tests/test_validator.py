import pytest

from core.validator import (
    available_genetic_codes,
    is_nucleotide_like,
    parse_fasta,
    validate_genetic_code,
    validate_protein,
    validate_records,
    validate_text,
)


def test_normalizes_case_whitespace_and_keeps_terminal_stop():
    r = validate_protein("mk t\nay*")
    assert r.ok and r.protein == "MKTAY" and r.terminal_stop
    assert r.protein_with_stop == "MKTAY*"


def test_stop_policies():
    assert validate_protein("MKT*", stop_policy="strip").terminal_stop is False
    assert validate_protein("MKT*", stop_policy="strip").warnings
    assert not validate_protein("MKT*", stop_policy="reject").ok
    with pytest.raises(ValueError):
        validate_protein("MKT", stop_policy="bogus")


def test_internal_stop_and_invalid_residues_report_positions():
    r = validate_protein("MK*TXU")
    assert not r.ok
    text = " ".join(r.errors)
    assert "internal stop" in text and "position(s) 3" in text
    assert "'X'" in text and "'U'" in text and "selenocysteine" in text


def test_empty_and_stop_only():
    assert not validate_protein("  \n").ok
    assert not validate_protein("*").ok


def test_dna_lookalike_rejected_by_default_and_allowed_with_override():
    # Positive nucleotide-like detection: DNA and RNA sequences are rejected by default.
    dna = validate_protein("ACGTACGTAC")
    assert not dna.ok and dna.nucleotide_like
    assert any("DNA/RNA" in e or "A/C/G/T" in e for e in dna.errors)

    orf = validate_protein("ATGGCTAGCTAAGCTTGA")
    assert not orf.ok and orf.nucleotide_like

    rna = validate_protein("AUGGCUAGCUAAGCU")
    assert not rna.ok and rna.nucleotide_like

    # Explicit override permits nucleotide-like peptide with clear warning.
    overridden = validate_protein("ACGTACGTAC", allow_nucleotide_like=True)
    assert overridden.ok and overridden.nucleotide_like
    assert any("nucleotide" in w for w in overridden.warnings)

    # Negative check: legitimate proteins containing A/C/G/T letters alongside non-ACGT amino acids are NOT rejected.
    for leg_prot in ("MKTAYIAKQR", "MATCGLK", "ACGTAAAAK", "ACGT"):
        res = validate_protein(leg_prot)
        assert res.ok and not res.nucleotide_like
    assert not is_nucleotide_like("MKTAYIAKQR")
    assert is_nucleotide_like("AAACCCGGGTTT")


def test_parse_fasta_multiple_records_and_headerless():
    recs = parse_fasta(">a first one\nMKT\nAY\n>b\nGGG")
    assert [(r.id, r.sequence, r.description) for r in recs] == [("a", "MKTAY", "first one"), ("b", "GGG", "")]
    assert parse_fasta("mkt ay")[0].sequence == "MKTAY"
    assert parse_fasta("") == []


def test_duplicate_ids_flagged():
    res = validate_records(parse_fasta(">a\nMK\n>a\nMK"))
    assert res[0].ok and not res[1].ok


def test_validate_text_empty():
    assert not validate_text("")[0].ok


def test_genetic_code_validation():
    assert validate_genetic_code("11") == 11
    with pytest.raises(ValueError):
        validate_genetic_code(99)
    with pytest.raises(ValueError):
        validate_genetic_code("abc")
    assert 1 in available_genetic_codes() and 11 in available_genetic_codes()


def test_table_specific_amino_acids():
    # Table 1 has no stop-as-residue; all 20 standard residues are valid.
    assert validate_protein("ACDEFGHIKLMNPQRSTVWY", table_id=1).ok


def test_whitespace_variants_and_crlf():
    assert validate_protein("MK\tT \r\n AY\r\n").protein == "MKTAY"
    r = parse_fasta(">a desc\r\nMKT\r\nAY\r\n")
    assert r[0].sequence == "MKTAY" and r[0].description == "desc"


def test_lowercase_fasta_with_wrapped_lines():
    res = validate_text(">p1\nmkta\nyiak\n")
    assert res[0].ok and res[0].protein == "MKTAYIAK"


def test_fasta_header_without_sequence_is_an_error():
    res = validate_text(">only_header\n")
    assert not res[0].ok and any("empty" in e for e in res[0].errors)


def test_digits_and_punctuation_are_rejected_with_positions():
    r = validate_protein("MK1T-A")
    assert not r.ok
    text = " ".join(r.errors)
    assert "'1'" in text and "'-'" in text and "position(s) 3" in text and "position(s) 5" in text


def test_terminal_stop_survives_whitespace_and_double_stop_is_rejected():
    assert validate_protein("MKT *").terminal_stop
    assert not validate_protein("MKT**").ok  # one terminal stop, one internal


def test_error_messages_are_readable_and_truncated_for_long_lists():
    r = validate_protein("X" * 25)
    assert len(r.errors) == 1 and "(+15 more)" in r.errors[0]


def test_every_ncbi_table_accepts_the_20_standard_amino_acids():
    for tid in available_genetic_codes():
        assert validate_protein("ACDEFGHIKLMNPQRSTVWY", table_id=tid).ok, tid


def test_invalid_table_id_raises_instead_of_validating():
    with pytest.raises(ValueError, match="unknown NCBI genetic code"):
        validate_protein("MK", table_id=99)
    assert validate_protein("MK", table_id="11").table_id == 11


def test_terminal_stop_rejected_when_table_has_no_dedicated_stop_codon():
    r = validate_protein("MKT*", table_id=27)
    assert not r.ok and any("no dedicated stop codon" in e for e in r.errors)
    assert validate_protein("MKT*", table_id=27, stop_policy="strip").ok
    assert validate_protein("MKT*", table_id=1).ok
