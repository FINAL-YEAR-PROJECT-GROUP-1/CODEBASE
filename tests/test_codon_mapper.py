import pytest
from Bio.Data import CodonTable

from core.codon_mapper import (
    codon_options,
    codon_to_amino_acid,
    get_table,
    is_stop_codon,
    normalize_codon,
    search_space_size,
    split_codons,
    stop_codons,
    synonymous_codons,
    synonymous_map,
    to_dna,
    translate,
    verify_translation,
)
from core.validator import available_genetic_codes

ALL_CODONS = {a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"}


# ---------------------------------------------------------------- synonymous codons

def test_synonymous_codons_standard_table():
    assert len(synonymous_codons("L")) == 6
    assert len(synonymous_codons("S")) == 6
    assert synonymous_codons("M") == ("ATG",)
    assert synonymous_codons("W") == ("TGG",)
    assert synonymous_codons("*") == ("TAA", "TAG", "TGA")
    assert synonymous_codons("l") == synonymous_codons("L")


def test_every_table_partitions_all_64_codons():
    for tid in available_genetic_codes():
        groups = synonymous_map(tid)
        flat = [c for cs in groups.values() for c in cs]
        assert len(flat) == 64 and set(flat) == ALL_CODONS, tid
        table = get_table(tid)
        assert groups.get("*", ()) == tuple(sorted(c for c in table.stop_codons if c not in table.forward_table))


def test_tables_without_a_dedicated_stop_codon():
    for tid in (27, 28, 31):  # every stop codon also encodes an amino acid
        assert "*" not in synonymous_map(tid) and stop_codons(tid) == ()
        with pytest.raises(ValueError, match="not encoded"):
            synonymous_codons("*", tid)
        assert not is_stop_codon("TGA", tid)
    assert codon_to_amino_acid("TGA", 27) in ("W", "G")  # sense meaning wins


def test_mapping_comes_from_biopython_not_a_hardcoded_table():
    table = CodonTable.unambiguous_dna_by_id[1]
    for codon, aa in table.forward_table.items():
        assert codon in synonymous_codons(aa)
        assert codon_to_amino_acid(codon) == aa


def test_synonymous_map_is_read_only():
    with pytest.raises(TypeError):
        synonymous_map(1)["A"] = ()


def test_codon_options_and_space_size():
    opts = codon_options("MK*")
    assert [len(o) for o in opts] == [1, 2, 3]
    assert search_space_size(opts) == 6
    assert len(codon_options("MK")) == 2
    assert len(codon_options("MK", include_stop=True)) == 3


# ---------------------------------------------------------------- alternative genetic codes

def test_vertebrate_mitochondrial_code():
    assert "ATA" in synonymous_codons("M", table_id=2)
    assert "ATA" not in synonymous_codons("I", table_id=2)
    assert stop_codons(2) == ("AGA", "AGG", "TAA", "TAG")
    assert codon_to_amino_acid("TGA", 2) == "W"
    assert codon_to_amino_acid("TGA", 1) == "*"
    assert translate("ATAAGA", 1) == "IR"
    assert translate("ATATGA", 2) == "MW"


def test_other_tables_differ_where_ncbi_says_so():
    assert codon_to_amino_acid("TGA", 4) == "W"  # Mycoplasma
    assert codon_to_amino_acid("AGA", 5) == "S"  # Invertebrate mitochondrial
    assert codon_to_amino_acid("CTG", 12) == "S"  # Alternative yeast nuclear
    assert synonymous_map(11) == synonymous_map(1)  # bacterial code shares the standard codon->aa map


def test_table_selection_errors():
    with pytest.raises(ValueError, match="unknown NCBI genetic code"):
        synonymous_codons("M", table_id=99)
    with pytest.raises(ValueError):
        translate("ATG", table_id="abc")


# ---------------------------------------------------------------- codon -> amino acid and validation

def test_codon_normalisation_and_lookup():
    assert codon_to_amino_acid("atg") == "M"
    assert codon_to_amino_acid("AUG") == "M"
    assert codon_to_amino_acid(" gcc ") == "A"
    assert normalize_codon("auu") == "ATT"


@pytest.mark.parametrize("bad", ["", "AT", "ATGA", "A TG", "ATN", "AT-", "123"])
def test_invalid_codons_raise_clear_errors(bad):
    with pytest.raises(ValueError) as exc:
        codon_to_amino_acid(bad)
    assert repr(bad) in str(exc.value)


def test_length_vs_character_error_messages():
    with pytest.raises(ValueError, match="exactly 3 nucleotides"):
        normalize_codon("AT")
    with pytest.raises(ValueError, match="invalid nucleotide"):
        normalize_codon("ATN")


def test_unsupported_amino_acids_list_the_supported_symbols():
    for bad in ("X", "B", "J", "O", "", "AA", "1"):
        with pytest.raises(ValueError, match="not encoded by genetic code table 1") as exc:
            synonymous_codons(bad)
        assert "supported symbols" in str(exc.value)


def test_dna_and_codon_splitting_validation():
    assert to_dna(" aug aaa\n") == "ATGAAA"
    assert split_codons("ATGAAA") == ["ATG", "AAA"]
    with pytest.raises(ValueError, match="invalid nucleotide"):
        to_dna("ATGN")
    with pytest.raises(ValueError, match="multiple of 3"):
        split_codons("ATGA")


# ---------------------------------------------------------------- stop codon configuration

def test_stop_codon_queries():
    assert stop_codons(1) == ("TAA", "TAG", "TGA")
    assert is_stop_codon("taa") and not is_stop_codon("ATG")
    assert is_stop_codon("AGA", 2) and not is_stop_codon("AGA", 1)


def test_codon_to_amino_acid_stop_configuration():
    assert codon_to_amino_acid("TAA") == "*"
    with pytest.raises(ValueError, match="stop codon"):
        codon_to_amino_acid("TAA", allow_stop=False)
    assert codon_to_amino_acid("ATG", allow_stop=False) == "M"


def test_translate_stop_policies():
    dna = "ATGTAAAAATGA"  # M * K *
    assert translate(dna) == "M*K*"
    assert translate(dna, stop_policy="keep") == "M*K*"
    assert translate(dna, stop_policy="truncate") == "M"
    assert translate(dna, to_stop=True) == "M"
    assert translate(dna, stop_policy="strip_terminal") == "M*K"
    assert translate("ATGAAA", stop_policy="strip_terminal") == "MK"
    assert translate("ATGAAA", stop_policy="error") == "MK"
    with pytest.raises(ValueError, match="TAA at codon position 2"):
        translate(dna, stop_policy="error")
    with pytest.raises(ValueError, match="stop_policy"):
        translate(dna, stop_policy="bogus")


def test_stop_stage_in_codon_options():
    assert codon_options("MK*")[-1] == ("TAA", "TAG", "TGA")
    assert codon_options("MK", include_stop=True)[-1] == ("TAA", "TAG", "TGA")
    assert codon_options("MK", table_id=2, include_stop=True)[-1] == ("AGA", "AGG", "TAA", "TAG")
    with pytest.raises(ValueError):
        codon_options("MX")


# ---------------------------------------------------------------- translation

def test_translate_basic_and_rna():
    assert translate("ATGAAAACC") == "MKT"
    assert translate("AUGAAA") == "MK"
    assert translate("atgaaa") == "MK"


def test_translate_rejects_bad_input():
    with pytest.raises(ValueError):
        translate("ATGA")
    with pytest.raises(ValueError):
        translate("ATGNNN")


def test_verify_translation():
    assert verify_translation("ATGAAATAA", "MK*")
    assert not verify_translation("ATGAAATAA", "MK")  # a trailing stop must match
    assert not verify_translation("ATGAAG", "MR")
    assert not verify_translation("ATGA", "M")  # malformed DNA is a failure, not an exception
    assert verify_translation("ATAAAA", "MK", table_id=2)
    assert not verify_translation("ATAAAA", "MK", table_id=1)


def test_round_trip_for_every_table():
    for tid in available_genetic_codes():
        protein = "ACDEFGHIKLMNPQRSTVWY" + ("*" if stop_codons(tid) else "")
        for pick in (0, -1):
            dna = "".join(o[pick] for o in codon_options(protein, tid))
            assert translate(dna, tid) == protein, tid
