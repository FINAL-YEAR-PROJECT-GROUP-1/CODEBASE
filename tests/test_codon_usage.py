import math

import pandas as pd
import pytest

from core.codon_mapper import synonymous_codons
from core.codon_usage import (
    build_codon_usage,
    list_hosts,
    load_all_hosts,
    load_codon_usage,
)
from tests.conftest import DATA, HOST


def shipped():
    return pd.read_csv(DATA / "codon_usage.csv", dtype=str)


def two_host_frame():
    """Synthetic second host (tests only): Lys codon preference reversed relative to the shipped host."""
    a = shipped()
    b = a.copy()
    b["host"] = "Synthetic test host"
    f = b.set_index("codon")["usage_frequency"]
    b.loc[b.codon == "AAA", "usage_frequency"] = f["AAG"]
    b.loc[b.codon == "AAG", "usage_frequency"] = f["AAA"]
    return pd.concat([a, b], ignore_index=True)


# ---------------------------------------------------------------- loading and validation

def test_loads_shipped_table_completely(usage):
    assert usage.host == HOST and usage.table_id == 1
    assert len(usage.frequencies) == 64
    assert usage.is_complete and not usage.incomplete_amino_acids and not usage.warnings


def test_frequencies_normalised_per_amino_acid(usage):
    for aa in ("L", "S", "R", "K", "M", "*"):
        assert math.isclose(sum(usage.frequency(c) for c in synonymous_codons(aa)), 1.0)
    assert usage.frequency("ATG") == 1.0


def test_any_scale_gives_the_same_normalised_table():
    counts = shipped()
    counts["usage_frequency"] = (counts["usage_frequency"].astype(float) * 1000).astype(str)
    a, b = build_codon_usage(shipped(), HOST), build_codon_usage(counts, HOST)
    assert all(math.isclose(a.frequencies[c], b.frequencies[c]) for c in a.frequencies)


def test_host_lookup_is_case_insensitive_and_lists_hosts():
    assert load_codon_usage(DATA / "codon_usage.csv", HOST.lower()).host == HOST
    assert list_hosts(DATA / "codon_usage.csv") == [HOST]
    with pytest.raises(ValueError, match="not found") as exc:
        load_codon_usage(DATA / "codon_usage.csv", "Unknown host")
    assert HOST in str(exc.value)


def test_validation_errors():
    df = shipped()
    bad = df.copy()
    bad.loc[bad.codon == "TTT", "amino_acid"] = "L"
    with pytest.raises(ValueError, match="mismatch"):
        build_codon_usage(bad, HOST)
    for value in ("-1", "abc", "nan", "inf"):
        neg = df.copy()
        neg.loc[neg.codon == "TTT", "usage_frequency"] = value
        with pytest.raises(ValueError, match="invalid usage_frequency"):
            build_codon_usage(neg, HOST)
    with pytest.raises(ValueError, match="missing column"):
        build_codon_usage(df.drop(columns=["codon"]), HOST)
    junk = pd.concat([df, pd.DataFrame([{"host": HOST, "amino_acid": "X", "codon": "NNN", "usage_frequency": "1"}])])
    with pytest.raises(ValueError, match="not valid for genetic code"):
        build_codon_usage(junk, HOST)
    with pytest.raises(ValueError, match="duplicate codon"):
        build_codon_usage(pd.concat([df, df.iloc[[0]]]), HOST)
    with pytest.raises(ValueError, match="epsilon"):
        build_codon_usage(df, HOST, epsilon=0)


def test_zero_is_accepted_but_negative_is_not():
    df = shipped()
    df.loc[df.codon == "CTA", "usage_frequency"] = "0"
    assert build_codon_usage(df, HOST).frequency("CTA") == 0.0


# ---------------------------------------------------------------- completeness

def test_missing_codons_reported_and_enforced():
    df = shipped()
    partial = df[df.codon != "TTT"]
    t = build_codon_usage(partial, HOST)
    assert t.missing_codons == ("TTT",) and t.incomplete_amino_acids == ("F",) and not t.is_complete
    assert any("missing" in w for w in t.warnings)
    with pytest.raises(ValueError, match="incomplete for amino acid"):
        build_codon_usage(partial, HOST, require_complete=True)
    assert build_codon_usage(df, HOST, require_complete=True).is_complete


def test_amino_acid_without_data_is_incomplete_and_uniform():
    df = shipped()
    df.loc[df.amino_acid == "L", "usage_frequency"] = "0"
    t = build_codon_usage(df, HOST)
    assert t.uniform_fallback == ("L",) and not t.is_complete
    assert t.frequency("CTG") == pytest.approx(1 / 6) and any("uniform" in w for w in t.warnings)
    with pytest.raises(ValueError, match="incomplete"):
        build_codon_usage(df, HOST, require_complete=True)


# ---------------------------------------------------------------- log score and zero-frequency policy

def test_log_score_is_the_sum_of_log_frequencies(usage):
    codons = ["ATG", "AAA", "AAG"]
    expected = sum(math.log(usage.frequency(c)) for c in codons)
    assert usage.score_codons(codons) == pytest.approx(expected)
    assert usage.score_dna("ATGAAAAAG") == pytest.approx(expected)
    assert usage.score_codons([]) == 0.0


def test_zero_frequency_is_floored_never_log_zero():
    df = shipped()
    df.loc[df.codon == "CTA", "usage_frequency"] = "0"
    t = build_codon_usage(df, HOST)
    assert t.zero_frequency_codons == ("CTA",) and t.zero_policy == "floor"
    assert t.log_frequency("CTA") == pytest.approx(math.log(1e-6))
    assert math.isfinite(t.score_dna("CTACTA"))
    assert any("zero-frequency" in w for w in t.warnings)
    assert build_codon_usage(df, HOST, epsilon=1e-3).log_frequency("CTA") == pytest.approx(math.log(1e-3))


def test_zero_policy_forbid_removes_zero_codons_from_choices():
    df = shipped()
    df.loc[df.codon == "CTA", "usage_frequency"] = "0"
    assert "CTA" in build_codon_usage(df, HOST).allowed_codons("L")
    forbid = build_codon_usage(df, HOST, zero_policy="forbid")
    assert "CTA" not in forbid.allowed_codons("L") and len(forbid.allowed_codons("L")) == 5
    assert math.isfinite(forbid.log_frequency("CTA"))  # scoring stays finite
    df.loc[df.amino_acid == "L", "usage_frequency"] = "0"
    assert len(build_codon_usage(df, HOST, zero_policy="forbid").allowed_codons("L")) == 6  # nothing to prefer
    with pytest.raises(ValueError, match="zero_policy"):
        build_codon_usage(shipped(), HOST, zero_policy="ignore")


def test_best_and_allowed_codons(usage):
    best = usage.best_codon("L")
    assert best == usage.allowed_codons("L")[0] and best == "CTG"
    assert len(usage.allowed_codons("L")) == 6
    assert usage.allowed_codons("L", 0.99) == (best,)
    with pytest.raises(ValueError, match="unknown codon"):
        usage.frequency("NNN")


# ---------------------------------------------------------------- suitability

def test_usage_suitability_bounds(usage):
    protein = "MKTAYIAKQR*"
    best = "".join(usage.best_codon(aa) for aa in protein)
    worst = "".join(min(synonymous_codons(aa), key=usage.frequency) for aa in protein)
    assert usage.usage_suitability(best) == pytest.approx(1.0)
    assert usage.usage_suitability(worst) == pytest.approx(0.0)
    mixed = best[:-6] + worst[-6:]
    assert 0 < usage.usage_suitability(mixed) < 1
    assert usage.usage_suitability(best) > usage.usage_suitability(mixed) > usage.usage_suitability(worst)


def test_usage_suitability_edge_cases(usage):
    assert usage.usage_suitability("ATGTGG") == 1.0  # single-codon amino acids: nothing to choose
    assert math.isnan(usage.usage_suitability(""))
    df = shipped()
    df.loc[df.codon == "CTA", "usage_frequency"] = "0"
    t = build_codon_usage(df, HOST)
    assert t.usage_suitability("CTA") == 0.0  # zero-frequency codon clamps to the bottom


# ---------------------------------------------------------------- CAI

def test_cai_of_best_codons_is_one(usage):
    best = "".join(usage.best_codon(aa) for aa in "MKTAYIAKQR*")
    assert usage.cai(best) == pytest.approx(1.0)


def test_cai_matches_hand_calculation(usage):
    w = usage.frequency("AAG") / usage.frequency("AAA")  # AAA is the preferred Lys codon
    assert usage.cai("AAAAAG") == pytest.approx(math.sqrt(w))
    assert usage.cai("AAG") == pytest.approx(w)
    assert 0 < usage.cai("AAGCTA") < 1


def test_cai_excludes_met_trp_and_stop(usage):
    assert math.isnan(usage.cai("ATGTGGTAA"))
    assert usage.cai("ATGAAGTGGTAA") == pytest.approx(usage.cai("AAG"))
    assert math.isnan(usage.cai(""))


def test_cai_skips_amino_acids_without_reference_data():
    df = shipped()
    df.loc[df.amino_acid == "L", "usage_frequency"] = "0"
    t = build_codon_usage(df, HOST)
    assert math.isnan(t.cai("CTGCTA"))  # only Leu codons, and Leu has no usable data
    ref = build_codon_usage(shipped(), HOST)
    assert t.cai("CTGAAG") == pytest.approx(t.cai("AAG"))
    assert not math.isnan(t.cai("CTGCTA", reference=ref))  # a valid reference restores it


def test_cai_with_explicit_reference_and_genetic_code_check(usage):
    df = shipped()
    ref = build_codon_usage(two_host_frame(), "Synthetic test host")
    assert usage.cai("AAA") == pytest.approx(1.0)
    assert usage.cai("AAA", reference=ref) == pytest.approx(ref.frequency("AAA") / ref.frequency("AAG"))
    mito = df.copy()
    mito.loc[mito.codon == "ATA", "amino_acid"] = "M"
    mito.loc[mito.codon.isin(["AGA", "AGG"]), "amino_acid"] = "*"
    mito.loc[mito.codon == "TGA", "amino_acid"] = "W"
    table2 = build_codon_usage(mito, HOST, table_id=2)
    with pytest.raises(ValueError, match="genetic code"):
        usage.cai("AAA", reference=table2)


# ---------------------------------------------------------------- multiple hosts

def test_hosts_are_independent_profiles():
    df = two_host_frame()
    profiles = load_all_hosts(df)
    assert set(profiles) == {HOST, "Synthetic test host"}
    a, b = profiles[HOST], profiles["Synthetic test host"]
    assert a.best_codon("K") != b.best_codon("K")
    assert a.score_dna("AAAAAA") != pytest.approx(b.score_dna("AAAAAA"))
    assert a.cai("AAGAAG") != pytest.approx(b.cai("AAGAAG"))
    assert a.frequency("CTG") == b.frequency("CTG")  # untouched codons stay equal by construction
    assert all(p.table_id == 1 for p in profiles.values())


def test_load_all_hosts_names_the_invalid_host():
    df = two_host_frame()
    df.loc[(df.host == "Synthetic test host") & (df.codon == "TTT"), "usage_frequency"] = "-5"
    with pytest.raises(ValueError, match="Synthetic test host"):
        load_all_hosts(df)
    assert set(load_all_hosts(two_host_frame(), require_complete=True)) == {HOST, "Synthetic test host"}


def test_dataframe_export_has_relative_adaptiveness(usage):
    df = usage.as_dataframe()
    assert len(df) == 64 and df["relative_adaptiveness"].max() == 1.0
    assert set(df.columns) == {"host", "amino_acid", "codon", "usage_frequency", "relative_adaptiveness"}
