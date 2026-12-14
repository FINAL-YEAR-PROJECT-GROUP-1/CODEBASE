import dataclasses
import itertools
import json
import math

import pandas as pd
import pytest

from core.candidate_manager import Candidate
from core.codon_mapper import synonymous_map
from core.codon_usage import build_codon_usage, load_all_hosts
from ml.feature_extractor import (
    ALL_CODONS,
    DEFAULT_GROUPS,
    CodonPairReference,
    FeatureError,
    FeatureExtractor,
    FeatureSchema,
    NULLABLE_FEATURES,
    align_frame,
    check_feature_frame,
    check_requested_features,
    validate_feature_frame,
)
from services import rna_structure
from tests.conftest import DATA, HOST

HOST_B = "Synthetic Host B"
SLUG_A, SLUG_B = "host_escherichia_coli_k_12", "host_synthetic_host_b"


def two_hosts():
    """Second host (tests only): the Lys codon preference is reversed relative to the first."""
    a = pd.read_csv(DATA / "codon_usage.csv", dtype=str)
    b = a.copy()
    b["host"] = HOST_B
    f = b.set_index("codon")["usage_frequency"]
    b.loc[b.codon == "AAA", "usage_frequency"] = f["AAG"]
    b.loc[b.codon == "AAG", "usage_frequency"] = f["AAA"]
    return load_all_hosts(pd.concat([a, b], ignore_index=True))


def uniform_usage(table_id):
    rows = [("Uniform", aa, c, "1") for aa, cs in synonymous_map(table_id).items() for c in cs]
    df = pd.DataFrame(rows, columns=["host", "amino_acid", "codon", "usage_frequency"])
    return build_codon_usage(df, "Uniform", table_id)


class FakeVienna:
    @staticmethod
    def fold(seq):
        k = len(seq) // 4
        return "(" * k + "." * (len(seq) - 2 * k) + ")" * k, -0.4 * len(seq)


@pytest.fixture
def extractor(usage):
    return FeatureExtractor(usage, groups=DEFAULT_GROUPS)


@pytest.fixture
def two_host_extractor():
    return FeatureExtractor(two_hosts(), groups=DEFAULT_GROUPS)


# ---------------------------------------------------------------- stable names and ordering

def test_feature_names_and_order_are_fixed(extractor):
    names = extractor.feature_names
    assert names[:11] == (
        "length_nt", "length_codons", "gc_percent", "gc3_percent", "mean_log_usage", "usage_suitability",
        "mean_relative_adaptiveness", "min_relative_adaptiveness", "rare_codon_fraction", "cai", SLUG_A,
    )
    codon_names = names[11:]
    assert len(names) == 11 + 64 and len(set(names)) == len(names)
    assert codon_names == tuple(f"codon_freq_{c}" for c in ALL_CODONS)
    assert (codon_names[0], codon_names[1], codon_names[-1]) == ("codon_freq_AAA", "codon_freq_AAC", "codon_freq_TTT")


def test_names_do_not_depend_on_the_instance_or_input_order(usage):
    hosts = two_hosts()
    a = FeatureExtractor(hosts, groups=DEFAULT_GROUPS)
    b = FeatureExtractor(dict(reversed(list(hosts.items()))), groups=DEFAULT_GROUPS)
    c = FeatureExtractor(list(hosts.values()), groups=DEFAULT_GROUPS)
    assert a.feature_names == b.feature_names == c.feature_names
    assert a.supported_hosts == (HOST, HOST_B)
    assert [n for n in a.feature_names if n.startswith("host_")] == [SLUG_A, SLUG_B]


def test_group_order_is_fixed_whatever_order_is_requested(usage):
    a = FeatureExtractor(usage, groups=["codon_frequency", "gc", "basic"])
    b = FeatureExtractor(usage, groups=("basic", "gc", "codon_frequency"))
    assert a.feature_names == b.feature_names and a.groups == ("basic", "gc", "codon_frequency")


def test_output_keys_follow_the_schema(extractor):
    out = extractor.extract("ATGAAAAAG", HOST)
    assert tuple(out) == extractor.feature_names
    assert extractor.extract_vector("ATGAAAAAG", HOST) == list(out.values())


# ---------------------------------------------------------------- feature values

def test_values_for_a_short_known_sequence(extractor, usage):
    f = extractor.extract("ATGAAAAAG", HOST)
    assert (f["length_nt"], f["length_codons"]) == (9.0, 3.0)
    assert f["gc_percent"] == pytest.approx(100 * 2 / 9)  # G of ATG and G of AAG
    assert f["gc3_percent"] == pytest.approx(100 * 2 / 3)  # third positions: G, A, G
    for codon in ("ATG", "AAA", "AAG"):
        assert f[f"codon_freq_{codon}"] == pytest.approx(1 / 3)
    assert sum(v for k, v in f.items() if k.startswith("codon_freq_")) == pytest.approx(1.0)
    assert f[SLUG_A] == 1.0
    logs = [usage.log_frequency(c) for c in ("ATG", "AAA", "AAG")]
    ws = [usage.relative_adaptiveness(c) for c in ("ATG", "AAA", "AAG")]
    assert f["mean_log_usage"] == pytest.approx(sum(logs) / 3)
    assert f["mean_relative_adaptiveness"] == pytest.approx(sum(ws) / 3) and f["min_relative_adaptiveness"] == min(ws)
    assert f["usage_suitability"] == pytest.approx(usage.usage_suitability("ATGAAAAAG"))
    assert f["cai"] == pytest.approx(usage.cai("ATGAAAAAG"))


def test_a_terminal_stop_codon_counts_for_length_and_frequency_but_not_for_usage(extractor, usage):
    f = extractor.extract("ATGAAATAA", HOST)
    assert f["length_nt"] == 9 and f["length_codons"] == 3 and f["codon_freq_TAA"] == pytest.approx(1 / 3)
    assert f["mean_log_usage"] == pytest.approx((usage.log_frequency("ATG") + usage.log_frequency("AAA")) / 2)
    assert f["cai"] == pytest.approx(usage.cai("ATGAAA"))
    assert f["gc_percent"] == pytest.approx(100 * 1 / 9)


def test_cai_is_not_a_number_when_no_codon_qualifies(extractor):
    f = extractor.extract("ATGTGG", HOST)  # only Met and Trp: no synonymous choice to adapt to
    assert math.isnan(f["cai"]) and "cai" in NULLABLE_FEATURES and math.isfinite(f["mean_log_usage"])


def test_rare_codon_proportion_uses_the_documented_threshold(usage):
    assert usage.relative_adaptiveness("AGG") < 0.2 <= usage.relative_adaptiveness("ATG")
    default = FeatureExtractor(usage, groups=["usage"])
    assert default.rare_threshold == 0.2
    assert default.extract("AGGAGG", HOST)["rare_codon_fraction"] == 1.0
    assert default.extract("ATGAGG", HOST)["rare_codon_fraction"] == 0.5
    assert default.extract("ATGAAA", HOST)["rare_codon_fraction"] == 0.0
    off = FeatureExtractor(usage, groups=["usage"], rare_threshold=0.0)  # nothing is below 0
    assert off.extract("AGGAGG", HOST)["rare_codon_fraction"] == 0.0
    assert FeatureExtractor(usage, groups=["usage"], rare_threshold=1.0).extract("ATGAGG", HOST)["rare_codon_fraction"] == 0.5
    assert off.schema.rare_threshold == 0.0
    for bad in (-0.1, 1.5):
        with pytest.raises(FeatureError, match="rare_threshold"):
            FeatureExtractor(usage, rare_threshold=bad)


def test_sequence_length_scales_with_the_sequence(extractor):
    short, long_ = extractor.extract("ATGAAA", HOST), extractor.extract("ATGAAA" * 10, HOST)
    assert (short["length_nt"], long_["length_nt"]) == (6.0, 60.0)
    assert (short["length_codons"], long_["length_codons"]) == (2.0, 20.0)


# ---------------------------------------------------------------- host-specific features

def test_host_specific_features_use_that_hosts_own_table(two_host_extractor):
    dna = "AAAAAGAAA"
    a, b = two_host_extractor.extract(dna, HOST), two_host_extractor.extract(dna, HOST_B)
    assert a["cai"] != pytest.approx(b["cai"]) and a["mean_log_usage"] != pytest.approx(b["mean_log_usage"])
    assert a["usage_suitability"] != pytest.approx(b["usage_suitability"])
    for key in ("length_nt", "gc_percent", "codon_freq_AAA"):  # host-independent features agree
        assert a[key] == b[key]


def test_host_is_encoded_one_hot(two_host_extractor):
    a, b = two_host_extractor.extract("ATGAAA", HOST), two_host_extractor.extract("ATGAAA", HOST_B)
    assert (a[SLUG_A], a[SLUG_B]) == (1.0, 0.0) and (b[SLUG_A], b[SLUG_B]) == (0.0, 1.0)


def test_host_lookup_ignores_case_and_surrounding_space(extractor):
    assert extractor.extract("ATGAAA", f"  {HOST.upper()} ") == extractor.extract("ATGAAA", HOST)


def test_unsupported_host_is_reported_with_the_supported_ones(extractor):
    with pytest.raises(FeatureError, match="unsupported host 'Pichia pastoris'") as exc:
        extractor.extract("ATGAAA", "Pichia pastoris")
    assert HOST in str(exc.value)


def test_duplicate_hosts_and_mixed_genetic_codes_are_rejected(usage):
    with pytest.raises(FeatureError, match="duplicate host"):
        FeatureExtractor([usage, dataclasses.replace(usage, host=HOST.upper())])
    with pytest.raises(FeatureError, match="one genetic code"):
        FeatureExtractor([usage, uniform_usage(2)])
    with pytest.raises(FeatureError, match="at least one host"):
        FeatureExtractor([])


def test_host_names_that_collapse_to_one_feature_name_are_rejected(usage):
    with pytest.raises(FeatureError, match="distinct feature names"):
        FeatureExtractor([dataclasses.replace(usage, host="A b"), dataclasses.replace(usage, host="a-b")])


def test_the_genetic_code_decides_what_a_stop_codon_is():
    # AGA is a stop codon in the vertebrate mitochondrial code and Arg in the standard code.
    std, mito = FeatureExtractor(uniform_usage(1), groups=["basic", "usage"]), FeatureExtractor(uniform_usage(2), groups=["basic", "usage"])
    assert std.extract("ATGAGA", "Uniform")["mean_relative_adaptiveness"] == 1.0
    assert mito.extract("ATGAGA", "Uniform")["length_codons"] == 2.0
    with pytest.raises(FeatureError, match="internal stop"):
        mito.extract("AGAATG", "Uniform")
    std.extract("AGAATG", "Uniform")


# ---------------------------------------------------------------- identical extraction for training and inference

def test_frame_extraction_equals_row_by_row_extraction(extractor):
    rows = pd.DataFrame({"dna_sequence": ["ATGAAAACC", "ATGAAGTAA", "CTGCTGCTG"], "host": [HOST] * 3,
                         "target_value": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    frame = extractor.extract_frame(rows)
    assert list(frame.columns) == list(extractor.feature_names) and list(frame.index) == ["a", "b", "c"]
    for idx, row in rows.iterrows():
        assert frame.loc[idx].tolist() == pytest.approx(extractor.extract_vector(row.dna_sequence, row.host), nan_ok=True)
    assert "target_value" not in frame.columns  # labels never leak into features


def test_candidates_and_training_rows_share_one_code_path(extractor):
    dna, protein = "ATGAAAACC", "MKT"
    cand = Candidate("c1", dna, protein, 0, 0.0, 0.0, 0)
    from_candidates = extractor.extract_candidates([cand], HOST)
    from_training = extractor.extract_frame(pd.DataFrame({"dna_sequence": [dna], "host": [HOST]}))
    assert list(from_candidates.index) == ["c1"]
    pd.testing.assert_frame_equal(from_candidates.reset_index(drop=True), from_training.reset_index(drop=True))


def test_row_order_and_repetition_do_not_change_a_rows_features(extractor):
    seqs = ["ATGAAAACC", "CTGCTGCTG", "GGTGGCGGA"]
    frame = extractor.extract_frame(pd.DataFrame({"dna_sequence": seqs, "host": [HOST] * 3}))
    shuffled = extractor.extract_frame(pd.DataFrame({"dna_sequence": seqs[::-1], "host": [HOST] * 3}))
    assert frame.iloc[0].tolist() == shuffled.iloc[2].tolist()
    assert extractor.extract(seqs[0], HOST) == extractor.extract(seqs[0], HOST)


def test_case_rna_letters_and_whitespace_do_not_change_features(extractor):
    reference = extractor.extract("ATGAAACCC", HOST)
    for variant in ("atgaaaccc", "AUGAAACCC", " ATG AAA\nCCC "):
        assert extractor.extract(variant, HOST) == reference


def test_a_matching_protein_is_accepted_and_a_wrong_one_rejected(extractor):
    assert extractor.extract("ATGAAA", HOST, protein="MK")
    assert extractor.extract("ATGAAATAA", HOST, protein="MK*")
    with pytest.raises(FeatureError, match="does not translate"):
        extractor.extract("ATGAAA", HOST, protein="MR")
    with pytest.raises(FeatureError, match="does not translate"):
        extractor.extract_candidates([Candidate("x", "ATGAAA", "MR", 0, 0.0, 0.0, 0)], HOST)


# ---------------------------------------------------------------- input validation

@pytest.mark.parametrize("dna, message", [
    ("", "empty"),
    ("ATGA", "multiple of 3"),
    ("ATGNNN", "invalid nucleotide"),
    ("ATG-AA", "invalid nucleotide"),
    (None, "invalid nucleotide"),
    ("TAA", "no sense codons"),
    ("ATGTAAAAA", "internal stop codon at codon position\\(s\\) \\[2\\]"),
])
def test_invalid_sequences_raise_feature_errors(extractor, dna, message):
    with pytest.raises(FeatureError, match=message):
        extractor.extract(dna, HOST)


def test_frame_extraction_validates_columns_and_names_the_failing_row(extractor):
    with pytest.raises(FeatureError, match="missing column"):
        extractor.extract_frame(pd.DataFrame({"dna_sequence": ["ATG"]}))
    with pytest.raises(FeatureError, match=r"row 1.*invalid nucleotide"):
        extractor.extract_frame(pd.DataFrame({"dna_sequence": ["ATGAAA", "ATGNNN"], "host": [HOST] * 2}))
    custom = pd.DataFrame({"cds": ["ATGAAA"], "organism": [HOST], "prot": ["MK"]})
    assert len(extractor.extract_frame(custom, "cds", "organism", "prot")) == 1


def test_invalid_configuration_is_rejected(usage):
    with pytest.raises(FeatureError, match="unsupported feature group"):
        FeatureExtractor(usage, groups=["gc", "magic"])
    with pytest.raises(FeatureError, match="at least one feature group"):
        FeatureExtractor(usage, groups=[])
    with pytest.raises(FeatureError, match="positive"):
        FeatureExtractor(usage, groups=["gc"], rna_five_prime_nt=0)


# ---------------------------------------------------------------- validating feature tables

@pytest.fixture
def table(extractor):
    return extractor.extract_frame(pd.DataFrame({"dna_sequence": ["ATGAAAACC", "CTGCTGCTG"], "host": [HOST] * 2}))


def test_a_correct_table_passes(table, extractor):
    assert validate_feature_frame(table, extractor.schema) == []
    check_feature_frame(table, extractor.schema)
    assert list(align_frame(table, extractor.schema).columns) == list(extractor.feature_names)


def test_missing_and_unsupported_features_are_reported(table, extractor):
    problems = validate_feature_frame(table.drop(columns=["gc_percent"]), extractor.schema)
    assert any("missing feature(s): ['gc_percent']" in p for p in problems)
    problems = validate_feature_frame(table.assign(expression=1.0), extractor.schema)
    assert any("unsupported feature(s): ['expression']" in p for p in problems)
    with pytest.raises(FeatureError, match="invalid feature table"):
        check_feature_frame(table.drop(columns=["cai", "gc_percent"]), extractor.schema)


def test_bad_values_are_reported(table, extractor):
    assert any("non-numeric" in p for p in validate_feature_frame(table.astype(object).assign(gc_percent="high"), extractor.schema))
    assert any("infinite" in p for p in validate_feature_frame(table.assign(gc_percent=[math.inf, 1.0]), extractor.schema))
    nan_length = table.assign(length_nt=[math.nan, 9.0])
    assert any("'length_nt' has missing value" in p for p in validate_feature_frame(nan_length, extractor.schema))
    assert validate_feature_frame(table.assign(cai=[math.nan, math.nan]), extractor.schema) == []  # nullable


def test_duplicate_columns_are_reported(table, extractor):
    doubled = pd.concat([table, table[["gc_percent"]]], axis=1)
    assert any("duplicate column" in p for p in validate_feature_frame(doubled, extractor.schema))


def test_align_frame_restores_the_schema_order(table, extractor):
    shuffled = table[list(reversed(table.columns))]
    aligned = align_frame(shuffled, extractor.schema)
    assert list(aligned.columns) == list(extractor.feature_names)
    assert aligned.equals(table.astype(float))
    with pytest.raises(FeatureError):
        align_frame(shuffled.drop(columns=["length_nt"]), extractor.schema)


def test_requested_features_must_exist_in_the_schema(extractor):
    check_requested_features(["gc_percent", "cai"], extractor.schema)
    with pytest.raises(FeatureError, match=r"unsupported feature\(s\): \['expression_level'\]"):
        check_requested_features(["gc_percent", "expression_level"], extractor.schema)


# ---------------------------------------------------------------- optional groups

def test_codon_pair_group_needs_a_reference(usage):
    with pytest.raises(FeatureError, match="needs a CodonPairReference"):
        FeatureExtractor(usage, groups=["codon_pair"])


def test_codon_pair_statistics_with_a_reference(usage):
    ref = CodonPairReference({("AAA", "AAG"): 2.0, ("GGG", "GGG"): -1.0}, "synthetic-pairs")
    ex = FeatureExtractor(usage, groups=["basic", "codon_pair"], pair_reference=ref)
    f = ex.extract("AAAAAGAAAAAG", HOST)  # pairs: (AAA,AAG) (AAG,AAA) (AAA,AAG)
    assert f["codon_pair_score_mean"] == pytest.approx(2.0) and f["codon_pair_coverage"] == pytest.approx(2 / 3)
    none = ex.extract("CCCCCCCCC", HOST)
    assert math.isnan(none["codon_pair_score_mean"]) and none["codon_pair_coverage"] == 0.0
    single = ex.extract("ATG", HOST)
    assert math.isnan(single["codon_pair_coverage"]) and math.isnan(single["codon_pair_score_mean"])
    assert ex.schema.pair_reference == "synthetic-pairs"


def test_codon_pair_reference_validation(tmp_path):
    with pytest.raises(FeatureError, match="invalid codon pair"):
        CodonPairReference({("AAN", "AAA"): 1.0}, "x")
    with pytest.raises(FeatureError, match="finite number"):
        CodonPairReference({("AAA", "AAG"): math.nan}, "x")
    with pytest.raises(FeatureError, match="duplicate codon pair"):
        CodonPairReference({("AAA", "AAG"): 1.0, ("aaa", "aag"): 2.0}, "x")
    with pytest.raises(FeatureError, match="at least one pair"):
        CodonPairReference({}, "x")
    with pytest.raises(FeatureError, match="needs a name"):
        CodonPairReference({("AAA", "AAG"): 1.0}, "")


def test_codon_pair_reference_from_a_table(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("codon1,codon2,score\nAAA,AAG,1.5\nauu,CCC,-0.5\n")
    ref = CodonPairReference.from_table(path)
    assert ref.name == "pairs" and len(ref) == 2 and ref.get("AAA", "AAG") == 1.5 and ref.get("ATT", "CCC") == -0.5
    with pytest.raises(FeatureError, match="missing column"):
        CodonPairReference.from_table(pd.DataFrame({"codon1": ["AAA"]}), "x")
    with pytest.raises(FeatureError, match="not a number"):
        CodonPairReference.from_table(pd.DataFrame({"codon1": ["AAA"], "codon2": ["AAG"], "score": ["n/a"]}), "x")
    with pytest.raises(FeatureError, match="duplicate pair"):
        CodonPairReference.from_table(pd.DataFrame({"codon1": ["AAA", "AAA"], "codon2": ["AAG", "AAG"], "score": ["1", "2"]}), "x")


def test_rna_features_with_a_mocked_backend(usage, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", FakeVienna)
    ex = FeatureExtractor(usage, groups=["basic", "rna"], rna_five_prime_nt=4)
    f = ex.extract("ATGAAACCCGGG", HOST)
    assert f["rna_mfe"] == pytest.approx(-4.8) and f["rna_mfe_per_nt"] == pytest.approx(-0.4)
    assert f["rna_paired_fraction"] == pytest.approx(0.5) and f["rna_pair_count"] == 3.0
    assert f["rna_five_prime_paired_fraction"] == 0.75  # "(((." in the first 4 nt
    assert ex.schema.rna_five_prime_nt == 4 and ex.schema.rna_window is None
    windowed = FeatureExtractor(usage, groups=["rna"], rna_window=8).extract("ATGAAACCCGGG", HOST)
    assert windowed["rna_mfe"] == pytest.approx(-0.4 * 8)


def test_rna_group_is_refused_when_viennarna_is_missing(usage, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    with pytest.raises(FeatureError, match="needs ViennaRNA"):
        FeatureExtractor(usage, groups=["rna"])


def test_automatic_groups_follow_what_is_available(usage, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    without = FeatureExtractor(usage)
    assert "rna" not in without.groups and without.groups == DEFAULT_GROUPS
    monkeypatch.setattr(rna_structure, "_RNA", FakeVienna)
    with_rna = FeatureExtractor(usage)
    assert with_rna.groups == DEFAULT_GROUPS + ("rna",) and with_rna.feature_names[-6] == "rna_mfe"
    ref = CodonPairReference({("AAA", "AAG"): 1.0}, "r")
    assert FeatureExtractor(usage, pair_reference=ref).groups == DEFAULT_GROUPS + ("codon_pair", "rna")
    # The schema differs, so a model trained without RNA features cannot be fed these vectors unnoticed.
    assert without.schema.differences(with_rna.schema)


def test_real_viennarna_features(usage):
    pytest.importorskip("RNA")
    ex = FeatureExtractor(usage, groups=["rna"])
    f = ex.extract("ATGGGGAAACCCTAA", HOST)  # ATG GGG AAA CCC TAA
    assert f["rna_mfe"] <= 0 and 0 <= f["rna_paired_fraction"] <= 1 and all(math.isfinite(v) for v in f.values())


# ---------------------------------------------------------------- schema

def test_schema_round_trips_through_json(extractor):
    data = json.loads(json.dumps(extractor.schema.to_dict()))
    restored = FeatureSchema.from_dict(data)
    assert restored == extractor.schema and restored.differences(extractor.schema) == []
    assert restored.names == extractor.feature_names and restored.hosts == (HOST,)


def test_invalid_schema_dictionaries_are_rejected(extractor):
    data = extractor.schema.to_dict()
    del data["names"]
    with pytest.raises(FeatureError, match="invalid feature schema"):
        FeatureSchema.from_dict(data)


def test_schema_differences_name_what_changed(usage):
    base = FeatureExtractor(usage, groups=DEFAULT_GROUPS).schema
    other_threshold = FeatureExtractor(usage, groups=DEFAULT_GROUPS, rare_threshold=0.1).schema
    fewer_groups = FeatureExtractor(usage, groups=["basic", "gc"]).schema
    more_hosts = FeatureExtractor(two_hosts(), groups=DEFAULT_GROUPS).schema
    assert any("rare_threshold" in d for d in base.differences(other_threshold))
    assert any("groups" in d for d in base.differences(fewer_groups)) and any("feature names differ" in d for d in base.differences(fewer_groups))
    assert any("hosts" in d for d in base.differences(more_hosts))
    reordered = dataclasses.replace(base, names=tuple(reversed(base.names)))
    assert any("different order" in d for d in base.differences(reordered))


def test_schema_records_how_the_vector_was_built(usage):
    s = FeatureExtractor(usage, groups=DEFAULT_GROUPS).schema
    assert (s.version, s.table_id, s.rare_threshold, s.groups) == (1, 1, 0.2, DEFAULT_GROUPS)
    assert s.pair_reference is None and s.rna_window is None and s.rna_five_prime_nt == 0


def test_all_codon_features_cover_every_codon_exactly_once():
    assert len(ALL_CODONS) == 64 == len(set(ALL_CODONS))
    assert ALL_CODONS == tuple("".join(p) for p in itertools.product("ACGT", repeat=3))
