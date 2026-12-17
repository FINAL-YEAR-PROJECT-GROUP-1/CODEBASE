import csv
import math
from io import StringIO

import pandas as pd
import pytest
from Bio import SeqIO

from core.candidate_manager import Candidate, CandidateManager
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import gc_count, gc_percent
from core.sequence_evaluator import HARD_CONSTRAINTS, EvaluationSettings
from services import rna_structure
from services.exporter import (
    CSV_COLUMN_NAMES,
    candidate_row,
    export_all,
    export_csv,
    export_fasta,
    fasta_header,
    format_blocks,
    format_candidate,
    parse_description,
    read_candidates_csv,
    read_fasta,
)
from services.ranking import RankingSettings, SearchLimits, finalize_ranking
from services.rna_structure import RNASettings
from tests.conftest import HOST

PROTEIN = "MKTAYIAKQR*"


class FakeRNA:
    @staticmethod
    def fold(seq):
        k = len(seq) // 4
        return "(" * k + "." * (len(seq) - 2 * k) + ")" * k, -0.4 * len(seq)


class FakeScorer:
    def annotate_candidates(self, candidates, host, allow_out_of_domain=False):
        for c in candidates:
            c.scores["ml_score_raw"] = c.scores["ml_score"] = c.scores["gc_percent"] / 100
            c.flags.update(ml_usable=True, ml_supported_host=True, ml_in_domain=True, ml_warnings=[],
                           ml_model_version="1.0", ml_target_semantics="sequence_quality")
        return []


@pytest.fixture(scope="module")
def pipeline(usage, detector):
    """Real DP candidates, evaluated, with RNA, ML and Pareto ranking, plus one rejected candidate."""
    dp = DPSettings(gc_min=45, gc_max=60, archive_limit=20)
    res = optimize(PROTEIN, usage, detector, dp)
    mgr = CandidateManager(PROTEIN, "p", pool_limit=8)
    mgr.add_labels(res.labels)
    cands = mgr.select()
    bad = Candidate("bad", cands[0].dna[:-3] + "CGT", PROTEIN, 0, 0.0, 0.0, 0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rna_structure, "_RNA", FakeRNA)
        final = finalize_ranking(
            cands + [bad], usage, detector, EvaluationSettings.from_dp(dp), RankingSettings(),
            RNASettings(mfe_per_nt_min=-0.5, mfe_per_nt_max=-0.3), FakeScorer(), HOST, SearchLimits.from_runs(res, mgr))
    return final


@pytest.fixture
def everything(pipeline):
    """Ranked candidates followed by the rejected one, as a UI would export them."""
    return pipeline.result.ranked + [c for c, _ in pipeline.rejected]


def lone(cid="x1", dna="ATGAAA", protein="MK", valid=None, **scores):
    flags = {} if valid is None else {"valid": valid}
    return Candidate(cid, dna, protein, 0, 0.0, 0.0, 0, scores=dict(scores), flags=flags)


# ---------------------------------------------------------------- CSV content

def test_csv_has_the_documented_columns_in_a_fixed_order(everything, tmp_path):
    export_csv(everything, tmp_path / "c.csv", HOST, 1)
    header = next(csv.reader(open(tmp_path / "c.csv", encoding="utf-8")))
    assert tuple(header) == CSV_COLUMN_NAMES and header[0] == "candidate_id" and header[-1] == "dna_sequence"
    for needed in ("rank", "pareto_front", "pareto_rank", "valid", "failed_constraints", "ml_score", "usage_suitability",
                   "gc_percent", "rna_mfe", "five_prime_mfe", "dp_five_prime_mfe", "rna_structure", "host",
                   "genetic_code_table", "protein_sequence"):
        assert needed in header
    assert all(f"constraint_{name}" in header for name in HARD_CONSTRAINTS)


def test_csv_round_trip_restores_every_candidate(pipeline, everything, tmp_path):
    result = export_csv(everything, tmp_path / "c.csv", HOST, 1)
    df = read_candidates_csv(tmp_path / "c.csv")
    assert result.n_written == len(everything) == len(df)
    assert list(df["candidate_id"]) == [c.id for c in everything]  # order preserved
    assert list(df["dna_sequence"]) == [c.dna for c in everything]
    assert list(df["protein_sequence"]) == [c.protein for c in everything]
    for row, c in zip(df.to_dict("records"), everything):
        assert row["length_nt"] == len(c.dna) and row["length_codons"] == len(c.dna) // 3
        assert row["gc_count"] == gc_count(c.dna) and row["gc_percent"] == pytest.approx(gc_percent(c.dna), rel=1e-12)
        assert row["host"] == HOST and row["genetic_code_table"] == 1


def test_scores_survive_the_round_trip_exactly(pipeline, tmp_path):
    ranked = pipeline.result.ranked
    export_csv(ranked, tmp_path / "c.csv")
    df = read_candidates_csv(tmp_path / "c.csv")
    for row, c in zip(df.to_dict("records"), ranked):
        assert row["usage_suitability"] == pytest.approx(c.scores["usage_suitability"], rel=1e-12)
        assert row["cai"] == pytest.approx(c.scores["cai"], rel=1e-12)
        assert row["log_score"] == pytest.approx(c.scores["log_score"], rel=1e-12)
        assert row["gc_suitability"] == pytest.approx(c.scores["gc_suitability"], rel=1e-12)
        assert row["weighted_score"] == pytest.approx(c.scores["weighted_score"], rel=1e-12)
        assert row["rna_mfe"] == pytest.approx(c.scores["mfe"], rel=1e-12)
        assert row["five_prime_mfe"] == pytest.approx(c.scores["five_prime_mfe"], rel=1e-12)
        if "dp_five_prime_mfe" in c.scores:
            assert row["dp_five_prime_mfe"] == pytest.approx(c.scores["dp_five_prime_mfe"], rel=1e-12)
        else:
            assert math.isnan(row["dp_five_prime_mfe"])
        assert row["rna_suitability"] == pytest.approx(c.scores["rna_suitability"], rel=1e-12)
        assert row["rna_structure"] == c.flags["rna_structure"]


def test_five_prime_mfe_and_dp_five_prime_mfe_round_trip_and_unavailable(tmp_path):
    with_mfe = lone(
        "with_mfe",
        dna="ATGAAAACCTAG",
        protein="MKT*",
        valid=True,
        five_prime_mfe=-1.234567890123,
        dp_five_prime_mfe=-0.987654321098,
    )
    without_mfe = lone(
        "without_mfe",
        dna="ATGAAGACCTAG",
        protein="MKT*",
        valid=True,
        five_prime_mfe=None,
        dp_five_prime_mfe=float("nan"),
    )
    export_csv([with_mfe, without_mfe], tmp_path / "mfe.csv", HOST, 1)
    df = read_candidates_csv(tmp_path / "mfe.csv").set_index("candidate_id")
    assert df.loc["with_mfe", "five_prime_mfe"] == pytest.approx(-1.234567890123, rel=1e-12)
    assert df.loc["with_mfe", "dp_five_prime_mfe"] == pytest.approx(-0.987654321098, rel=1e-12)
    assert math.isnan(df.loc["without_mfe", "five_prime_mfe"])
    assert math.isnan(df.loc["without_mfe", "dp_five_prime_mfe"])


def test_ml_score_and_pareto_status_are_exported(pipeline, tmp_path):
    ranked = pipeline.result.ranked
    export_csv(ranked, tmp_path / "c.csv")
    df = read_candidates_csv(tmp_path / "c.csv")
    assert list(df["rank"]) == [c.flags["rank"] for c in ranked] and list(df["rank"]) == sorted(df["rank"])
    assert list(df["pareto_front"]) == [c.flags["pareto_front"] for c in ranked]
    assert list(df["pareto_rank"]) == [c.flags["pareto_rank"] for c in ranked]
    assert list(df["dominated_by_count"]) == [c.flags["dominated_by_count"] for c in ranked]
    assert list(df["ml_score"]) == pytest.approx([c.scores["ml_score"] for c in ranked], rel=1e-12)
    assert bool(df["pareto_front"].any()) and bool(df["ml_usable"].all()) and set(df["ml_model_version"]) == {"1.0"}
    assert str(df["pareto_front"].dtype) == "boolean" and str(df["rank"].dtype) == "Int64"


def test_constraint_status_is_exported_for_valid_and_rejected_candidates(pipeline, everything, tmp_path):
    export_csv(everything, tmp_path / "c.csv")
    df = read_candidates_csv(tmp_path / "c.csv")
    valid, bad = df[df.candidate_id != "bad"], df[df.candidate_id == "bad"].iloc[0]
    assert bool(valid["valid"].all()) and set(valid["failed_constraints"]) == {""}
    assert set(valid["constraint_translation"]) == {"pass"} and set(valid["constraint_gc_windows"]) == {"n/a"}
    assert not bad["valid"]
    assert "translation" in bad["failed_constraints"].split(";") and bad["constraint_translation"] == "fail"
    assert bad["constraint_gc_range"] in ("pass", "fail")


def test_rejected_candidates_stay_visible_but_unranked(pipeline, everything, tmp_path):
    export_csv(everything, tmp_path / "c.csv")
    bad = read_candidates_csv(tmp_path / "c.csv").set_index("candidate_id").loc["bad"]
    assert math.isnan(bad["weighted_score"]) and pd.isna(bad["rank"]) and pd.isna(bad["pareto_front"])


def test_missing_values_are_empty_not_zero(tmp_path):
    export_csv([lone()], tmp_path / "c.csv")
    raw = list(csv.DictReader(open(tmp_path / "c.csv", encoding="utf-8")))[0]
    assert raw["rna_mfe"] == "" and raw["ml_score"] == "" and raw["valid"] == "" and raw["rank"] == ""
    assert raw["constraint_translation"] == "not_evaluated"
    df = read_candidates_csv(tmp_path / "c.csv")
    assert math.isnan(df.loc[0, "rna_mfe"]) and bool(df["valid"].isna().all())
    assert bool(df["rank"].isna().all()) and bool(df["pareto_front"].isna().all())


def test_gc_figures_come_from_the_dna_not_from_the_candidates_bookkeeping(tmp_path):
    liar = Candidate("liar", "GGGAAA", "GK", 999, 99.9, 0.0, 0)
    row = candidate_row(liar)
    assert row["gc_count"] == 3 and row["gc_percent"] == 50.0 and row["length_nt"] == 6


def test_text_with_commas_quotes_and_newlines_survives(tmp_path):
    c = lone(valid=True)
    c.flags.update(ml_warnings=['host "X", not trained', "second\nline"], ml_usable=False)
    export_csv([c], tmp_path / "c.csv")
    df = read_candidates_csv(tmp_path / "c.csv")
    assert df.loc[0, "ml_warnings"] == 'host "X", not trained | second\nline'


def test_spreadsheet_formulas_are_neutralised_and_restored(tmp_path):
    ids = ["=SUM(A1:A9)", "+1", "-2", "@cmd", "\tx", "normal"]
    cands = [lone(cid, valid=True) for cid in ids]
    cands[0].flags["rna_structure"] = "=HYPERLINK(\"http://x\")"
    export_csv(cands, tmp_path / "c.csv", host="-evil host")
    raw = list(csv.DictReader(open(tmp_path / "c.csv", encoding="utf-8", newline="")))
    assert [r["candidate_id"] for r in raw] == ["'=SUM(A1:A9)", "'+1", "'-2", "'@cmd", "'\tx", "normal"]
    assert raw[0]["host"] == "'-evil host" and raw[0]["rna_structure"].startswith("'=")
    df = read_candidates_csv(tmp_path / "c.csv")
    assert list(df["candidate_id"]) == ids and df.loc[0, "host"] == "-evil host"


def test_negative_numbers_are_not_mistaken_for_formulas(tmp_path):
    c = lone(valid=True, mfe=-4.8, mfe_per_nt=-0.4, log_score=-3.2)
    export_csv([c], tmp_path / "c.csv")
    raw = list(csv.DictReader(open(tmp_path / "c.csv", encoding="utf-8")))[0]
    assert raw["rna_mfe"] == "-4.8" and raw["log_score"] == "-3.2"  # numeric cells are left alone
    assert read_candidates_csv(tmp_path / "c.csv").loc[0, "rna_mfe"] == -4.8


def test_existing_files_are_only_replaced_on_request(tmp_path):
    path = tmp_path / "c.csv"
    export_csv([lone()], path)
    with pytest.raises(FileExistsError):
        export_csv([lone()], path, overwrite=False)
    export_csv([lone(), lone("x2")], path)
    assert len(read_candidates_csv(path)) == 2


def test_an_empty_export_is_a_valid_file(tmp_path):
    result = export_csv([], tmp_path / "sub" / "c.csv")  # parent folder is created
    assert result.n_written == 0 and len(read_candidates_csv(result.path)) == 0


def test_files_that_are_not_exports_are_refused(tmp_path):
    (tmp_path / "other.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not a candidate export"):
        read_candidates_csv(tmp_path / "other.csv")
    bad = tmp_path / "bad.csv"
    export_csv([lone(valid=True)], bad)
    bad.write_text(bad.read_text().replace(",true,", ",maybe,", 1))
    with pytest.raises(ValueError, match="non-boolean"):
        read_candidates_csv(bad)


# ---------------------------------------------------------------- FASTA

def test_only_validated_candidates_are_written_to_fasta(pipeline, everything, tmp_path):
    result = export_fasta(everything + [lone("fresh")], tmp_path / "c.fasta", HOST)
    records = read_fasta(tmp_path / "c.fasta")
    valid = pipeline.result.ranked
    assert result.n_written == len(records) == len(valid)
    assert [r.id for r in records] == [c.id for c in valid]
    assert [r.sequence for r in records] == [c.dna for c in valid]  # exactly the validated DNA
    assert dict(result.skipped) == {"bad": "failed a hard constraint", "fresh": "not evaluated"}


def test_fasta_sequences_translate_back_to_the_protein(pipeline, tmp_path):
    from core.codon_mapper import translate

    export_fasta(pipeline.result.ranked, tmp_path / "c.fasta")
    assert {translate(r.sequence) for r in read_fasta(tmp_path / "c.fasta")} == {PROTEIN}


def test_fasta_headers_carry_identifier_and_metadata(pipeline, tmp_path):
    ranked = pipeline.result.ranked
    export_fasta(ranked, tmp_path / "c.fasta", HOST)
    for rec, c in zip(read_fasta(tmp_path / "c.fasta"), ranked):
        f = rec.fields
        assert rec.id == c.id and f["host"] == HOST and f["valid"] == "true"
        assert int(f["length_nt"]) == len(c.dna) and float(f["gc"]) == pytest.approx(gc_percent(c.dna), abs=0.01)
        assert f["pareto_front"] == ("true" if c.flags["pareto_front"] else "false") and int(f["rank"]) == c.flags["rank"]
        assert float(f["ml_score"]) == pytest.approx(c.scores["ml_score"], rel=1e-3)
        assert float(f["usage_suitability"]) == pytest.approx(c.scores["usage_suitability"], rel=1e-3)
        assert float(f["rna_mfe"]) == pytest.approx(c.scores["mfe"], rel=1e-3)


def test_fasta_is_readable_by_biopython(pipeline, tmp_path):
    ranked = pipeline.result.ranked
    export_fasta(ranked, tmp_path / "c.fasta", HOST, line_width=30)
    parsed = list(SeqIO.parse(tmp_path / "c.fasta", "fasta"))
    assert [p.id for p in parsed] == [c.id for c in ranked] and [str(p.seq) for p in parsed] == [c.dna for c in ranked]
    assert "host=" in parsed[0].description


def test_fasta_lines_are_wrapped_without_spaces(tmp_path):
    c = lone("long", dna="ATG" * 50, protein="M" * 50, valid=True)
    export_fasta([c], tmp_path / "c.fasta", line_width=60)
    lines = (tmp_path / "c.fasta").read_text().splitlines()
    assert lines[0].startswith(">long ") and [len(x) for x in lines[1:]] == [60, 60, 30]
    assert all(" " not in x for x in lines[1:])
    assert read_fasta(tmp_path / "c.fasta")[0].sequence == "ATG" * 50
    with pytest.raises(ValueError, match="line_width"):
        export_fasta([c], tmp_path / "d.fasta", line_width=0)


def test_fasta_skips_unusable_records_and_says_why(tmp_path):
    good = lone("ok", "ATGAAA", "MK", valid=True)
    bad_len = lone("short", "ATGAA", "M", valid=True)
    bad_char = lone("nonsense", "ATGNNN", "MX", valid=True)
    dup1, dup2 = lone("d 1", valid=True), lone("d_1", valid=True)
    result = export_fasta([good, bad_len, bad_char, dup1, dup2], tmp_path / "c.fasta")
    assert [r.id for r in read_fasta(tmp_path / "c.fasta")] == ["ok", "d_1"]  # spaces in ids become underscores
    reasons = dict(result.skipped)
    assert reasons["short"].startswith("invalid DNA") and reasons["nonsense"].startswith("invalid DNA")
    assert reasons["d_1"] == "duplicate identifier"


def test_fasta_normalises_case_and_rna_letters(tmp_path):
    export_fasta([lone("a", "atgaaa", valid=True), lone("b", "AUGAAA", valid=True)], tmp_path / "c.fasta")
    assert [r.sequence for r in read_fasta(tmp_path / "c.fasta")] == ["ATGAAA", "ATGAAA"]


def test_header_values_with_spaces_or_quotes_are_quoted_safely():
    c = lone("h", valid=True)
    header = fasta_header(c, host='Escherichia coli "K-12"\nline')
    assert "\n" not in header and header.startswith(">h ")
    # quotes and control characters become spaces, and the value is quoted because it contains spaces
    assert parse_description(header.split(" ", 1)[1])["host"] == "Escherichia coli  K-12  line"
    assert parse_description(header.split(" ", 1)[1])["valid"] == "true"


def test_description_fields_round_trip():
    c = lone("h", valid=True, ml_score=0.123456789)
    c.flags.update(rank=2, pareto_front=False)
    fields = parse_description(fasta_header(c, "Pichia pastoris").split(" ", 1)[1])
    assert fields["host"] == "Pichia pastoris" and fields["rank"] == "2" and fields["pareto_front"] == "false"
    assert fields["ml_score"] == "0.1235" and fields["length_nt"] == "6"
    assert parse_description('broken "quote') == {}


def test_an_export_with_nothing_valid_writes_an_empty_file(tmp_path):
    result = export_fasta([lone("a", valid=False)], tmp_path / "c.fasta")
    assert result.n_written == 0 and (tmp_path / "c.fasta").read_text() == "" and read_fasta(tmp_path / "c.fasta") == []


def test_reading_a_file_with_data_before_a_header_fails(tmp_path):
    (tmp_path / "x.fasta").write_text("ATGAAA\n>a\nATG\n")
    with pytest.raises(ValueError, match="before the first"):
        read_fasta(tmp_path / "x.fasta")


def test_multi_line_fasta_is_reassembled(tmp_path):
    (tmp_path / "x.fasta").write_text(">a desc here\nATG\nAAA\n\n>b\nCCC\n")
    recs = read_fasta(tmp_path / "x.fasta")
    assert [(r.id, r.description, r.sequence) for r in recs] == [("a", "desc here", "ATGAAA"), ("b", "", "CCC")]


# ---------------------------------------------------------------- readable blocks for the screen

def test_blocks_of_ten_with_position_numbers():
    dna = "ATGAAAACCGCGTATATTGCGAAACAGCGT"  # 30 nt
    assert format_blocks(dna) == " 1 ATGAAAACCG CGTATATTGC GAAACAGCGT"


def test_long_sequences_wrap_into_numbered_lines():
    dna = ("ACGT" * 33)[:130]
    lines = format_blocks(dna).splitlines()
    assert [ln.split()[0] for ln in lines] == ["1", "61", "121"] and lines[0].startswith("  1 ")
    assert all(len(ln.split()) <= 7 for ln in lines)  # a number plus six blocks
    assert "".join(ch for ch in format_blocks(dna) if ch in "ACGT") == dna  # nothing lost or changed


def test_block_options_and_edge_cases():
    assert format_blocks("ATGAAA", block_size=3, blocks_per_line=1, numbered=False) == "ATG\nAAA"
    assert format_blocks("atg aaa\n") == "1 ATGAAA"
    assert format_blocks("") == ""
    with pytest.raises(ValueError):
        format_blocks("ATG", block_size=0)
    with pytest.raises(ValueError):
        format_blocks("ATG", blocks_per_line=0)


def test_candidate_display_shows_status_and_blocks(pipeline):
    c = pipeline.result.ranked[0]
    text = format_candidate(c, HOST)
    head, body = text.split("\n", 1)
    assert c.id in head and "valid" in head and HOST in head and "non-dominated" in head and f"{len(c.dna)} nt" in head
    assert "".join(ch for ch in body if ch in "ACGT") == c.dna
    rejected = format_candidate(pipeline.rejected[0][0])
    assert "REJECTED" in rejected.split("\n")[0]
    assert "not evaluated" in format_candidate(lone()).split("\n")[0]


# ---------------------------------------------------------------- bundles

def test_export_all_writes_both_files(everything, pipeline, tmp_path):
    out = export_all(everything, tmp_path, "run1", HOST, 1)
    assert out["csv"].path == tmp_path / "run1.csv" and out["fasta"].path == tmp_path / "run1.fasta"
    assert out["csv"].n_written == len(everything) and out["fasta"].n_written == len(pipeline.result.ranked)
    assert len(read_candidates_csv(out["csv"].path)) == len(everything)


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", ".hidden", "-x", "x y", "C:evil"])
def test_output_names_cannot_leave_the_folder(tmp_path, name):
    with pytest.raises(ValueError, match="basename"):
        export_all([lone()], tmp_path, name)
    assert list(tmp_path.iterdir()) == []


def test_csv_text_is_plain_utf8_with_one_header_row(everything, tmp_path):
    export_csv(everything, tmp_path / "c.csv", HOST)
    text = (tmp_path / "c.csv").read_text(encoding="utf-8")
    rows = list(csv.reader(StringIO(text)))
    assert len(rows) == len(everything) + 1 and len({len(r) for r in rows}) == 1
