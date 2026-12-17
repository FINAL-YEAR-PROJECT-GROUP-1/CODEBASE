import pandas as pd
import pytest

from core.csv_schemas import SCHEMAS, TARGET_SEMANTICS, validate_csv, validate_data_dir
from tests.conftest import DATA


def frame(schema, rows):
    return pd.DataFrame(rows, columns=list(SCHEMAS[schema].column_names[: len(rows[0])]))


def check(schema, text, tmp_path, **kw):
    p = tmp_path / f"{schema}.csv"
    p.write_text(text)
    return validate_csv(p, schema, **kw)


def has(messages, fragment):
    return any(fragment in m for m in messages)


# ---------------------------------------------------------------- shipped files

def test_shipped_files_match_schema_headers():
    for name, schema in SCHEMAS.items():
        cols = (DATA / schema.filename).read_text().splitlines()[0].split(",")
        assert set(schema.required_names) <= set(cols), name  # every required column present
        assert [c for c in schema.column_names if c in cols] == cols, name  # no extras, schema order


def test_shipped_files_validate():
    reports = validate_data_dir(DATA)
    for name, rep in reports.items():
        assert rep.ok, (name, rep.errors)
    assert reports["codon_usage"].row_count == 64
    assert not reports["codon_usage"].warnings  # complete table, no zero groups
    assert reports["undesirable_motifs"].row_count == 19


def test_training_template_is_header_only_with_no_invented_labels(tmp_path):
    # Verify header-only ml_training_data template passes schema validation with a no-data warning
    empty_tpl = tmp_path / "ml_training_data.csv"
    empty_tpl.write_text(SCHEMAS["ml_training_data"].header() + "\n", encoding="utf-8")
    empty_rep = validate_csv(empty_tpl, "ml_training_data")
    assert empty_rep.ok and empty_rep.row_count == 0 and has(empty_rep.warnings, "no data rows")

    # Verify the workspace ml_training_data.csv (whether header-only template or populated dataset) is valid
    rep = validate_csv(DATA / "ml_training_data.csv", "ml_training_data")
    assert rep.ok


def test_expected_column_names():
    assert SCHEMAS["codon_usage"].column_names == ("host", "amino_acid", "codon", "usage_frequency")
    assert SCHEMAS["ml_training_data"].required_names == (
        "sequence_id", "group_id", "host", "dna_sequence", "protein_sequence",
        "target_value", "target_semantics", "source")


# ---------------------------------------------------------------- generic problems

def test_missing_file_empty_file_and_unknown_schema(tmp_path):
    assert has(validate_csv(tmp_path / "nope.csv", "codon_usage").errors, "file not found")
    assert has(check("codon_usage", "", tmp_path).errors, "empty")
    with pytest.raises(ValueError):
        validate_csv(tmp_path / "x.csv", "bogus")


def test_missing_required_column_and_unknown_column(tmp_path):
    rep = check("codon_usage", "host,codon,usage_frequency\nH,TTT,1\n", tmp_path)
    assert not rep.ok and has(rep.errors, "missing required column") and has(rep.errors, "amino_acid")
    rep = check("undesirable_motifs", "motif,color\nGAATTC,red\n", tmp_path)
    assert rep.ok and has(rep.warnings, "unknown column")


def test_header_matching_ignores_case_and_spaces(tmp_path):
    assert check("undesirable_motifs", " Motif \nGAATTC\n", tmp_path).ok


def test_comment_lines_ignored(tmp_path):
    assert check("undesirable_motifs", "# comment\nmotif\nGAATTC\n", tmp_path).ok


def test_dataframe_source():
    rep = validate_csv(frame("undesirable_motifs", [("EcoRI", "GAATTC")]), "undesirable_motifs")
    assert rep.ok and rep.row_count == 1


# ---------------------------------------------------------------- codon_usage

HEAD = "host,amino_acid,codon,usage_frequency\n"


def test_codon_usage_type_and_range_errors(tmp_path):
    rep = check("codon_usage", HEAD + "H,F,TTT,abc\nH,F,TTC,nan\nH,F,TTT,-1\n", tmp_path)
    assert has(rep.errors, "must be float") and has(rep.errors, "'abc'")
    assert has(check("codon_usage", HEAD + "H,F,TTT,\n", tmp_path).errors, "empty value")


def test_codon_usage_negative_frequency_rejected_zero_allowed(tmp_path):
    assert has(check("codon_usage", HEAD + "H,F,TTT,-1\n", tmp_path).errors, ">= 0")
    assert not has(check("codon_usage", HEAD + "H,F,TTT,0\n", tmp_path).errors, ">= 0")


def test_codon_usage_codon_and_amino_acid_rules(tmp_path):
    rep = check("codon_usage", HEAD + "H,F,TTX,1\nH,FF,TTC,1\nH,L,TTT,1\n", tmp_path)
    assert has(rep.errors, "codon not valid") and has(rep.errors, "one character") and has(rep.errors, "encodes 'F'")


def test_codon_usage_duplicates_and_incomplete_hosts(tmp_path):
    rep = check("codon_usage", HEAD + "H,F,TTT,1\nh,F,TTT,2\n", tmp_path)
    assert has(rep.errors, "duplicate (host, codon)") and has(rep.warnings, "codon(s) missing")


def test_codon_usage_zero_group_warns(tmp_path):
    rep = check("codon_usage", HEAD + "H,M,ATG,0\n", tmp_path)
    assert has(rep.warnings, "all codons of 'M'")


def test_codon_usage_alternative_genetic_code(tmp_path):
    text = HEAD + "H,M,ATA,1\n"
    assert not check("codon_usage", text, tmp_path, table_id=1).ok  # ATA is Ile in table 1
    assert check("codon_usage", text, tmp_path, table_id=2).ok  # Met in vertebrate mitochondrial


# ---------------------------------------------------------------- undesirable_motifs

def test_motif_rules(tmp_path):
    rep = check("undesirable_motifs", "name,motif,both_strands\na,GAATNC,maybe\nb,,true\n", tmp_path)
    assert has(rep.errors, "only A, C, G, T") and has(rep.errors, "must be bool") and has(rep.errors, "empty value")


def test_motif_duplicates_warn(tmp_path):
    rep = check("undesirable_motifs", "name,motif\na,GAATTC\na,gaattc\nb,A\n", tmp_path)
    assert rep.ok and has(rep.warnings, "duplicate motif sequence") and has(rep.warnings, "duplicate motif name")
    assert has(rep.warnings, "single nucleotide")


# ---------------------------------------------------------------- input_sequences

def test_input_sequences_use_validator_rules(tmp_path):
    rep = check("input_sequences", "id,protein_sequence\na,MKT\nb,MKX\nb,\nc,MK*T\n", tmp_path)
    assert has(rep.errors, "duplicate id") and has(rep.errors, "invalid amino acid 'X'")
    assert has(rep.errors, "empty value") and has(rep.errors, "internal stop")


def test_input_sequences_genetic_code_column(tmp_path):
    rep = check("input_sequences", "id,protein_sequence,genetic_code_table\na,MK,99\nb,MK,x\nc,MK,11\n", tmp_path)
    assert has(rep.errors, "unknown NCBI genetic code") and has(rep.errors, "must be int")
    assert not has(rep.errors, "row 3")


# ---------------------------------------------------------------- ml_training_data

ML_HEAD = ",".join(SCHEMAS["ml_training_data"].column_names[:9]) + "\n"


def ml_row(**over):
    row = dict(sequence_id="s1", group_id="g1", host="H", dna_sequence="ATGAAA", protein_sequence="MK",
               target_value="1.5", target_semantics="measured_expression", source="unit test", reference="")
    row.update(over)
    return ",".join(row.values()) + "\n"


def test_ml_valid_row(tmp_path):
    rep = check("ml_training_data", ML_HEAD + ml_row(), tmp_path)
    assert rep.ok and rep.row_count == 1 and has(rep.warnings, "fewer than 2 distinct group_id")


def test_ml_two_groups_no_split_warning(tmp_path):
    rep = check("ml_training_data", ML_HEAD + ml_row() + ml_row(sequence_id="s2", group_id="g2"), tmp_path)
    assert rep.ok and not rep.warnings


def test_ml_dna_and_translation_rules(tmp_path):
    rep = check("ml_training_data", ML_HEAD + ml_row(dna_sequence="ATGAA") + ml_row(sequence_id="s2", dna_sequence="ATGAAAN")
                + ml_row(sequence_id="s3", dna_sequence="ATGAAG", protein_sequence="MR"), tmp_path)
    assert len([e for e in rep.errors if "multiple of 3" in e]) == 2
    assert has(rep.errors, "translates to 'MK'")


def test_ml_stop_codon_handling(tmp_path):
    ok = check("ml_training_data", ML_HEAD + ml_row(dna_sequence="ATGAAATAA", protein_sequence="MK*"), tmp_path)
    assert ok.ok
    mismatch = check("ml_training_data", ML_HEAD + ml_row(dna_sequence="ATGAAATAA", protein_sequence="MK"), tmp_path)
    assert has(mismatch.errors, "translates to 'MK*'")


def test_ml_target_and_provenance_rules(tmp_path):
    rows = (ml_row(target_value="high") + ml_row(sequence_id="s2", target_value="nan")
            + ml_row(sequence_id="s3", target_semantics="guess") + ml_row(sequence_id="s4", source=""))
    rep = check("ml_training_data", ML_HEAD + rows, tmp_path)
    assert has(rep.errors, "'high'") and has(rep.errors, "'nan'")
    assert has(rep.errors, "target_semantics 'guess'") and has(rep.errors, "required column 'source'")
    assert set(TARGET_SEMANTICS) == {"measured_expression", "sequence_quality"}


def test_ml_duplicate_ids_and_genetic_code(tmp_path):
    rep = check("ml_training_data", ML_HEAD + ml_row() + ml_row(), tmp_path)
    assert has(rep.errors, "duplicate sequence_id")
    # ATA is Met only in table 2: the same row is valid there and invalid in table 1.
    header = ML_HEAD.strip() + ",genetic_code_table\n"
    row = ml_row(dna_sequence="ATAAAA", protein_sequence="MK").strip()
    assert check("ml_training_data", header + row + ",2\n", tmp_path).ok
    assert not check("ml_training_data", header + row + ",1\n", tmp_path).ok
