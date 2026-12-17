from pathlib import Path

import pandas as pd
import pytest

from core.codon_mapper import translate
from services.batch import (
    BatchInputRecord,
    batch_results_dataframe,
    export_batch_csv,
    load_batch_csv,
    load_batch_fasta,
    run_batch,
)
from services.pipeline import PipelineSettings


def test_load_batch_csv_matches_input_sequences_schema_and_uses_row_hosts_and_codes(tmp_path):
    csv_path = tmp_path / "batch.csv"
    csv_path.write_text(
        "id,protein_sequence,host,genetic_code_table,description\n"
        "ecoli_pep,MKTAYIAKQR,Escherichia coli K-12,1,E. coli test\n"
        "yeast_pep,MKTAYIAK,Saccharomyces cerevisiae,1,Yeast test\n"
        "bad_seq,MKXTAYIA,Escherichia coli K-12,1,Invalid residue X\n"
        "bad_tid,MKTAYIAK,Escherichia coli K-12,99,Invalid table 99\n"
        "bad_host,MKTAYIAK,Unknown Organism,1,Missing host\n"
        "dna_seq,ACGTACGTAC,Escherichia coli K-12,1,Nucleotide-like input\n",
        encoding="utf-8",
    )
    items = load_batch_csv(csv_path)
    assert len(items) == 6
    assert items[1].host == "Saccharomyces cerevisiae"

    progress = []
    batch = run_batch(
        items,
        base_settings=PipelineSettings(
            gc_min=35.0,
            gc_max=65.0,
            preset="Fast",
            rna_enabled=False,
            use_five_prime_dp_objective=False,
            ml_enabled=False,
            save_history=False,
        ),
        progress_callback=lambda done, total, sid: progress.append((done, total, sid)),
    )
    assert len(batch.records) == 6
    assert [r.sequence_id for r in batch.succeeded] == ["ecoli_pep", "yeast_pep"]
    assert [r.sequence_id for r in batch.failed] == ["bad_seq", "bad_tid", "bad_host", "dna_seq"]
    assert progress and progress[-1] == (6, 6, "dna_seq")

    # Verify independent host and exact translation for each successful sequence.
    assert batch.succeeded[0].pipeline_result.host == "Escherichia coli K-12"
    assert batch.succeeded[1].pipeline_result.host == "Saccharomyces cerevisiae"
    for item in batch.succeeded:
        expected = item.pipeline_result.protein
        for cand in item.pipeline_result.candidates:
            assert translate(cand.dna, item.genetic_code_table) == expected

    # Combined CSV includes sequence_id, candidate_id, host, genetic_code_table.
    out_csv = export_batch_csv(batch, tmp_path / "combined.csv")
    df = pd.read_csv(out_csv)
    assert {"sequence_id", "candidate_id", "host", "genetic_code_table"} <= set(df.columns)
    assert set(df["sequence_id"]) == {"ecoli_pep", "yeast_pep"}
    assert df["candidate_id"].notna().all()


def test_batch_fasta_and_duplicate_id_handling(tmp_path):
    fasta = ">pep1 first\nMKTAYIAKQR\n>pep1 duplicate\nMKTAYIAK\n>pep2 ok\nMKTAYIAK\n"
    items = load_batch_fasta(fasta, default_host="Escherichia coli K-12", default_table_id=1)
    assert len(items) == 3
    batch = run_batch(
        items,
        base_settings=PipelineSettings(
            gc_min=35.0,
            gc_max=65.0,
            preset="Fast",
            rna_enabled=False,
            use_five_prime_dp_objective=False,
            ml_enabled=False,
            save_history=False,
        ),
    )
    assert [r.sequence_id for r in batch.succeeded] == ["pep1", "pep2"]
    assert len(batch.failed) == 1 and "duplicate sequence_id" in batch.failed[0].errors[0]
    df = batch_results_dataframe(batch)
    assert set(df["sequence_id"]) == {"pep1", "pep2"}


def test_batch_csv_requires_required_schema_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,sequence\nx,MKT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required input_sequences column"):
        load_batch_csv(bad_csv)
