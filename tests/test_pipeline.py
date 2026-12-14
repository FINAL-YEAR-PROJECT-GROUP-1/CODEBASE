import pytest

from core.codon_mapper import translate
from core.motif_detector import MotifDetector, parse_custom_motifs
from core.sequence_evaluator import EvaluationSettings, evaluate_candidates
from ml.ml_scorer import ModelStatus
from services import rna_structure
from services.exporter import export_csv, export_fasta, read_candidates_csv, read_fasta
from services.history import load_run
from services.pipeline import PipelineSettings, available_hosts, run_pipeline
from tests.conftest import DATA, HOST
from tests.ml_testdata import make_extractor, save_test_model


def test_pipeline_demo_protein_end_to_end_and_exports(tmp_path):
    settings = PipelineSettings(
        gc_min=40.0,
        gc_max=60.0,
        archive_limit=50,
        pool_limit=40,
        save_history=True,
        results_dir=tmp_path / "results",
        model_path=tmp_path / "no_model.joblib",
        metadata_path=tmp_path / "no_meta.json",
    )
    res = run_pipeline("MKTAYIAKQR", HOST, settings)
    assert res.ok
    assert res.protein == "MKTAYIAKQR"
    assert res.host == HOST
    assert len(res.candidates) > 0
    assert len(res.pareto_front) >= 2
    assert res.history_path is not None and res.history_path.is_file()
    assert res.rna_status is not None and res.rna_status.available
    assert res.ml_status is not None and not res.ml_status.available

    for c in res.candidates:
        assert c.flags["valid"] is True
        assert translate(c.dna) == "MKTAYIAKQR"
        assert res.rna_sequences[c.id] == c.dna.replace("T", "U")
        assert "mfe" in c.scores and "five_prime_mfe" in c.scores

    csv_out = export_csv(res.candidates, tmp_path / "out.csv", host=res.host, genetic_code_table=1)
    fasta_out = export_fasta(res.candidates, tmp_path / "out.fasta", host=res.host)
    assert csv_out.n_written == len(res.candidates)
    assert fasta_out.n_written == len(res.candidates)

    df = read_candidates_csv(csv_out.path)
    assert len(df) == len(res.candidates)
    for rec in read_fasta(fasta_out.path):
        assert translate(rec.sequence) == "MKTAYIAKQR"

    saved = load_run(res.run_id, tmp_path / "results")
    assert saved["run_id"] == res.run_id
    assert saved["validation_status"]["all_valid_translate_to_input"] is True


def test_pipeline_with_ml_scorer_and_hard_constraints_cannot_be_overridden(tmp_path):
    model_path, meta_path, _, _ = save_test_model(tmp_path / "models", host_counts={HOST: 40})
    settings = PipelineSettings(
        gc_min=45.0,
        gc_max=55.0,
        archive_limit=30,
        pool_limit=20,
        ml_allow_out_of_domain=True,
        save_history=False,
        model_path=model_path,
        metadata_path=meta_path,
    )
    res = run_pipeline("MKTAYIAKQR", HOST, settings)
    assert res.ok
    assert res.ml_status is not None and res.ml_status.available
    assert all("ml_score" in c.scores for c in res.candidates)
    # Every returned candidate still obeys hard constraints even when ML is active
    for c in res.candidates:
        assert 45.0 <= c.gc_percent <= 55.0
        assert translate(c.dna) == "MKTAYIAKQR"


def test_pipeline_degrades_gracefully_without_viennarna(tmp_path, monkeypatch):
    monkeypatch.setattr(rna_structure, "_RNA", None)
    monkeypatch.setattr(rna_structure, "_IMPORT_ERROR", "ModuleNotFoundError: No module named 'RNA'")
    settings = PipelineSettings(
        save_history=False,
        model_path=tmp_path / "missing.joblib",
        metadata_path=tmp_path / "missing.json",
    )
    res = run_pipeline("MKTAYIAKQR", HOST, settings)
    assert res.ok
    assert any("5' RNA DP objective skipped" in w for w in res.warnings)
    assert res.rna_status is not None and not res.rna_status.available
    assert all("mfe" not in c.scores for c in res.candidates)


def test_pipeline_supports_second_host_yeast(tmp_path):
    hosts = available_hosts()
    assert "Escherichia coli K-12" in hosts and "Saccharomyces cerevisiae" in hosts
    settings = PipelineSettings(
        gc_min=30.0,
        gc_max=60.0,
        save_history=False,
        model_path=tmp_path / "missing.joblib",
        metadata_path=tmp_path / "missing.json",
    )
    res = run_pipeline("MKTAYIAKQR", "Saccharomyces cerevisiae", settings)
    assert res.ok and res.host == "Saccharomyces cerevisiae"
    assert all(translate(c.dna) == "MKTAYIAKQR" for c in res.candidates)


def test_pipeline_handles_invalid_protein_and_unknown_host(tmp_path):
    s = PipelineSettings(save_history=False)
    bad_prot = run_pipeline("MKX", HOST, s)
    assert not bad_prot.ok and bad_prot.errors

    bad_host = run_pipeline("MKTAYIAKQR", "Unknown organism", s)
    assert not bad_host.ok and bad_host.errors
