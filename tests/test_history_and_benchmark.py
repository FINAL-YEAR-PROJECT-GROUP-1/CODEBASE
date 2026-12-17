import pandas as pd
import pytest

from services.benchmark import (
    BenchmarkSettings,
    build_benchmark_figures,
    export_benchmark_csv,
    run_benchmark,
)
from services.history import compare_runs, list_runs, load_run, reproduce_run
from services.pipeline import PipelineSettings, run_pipeline
from tests.conftest import HOST


def test_history_persists_lists_loads_and_compares_runs(tmp_path):
    results_dir = tmp_path / "results"
    r1 = run_pipeline(
        "MKTAYIAKQR",
        HOST,
        PipelineSettings(
            gc_min=40, gc_max=60, archive_limit=20, pool_limit=20,
            results_dir=results_dir, save_history=True,
            model_path=tmp_path / "no.joblib", metadata_path=tmp_path / "no.json",
        ),
    )
    r2 = run_pipeline(
        "MKTAYIAKQR",
        HOST,
        PipelineSettings(
            gc_min=45, gc_max=55, archive_limit=20, pool_limit=20,
            results_dir=results_dir, save_history=True,
            model_path=tmp_path / "no.joblib", metadata_path=tmp_path / "no.json",
        ),
    )
    assert r1.history_path is not None and r1.history_path.is_file()
    assert r2.history_path is not None and r2.history_path.is_file()

    listed = list_runs(results_dir)
    assert len(listed) == 2
    loaded = load_run(r1.run_id, results_dir)
    for key in (
        "run_id", "timestamp", "input_protein", "normalized_protein", "host",
        "optimization_settings", "algorithm_configuration", "versions",
        "execution_time_s", "states_explored", "states_pruned", "candidates",
        "pareto_ranking", "warnings", "validation_status",
    ):
        assert key in loaded

    diff = compare_runs(loaded, load_run(r2.run_id, results_dir))
    assert diff["same_protein"] is True and diff["same_host"] is True
    assert "gc_min" in diff["changed_settings"]

    # Check required environment versions and SHA-256 hashes (no personal absolute paths).
    versions = loaded["versions"]
    libs = versions["library_versions"]
    for key in ("python", "ViennaRNA", "biopython", "scikit-learn", "pandas", "numpy"):
        assert key in libs and libs[key] and libs[key] != "unavailable"
    assert versions.get("codon_usage_sha256")
    assert versions.get("codon_usage_sha256s")
    assert versions.get("motifs_sha256")
    assert "/Users/" not in r1.history_path.read_text(encoding="utf-8")

    # Reproduce identical run from JSON record.
    rep = reproduce_run(r1.history_path)
    assert rep.reproducible is True
    assert rep.exact_sequence_match is True
    assert rep.saved_candidate_count == rep.reproduced_candidate_count == rep.shared_dna_count
    assert rep.max_objective_diff == pytest.approx(0.0, abs=1e-12)
    assert rep.objective_mismatches == [] and rep.hash_mismatches == []

    # Mutating a saved objective value or DNA must NOT falsely classify as reproducible.
    import copy
    import json

    tampered_score_path = tmp_path / "tampered_score.json"
    bad_score = copy.deepcopy(loaded)
    bad_score["candidates"][0]["scores"]["log_score"] = -999.0
    tampered_score_path.write_text(json.dumps(bad_score), encoding="utf-8")
    rep_bad_score = reproduce_run(tampered_score_path)
    assert rep_bad_score.reproducible is False
    assert rep_bad_score.objective_mismatches

    tampered_dna_path = tmp_path / "tampered_dna.json"
    bad_dna = copy.deepcopy(loaded)
    bad_dna["candidates"][0]["dna"] = "ATG" * 10
    tampered_dna_path.write_text(json.dumps(bad_dna), encoding="utf-8")
    rep_bad_dna = reproduce_run(tampered_dna_path)
    assert rep_bad_dna.reproducible is False
    assert not rep_bad_dna.exact_sequence_match


def test_benchmark_greedy_exhaustive_dp_and_exports(tmp_path):
    report = run_benchmark(
        proteins=("MKTAYI", "MKTAYIAK"),
        settings=BenchmarkSettings(
            gc_min=40.0,
            gc_max=65.0,
            use_five_prime_mfe=True,
            dp_archive_limit=None,
            max_exhaustive_space=10000,
        ),
    )
    df = report.to_dataframe()
    assert len(df) == 6
    dp_rows = df[df["method"] == "dp"]
    assert bool((dp_rows["status"] == "ok").all())
    assert bool((dp_rows["matches_exhaustive"] == True).all())  # noqa: E712
    assert bool((dp_rows["peak_memory_kb"] > 0).all())

    csv_path = export_benchmark_csv(report, tmp_path / "benchmark.csv")
    assert csv_path.is_file()
    assert len(pd.read_csv(csv_path)) == 6

    figs = build_benchmark_figures(report)
    assert set(figs) == {"runtime", "states", "pareto_size"}


def test_benchmark_skips_exhaustive_above_safety_limit():
    report = run_benchmark(
        proteins=("MKTAYIAKQR",),
        settings=BenchmarkSettings(max_exhaustive_space=500, dp_archive_limit=20),
    )
    df = report.to_dataframe().set_index("method")
    assert df.loc["exhaustive", "status"] == "skipped"
    assert "exceeds safety limit" in df.loc["exhaustive", "note"]
    assert df.loc["dp", "status"] == "ok"
