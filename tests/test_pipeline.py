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


def test_pipeline_dual_host_tradeoff_disabled_vs_enabled_and_exports(tmp_path):
    import json
    from services.exporter import export_csv, read_candidates_csv

    base_settings = PipelineSettings(
        gc_min=35.0,
        gc_max=65.0,
        use_five_prime_dp_objective=False,
        rna_enabled=False,
        ml_enabled=False,
        save_history=False,
    )
    dual_settings = PipelineSettings(
        gc_min=35.0,
        gc_max=65.0,
        second_host="Saccharomyces cerevisiae",
        use_five_prime_dp_objective=False,
        rna_enabled=False,
        ml_enabled=False,
        save_history=True,
        results_dir=tmp_path,
    )
    r_base = run_pipeline("MKTAYIAKQR", HOST, base_settings)
    r_dual = run_pipeline("MKTAYIAKQR", HOST, dual_settings)

    # Disabled default preserves original behavior completely.
    assert r_base.ok and r_base.second_host is None
    assert all("log_score_host2" not in c.scores for c in r_base.candidates)

    # Dual host produces multi-point Pareto front with valid translation and authentic host-2 metrics.
    assert r_dual.ok and r_dual.second_host == "Saccharomyces cerevisiae"
    assert len(r_dual.pareto_front) >= 2
    assert "log_score_host2" in r_dual.final_ranking.result.active_objectives
    for c in r_dual.candidates:
        assert translate(c.dna) == "MKTAYIAKQR"
        assert c.flags.get("second_host") == "Saccharomyces cerevisiae"
        assert "log_score_host2" in c.scores and "usage_suitability_host2" in c.scores and "cai_host2" in c.scores

    # Verify genuine trade-off: best E. coli candidate != best S. cerevisiae candidate or strict anti-correlation on front.
    front_h1 = [c.log_score for c in r_dual.pareto_front]
    front_h2 = [c.scores["log_score_host2"] for c in r_dual.pareto_front]
    assert max(front_h1) > min(front_h1) and max(front_h2) > min(front_h2)

    # CSV and JSON exports preserve second-host fields.
    csv_path = tmp_path / "dual.csv"
    export_csv(r_dual.candidates, csv_path, host=r_dual.host, genetic_code_table=r_dual.genetic_code_table)
    df = read_candidates_csv(csv_path)
    assert set(df["second_host"]) == {"Saccharomyces cerevisiae"}
    assert df["log_score_host2"].tolist() == pytest.approx([c.scores["log_score_host2"] for c in r_dual.candidates], rel=1e-12)
    assert df["usage_suitability_host2"].tolist() == pytest.approx(
        [c.scores["usage_suitability_host2"] for c in r_dual.candidates], rel=1e-12
    )
    assert df["cai_host2"].tolist() == pytest.approx([c.scores["cai_host2"] for c in r_dual.candidates], rel=1e-12)

    assert r_dual.history_path is not None
    payload = json.loads(r_dual.history_path.read_text(encoding="utf-8"))
    assert payload["second_host"] == "Saccharomyces cerevisiae"
    assert payload["algorithm_configuration"]["second_host"] == "Saccharomyces cerevisiae"
    assert "log_score_host2" in payload["candidates"][0]["scores"]

    # Rejects same host or unknown second_host cleanly.
    same = run_pipeline("MKTAYIAKQR", HOST, PipelineSettings(second_host=HOST, save_history=False))
    assert not same.ok and same.errors
    bad = run_pipeline("MKTAYIAKQR", HOST, PipelineSettings(second_host="DoesNotExist", save_history=False))
    assert not bad.ok and bad.errors


def test_optimization_presets_suggest_exact_balanced_fast_and_warn_only_on_truncation(tmp_path):
    from core.codon_mapper import codon_options
    from core.codon_usage import load_codon_usage
    from core.gc_analyzer import GCConstraint, gc_count
    from core.motif_detector import MotifDetector, load_motifs
    from core.pareto_optimizer import pareto_front
    import itertools
    from services.pipeline import DEFAULT_CODON_USAGE_PATH, DEFAULT_MOTIFS_PATH, apply_preset, suggest_preset

    assert suggest_preset("MKTAYIAKQR") == "Exact"
    assert suggest_preset(50) == "Balanced"
    assert suggest_preset(200) == "Fast"

    # Exact preset on MKTAYIAKQR: uncapped, zero approximation warnings, matches exhaustive DP objectives.
    exact_settings = apply_preset(
        "Exact",
        PipelineSettings(
            gc_min=40.0,
            gc_max=65.0,
            rna_enabled=True,
            ml_enabled=False,
            save_history=False,
        ),
    )
    res_exact = run_pipeline("MKTAYIAKQR", HOST, exact_settings)
    assert res_exact.ok
    assert res_exact.active_preset == "Exact"
    assert res_exact.is_exact is True
    assert not any("approximate" in w.lower() for w in res_exact.warnings)
    assert any("Exact search" in n for n in res_exact.notes)

    # Verify MKTAYIAKQR Exact DP front matches independent exhaustive enumeration over (log_score, -rare, five_prime_mfe).
    usage = load_codon_usage(DEFAULT_CODON_USAGE_PATH, host=HOST)
    detector = MotifDetector(load_motifs(DEFAULT_MOTIFS_PATH))
    con = GCConstraint(40.0, 65.0, 30)
    exhaustive = []
    for tup in itertools.product(*(codon_options("MKTAYIAKQR"))):
        dna = "".join(tup)
        if con.satisfied(gc_count(dna)) and not detector.report(dna):
            fp = rna_structure.five_prime_mfe(dna, 30)
            vec = (
                round(usage.score_dna(dna), 9),
                -sum(usage.relative_adaptiveness(c) < 0.2 for c in tup),
                round(float(fp), 6),
            )
            exhaustive.append((dna, vec))
    exh_vecs = {vec for _, vec in pareto_front(exhaustive, lambda item: item[1])}
    dp_all_vecs = [
        (round(l.log_score, 9), -l.rare_codons, round(float(l.five_prime_mfe), 6))
        for l in res_exact.dp_result.labels
    ]
    dp_global_front = set(pareto_front(dp_all_vecs, lambda v: v))
    assert exh_vecs <= set(dp_all_vecs)
    assert dp_global_front == exh_vecs

    # Fast preset uses tighter limits and never claims Exact.
    fast_settings = PipelineSettings(preset="Fast", save_history=False, ml_enabled=False)
    assert fast_settings.archive_limit == 15 and fast_settings.pool_limit == 60
    res_fast = run_pipeline("MKTAYIAKQR", HOST, fast_settings)
    assert res_fast.ok and res_fast.active_preset == "Fast" and res_fast.is_exact is False

    # Tight cap that actually truncates produces explicit approximation warning, whereas Exact override on long protein safely falls back.
    capped = PipelineSettings(archive_limit=1, pool_limit=3, ml_enabled=False, save_history=False)
    res_capped = run_pipeline("MKTAYIAKQR", HOST, capped)
    assert res_capped.ok and res_capped.is_exact is False
    assert any("approximate" in w.lower() for w in res_capped.warnings)

    # Exact manual override on a >25 aa protein safely falls back to Balanced bounded mode and never labels itself Exact.
    long_prot = "MKTAYIAKQR" * 3  # 30 aa > EXACT_PRESET_MAX_AA
    res_fallback = run_pipeline(long_prot, HOST, PipelineSettings(preset="Exact", ml_enabled=False, rna_enabled=False, use_five_prime_dp_objective=False, save_history=False))
    assert res_fallback.ok
    assert res_fallback.is_exact is False
    assert "fallback" in res_fallback.active_preset.lower()
    assert any("approximate" in w.lower() for w in res_fallback.warnings)


def test_five_prime_leader_dp_pipeline_and_history(tmp_path):
    import itertools
    import json
    from core.codon_mapper import codon_options
    from core.codon_usage import load_codon_usage
    from core.gc_analyzer import GCConstraint, gc_count
    from core.motif_detector import MotifDetector, load_motifs
    from core.pareto_optimizer import pareto_front
    from services.pipeline import DEFAULT_CODON_USAGE_PATH, DEFAULT_MOTIFS_PATH

    leader = "CCCCCCCCCC"
    s_leader = PipelineSettings(
        gc_min=35.0,
        gc_max=65.0,
        five_prime_leader=leader,
        preset="Exact",
        ml_enabled=False,
        save_history=True,
        results_dir=tmp_path,
    )
    res_empty = run_pipeline(
        "MKTAYIAK",
        HOST,
        PipelineSettings(gc_min=35.0, gc_max=65.0, five_prime_leader="", preset="Exact", ml_enabled=False, save_history=False),
    )
    res_leader = run_pipeline("MKTAYIAK", HOST, s_leader)
    assert res_empty.ok and res_leader.ok
    # Empty leader reproduces normal leaderless 5' MFE; valid leader updates DP & candidate 5' MFE while matching exhaustive with leader.
    for c in res_leader.candidates:
        expected_fp = rna_structure.five_prime_mfe(c.dna, 30, leader)
        assert c.scores["dp_five_prime_mfe"] == pytest.approx(expected_fp, abs=1e-9)
        assert c.scores["five_prime_mfe"] == pytest.approx(expected_fp, abs=1e-9)

    usage = load_codon_usage(DEFAULT_CODON_USAGE_PATH, host=HOST)
    detector = MotifDetector(load_motifs(DEFAULT_MOTIFS_PATH))
    con = GCConstraint(35.0, 65.0, 24)
    exh = []
    for tup in itertools.product(*codon_options("MKTAYIAK")):
        dna = "".join(tup)
        if con.satisfied(gc_count(dna)) and not detector.report(dna):
            fp = rna_structure.five_prime_mfe(dna, 30, leader)
            exh.append((round(usage.score_dna(dna), 9), -sum(usage.relative_adaptiveness(c) < 0.2 for c in tup), round(float(fp), 6)))
    exh_front = set(pareto_front(exh, lambda v: v))
    dp_front = set(
        pareto_front(
            [(round(l.log_score, 9), -l.rare_codons, round(float(l.five_prime_mfe), 6)) for l in res_leader.dp_result.labels],
            lambda v: v,
        )
    )
    assert dp_front == exh_front

    # Propagated through history & metadata.
    assert res_leader.metadata["five_prime_leader"] == leader
    payload = json.loads(res_leader.history_path.read_text(encoding="utf-8"))
    assert payload["optimization_settings"]["five_prime_leader"] == leader
    assert payload["algorithm_configuration"]["five_prime_leader"] == leader

    # Invalid leaders rejected upfront.
    with pytest.raises(ValueError, match="A, C, G, and T only"):
        PipelineSettings(five_prime_leader="ACGU")
    with pytest.raises(ValueError, match="exceeds maximum 60"):
        PipelineSettings(five_prime_leader="A" * 61)


def test_protein_length_guard_and_runtime_estimator():
    from core.validator import DEFAULT_MAX_PROTEIN_LENGTH
    from services.pipeline import estimate_runtime

    assert DEFAULT_MAX_PROTEIN_LENGTH == 1500
    too_long = "M" + "K" * DEFAULT_MAX_PROTEIN_LENGTH
    res = run_pipeline(too_long, HOST, PipelineSettings(save_history=False))
    assert not res.ok
    assert any("1501 aa" in e and "1500 aa" in e for e in res.errors)
    assert res.timings_s.get("dp_optimization") is None  # rejected early before DP

    with pytest.raises(ValueError, match="max_protein_length"):
        PipelineSettings(max_protein_length=0)

    # Runtime estimate scales coherently with length, pool_limit, rna_top_n, and RNA enablement.
    serial_30 = estimate_runtime(30, PipelineSettings(rna_parallel=False, pool_limit=200))
    serial_60 = estimate_runtime(60, PipelineSettings(rna_parallel=False, pool_limit=200))
    serial_238 = estimate_runtime(238, PipelineSettings(rna_parallel=False, pool_limit=200))
    assert 2.0 <= serial_30.estimated_seconds <= 5.0
    assert 8.0 <= serial_60.estimated_seconds <= 14.0
    assert 90.0 <= serial_238.estimated_seconds <= 125.0

    par_238 = estimate_runtime(238, PipelineSettings(rna_parallel=True, pool_limit=200))
    top30_238 = estimate_runtime(238, PipelineSettings(rna_parallel=True, pool_limit=200, rna_top_n=30))
    no_rna_238 = estimate_runtime(238, PipelineSettings(rna_enabled=False))
    assert top30_238.estimated_seconds < par_238.estimated_seconds < serial_238.estimated_seconds
    assert no_rna_238.estimated_seconds < top30_238.estimated_seconds
    assert "machine-dependent" in serial_238.note.lower()
