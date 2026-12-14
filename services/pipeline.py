"""Unified end-to-end codon optimization pipeline.

Coordinates protein validation, host codon-table retrieval, multi-objective dynamic programming
(with optional 5' mRNA secondary-structure objective), backtracking reconstruction, hard-constraint
verification (translation, GC bounds, sliding-window GC, Aho-Corasick motifs), RNA sequence
generation and ViennaRNA folding, optional ML scoring, final Pareto ranking, and run history
persistence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Optional, Union
import uuid

from core.candidate_manager import Candidate, CandidateManager, SelectionReport
from core.codon_mapper import translate
from core.codon_usage import CodonUsageTable, load_project_hosts
from core.dp_optimizer import DPResult, DPSettings, optimize
from core.motif_detector import Motif, MotifDetector, load_motifs, parse_custom_motifs
from core.sequence_evaluator import EvaluationSettings, evaluate_candidates
from core.validator import STOP, ValidationResult, validate_genetic_code, validate_protein
from ml import model_validator as mv
from ml.feature_extractor import FeatureExtractor
from ml.ml_scorer import ModelStatus, annotate_with_ml, load_scorer, model_status
from services import history as history_service
from services import rna_structure
from services.ranking import (
    DEFAULT_OBJECTIVES as DEFAULT_RANKING_OBJECTIVES,
    FinalRanking,
    RankingResult,
    RankingSettings,
    SearchLimits,
    rank_candidates,
)
from services.rna_structure import RNASettings, RNAStatus, dna_to_rna

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CODON_USAGE_PATH = DEFAULT_DATA_DIR / "codon_usage.csv"
DEFAULT_MOTIFS_PATH = DEFAULT_DATA_DIR / "undesirable_motifs.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

PIPELINE_RANKING_OBJECTIVES = (
    "usage_suitability",
    "gc_suitability",
    "five_prime_mfe",
    "rna_suitability",
    "ml_score",
)


@dataclass(frozen=True)
class PipelineSettings:
    genetic_code_table: int = 1
    stop_policy: str = "terminal"  # "terminal" | "strip" | "reject"
    gc_min: float = 40.0
    gc_max: float = 60.0
    window_size: Optional[int] = None
    window_gc_min: Optional[float] = None
    window_gc_max: Optional[float] = None
    min_relative_adaptiveness: float = 0.0
    rare_threshold: float = 0.2
    archive_limit: Optional[int] = 50
    pool_limit: int = 200
    min_codon_distance: int = 0
    # DP 5' RNA objective (~30 nt opening region)
    use_five_prime_dp_objective: bool = True
    five_prime_nt: int = 30
    five_prime_prefix_limit: Optional[int] = 2000
    # Motifs
    motifs_enabled: bool = True
    motif_categories: Optional[tuple[str, ...]] = None
    custom_motifs: str = ""
    custom_motifs_both_strands: bool = False
    # Post-DP RNA analysis
    rna_enabled: bool = True
    rna_window: Optional[int] = None
    rna_mfe_per_nt_min: Optional[float] = None
    rna_mfe_per_nt_max: Optional[float] = None
    rna_softness: float = 0.1
    rna_ensemble: bool = False
    # Optional ML scoring (never modifies codons or overrides hard constraints)
    ml_enabled: bool = True
    ml_allow_out_of_domain: bool = False
    # Final ranking
    ranking_objectives: tuple[str, ...] = PIPELINE_RANKING_OBJECTIVES
    ranking_weights: Optional[dict[str, float]] = None
    sort_by: str = "pareto"
    top_k: Optional[int] = None
    # Paths & persistence
    record_id: str = "seq"
    save_history: bool = True
    results_dir: Optional[Path] = None
    codon_usage_path: Optional[Path] = None
    hosts_dir: Optional[Path] = None
    motifs_path: Optional[Path] = None
    model_path: Optional[Path] = None
    metadata_path: Optional[Path] = None

    def __post_init__(self) -> None:
        validate_genetic_code(self.genetic_code_table)
        if not 0 <= self.gc_min <= self.gc_max <= 100:
            raise ValueError(f"GC interval must satisfy 0 <= min <= max <= 100, got [{self.gc_min}, {self.gc_max}]")
        if self.window_size is not None:
            if self.window_size < 3:
                raise ValueError("window_size must be >= 3 nt")
            w_lo = self.gc_min if self.window_gc_min is None else self.window_gc_min
            w_hi = self.gc_max if self.window_gc_max is None else self.window_gc_max
            if not 0 <= w_lo <= w_hi <= 100:
                raise ValueError(f"window GC interval must satisfy 0 <= min <= max <= 100, got [{w_lo}, {w_hi}]")
        if not 0 <= self.min_relative_adaptiveness <= 1:
            raise ValueError("min_relative_adaptiveness must be in [0, 1]")
        if not 0 <= self.rare_threshold <= 1:
            raise ValueError("rare_threshold must be in [0, 1]")
        if self.archive_limit is not None and self.archive_limit < 1:
            raise ValueError("archive_limit must be >= 1 or None")
        if self.pool_limit < 1:
            raise ValueError("pool_limit must be >= 1")
        if self.min_codon_distance < 0:
            raise ValueError("min_codon_distance must be >= 0")
        if self.five_prime_nt < 3:
            raise ValueError("five_prime_nt must be >= 3")
        # Validate nested settings upfront so errors surface immediately.
        RNASettings(
            enabled=self.rna_enabled,
            window=self.rna_window,
            mfe_per_nt_min=self.rna_mfe_per_nt_min,
            mfe_per_nt_max=self.rna_mfe_per_nt_max,
            softness=self.rna_softness,
            five_prime_nt=self.five_prime_nt,
            ensemble=self.rna_ensemble,
        )
        RankingSettings(
            objectives=self.ranking_objectives,
            weights=self.ranking_weights,
            sort_by=self.sort_by,
            min_codon_distance=self.min_codon_distance,
            top_k=self.top_k,
        )


@dataclass
class PipelineResult:
    ok: bool
    run_id: str
    timestamp: str
    protein_input: str
    protein: str
    host: str
    genetic_code_table: int
    settings: PipelineSettings
    validation: Optional[ValidationResult] = None
    dp_result: Optional[DPResult] = None
    selection_report: Optional[SelectionReport] = None
    final_ranking: Optional[FinalRanking] = None
    candidates: list[Candidate] = field(default_factory=list)
    pareto_front: list[Candidate] = field(default_factory=list)
    rejected: list[tuple[Candidate, list[str]]] = field(default_factory=list)
    rna_sequences: dict[str, str] = field(default_factory=dict)
    rna_status: Optional[RNAStatus] = None
    ml_status: Optional[ModelStatus] = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    history_path: Optional[Path] = None


def available_hosts(
    codon_usage_path: Optional[Union[str, Path]] = None,
    hosts_dir: Optional[Union[str, Path]] = None,
    table_id: int = 1,
) -> dict[str, CodonUsageTable]:
    """Load all verified host codon usage tables available to the pipeline."""
    usage_path = Path(codon_usage_path) if codon_usage_path else DEFAULT_CODON_USAGE_PATH
    return load_project_hosts(usage_path, hosts_dir=hosts_dir, table_id=table_id)


def _resolve_host_table(
    host: str,
    codon_usage_path: Optional[Path],
    hosts_dir: Optional[Path],
    table_id: int,
) -> tuple[CodonUsageTable, dict[str, CodonUsageTable]]:
    tables = available_hosts(codon_usage_path, hosts_dir, table_id=table_id)
    by_lower = {name.strip().lower(): table for name, table in tables.items()}
    key = str(host).strip().lower()
    if key not in by_lower:
        raise ValueError(f"host {host!r} not found; available hosts: {sorted(tables)}")
    return by_lower[key], tables


def _build_motif_detector(settings: PipelineSettings) -> tuple[MotifDetector, Optional[Path]]:
    motifs: list[Motif] = []
    motifs_path = Path(settings.motifs_path) if settings.motifs_path else DEFAULT_MOTIFS_PATH
    if settings.motifs_enabled and motifs_path.is_file():
        motifs.extend(load_motifs(motifs_path, categories=settings.motif_categories))
    if settings.custom_motifs.strip():
        motifs.extend(parse_custom_motifs(settings.custom_motifs, both_strands=settings.custom_motifs_both_strands))
    return MotifDetector(motifs), motifs_path if motifs_path.is_file() else None


def _score_with_optional_ml(
    valid: list[Candidate],
    host: str,
    tables: dict[str, CodonUsageTable],
    settings: PipelineSettings,
) -> tuple[ModelStatus, Optional[str]]:
    if not settings.ml_enabled:
        return ModelStatus(False, "ML scoring disabled in settings"), "ML scoring skipped: disabled in settings"

    disk_status = model_status(settings.model_path, settings.metadata_path)
    if not disk_status.available:
        return disk_status, f"ML scoring skipped: {disk_status.message}"

    try:
        meta = mv.load_metadata(settings.metadata_path)
    except mv.ModelError as exc:
        st = ModelStatus(False, f"ML metadata could not be read: {exc}")
        return st, st.message

    schema = meta.schema
    schema_tables = [tables[h] for h in schema.hosts if h in tables]
    if len(schema_tables) != len(schema.hosts):
        missing = [h for h in schema.hosts if h not in tables]
        st = ModelStatus(False, f"ML model expects host table(s) not loaded: {missing}")
        return st, st.message

    try:
        extractor = FeatureExtractor(
            schema_tables,
            groups=schema.groups,
            rare_threshold=schema.rare_threshold,
            rna_window=schema.rna_window,
            rna_five_prime_nt=schema.rna_five_prime_nt if "rna" in schema.groups else 30,
        )
    except Exception as exc:
        st = ModelStatus(False, f"ML feature extractor could not be initialized: {exc}")
        return st, st.message

    scorer, status = load_scorer(extractor, settings.model_path, settings.metadata_path)
    if scorer is None:
        return status, status.message

    if host not in schema.hosts:
        for c in valid:
            c.flags.update(
                ml_usable=False,
                ml_supported_host=False,
                ml_in_domain=False,
                ml_warnings=[f"host {host!r} is outside the ML model's trained hosts {list(schema.hosts)}"],
                ml_model_version=status.model_version,
                ml_target_semantics=status.target_semantics,
            )
        note = f"ML scoring skipped for host {host!r}: model was trained only on {list(schema.hosts)}"
        return status, note

    _, msg = annotate_with_ml(scorer, valid, host, allow_out_of_domain=settings.ml_allow_out_of_domain)
    return status, msg


def run_pipeline(
    protein: str,
    host: str = "Escherichia coli K-12",
    settings: Optional[PipelineSettings] = None,
) -> PipelineResult:
    """Execute the full MOCOUDPSGD codon optimization pipeline."""
    t_start = perf_counter()
    timings: dict[str, float] = {}
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if settings is None:
        settings = PipelineSettings()

    result = PipelineResult(
        ok=False,
        run_id=run_id,
        timestamp=timestamp,
        protein_input=str(protein),
        protein="",
        host=str(host),
        genetic_code_table=settings.genetic_code_table,
        settings=settings,
    )

    # 1. Validate protein sequence.
    t0 = perf_counter()
    val = validate_protein(
        protein,
        table_id=settings.genetic_code_table,
        stop_policy=settings.stop_policy,
        record_id=settings.record_id,
    )
    timings["validation"] = perf_counter() - t0
    result.validation = val
    result.warnings.extend(val.warnings)
    if not val.ok:
        result.errors.extend(val.errors)
        timings["total"] = perf_counter() - t_start
        result.timings_s = timings
        return result

    target_protein = val.protein_with_stop
    result.protein = target_protein

    # 2 & 3. Validate host organism and retrieve codon usage table.
    t0 = perf_counter()
    try:
        usage, all_tables = _resolve_host_table(
            host, settings.codon_usage_path, settings.hosts_dir, settings.genetic_code_table
        )
    except ValueError as exc:
        result.errors.append(str(exc))
        timings["host_lookup"] = perf_counter() - t0
        timings["total"] = perf_counter() - t_start
        result.timings_s = timings
        return result
    result.host = usage.host
    result.warnings.extend(usage.warnings)

    try:
        detector, motifs_path_used = _build_motif_detector(settings)
    except ValueError as exc:
        result.errors.append(f"invalid motif configuration: {exc}")
        timings["host_lookup"] = perf_counter() - t0
        timings["total"] = perf_counter() - t_start
        result.timings_s = timings
        return result
    timings["host_lookup"] = perf_counter() - t0

    # 4. Execute Dynamic Programming optimization.
    t0 = perf_counter()
    rna_stat = rna_structure.get_status()
    dp_objectives = ["log_score", "rare_codons"]
    if settings.use_five_prime_dp_objective:
        if rna_stat.available:
            dp_objectives.append("five_prime_mfe")
        else:
            result.warnings.append(
                f"5' RNA DP objective skipped ({rna_stat.message}); running DP with codon usage and rare-codon objectives only"
            )

    dp_settings = DPSettings(
        gc_min=settings.gc_min,
        gc_max=settings.gc_max,
        window_size=settings.window_size,
        window_gc_min=settings.window_gc_min,
        window_gc_max=settings.window_gc_max,
        archive_limit=settings.archive_limit,
        min_relative_adaptiveness=settings.min_relative_adaptiveness,
        rare_threshold=settings.rare_threshold,
        objectives=tuple(dp_objectives),
        five_prime_nt=settings.five_prime_nt,
        five_prime_prefix_limit=settings.five_prime_prefix_limit,
    )
    dp_res = optimize(target_protein, usage, detector, dp_settings)
    timings["dp_optimization"] = perf_counter() - t0
    result.dp_result = dp_res
    for msg in dp_res.messages:
        if dp_res.ok:
            result.warnings.append(msg)
        else:
            result.errors.append(msg)
    if not dp_res.ok:
        timings["total"] = perf_counter() - t_start
        result.timings_s = timings
        return result

    # 5. Backtracking & candidate pool selection.
    t0 = perf_counter()
    mgr = CandidateManager(
        protein=target_protein,
        record_id=settings.record_id,
        pool_limit=settings.pool_limit,
        gc_target=(settings.gc_min, settings.gc_max),
        min_codon_distance=settings.min_codon_distance,
    )
    mgr.add_labels(dp_res.labels)
    selected = mgr.select()
    result.selection_report = mgr.report
    timings["backtracking"] = perf_counter() - t0

    # 6-12. Hard-constraint verification, translation check, RNA generation & ViennaRNA folding.
    t0 = perf_counter()
    eval_stop_policy = "require" if target_protein.endswith(STOP) else "forbid"
    eval_settings = EvaluationSettings.from_dp(dp_settings, stop_policy=eval_stop_policy)
    rna_cfg = RNASettings(
        enabled=settings.rna_enabled,
        window=settings.rna_window,
        mfe_per_nt_min=settings.rna_mfe_per_nt_min,
        mfe_per_nt_max=settings.rna_mfe_per_nt_max,
        softness=settings.rna_softness,
        five_prime_nt=settings.five_prime_nt,
        ensemble=settings.rna_ensemble,
    )
    valid, rejected = evaluate_candidates(selected, usage, detector, eval_settings, rna_settings=rna_cfg)

    # Explicit translation verification & RNA sequence generation for every valid candidate.
    verified_valid: list[Candidate] = []
    for c in valid:
        translated = translate(c.dna, usage.table_id)
        if translated != target_protein:
            c.flags["valid"] = False
            failed_list = c.flags.get("failed_constraints")
            if isinstance(failed_list, list):
                failed_list.append("translation")
            else:
                c.flags["failed_constraints"] = ["translation"]
            rejected.append((c, [f"translation check failed: got {translated!r}, expected {target_protein!r}"]))
            continue
        rna_seq = dna_to_rna(c.dna)
        c.flags["rna_sequence"] = rna_seq
        result.rna_sequences[c.id] = rna_seq
        verified_valid.append(c)

    result.rna_status = rna_structure.get_status() if not settings.rna_enabled else (
        RNAStatus(
            rna_stat.available,
            str(valid[0].flags.get("rna_status", rna_stat.message)) if valid else rna_stat.message,
            rna_stat.version,
        )
    )
    if settings.rna_enabled and not result.rna_status.available:
        result.warnings.append(result.rna_status.message)
    timings["evaluation_and_rna"] = perf_counter() - t0

    # 13 & 14. Optional ML scoring (graceful degradation if no model or incompatible).
    t0 = perf_counter()
    ml_stat, ml_note = _score_with_optional_ml(verified_valid, usage.host, all_tables, settings)
    result.ml_status = ml_stat
    if ml_note:
        result.notes.append(ml_note)
    if ml_stat.available and not ml_stat.biological_validation_complete:
        result.notes.append(
            "ML biological validation is incomplete: predictions reflect held-out dataset fit only and never override hard constraints."
        )
    timings["ml_scoring"] = perf_counter() - t0

    # 15 & 16. Final multi-objective ranking & Pareto front generation.
    t0 = perf_counter()
    rank_cfg = RankingSettings(
        objectives=settings.ranking_objectives,
        weights=settings.ranking_weights,
        sort_by=settings.sort_by,
        min_codon_distance=settings.min_codon_distance,
        top_k=settings.top_k,
    )
    limits = SearchLimits.from_runs(dp_res, mgr)
    ranking_res: RankingResult = rank_candidates(verified_valid, rank_cfg, search_limits=limits) if verified_valid else RankingResult(search_limits=limits)
    final_ranking = FinalRanking(result=ranking_res, valid=verified_valid, rejected=rejected)
    if rejected:
        final_ranking.messages.append(f"{len(rejected)} candidate(s) rejected by hard constraints")
    final_ranking.messages.extend(ranking_res.messages)

    result.final_ranking = final_ranking
    result.candidates = ranking_res.ranked
    result.pareto_front = ranking_res.front
    result.rejected = rejected
    result.notes.extend(ranking_res.notes)
    if ranking_res.statement:
        result.notes.append(ranking_res.statement)
    for msg in ranking_res.messages:
        if "skipped" in msg:
            result.notes.append(msg)
    result.ok = bool(result.candidates)
    if not result.ok:
        result.errors.append("no valid candidates survived post-DP verification")
    timings["ranking"] = perf_counter() - t0

    # 17. Reproducibility metadata & history saving.
    usage_path = Path(settings.codon_usage_path) if settings.codon_usage_path else DEFAULT_CODON_USAGE_PATH
    result.metadata = {
        "codon_usage_path": str(usage_path),
        "codon_usage_sha256": history_service.file_sha256(usage_path),
        "motifs_path": str(motifs_path_used) if motifs_path_used else None,
        "motifs_sha256": history_service.file_sha256(motifs_path_used) if motifs_path_used else None,
        "ml_model_version": ml_stat.model_version,
        "ml_model_type": ml_stat.model_type,
        "ml_target_semantics": ml_stat.target_semantics,
        "ml_biological_validation_complete": ml_stat.biological_validation_complete,
        "library_versions": history_service.collect_library_versions(),
    }

    timings["total"] = perf_counter() - t_start
    result.timings_s = timings

    if settings.save_history and result.ok:
        t0 = perf_counter()
        result.history_path = history_service.save_run(result, settings.results_dir)
        timings["history_save"] = perf_counter() - t0
        timings["total"] = perf_counter() - t_start

    return result
