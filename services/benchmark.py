"""Benchmarking suite comparing Greedy, Exhaustive (brute-force), and Multi-Objective DP.

Runs on short proteins (typically 6-10 amino acids) where exhaustive enumeration is safe
and feasible, measuring actual execution time, peak Python memory (`tracemalloc`), states
explored and pruned, candidate counts, objective values, and whether DP matches exhaustive
Pareto-front results.
"""
from __future__ import annotations

import csv
import itertools
import math
import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Optional, Sequence, Union

import pandas as pd

from core.backtracking import reconstruct_dna
from core.codon_mapper import codon_options, translate
from core.codon_usage import CodonUsageTable, load_codon_usage
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import GCConstraint, gc_count, gc_percent, window_violations
from core.motif_detector import MotifDetector, load_motifs
from core.pareto_optimizer import pareto_front
from core.validator import normalize_sequence
from services import rna_structure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USAGE_PATH = PROJECT_ROOT / "data" / "codon_usage.csv"
DEFAULT_MOTIFS_PATH = PROJECT_ROOT / "data" / "undesirable_motifs.csv"
DEFAULT_BENCHMARK_CSV = PROJECT_ROOT / "results" / "benchmark_results.csv"

DEFAULT_BENCHMARK_PROTEINS = (
    "MKTAYI",      # 6 aa
    "MKTAYIAK",    # 8 aa
    "MKTAYIAKQR",  # 10 aa
)
DEFAULT_MAX_EXHAUSTIVE_SPACE = 50_000


@dataclass(frozen=True)
class BenchmarkSettings:
    host: str = "Escherichia coli K-12"
    gc_min: float = 40.0
    gc_max: float = 65.0
    window_size: Optional[int] = None
    window_gc_min: Optional[float] = None
    window_gc_max: Optional[float] = None
    rare_threshold: float = 0.2
    min_relative_adaptiveness: float = 0.0
    use_five_prime_mfe: bool = True
    five_prime_nt: int = 30
    dp_archive_limit: Optional[int] = None  # None = exact DP for rigorous verification against exhaustive
    max_exhaustive_space: int = DEFAULT_MAX_EXHAUSTIVE_SPACE
    measure_memory: bool = True

    def __post_init__(self) -> None:
        if self.max_exhaustive_space < 1:
            raise ValueError("max_exhaustive_space must be >= 1")
        if not 0 <= self.gc_min <= self.gc_max <= 100:
            raise ValueError(f"invalid GC interval [{self.gc_min}, {self.gc_max}]")


@dataclass
class MethodBenchmark:
    protein: str
    length_aa: int
    search_space: int
    method: str  # "greedy" | "exhaustive" | "dp"
    status: str  # "ok" | "infeasible" | "skipped"
    execution_time_s: float
    peak_memory_kb: float
    states_explored: int
    states_pruned: int
    candidates_generated: int
    pareto_front_size: int
    max_log_score: Optional[float] = None
    min_rare_codons: Optional[int] = None
    max_five_prime_mfe: Optional[float] = None
    matches_exhaustive: Optional[bool] = None
    approximate: bool = False
    note: str = ""
    front_vectors: list[tuple[float, ...]] = field(default_factory=list, repr=False)


@dataclass
class BenchmarkReport:
    timestamp: str
    host: str
    objectives: tuple[str, ...]
    settings: BenchmarkSettings
    entries: list[MethodBenchmark] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for e in self.entries:
            rows.append({
                "protein": e.protein,
                "length_aa": e.length_aa,
                "search_space": e.search_space,
                "method": e.method,
                "status": e.status,
                "execution_time_s": e.execution_time_s,
                "peak_memory_kb": e.peak_memory_kb,
                "states_explored": e.states_explored,
                "states_pruned": e.states_pruned,
                "candidates_generated": e.candidates_generated,
                "pareto_front_size": e.pareto_front_size,
                "max_log_score": e.max_log_score,
                "min_rare_codons": e.min_rare_codons,
                "max_five_prime_mfe": e.max_five_prime_mfe,
                "matches_exhaustive": e.matches_exhaustive,
                "approximate": e.approximate,
                "note": e.note,
            })
        return pd.DataFrame(rows)


def _rounded_vectors(vectors: Iterable[tuple[float, ...]]) -> set[tuple[float, ...]]:
    return {tuple(round(float(v), 6) for v in vec) for vec in vectors}


def _run_with_memory(measure: bool, fn):
    if not measure:
        t0 = perf_counter()
        out = fn()
        return out, perf_counter() - t0, 0.0
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    t0 = perf_counter()
    try:
        out = fn()
        dt = perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return out, dt, peak / 1024.0


def _score_dna(
    codons: Sequence[str],
    usage: CodonUsageTable,
    rare_threshold: float,
    use_five_prime: bool,
    five_prime_nt: int,
) -> tuple[float, int, Optional[float]]:
    ls = sum(usage.log_frequency(c) for c in codons)
    rare = sum(1 for c in codons if usage.relative_adaptiveness(c) < rare_threshold)
    fp = rna_structure.five_prime_mfe("".join(codons), five_prime_nt) if use_five_prime else None
    return ls, rare, fp


def _vec(ls: float, rare: int, fp: Optional[float], use_five_prime: bool) -> tuple[float, ...]:
    return (ls, -float(rare), float(fp)) if (use_five_prime and fp is not None) else (ls, -float(rare))


def _greedy_benchmark(
    prot: str,
    search_space: int,
    usage: CodonUsageTable,
    detector: MotifDetector,
    settings: BenchmarkSettings,
    use_five_prime: bool,
) -> MethodBenchmark:
    def _exec():
        codons = [usage.allowed_codons(aa, settings.min_relative_adaptiveness)[0] for aa in prot]
        dna = "".join(codons)
        gc_ok = GCConstraint(settings.gc_min, settings.gc_max, len(dna)).satisfied(gc_count(dna))
        motif_ok = detector.is_clean(dna)
        win_ok = True
        if settings.window_size is not None and len(dna) >= settings.window_size:
            w_lo = settings.gc_min if settings.window_gc_min is None else settings.window_gc_min
            w_hi = settings.gc_max if settings.window_gc_max is None else settings.window_gc_max
            win_ok = not window_violations(dna, settings.window_size, w_lo, w_hi)
        ls, rare, fp = _score_dna(codons, usage, settings.rare_threshold, use_five_prime, settings.five_prime_nt)
        return dna, codons, (gc_ok and motif_ok and win_ok), ls, rare, fp

    (dna, codons, feasible, ls, rare, fp), dt, mem_kb = _run_with_memory(settings.measure_memory, _exec)
    vec = _vec(ls, rare, fp, use_five_prime)
    note = "" if feasible else "greedy choice violated GC or motif hard constraint"
    return MethodBenchmark(
        protein=prot,
        length_aa=len(prot.rstrip("*")),
        search_space=search_space,
        method="greedy",
        status="ok" if feasible else "infeasible",
        execution_time_s=dt,
        peak_memory_kb=mem_kb,
        states_explored=len(codons),
        states_pruned=0,
        candidates_generated=1 if feasible else 0,
        pareto_front_size=1 if feasible else 0,
        max_log_score=ls if feasible else None,
        min_rare_codons=rare if feasible else None,
        max_five_prime_mfe=fp if (feasible and use_five_prime) else None,
        matches_exhaustive=None,
        approximate=True,
        note=note,
        front_vectors=[vec] if feasible else [],
    )


def _exhaustive_benchmark(
    prot: str,
    options: list[tuple[str, ...]],
    search_space: int,
    usage: CodonUsageTable,
    detector: MotifDetector,
    settings: BenchmarkSettings,
    use_five_prime: bool,
) -> MethodBenchmark:
    if search_space > settings.max_exhaustive_space:
        return MethodBenchmark(
            protein=prot,
            length_aa=len(prot.rstrip("*")),
            search_space=search_space,
            method="exhaustive",
            status="skipped",
            execution_time_s=0.0,
            peak_memory_kb=0.0,
            states_explored=0,
            states_pruned=0,
            candidates_generated=0,
            pareto_front_size=0,
            note=f"search space {search_space:,} exceeds safety limit {settings.max_exhaustive_space:,}",
        )

    gc_con = GCConstraint(settings.gc_min, settings.gc_max, 3 * len(options))
    w_lo = settings.gc_min if settings.window_gc_min is None else settings.window_gc_min
    w_hi = settings.gc_max if settings.window_gc_max is None else settings.window_gc_max

    def _exec():
        feasible_rows: list[tuple[str, float, int, Optional[float], tuple[float, ...]]] = []
        pruned = 0
        explored = 0
        for combo in itertools.product(*options):
            explored += 1
            dna = "".join(combo)
            if not gc_con.satisfied(gc_count(dna)) or not detector.is_clean(dna):
                pruned += 1
                continue
            if settings.window_size is not None and len(dna) >= settings.window_size:
                if window_violations(dna, settings.window_size, w_lo, w_hi):
                    pruned += 1
                    continue
            ls, rare, fp = _score_dna(combo, usage, settings.rare_threshold, use_five_prime, settings.five_prime_nt)
            feasible_rows.append((dna, ls, rare, fp, _vec(ls, rare, fp, use_five_prime)))
        front = pareto_front(feasible_rows, key=lambda r: r[4]) if feasible_rows else []
        return explored, pruned, feasible_rows, front

    (explored, pruned, feasible_rows, front), dt, mem_kb = _run_with_memory(settings.measure_memory, _exec)
    return MethodBenchmark(
        protein=prot,
        length_aa=len(prot.rstrip("*")),
        search_space=search_space,
        method="exhaustive",
        status="ok" if front else "infeasible",
        execution_time_s=dt,
        peak_memory_kb=mem_kb,
        states_explored=explored,
        states_pruned=pruned,
        candidates_generated=len(feasible_rows),
        pareto_front_size=len(front),
        max_log_score=max((r[1] for r in front), default=None),
        min_rare_codons=min((r[2] for r in front), default=None),
        max_five_prime_mfe=max((r[3] for r in front if r[3] is not None), default=None) if use_five_prime else None,
        matches_exhaustive=True if front else None,
        approximate=False,
        note="" if front else "no sequence satisfied all hard constraints",
        front_vectors=[r[4] for r in front],
    )


def _dp_benchmark(
    prot: str,
    search_space: int,
    usage: CodonUsageTable,
    detector: MotifDetector,
    settings: BenchmarkSettings,
    use_five_prime: bool,
    exhaustive_entry: MethodBenchmark,
) -> MethodBenchmark:
    objectives = ("log_score", "rare_codons", "five_prime_mfe") if use_five_prime else ("log_score", "rare_codons")
    dp_cfg = DPSettings(
        gc_min=settings.gc_min,
        gc_max=settings.gc_max,
        window_size=settings.window_size,
        window_gc_min=settings.window_gc_min,
        window_gc_max=settings.window_gc_max,
        archive_limit=settings.dp_archive_limit,
        min_relative_adaptiveness=settings.min_relative_adaptiveness,
        rare_threshold=settings.rare_threshold,
        objectives=objectives,
        five_prime_nt=settings.five_prime_nt,
        five_prime_prefix_limit=None if settings.dp_archive_limit is None else 2000,
    )

    def _exec():
        res = optimize(prot, usage, detector, dp_cfg)
        front = pareto_front(res.labels, key=lambda r: r.objectives) if res.labels else []
        # Verify reconstruction & translation for every front label.
        for lab in front:
            dna = reconstruct_dna(lab)
            if translate(dna, usage.table_id) != prot:
                raise AssertionError(f"DP reconstruction translation mismatch for {prot}")
        return res, front

    (res, front), dt, mem_kb = _run_with_memory(settings.measure_memory, _exec)

    matches: Optional[bool] = None
    if exhaustive_entry.status == "ok":
        dp_vecs = _rounded_vectors(r.objectives for r in front)
        ex_vecs = _rounded_vectors(exhaustive_entry.front_vectors)
        matches = dp_vecs == ex_vecs
    elif exhaustive_entry.status == "infeasible":
        matches = not res.ok

    return MethodBenchmark(
        protein=prot,
        length_aa=len(prot.rstrip("*")),
        search_space=search_space,
        method="dp",
        status="ok" if res.ok else "infeasible",
        execution_time_s=dt,
        peak_memory_kb=mem_kb,
        states_explored=res.stats.states_explored,
        states_pruned=res.stats.pruned_total,
        candidates_generated=len(res.labels),
        pareto_front_size=len(front),
        max_log_score=max((r.log_score for r in front), default=None),
        min_rare_codons=min((r.rare_codons for r in front), default=None),
        max_five_prime_mfe=(
            max((r.five_prime_mfe for r in front if r.five_prime_mfe is not None), default=None)
            if use_five_prime
            else None
        ),
        matches_exhaustive=matches,
        approximate=res.approximate,
        note="; ".join(res.messages),
        front_vectors=[tuple(r.objectives) for r in front],
    )


def run_benchmark(
    proteins: Sequence[str] = DEFAULT_BENCHMARK_PROTEINS,
    usage: Optional[CodonUsageTable] = None,
    detector: Optional[MotifDetector] = None,
    settings: Optional[BenchmarkSettings] = None,
) -> BenchmarkReport:
    """Run Greedy vs Exhaustive vs DP benchmarks on short proteins."""
    settings = settings or BenchmarkSettings()
    if usage is None:
        usage = load_codon_usage(DEFAULT_USAGE_PATH, settings.host)
    if detector is None:
        detector = MotifDetector(load_motifs(DEFAULT_MOTIFS_PATH) if DEFAULT_MOTIFS_PATH.is_file() else ())

    rna_ok = rna_structure.get_status().available
    use_five_prime = settings.use_five_prime_mfe and rna_ok
    objectives = ("log_score", "rare_codons", "five_prime_mfe") if use_five_prime else ("log_score", "rare_codons")

    entries: list[MethodBenchmark] = []
    for raw_prot in proteins:
        prot = normalize_sequence(raw_prot)
        options = [usage.allowed_codons(aa, settings.min_relative_adaptiveness) for aa in prot]
        search_space = math.prod(len(o) for o in options)

        greedy_entry = _greedy_benchmark(prot, search_space, usage, detector, settings, use_five_prime)
        ex_entry = _exhaustive_benchmark(prot, options, search_space, usage, detector, settings, use_five_prime)
        dp_entry = _dp_benchmark(prot, search_space, usage, detector, settings, use_five_prime, ex_entry)
        if greedy_entry.status == "ok" and ex_entry.status == "ok":
            greedy_entry.matches_exhaustive = (
                _rounded_vectors(greedy_entry.front_vectors) == _rounded_vectors(ex_entry.front_vectors)
            )
        entries.extend([greedy_entry, ex_entry, dp_entry])

    return BenchmarkReport(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        host=usage.host,
        objectives=objectives,
        settings=settings,
        entries=entries,
    )


def export_benchmark_csv(report: BenchmarkReport, path: Union[str, Path] = DEFAULT_BENCHMARK_CSV) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = report.to_dataframe()
    df.to_csv(out, index=False, quoting=csv.QUOTE_MINIMAL)
    return out


def build_benchmark_figures(report: BenchmarkReport) -> dict[str, Any]:
    """Build Plotly comparison figures (runtime, states, and Pareto front size)."""
    import plotly.express as px

    df = report.to_dataframe()
    active = df[df["status"] != "skipped"].copy()
    fig_runtime = px.bar(
        active,
        x="protein",
        y="execution_time_s",
        color="method",
        barmode="group",
        title="Execution Time: Greedy vs Exhaustive vs Multi-Objective DP",
        labels={"protein": "Protein Sequence", "execution_time_s": "Execution Time (s)", "method": "Method"},
        text_auto=True,
    )
    fig_runtime.update_traces(texttemplate="%{y:.4f}", textposition="outside")
    states_df = active[[m in ("exhaustive", "dp") for m in active["method"]]]
    fig_states = px.bar(
        states_df,
        x="protein",
        y="states_explored",
        color="method",
        barmode="group",
        title="Search States Explored: Exhaustive vs DP",
        labels={"protein": "Protein Sequence", "states_explored": "States / Combinations Explored", "method": "Method"},
        text_auto=True,
    )
    fig_front = px.bar(
        active,
        x="protein",
        y="pareto_front_size",
        color="method",
        barmode="group",
        title="Pareto Front Size Recovered",
        labels={"protein": "Protein Sequence", "pareto_front_size": "Non-Dominated Solutions", "method": "Method"},
        text_auto=True,
    )
    return {"runtime": fig_runtime, "states": fig_states, "pareto_size": fig_front}
