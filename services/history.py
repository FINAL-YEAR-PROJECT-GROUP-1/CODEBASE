"""Run history and reproducibility persistence under `results/`.

Each completed pipeline run can be saved as a self-contained JSON record containing inputs,
settings, algorithm configuration, dataset/model/library versions, search statistics, execution
timings, generated candidates with metrics and Pareto rankings, warnings, and validation status.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from ml import model_validator as mv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def _json_safe(value: Any) -> Any:
    """Recursively convert values into strict JSON-compatible types (NaN/Inf -> None, Paths portable)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return mv.to_project_relative_path(value, PROJECT_ROOT)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return str(value)


def collect_git_commit(project_root: Path = PROJECT_ROOT) -> Optional[str]:
    """Return current HEAD commit SHA-1 when inside a Git repository, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except Exception:
        pass
    return None


def file_sha256(path: Union[str, Path]) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect_library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg, mod_name in (
        ("biopython", "Bio"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn"),
        ("joblib", "joblib"),
        ("ViennaRNA", "RNA"),
        ("plotly", "plotly"),
        ("streamlit", "streamlit"),
    ):
        try:
            mod = __import__(mod_name)
            versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[pkg] = "unavailable"
    return versions


def _serialize_candidate(c: Any, rna_seq: Optional[str] = None) -> dict[str, Any]:
    return _json_safe({
        "id": c.id,
        "dna": c.dna,
        "rna": rna_seq if rna_seq is not None else c.flags.get("rna_sequence"),
        "protein": c.protein,
        "gc_count": c.gc_count,
        "gc_percent": c.gc_percent,
        "log_score": c.log_score,
        "rare_codons": c.rare_codons,
        "scores": dict(c.scores),
        "flags": dict(c.flags),
        "provenance": dict(c.provenance),
    })


def build_run_record(result: Any) -> dict[str, Any]:
    """Convert a `PipelineResult` into a reproducible JSON-serializable dictionary."""
    dp = getattr(result, "dp_result", None)
    stats = getattr(dp, "stats", None) if dp is not None else None
    fr = getattr(result, "final_ranking", None)
    rr = getattr(fr, "result", None) if fr is not None else None
    sel = getattr(result, "selection_report", None)
    rna_seqs = getattr(result, "rna_sequences", {}) or {}

    search_stats = {
        "search_space": getattr(dp, "search_space", 0) if dp is not None else 0,
        "states_explored": getattr(stats, "states_explored", 0) if stats is not None else 0,
        "states_created": getattr(stats, "states_created", 0) if stats is not None else 0,
        "states_reused": getattr(stats, "states_reused", 0) if stats is not None else 0,
        "states_pruned": getattr(stats, "pruned_total", 0) if stats is not None else 0,
        "pruned_motif": getattr(stats, "pruned_motif", 0) if stats is not None else 0,
        "pruned_gc": getattr(stats, "pruned_gc", 0) if stats is not None else 0,
        "pruned_window": getattr(stats, "pruned_window", 0) if stats is not None else 0,
        "transitions_evaluated": getattr(stats, "transitions_evaluated", 0) if stats is not None else 0,
        "records_created": getattr(stats, "records_created", 0) if stats is not None else 0,
        "dominated_discarded": getattr(stats, "dominated_discarded", 0) if stats is not None else 0,
        "archive_truncations": getattr(stats, "archive_truncations", 0) if stats is not None else 0,
        "max_layer_states": getattr(stats, "max_layer_states", 0) if stats is not None else 0,
        "approximate": bool(getattr(dp, "approximate", False)) if dp is not None else False,
        "pool_size": getattr(sel, "pool_size", len(result.candidates)) if sel is not None else len(result.candidates),
        "pool_selected": getattr(sel, "selected", len(result.candidates)) if sel is not None else len(result.candidates),
        "pool_truncated": bool(getattr(sel, "truncated", False)) if sel is not None else False,
    }

    pareto_ranking = {
        "n_candidates": getattr(rr, "n_candidates", len(result.candidates)) if rr is not None else len(result.candidates),
        "n_non_dominated": getattr(rr, "n_non_dominated", len(result.pareto_front)) if rr is not None else len(result.pareto_front),
        "active_objectives": list(getattr(rr, "active_objectives", ())) if rr is not None else [],
        "skipped_objectives": dict(getattr(rr, "skipped_objectives", {})) if rr is not None else {},
        "front_ids": [c.id for c in result.pareto_front],
        "statement": getattr(rr, "statement", "") if rr is not None else "",
        "notes": list(getattr(rr, "notes", [])) if rr is not None else [],
        "rejected_count": len(result.rejected),
    }

    val = getattr(result, "validation", None)
    validation_status = {
        "input_ok": bool(getattr(val, "ok", False)) if val is not None else False,
        "input_errors": list(getattr(val, "errors", [])) if val is not None else [],
        "input_warnings": list(getattr(val, "warnings", [])) if val is not None else [],
        "valid_candidates": len(result.candidates),
        "rejected_candidates": len(result.rejected),
        "all_valid_translate_to_input": all(
            c.flags.get("translation_ok") is True for c in result.candidates
        ),
    }

    algo_config = {
        "active_preset": getattr(result, "active_preset", None),
        "exact_search": bool(getattr(result, "is_exact", False)),
        "dp_objectives": list(dp.settings.objectives) if dp is not None else [],
        "second_host": getattr(result, "second_host", None),
        "archive_limit": dp.settings.archive_limit if dp is not None else None,
        "five_prime_nt": dp.settings.five_prime_nt if dp is not None else None,
        "five_prime_leader": dp.settings.five_prime_leader if dp is not None else getattr(result.settings, "five_prime_leader", ""),
        "five_prime_prefix_limit": dp.settings.five_prime_prefix_limit if dp is not None else None,
        "pool_limit": getattr(result.settings, "pool_limit", None),
        "approximate": search_stats["approximate"] or search_stats["pool_truncated"],
    }

    timings = dict(getattr(result, "timings_s", {}) or {})
    versions_meta = _json_safe(dict(getattr(result, "metadata", {}) or {}))
    if "library_versions" not in versions_meta:
        versions_meta["library_versions"] = collect_library_versions()
    if "git_commit" not in versions_meta or versions_meta["git_commit"] is None:
        versions_meta["git_commit"] = collect_git_commit()

    record = {
        "schema_version": 2,
        "run_id": result.run_id,
        "timestamp": result.timestamp,
        "git_commit": versions_meta.get("git_commit"),
        "ok": bool(result.ok),
        "input_protein": result.protein_input,
        "normalized_protein": result.protein,
        "host": result.host,
        "second_host": getattr(result, "second_host", None),
        "genetic_code_table": result.genetic_code_table,
        "optimization_settings": _json_safe(result.settings),
        "algorithm_configuration": algo_config,
        "versions": versions_meta,
        "execution_time_s": float(timings.get("total", 0.0)),
        "timings_s": timings,
        "search_stats": search_stats,
        "states_explored": search_stats["states_explored"],
        "states_pruned": search_stats["states_pruned"],
        "candidates": [_serialize_candidate(c, rna_seqs.get(c.id)) for c in result.candidates],
        "rejected": [
            {"id": c.id, "dna": c.dna, "reasons": list(reasons)}
            for c, reasons in result.rejected
        ],
        "pareto_ranking": pareto_ranking,
        "rna_status": _json_safe(result.rna_status),
        "ml_status": _json_safe(result.ml_status),
        "warnings": list(result.warnings),
        "errors": list(result.errors),
        "notes": list(result.notes),
        "validation_status": validation_status,
    }
    return _json_safe(record)


def save_run(result: Any, results_dir: Optional[Union[str, Path]] = None) -> Path:
    """Persist a run record as JSON inside `results_dir` (default: `results/`)."""
    out_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    record = build_run_record(result)
    path = out_dir / f"run_{result.run_id}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_run(
    run_id_or_path: Union[str, Path], results_dir: Optional[Union[str, Path]] = None
) -> dict[str, Any]:
    """Load a saved run JSON by file path or `run_id`."""
    candidate = Path(run_id_or_path)
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    base = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    for name in (str(run_id_or_path), f"run_{run_id_or_path}.json", f"{run_id_or_path}.json"):
        p = base / name
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"run record not found: {run_id_or_path}")


def list_runs(results_dir: Optional[Union[str, Path]] = None) -> list[dict[str, Any]]:
    """Return all saved run records (newest timestamp first)."""
    base = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    if not base.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(base.glob("run_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "run_id" in data:
                data["_path"] = str(path)
                runs.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    runs.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return runs


def compare_runs(run_a: Mapping[str, Any], run_b: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize differences in configuration, search stats, and candidate outcomes between two runs."""
    cands_a = {c["dna"]: c for c in run_a.get("candidates", []) if "dna" in c}
    cands_b = {c["dna"]: c for c in run_b.get("candidates", []) if "dna" in c}
    shared_dna = sorted(set(cands_a) & set(cands_b))

    def _best_metric(cands: list[Mapping[str, Any]], key: str) -> Optional[float]:
        vals = [
            float(c["scores"][key])
            for c in cands
            if isinstance(c.get("scores"), Mapping) and c["scores"].get(key) is not None
        ]
        return max(vals) if vals else None

    settings_a = run_a.get("optimization_settings", {}) or {}
    settings_b = run_b.get("optimization_settings", {}) or {}
    changed_settings = {
        k: (settings_a.get(k), settings_b.get(k))
        for k in sorted(set(settings_a) | set(settings_b))
        if settings_a.get(k) != settings_b.get(k)
    }

    return {
        "run_a_id": run_a.get("run_id"),
        "run_b_id": run_b.get("run_id"),
        "same_protein": run_a.get("normalized_protein") == run_b.get("normalized_protein"),
        "same_host": run_a.get("host") == run_b.get("host"),
        "changed_settings": changed_settings,
        "execution_time_s": (run_a.get("execution_time_s"), run_b.get("execution_time_s")),
        "states_explored": (run_a.get("states_explored"), run_b.get("states_explored")),
        "states_pruned": (run_a.get("states_pruned"), run_b.get("states_pruned")),
        "candidate_counts": (len(cands_a), len(cands_b)),
        "pareto_front_sizes": (
            run_a.get("pareto_ranking", {}).get("n_non_dominated"),
            run_b.get("pareto_ranking", {}).get("n_non_dominated"),
        ),
        "shared_candidate_dna_count": len(shared_dna),
        "best_usage_suitability": (
            _best_metric(run_a.get("candidates", []), "usage_suitability"),
            _best_metric(run_b.get("candidates", []), "usage_suitability"),
        ),
        "best_five_prime_mfe": (
            _best_metric(run_a.get("candidates", []), "five_prime_mfe"),
            _best_metric(run_b.get("candidates", []), "five_prime_mfe"),
        ),
    }


@dataclass(frozen=True)
class ReproducibilityReport:
    """Comparison outcome between a saved run JSON record and a fresh re-execution."""

    run_id: str
    reproduced_run_id: str
    reproducible: bool
    summary: str
    saved_candidate_count: int
    reproduced_candidate_count: int
    shared_dna_count: int
    exact_sequence_match: bool
    missing_dnas: list[str]
    extra_dnas: list[str]
    max_objective_diff: float
    objective_mismatches: list[str]
    hash_mismatches: list[str]
    tolerance: float
    execution_time_s: float


def _reconstruct_pipeline_settings(saved: Mapping[str, Any]) -> Any:
    from services.pipeline import PipelineSettings

    raw = dict(saved.get("optimization_settings", {}) or {})
    valid_names = {f.name for f in fields(PipelineSettings)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    for tup_field in ("motif_categories", "ranking_objectives"):
        if tup_field in filtered and isinstance(filtered[tup_field], list):
            filtered[tup_field] = tuple(filtered[tup_field])
    for path_field in ("codon_usage_path", "hosts_dir", "motifs_path", "model_path", "metadata_path"):
        if filtered.get(path_field):
            filtered[path_field] = mv.resolve_project_path(str(filtered[path_field]), PROJECT_ROOT)
    filtered["save_history"] = False
    filtered["results_dir"] = None
    if "genetic_code_table" not in filtered and "genetic_code_table" in saved:
        filtered["genetic_code_table"] = int(saved["genetic_code_table"])
    return PipelineSettings(**filtered)


def reproduce_run(json_path: Union[str, Path], tol: float = 1e-6) -> ReproducibilityReport:
    """Load a saved run JSON, re-execute `run_pipeline`, and verify DNA & objective identity."""
    from services.pipeline import run_pipeline

    if tol < 0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")

    saved = load_run(json_path)
    settings = _reconstruct_pipeline_settings(saved)
    protein = str(saved.get("input_protein") or saved.get("normalized_protein") or "")
    host = str(saved.get("host") or "")
    new_res = run_pipeline(protein, host=host, settings=settings)

    saved_cands = list(saved.get("candidates", []) or [])
    saved_dnas = [str(c.get("dna", "")) for c in saved_cands]
    new_dnas = [c.dna for c in new_res.candidates]

    saved_set, new_set = set(saved_dnas), set(new_dnas)
    missing_dnas = sorted(saved_set - new_set)
    extra_dnas = sorted(new_set - saved_set)
    exact_sequence_match = bool(saved_dnas == new_dnas and saved_set == new_set)

    # Check input dataset / motif file SHA-256 consistency when saved.
    hash_mismatches: list[str] = []
    saved_ver = saved.get("versions", {}) or {}
    new_meta = new_res.metadata or {}
    for hkey in ("codon_usage_sha256", "motifs_sha256"):
        old_h = saved_ver.get(hkey)
        new_h = new_meta.get(hkey)
        if old_h is not None and new_h is not None and old_h != new_h:
            hash_mismatches.append(f"{hkey}: saved {old_h[:12]} != current {new_h[:12]}")
    old_map = saved_ver.get("codon_usage_sha256s") or {}
    new_map = new_meta.get("codon_usage_sha256s") or {}
    for rel, old_h in old_map.items():
        if rel in new_map and old_h is not None and new_map[rel] is not None and old_h != new_map[rel]:
            hash_mismatches.append(f"{rel}: saved {old_h[:12]} != current {new_map[rel][:12]}")

    # Compare objective scores and discrete DP metrics per candidate DNA.
    saved_by_dna = {str(c.get("dna", "")): c for c in saved_cands}
    new_by_dna = {c.dna: c for c in new_res.candidates}
    compare_metrics = (
        "log_score",
        "usage_suitability",
        "cai",
        "gc_percent",
        "gc_suitability",
        "mfe",
        "five_prime_mfe",
        "dp_five_prime_mfe",
        "log_score_host2",
        "usage_suitability_host2",
        "cai_host2",
        "ml_score",
        "weighted_score",
    )
    max_diff = 0.0
    mismatches: list[str] = []
    for dna in sorted(saved_set & new_set):
        sc_old = saved_by_dna[dna].get("scores") or {}
        sc_new = new_by_dna[dna].scores
        for m in compare_metrics:
            in_old = m in sc_old and sc_old[m] is not None
            in_new = m in sc_new and sc_new[m] is not None and math.isfinite(float(sc_new[m]))
            if in_old != in_new:
                mismatches.append(f"{dna[:12]}.. {m}: presence mismatch (saved={in_old}, new={in_new})")
                continue
            if in_old and in_new:
                v_old, v_new = float(sc_old[m]), float(sc_new[m])
                diff = abs(v_old - v_new)
                limit = tol * max(1.0, abs(v_old), abs(v_new))
                max_diff = max(max_diff, diff)
                if diff > limit:
                    mismatches.append(f"{dna[:12]}.. {m}: saved={v_old:.8g} vs new={v_new:.8g} (diff={diff:.3g})")
        for fkey in ("pareto_front", "pareto_rank"):
            f_old = (saved_by_dna[dna].get("flags") or {}).get(fkey)
            f_new = new_by_dna[dna].flags.get(fkey)
            if f_old != f_new:
                mismatches.append(f"{dna[:12]}.. {fkey}: saved={f_old!r} vs new={f_new!r}")

    reproducible = bool(
        new_res.ok
        and exact_sequence_match
        and not mismatches
        and not hash_mismatches
        and max_diff <= max(tol, 1e-12) * max(1.0, max_diff)
    )
    if not new_res.ok:
        summary = f"Re-execution failed: {'; '.join(new_res.errors)}"
        reproducible = False
    elif reproducible:
        summary = (
            f"Run `{saved.get('run_id')}` reproduced identically: {len(new_dnas)}/{len(saved_dnas)} candidate DNAs "
            f"and all checked objective values match within tol={tol:.1e} (max diff {max_diff:.2e})."
        )
    else:
        reasons = []
        if not exact_sequence_match:
            reasons.append(f"DNA set/order differs (missing={len(missing_dnas)}, extra={len(extra_dnas)})")
        if mismatches:
            reasons.append(f"{len(mismatches)} objective/ranking mismatch(es)")
        if hash_mismatches:
            reasons.append(f"{len(hash_mismatches)} dataset/motif hash change(s)")
        summary = f"Run `{saved.get('run_id')}` is NOT strictly identical: {'; '.join(reasons)}."

    return ReproducibilityReport(
        run_id=str(saved.get("run_id", "")),
        reproduced_run_id=new_res.run_id,
        reproducible=reproducible,
        summary=summary,
        saved_candidate_count=len(saved_dnas),
        reproduced_candidate_count=len(new_dnas),
        shared_dna_count=len(saved_set & new_set),
        exact_sequence_match=exact_sequence_match,
        missing_dnas=missing_dnas,
        extra_dnas=extra_dnas,
        max_objective_diff=max_diff,
        objective_mismatches=mismatches,
        hash_mismatches=hash_mismatches,
        tolerance=tol,
        execution_time_s=float(new_res.timings_s.get("total", 0.0)),
    )
