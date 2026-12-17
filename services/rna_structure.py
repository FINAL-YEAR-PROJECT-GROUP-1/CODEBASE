"""RNA secondary-structure scoring through the ViennaRNA Python bindings (optional dependency).

RNA structural objective
------------------------
The objective is NOT "minimise the MFE". A lower (more negative) MFE means a more stable fold, and very
stable structure, especially around the start codon and 5' end, can hinder ribosome access and translation
initiation. How structure relates to expression also depends on the host and the construct, so no universal
optimum exists. The service therefore:

* reports the MFE, MFE per nucleotide, the dot-bracket structure and further metrics for every candidate;
* turns them into an objective only if the user configures a target interval for MFE per nucleotide
  (kcal/mol/nt). `rna_suitability` is 1.0 inside the interval and decays smoothly outside it, so both
  too-stable and too-unstable folds are penalised;
* produces no objective score when no interval is set, so RNA data never silently steers the ranking.

Metrics (all from the MFE structure unless noted)
    mfe, mfe_per_nt, paired_fraction, five_prime_paired_fraction (first `five_prime_nt` nt), pair_count,
    max_stem_length (longest run of consecutive '('), and, with `ensemble=True`: ensemble_free_energy,
    mfe_probability (Boltzmann probability of the MFE structure) and ensemble_diversity (mean base-pair
    distance). Ensemble metrics are omitted if the installed ViennaRNA cannot compute them.

Without ViennaRNA every function degrades cleanly: `get_status()` explains why, `fold_dna()` returns None
and `annotate_candidates()` leaves candidates untouched.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable, Optional

from core.candidate_manager import Candidate
from core.codon_mapper import to_dna
from core.gc_analyzer import interval_distance

_IMPORT_ERROR: Optional[str] = None
MAX_FIVE_PRIME_LEADER_NT = 60
_ACGT_RE = re.compile(r"^[ACGT]*$")


def validate_five_prime_leader(leader: str = "") -> str:
    """Validate optional upstream 5' leader sequence: A, C, G, T only, length <= 60 nt."""
    if leader is None:
        return ""
    cleaned = re.sub(r"\s+", "", str(leader)).upper()
    if len(cleaned) > MAX_FIVE_PRIME_LEADER_NT:
        raise ValueError(
            f"five_prime_leader length ({len(cleaned)} nt) exceeds maximum {MAX_FIVE_PRIME_LEADER_NT} nt"
        )
    bad = sorted(set(cleaned) - {"A", "C", "G", "T"})
    if bad:
        raise ValueError(
            f"five_prime_leader accepts A, C, G, and T only; invalid character(s): {bad}"
        )
    return cleaned


try:
    import RNA as _RNA  # type: ignore[import-not-found]  # ViennaRNA Python bindings
    _ORIGINAL_RNA_FOLD = _RNA.fold
except Exception as _exc:  # missing package or unloadable binary
    _RNA = None
    _ORIGINAL_RNA_FOLD = None
    _IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"


@dataclass(frozen=True)
class RNASettings:
    enabled: bool = True
    window: Optional[int] = None  # fold only the first N nt (5' region); None folds everything
    # Target interval for MFE per nucleotide (kcal/mol/nt). Lowest MFE is not assumed best;
    # without an interval no suitability score is produced.
    mfe_per_nt_min: Optional[float] = None
    mfe_per_nt_max: Optional[float] = None
    softness: float = 0.1  # suitability = exp(-distance_to_interval / softness)
    five_prime_nt: int = 30  # length of the coding 5' region included in five_prime_mfe
    five_prime_leader: str = ""  # optional upstream 5' leader (A/C/G/T only, max 60 nt) prepended for 5' folding
    ensemble: bool = False  # also compute partition-function metrics (slower)
    parallel: bool = True  # use ProcessPoolExecutor for multi-candidate full folding when real ViennaRNA is active
    top_n: Optional[int] = None  # optional cap on how many candidates receive post-DP full RNA folding
    max_workers: Optional[int] = None  # process pool workers (None = auto)

    def __post_init__(self) -> None:
        lo, hi = self.mfe_per_nt_min, self.mfe_per_nt_max
        if (lo is None) != (hi is None):
            raise ValueError("set both mfe_per_nt_min and mfe_per_nt_max, or neither")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("mfe_per_nt_min must be <= mfe_per_nt_max")
        if self.softness <= 0:
            raise ValueError("softness must be > 0")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be positive")
        if self.five_prime_nt < 1:
            raise ValueError("five_prime_nt must be positive")
        object.__setattr__(self, "five_prime_leader", validate_five_prime_leader(self.five_prime_leader))
        if self.top_n is not None and self.top_n < 1:
            raise ValueError("top_n must be >= 1 or None")
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError("max_workers must be >= 1 or None")


@dataclass(frozen=True)
class RNAStatus:
    available: bool
    message: str
    version: Optional[str] = None


@dataclass(frozen=True)
class RNAResult:
    mfe: float  # kcal/mol
    structure: str  # dot-bracket
    length_folded: int
    mfe_per_nt: float
    paired_fraction: float
    five_prime_paired_fraction: float = 0.0
    pair_count: int = 0
    max_stem_length: int = 0
    ensemble_free_energy: Optional[float] = None
    mfe_probability: Optional[float] = None
    ensemble_diversity: Optional[float] = None


def get_status() -> RNAStatus:
    if _RNA is None:
        if _IMPORT_ERROR and not _IMPORT_ERROR.startswith("ModuleNotFoundError"):
            return RNAStatus(False, f"ViennaRNA could not be loaded ({_IMPORT_ERROR}); RNA structure scoring is skipped")
        return RNAStatus(False, "ViennaRNA is not installed; RNA structure scoring is skipped (pip install ViennaRNA)")
    return RNAStatus(True, "ViennaRNA available", str(getattr(_RNA, "__version__", "unknown")))


def dna_to_rna(dna: str) -> str:
    """Transcribe coding-strand DNA to RNA (T -> U); validates A/C/G/T/U input."""
    return to_dna(dna).replace("T", "U")


def structure_metrics(structure: str, five_prime_nt: int = 30) -> dict[str, float]:
    """Metrics computed from a dot-bracket string alone (no ViennaRNA needed)."""
    n = len(structure)
    if n == 0:
        raise ValueError("empty structure")
    if structure.count("(") != structure.count(")"):
        raise ValueError("unbalanced dot-bracket structure")
    paired = structure.count("(") + structure.count(")")
    head = structure[:five_prime_nt]
    runs = re.findall(r"\(+", structure)
    return {
        "pair_count": structure.count("("),
        "paired_fraction": paired / n,
        "five_prime_paired_fraction": (head.count("(") + head.count(")")) / len(head),
        "max_stem_length": max(map(len, runs), default=0),
    }


def _ensemble_metrics(rna: str, structure: str, mfe: float) -> dict[str, float]:
    make = getattr(_RNA, "fold_compound", None)
    if make is None:
        return {}
    try:
        fc = make(rna)
        fc.mfe()
        fc.exp_params_rescale(mfe)  # avoids partition-function overflow on long sequences
        _, gfe = fc.pf()
        return {
            "ensemble_free_energy": float(gfe),
            "mfe_probability": float(fc.pr_structure(structure)),
            "ensemble_diversity": float(fc.mean_bp_distance()),
        }
    except (AttributeError, RuntimeError, TypeError):
        return {}


def _is_real_viennarna() -> bool:
    return _RNA is not None and _ORIGINAL_RNA_FOLD is not None and _RNA.fold is _ORIGINAL_RNA_FOLD


@lru_cache(maxsize=65536)
def _cached_fold(rna: str) -> tuple[str, float]:
    if _RNA is None:
        raise RuntimeError("ViennaRNA is unavailable")
    structure, mfe = _RNA.fold(rna)
    return structure, float(mfe)


@lru_cache(maxsize=8192)
def _cached_fold_result(rna: str, five_prime_nt: int, ensemble: bool) -> RNAResult:
    if _RNA is None:
        raise RuntimeError("ViennaRNA is unavailable")
    structure, mfe = _RNA.fold(rna)
    m = structure_metrics(structure, five_prime_nt)
    extra = _ensemble_metrics(rna, structure, float(mfe)) if ensemble else {}
    return RNAResult(
        float(mfe), structure, len(rna), float(mfe) / len(rna),
        m["paired_fraction"], m["five_prime_paired_fraction"], int(m["pair_count"]), int(m["max_stem_length"]),
        **extra,
    )


def clear_fold_cache() -> None:
    """Clear in-process 5' and full-sequence ViennaRNA fold caches."""
    _cached_fold.cache_clear()
    _cached_fold_result.cache_clear()
    _ANNOTATE_MEMO.clear()


_ANNOTATE_MEMO: dict[tuple[str, Optional[int], int, bool, str], tuple[RNAResult, Optional[float]]] = {}


def five_prime_mfe(dna: str, five_prime_nt: int = 30, five_prime_leader: str = "") -> Optional[float]:
    """MFE (kcal/mol) of `five_prime_leader` + opening `five_prime_nt` coding nucleotides transcribed to RNA.

    When `five_prime_leader` is empty, folds coding[0:five_prime_nt] (matching original behavior).
    When `five_prime_leader` is provided (A/C/G/T, up to 60 nt), folds (leader + coding[0:five_prime_nt]).
    Higher values (closer to 0.0 kcal/mol) indicate weaker 5' secondary structure and better
    accessibility around the translation start region. Returns None if ViennaRNA is unavailable.
    """
    if five_prime_nt < 1:
        raise ValueError("five_prime_nt must be positive")
    norm_leader = validate_five_prime_leader(five_prime_leader)
    if _RNA is None:
        return None
    coding_rna = dna_to_rna(dna)[:five_prime_nt]
    if not coding_rna:
        raise ValueError("empty sequence")
    rna = (dna_to_rna(norm_leader) + coding_rna) if norm_leader else coding_rna
    if _is_real_viennarna():
        _, mfe = _cached_fold(rna)
        return mfe
    _, mfe = _RNA.fold(rna)
    return float(mfe)


def fold_dna(
    dna: str,
    window: Optional[int] = None,
    five_prime_nt: int = 30,
    ensemble: bool = False,
) -> Optional[RNAResult]:
    """MFE fold of the DNA transcribed to RNA (cached for real ViennaRNA). Returns None if unavailable."""
    if _RNA is None:
        return None
    rna = dna_to_rna(dna)
    if window is not None:
        rna = rna[:window]
    if not rna:
        raise ValueError("empty sequence")
    if _is_real_viennarna():
        return _cached_fold_result(rna, five_prime_nt, ensemble)
    structure, mfe = _RNA.fold(rna)
    m = structure_metrics(structure, five_prime_nt)
    extra = _ensemble_metrics(rna, structure, float(mfe)) if ensemble else {}
    return RNAResult(
        float(mfe), structure, len(rna), float(mfe) / len(rna),
        m["paired_fraction"], m["five_prime_paired_fraction"], int(m["pair_count"]), int(m["max_stem_length"]),
        **extra,
    )


def _fold_worker(task: tuple[str, Optional[int], int, bool, str]) -> tuple[RNAResult, Optional[float]]:
    """Top-level picklable worker for ProcessPoolExecutor folding."""
    rna_seq, window, five_prime_nt, ensemble, leader_rna = task
    folded_rna = rna_seq[:window] if window is not None else rna_seq
    res = _cached_fold_result(folded_rna, five_prime_nt, ensemble)
    if not leader_rna and res.length_folded <= five_prime_nt:
        fp_mfe: Optional[float] = res.mfe
    else:
        _, mfe_5p = _cached_fold(leader_rna + rna_seq[:five_prime_nt])
        fp_mfe = float(mfe_5p)
    return res, fp_mfe


def _apply_fold_to_candidate(
    c: Candidate,
    res: RNAResult,
    fp_mfe: Optional[float],
    settings: RNASettings,
) -> None:
    c.scores.update(
        mfe=res.mfe, mfe_per_nt=res.mfe_per_nt, paired_fraction=res.paired_fraction,
        five_prime_paired_fraction=res.five_prime_paired_fraction,
        pair_count=float(res.pair_count), max_stem_length=float(res.max_stem_length),
    )
    for name in ("ensemble_free_energy", "mfe_probability", "ensemble_diversity"):
        value = getattr(res, name)
        if value is not None:
            c.scores[name] = value
    c.flags["rna_structure"] = res.structure
    if fp_mfe is not None:
        c.scores["five_prime_mfe"] = fp_mfe
    suit = rna_suitability(res.mfe_per_nt, settings)
    if suit is not None:
        c.scores["rna_suitability"] = suit


def rna_suitability(mfe_per_nt: float, settings: RNASettings) -> Optional[float]:
    """1.0 inside the configured MFE/nt interval, decaying outside; None if no interval is set."""
    if settings.mfe_per_nt_min is None or settings.mfe_per_nt_max is None:
        return None
    dist = interval_distance(mfe_per_nt, settings.mfe_per_nt_min, settings.mfe_per_nt_max)
    return math.exp(-dist / settings.softness)


def annotate_candidates(
    candidates: Iterable[Candidate],
    settings: RNASettings,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> RNAStatus:
    """Add RNA metrics (with optional caching, top-N limit, and parallel folding) to candidate.scores."""
    status = get_status()
    if not settings.enabled:
        return RNAStatus(status.available, "RNA scoring disabled in settings", status.version)
    if not status.available:
        return status

    cand_list = list(candidates)
    if settings.top_n is not None and len(cand_list) > settings.top_n:
        for skipped_c in cand_list[settings.top_n:]:
            skipped_c.flags["rna_skipped_top_n"] = True
        target_cands = cand_list[:settings.top_n]
    else:
        target_cands = cand_list

    total = len(target_cands)
    if total == 0:
        return status

    use_real = _is_real_viennarna()
    errors = 0
    if not use_real:
        for idx, c in enumerate(target_cands, 1):
            try:
                res = fold_dna(c.dna, settings.window, settings.five_prime_nt, settings.ensemble)
            except Exception as exc:  # one bad fold should not abort the whole run
                c.flags["rna_error"] = str(exc)
                errors += 1
                if progress_callback is not None:
                    progress_callback(idx, total)
                continue
            if res is not None:
                if not settings.five_prime_leader and res.length_folded <= settings.five_prime_nt:
                    fp_mfe: Optional[float] = res.mfe
                else:
                    try:
                        fp_mfe = five_prime_mfe(c.dna, settings.five_prime_nt, settings.five_prime_leader)
                    except Exception:
                        fp_mfe = None
                _apply_fold_to_candidate(c, res, fp_mfe, settings)
            if progress_callback is not None:
                progress_callback(idx, total)
        if errors:
            return RNAStatus(True, f"ViennaRNA folding failed for {errors} candidate(s)", status.version)
        return status

    # Real ViennaRNA path: validate & deduplicate RNA keys first, then fold uncached tasks (parallel or serial).
    cand_rnas: list[tuple[Candidate, Optional[str]]] = []
    unique_rnas: list[str] = []
    seen_rnas: set[str] = set()
    for c in target_cands:
        try:
            rna_seq = dna_to_rna(c.dna)
            if not rna_seq:
                raise ValueError("empty sequence")
        except Exception as exc:
            c.flags["rna_error"] = str(exc)
            errors += 1
            cand_rnas.append((c, None))
            continue
        cand_rnas.append((c, rna_seq))
        if rna_seq not in seen_rnas:
            seen_rnas.add(rna_seq)
            unique_rnas.append(rna_seq)

    leader_rna = dna_to_rna(settings.five_prime_leader) if settings.five_prime_leader else ""
    results_by_rna: dict[str, tuple[RNAResult, Optional[float]]] = {}
    errors_by_rna: dict[str, str] = {}
    completed = 0
    uncached_rnas: list[str] = []
    for rna_seq in unique_rnas:
        mkey = (rna_seq, settings.window, settings.five_prime_nt, settings.ensemble, leader_rna)
        if mkey in _ANNOTATE_MEMO:
            results_by_rna[rna_seq] = _ANNOTATE_MEMO[mkey]
            completed += 1
            if progress_callback is not None:
                progress_callback(min(completed, total), total)
        else:
            uncached_rnas.append(rna_seq)

    def _run_serial(seqs: list[str]) -> None:
        nonlocal completed
        for rna_seq in seqs:
            try:
                pair = _fold_worker((rna_seq, settings.window, settings.five_prime_nt, settings.ensemble, leader_rna))
                results_by_rna[rna_seq] = pair
                _ANNOTATE_MEMO[(rna_seq, settings.window, settings.five_prime_nt, settings.ensemble, leader_rna)] = pair
            except Exception as exc:
                errors_by_rna[rna_seq] = str(exc)
            completed += 1
            if progress_callback is not None:
                progress_callback(min(completed, total), total)

    worker_cap = settings.max_workers if settings.max_workers is not None else min(os.cpu_count() or 1, 8)
    if settings.parallel and worker_cap > 1 and len(uncached_rnas) >= 4:
        workers = min(worker_cap, len(uncached_rnas))
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(_fold_worker, (rna_seq, settings.window, settings.five_prime_nt, settings.ensemble, leader_rna)): rna_seq
                    for rna_seq in uncached_rnas
                }
                for fut in as_completed(future_map):
                    rna_seq = future_map[fut]
                    try:
                        res, fp_mfe = fut.result()
                        if res is not None:
                            pair = (res, fp_mfe)
                            results_by_rna[rna_seq] = pair
                            _ANNOTATE_MEMO[(rna_seq, settings.window, settings.five_prime_nt, settings.ensemble, leader_rna)] = pair
                    except Exception as exc:
                        errors_by_rna[rna_seq] = str(exc)
                    completed += 1
                    if progress_callback is not None:
                        progress_callback(min(completed, total), total)
        except Exception:
            remaining = [r for r in uncached_rnas if r not in results_by_rna and r not in errors_by_rna]
            _run_serial(remaining)
    else:
        _run_serial(uncached_rnas)

    for c, rna_seq in cand_rnas:
        if rna_seq is None:
            continue
        if rna_seq in errors_by_rna:
            c.flags["rna_error"] = errors_by_rna[rna_seq]
            errors += 1
            continue
        pair = results_by_rna.get(rna_seq)
        if pair is not None:
            res, fp_mfe = pair
            _apply_fold_to_candidate(c, res, fp_mfe, settings)

    if progress_callback is not None and completed < total:
        progress_callback(total, total)

    if errors:
        return RNAStatus(True, f"ViennaRNA folding failed for {errors} candidate(s)", status.version)
    return status
