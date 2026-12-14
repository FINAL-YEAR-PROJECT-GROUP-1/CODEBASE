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

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

from core.candidate_manager import Candidate
from core.codon_mapper import to_dna
from core.gc_analyzer import interval_distance

_IMPORT_ERROR: Optional[str] = None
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
    five_prime_nt: int = 30  # length of the 5' region for five_prime_paired_fraction
    ensemble: bool = False  # also compute partition-function metrics (slower)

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


@lru_cache(maxsize=65536)
def _cached_fold(rna: str) -> tuple[str, float]:
    if _RNA is None:
        raise RuntimeError("ViennaRNA is unavailable")
    structure, mfe = _RNA.fold(rna)
    return structure, float(mfe)


def five_prime_mfe(dna: str, five_prime_nt: int = 30) -> Optional[float]:
    """MFE (kcal/mol) of the opening `five_prime_nt` nucleotides transcribed to RNA.

    Higher values (closer to 0.0 kcal/mol) indicate weaker 5' secondary structure and better
    accessibility around the translation start region. Returns None if ViennaRNA is unavailable.
    """
    if five_prime_nt < 1:
        raise ValueError("five_prime_nt must be positive")
    if _RNA is None:
        return None
    rna = dna_to_rna(dna)[:five_prime_nt]
    if not rna:
        raise ValueError("empty sequence")
    if _RNA.fold is _ORIGINAL_RNA_FOLD:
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
    """MFE fold of the DNA transcribed to RNA. Returns None if ViennaRNA is unavailable."""
    if _RNA is None:
        return None
    rna = dna_to_rna(dna)
    if window is not None:
        rna = rna[:window]
    if not rna:
        raise ValueError("empty sequence")
    structure, mfe = _RNA.fold(rna)
    m = structure_metrics(structure, five_prime_nt)
    extra = _ensemble_metrics(rna, structure, float(mfe)) if ensemble else {}
    return RNAResult(
        float(mfe), structure, len(rna), float(mfe) / len(rna),
        m["paired_fraction"], m["five_prime_paired_fraction"], int(m["pair_count"]), int(m["max_stem_length"]),
        **extra,
    )


def rna_suitability(mfe_per_nt: float, settings: RNASettings) -> Optional[float]:
    """1.0 inside the configured MFE/nt interval, decaying outside; None if no interval is set."""
    if settings.mfe_per_nt_min is None or settings.mfe_per_nt_max is None:
        return None
    dist = interval_distance(mfe_per_nt, settings.mfe_per_nt_min, settings.mfe_per_nt_max)
    return math.exp(-dist / settings.softness)


def annotate_candidates(candidates: Iterable[Candidate], settings: RNASettings) -> RNAStatus:
    """Add RNA metrics (and rna_suitability when an interval is configured) to candidate.scores."""
    status = get_status()
    if not settings.enabled:
        return RNAStatus(status.available, "RNA scoring disabled in settings", status.version)
    if not status.available:
        return status
    errors = 0
    for c in candidates:
        try:
            res = fold_dna(c.dna, settings.window, settings.five_prime_nt, settings.ensemble)
        except Exception as exc:  # one bad fold should not abort the whole run
            c.flags["rna_error"] = str(exc)
            errors += 1
            continue
        if res is None:
            continue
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
        if res.length_folded <= settings.five_prime_nt:
            c.scores["five_prime_mfe"] = res.mfe
        else:
            try:
                fp_mfe = five_prime_mfe(c.dna, settings.five_prime_nt)
                if fp_mfe is not None:
                    c.scores["five_prime_mfe"] = fp_mfe
            except Exception:
                pass
        suit = rna_suitability(res.mfe_per_nt, settings)
        if suit is not None:
            c.scores["rna_suitability"] = suit
    if errors:
        return RNAStatus(True, f"ViennaRNA folding failed for {errors} candidate(s)", status.version)
    return status
