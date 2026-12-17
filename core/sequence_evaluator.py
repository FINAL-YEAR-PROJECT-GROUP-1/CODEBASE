"""Independent post-DP validation of complete candidate sequences.

Nothing here trusts the DP's bookkeeping: every check starts from the DNA string and the original protein.

Hard constraints (a failure rejects the candidate)
    valid_codons   the DNA parses into complete A/C/G/T codons of the selected genetic code
    translation    the DNA translates, under that code, to exactly the expected protein
    stop_policy    stop codons follow the configured policy; an internal stop codon is never allowed
    gc_range       global GC% inside [gc_min, gc_max]
    gc_windows     every full sliding window inside the window limits (only if a window is configured)
    motifs         no prohibited motif on either configured strand
    allowed_codons every codon is one the host profile allows (only if a restriction is configured)

Soft metrics (reported, never able to rescue a failed hard constraint)
    codon usage score, usage suitability, CAI, rare-codon share, GC suitability, RNA MFE and structure.
    `valid` depends on the hard constraints alone, so a candidate with an excellent score but a failed
    constraint is still rejected and is excluded from ranking.

RNA folding is optional and runs only for candidates that passed every hard constraint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

from .candidate_manager import Candidate
from .codon_mapper import codon_to_amino_acid, split_codons, to_dna, translate
from .codon_usage import CodonUsageTable
from .dp_optimizer import DPSettings
from .gc_analyzer import (
    GCConstraint,
    WindowViolation,
    find_window_violations,
    gc_count,
    gc_percent,
    interval_distance,
    sliding_window_gc,
)
from .motif_detector import MotifDetector, MotifMatch
from .validator import STOP, normalize_sequence

# as_protein: the protein as given decides (trailing '*' means a stop codon is required)
# require:    a terminal stop codon is required whether or not the protein ends with '*'
# forbid:     no stop codon is allowed anywhere
STOP_POLICIES = ("as_protein", "require", "forbid")

HARD_CONSTRAINTS = ("valid_codons", "translation", "stop_policy", "gc_range", "gc_windows", "motifs", "allowed_codons")


@dataclass(frozen=True)
class EvaluationSettings:
    gc_min: float = 40.0
    gc_max: float = 60.0
    window_size: Optional[int] = None
    window_gc_min: Optional[float] = None
    window_gc_max: Optional[float] = None
    rare_threshold: float = 0.2
    stop_policy: str = "as_protein"
    # Codons below this fraction of the best synonym's frequency are invalid; 0 switches the check off
    # (it is also applied when the host profile uses zero_policy="forbid").
    min_relative_adaptiveness: float = 0.0

    def __post_init__(self) -> None:
        if self.stop_policy not in STOP_POLICIES:
            raise ValueError(f"stop_policy must be one of {STOP_POLICIES}, got {self.stop_policy!r}")
        if not 0 <= self.gc_min <= self.gc_max <= 100:
            raise ValueError(f"GC interval must satisfy 0 <= min <= max <= 100, got [{self.gc_min}, {self.gc_max}]")
        if not 0 <= self.min_relative_adaptiveness <= 1:
            raise ValueError("min_relative_adaptiveness must be in [0, 1]")

    @classmethod
    def from_dp(cls, dp: DPSettings, stop_policy: str = "as_protein") -> "EvaluationSettings":
        """Use exactly the constraints the DP enforced."""
        return cls(dp.gc_min, dp.gc_max, dp.window_size, dp.window_gc_min, dp.window_gc_max, dp.rare_threshold,
                   stop_policy, dp.min_relative_adaptiveness)

    @property
    def window_bounds(self) -> tuple[float, float]:
        lo = self.gc_min if self.window_gc_min is None else self.window_gc_min
        hi = self.gc_max if self.window_gc_max is None else self.window_gc_max
        return lo, hi


@dataclass
class Evaluation:
    genetic_code_table: int = 1
    expected_protein: str = ""
    translated_protein: str = ""
    # --- hard constraints (False until proven; None = not applicable)
    codons_valid: bool = False
    translation_ok: bool = False
    stop_policy_ok: bool = False
    gc_in_range: bool = False
    window_ok: Optional[bool] = None
    allowed_codons_ok: Optional[bool] = None
    motif_hits: list[str] = field(default_factory=list)  # "label@start", kept for compact reporting
    motif_matches: list[MotifMatch] = field(default_factory=list)
    # --- GC detail
    gc_percent: float = 0.0
    gc_deviation: float = 0.0
    gc_suitability: float = 0.0  # 1 at the interval midpoint, 0 at/after its edges
    window_violation_count: int = 0
    window_violations: list[WindowViolation] = field(default_factory=list)
    window_gc_min: Optional[float] = None
    window_gc_max: Optional[float] = None
    # --- soft metrics
    cai: float = float("nan")
    log_score: float = float("nan")
    usage_suitability: float = float("nan")
    rare_codons: int = 0
    rare_fraction: float = 0.0
    rna_available: Optional[bool] = None  # None: RNA scoring not requested
    rna_mfe: Optional[float] = None
    rna_mfe_per_nt: Optional[float] = None
    rna_structure: Optional[str] = None
    problems: list[str] = field(default_factory=list)  # reasons a hard constraint failed
    notes: list[str] = field(default_factory=list)  # informational, never affect validity

    @property
    def motifs_ok(self) -> bool:
        return not self.motif_hits

    @property
    def constraints(self) -> dict[str, Optional[bool]]:
        """Result of every hard constraint; None means it does not apply."""
        return {
            "valid_codons": self.codons_valid,
            "translation": self.translation_ok,
            "stop_policy": self.stop_policy_ok,
            "gc_range": self.gc_in_range,
            "gc_windows": self.window_ok,
            "motifs": self.codons_valid and self.motifs_ok,
            "allowed_codons": self.allowed_codons_ok,
        }

    @property
    def failed_constraints(self) -> list[str]:
        return [name for name, ok in self.constraints.items() if ok is False]

    @property
    def valid(self) -> bool:
        """True only if every applicable hard constraint holds. Scores play no part."""
        return not self.failed_constraints


def _gc_suitability(pct: float, lo: float, hi: float) -> float:
    half = (hi - lo) / 2
    if half <= 0:
        return 1.0 if pct == lo else 0.0
    return max(0.0, 1.0 - abs(pct - (lo + hi) / 2) / half)


def _expected_protein(protein: str, policy: str) -> tuple[str, Optional[str]]:
    """The protein the DNA must translate to under the stop policy, plus a note if it was adjusted."""
    body = protein[:-1] if protein.endswith(STOP) else protein
    if policy == "require":
        return body + STOP, None
    if policy == "forbid":
        note = "protein ends with '*' but stop_policy='forbid': the terminal stop was removed from the expected protein"
        return body, note if protein.endswith(STOP) else None
    return protein, None


def evaluate_sequence(
    dna: str,
    protein: str,
    usage: CodonUsageTable,
    detector: MotifDetector,
    settings: EvaluationSettings,
    rna_settings: object = None,
) -> Evaluation:
    """Re-verify a DNA sequence from scratch. `rna_settings` (services.rna_structure.RNASettings) adds RNA data."""
    ev = Evaluation(genetic_code_table=usage.table_id)
    protein = normalize_sequence(protein)
    ev.expected_protein, note = _expected_protein(protein, settings.stop_policy)
    if note:
        ev.notes.append(note)

    try:
        seq = to_dna(dna)
        codons = split_codons(seq)
        if not codons:
            raise ValueError("sequence is empty")
    except ValueError as exc:
        ev.problems.append(f"invalid codons: {exc}")
        return ev
    ev.codons_valid = True

    # Translation equivalence and stop-codon policy.
    ev.translated_protein = translate(seq, usage.table_id)
    ev.translation_ok = ev.translated_protein == ev.expected_protein
    if not ev.translation_ok:
        ev.problems.append(
            f"translation mismatch: got {ev.translated_protein!r}, expected {ev.expected_protein!r}"
        )
    internal = [i + 1 for i, aa in enumerate(ev.translated_protein[:-1]) if aa == STOP]
    ends_with_stop = ev.translated_protein.endswith(STOP)
    if internal:
        ev.problems.append(f"internal stop codon at codon position(s) {internal[:5]}")
    if settings.stop_policy == "forbid":
        ev.stop_policy_ok = STOP not in ev.translated_protein
        if not ev.stop_policy_ok and not internal:
            ev.problems.append("stop codon present but stop_policy='forbid'")
    elif settings.stop_policy == "require":
        ev.stop_policy_ok = ends_with_stop and not internal
        if not ends_with_stop:
            ev.problems.append("terminal stop codon required by stop_policy='require' but absent")
    else:
        ev.stop_policy_ok = ends_with_stop == protein.endswith(STOP) and not internal
        if ends_with_stop != protein.endswith(STOP) and not internal:
            ev.problems.append("terminal stop codon does not match the protein (stop_policy='as_protein')")

    # Global GC and sliding windows.
    ev.gc_percent = gc_percent(seq)
    ev.gc_in_range = GCConstraint(settings.gc_min, settings.gc_max, len(seq)).satisfied(gc_count(seq))
    ev.gc_deviation = interval_distance(ev.gc_percent, settings.gc_min, settings.gc_max)
    ev.gc_suitability = _gc_suitability(ev.gc_percent, settings.gc_min, settings.gc_max)
    if not ev.gc_in_range:
        ev.problems.append(f"GC {ev.gc_percent:.1f}% outside [{settings.gc_min}, {settings.gc_max}]")
    # Like the DP, only full windows are checked.
    if settings.window_size is not None and len(seq) >= settings.window_size:
        lo, hi = settings.window_bounds
        values = sliding_window_gc(seq, settings.window_size)
        ev.window_gc_min, ev.window_gc_max = float(values.min()), float(values.max())
        ev.window_violations = find_window_violations(seq, settings.window_size, lo, hi)
        ev.window_violation_count = len(ev.window_violations)
        ev.window_ok = not ev.window_violations
        if ev.window_violations:
            ev.problems.append(
                f"{len(ev.window_violations)} GC window(s) outside [{lo}, {hi}] (first at {ev.window_violations[0].start})"
            )

    # Prohibited motifs.
    ev.motif_matches = detector.report(seq)
    ev.motif_hits = [f"{m.name}{' (rc)' if m.strand == '-' else ''}@{m.start}" for m in ev.motif_matches]
    if ev.motif_hits:
        ev.problems.append("prohibited motif(s): " + ", ".join(ev.motif_hits))

    # Host restriction on which codons may be used.
    if settings.min_relative_adaptiveness > 0 or usage.zero_policy == "forbid":
        bad = []
        for i, codon in enumerate(codons, 1):
            allowed = usage.allowed_codons(codon_to_amino_acid(codon, usage.table_id), settings.min_relative_adaptiveness)
            if codon not in allowed:
                bad.append(f"{codon}@{i}")
        ev.allowed_codons_ok = not bad
        if bad:
            ev.problems.append("codon(s) not allowed by the host profile: " + ", ".join(bad[:5]))

    # Soft metrics.
    ev.cai = usage.cai(seq)
    ev.log_score = usage.score_codons(codons)
    ev.usage_suitability = usage.usage_suitability(seq)
    ev.rare_codons = sum(usage.relative_adaptiveness(c) < settings.rare_threshold for c in codons)
    ev.rare_fraction = ev.rare_codons / len(codons)
    if math.isnan(ev.cai):
        ev.notes.append("CAI not available: the sequence has no codon with usable reference data")

    if rna_settings is not None and getattr(rna_settings, "enabled", True):
        _add_rna(ev, seq, rna_settings)
    return ev


def _add_rna(ev: Evaluation, seq: str, rna_settings: object) -> None:
    from services import rna_structure  # imported lazily: services depends on core, not the other way round

    status = rna_structure.get_status()
    ev.rna_available = status.available
    if not status.available:
        ev.notes.append(status.message)
        return
    try:
        res = rna_structure.fold_dna(
            seq, rna_settings.window, rna_settings.five_prime_nt, rna_settings.ensemble
        )
    except Exception as exc:  # RNA data is optional; a failed fold must not decide validity
        ev.notes.append(f"RNA folding failed: {exc}")
        return
    if res is not None:
        ev.rna_mfe, ev.rna_mfe_per_nt, ev.rna_structure = res.mfe, res.mfe_per_nt, res.structure


def evaluate_candidates(
    candidates: list[Candidate],
    usage: CodonUsageTable,
    detector: MotifDetector,
    settings: EvaluationSettings,
    rna_settings: object = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[Candidate], list[tuple[Candidate, list[str]]]]:
    """Evaluate every candidate, write scores/flags onto it, and split into (valid, rejected+reasons).

    Rejected candidates are excluded from the valid list whatever their scores. RNA folding, if requested,
    runs only for the valid ones.
    """
    valid: list[Candidate] = []
    rejected: list[tuple[Candidate, list[str]]] = []
    for c in candidates:
        ev = evaluate_sequence(c.dna, c.protein, usage, detector, settings)
        c.scores.update(
            cai=ev.cai, log_score=ev.log_score, usage_suitability=ev.usage_suitability, gc_percent=ev.gc_percent,
            gc_deviation=ev.gc_deviation, gc_suitability=ev.gc_suitability, rare_fraction=ev.rare_fraction,
        )
        if ev.window_gc_min is not None:
            c.scores.update(window_gc_min=ev.window_gc_min, window_gc_max=ev.window_gc_max)
        c.flags.update(
            translation_ok=ev.translation_ok, stop_policy_ok=ev.stop_policy_ok, gc_ok=ev.gc_in_range,
            motif_ok=ev.motifs_ok, window_ok=ev.window_ok, codons_ok=ev.codons_valid,
            constraints=ev.constraints, failed_constraints=ev.failed_constraints,
            valid=ev.valid, problems=ev.problems, notes=ev.notes,
        )
        if ev.valid:
            valid.append(c)
        else:
            rejected.append((c, ev.problems))
    if rna_settings is not None and valid:
        from services import rna_structure

        status = rna_structure.annotate_candidates(valid, rna_settings, progress_callback=progress_callback)
        for c in valid:
            c.flags["rna_status"] = status.message
    return valid, rejected


def valid_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Candidates that were evaluated and passed every hard constraint; unevaluated ones are excluded."""
    return [c for c in candidates if c.flags.get("valid") is True]
