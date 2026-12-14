"""GC content, target intervals, DP feasibility pruning and sliding-window GC."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import ceil, floor
from typing import Optional, Sequence, Union

import numpy as np


def gc_count(seq: str) -> int:
    s = seq.upper()
    return s.count("G") + s.count("C")


def gc_percent(seq: str) -> float:
    return 100.0 * gc_count(seq) / len(seq) if seq else 0.0


def validate_gc_interval(gc_min: float, gc_max: float) -> None:
    if not (0 <= gc_min <= gc_max <= 100):
        raise ValueError(f"GC interval must satisfy 0 <= min <= max <= 100, got [{gc_min}, {gc_max}]")


def interval_distance(value: float, low: float, high: float) -> float:
    """0 inside [low, high], otherwise distance to the nearest bound."""
    return max(low - value, value - high, 0.0)


@dataclass(frozen=True)
class GCConstraint:
    """GC% interval converted to integer GC-count bounds for a fixed total length (nt)."""

    gc_min: float
    gc_max: float
    length_nt: int
    min_count: int = field(init=False)
    max_count: int = field(init=False)

    def __post_init__(self) -> None:
        validate_gc_interval(self.gc_min, self.gc_max)
        if self.length_nt <= 0:
            raise ValueError("length_nt must be positive")
        # Fractions avoid float error at exact boundaries (e.g. 45% of 40 nt).
        lo = ceil(Fraction(str(self.gc_min)) * self.length_nt / 100)
        hi = floor(Fraction(str(self.gc_max)) * self.length_nt / 100)
        object.__setattr__(self, "min_count", lo)
        object.__setattr__(self, "max_count", hi)

    @property
    def satisfiable(self) -> bool:
        """False if no integer GC count fits the interval at this length."""
        return self.min_count <= self.max_count

    def satisfied(self, gc_total: int) -> bool:
        return self.min_count <= gc_total <= self.max_count

    def is_feasible(
        self,
        gc_so_far: int,
        remaining_codons: int,
        remaining_min: Optional[int] = None,
        remaining_max: Optional[int] = None,
    ) -> bool:
        """Can a partial sequence still end inside the interval?

        Default bounds: GC_min_possible = Gc, GC_max_possible = Gc + 3*r.
        Pass the exact suffix bounds (see `suffix_gc_bounds`) for tighter pruning.
        """
        lower = gc_so_far + (remaining_min if remaining_min is not None else 0)
        upper = gc_so_far + (remaining_max if remaining_max is not None else 3 * remaining_codons)
        return lower <= self.max_count and upper >= self.min_count


def codon_gc_count(codon: str) -> int:
    return gc_count(codon)


def dp_gc_bounds(gc_so_far: int, remaining_codons: int) -> tuple[int, int]:
    """PRD bounds for a DP state: (GC_min_possible, GC_max_possible) = (Gc, Gc + 3*r)."""
    if gc_so_far < 0 or remaining_codons < 0:
        raise ValueError("gc_so_far and remaining_codons must be non-negative")
    return gc_so_far, gc_so_far + 3 * remaining_codons


@dataclass(frozen=True)
class PartialGCStatus:
    gc_so_far: int
    min_possible: int  # lowest final GC count still reachable
    max_possible: int  # highest final GC count still reachable
    min_allowed: int  # interval converted to counts for the final length
    max_allowed: int
    feasible: bool
    reason: str = ""  # why it is infeasible; empty when feasible


def partial_gc_status(
    prefix: str,
    remaining: Union[int, Sequence[Sequence[str]]],
    gc_min: float,
    gc_max: float,
) -> PartialGCStatus:
    """Can `prefix` still be completed inside [gc_min, gc_max]?

    `remaining` is either the number of codons left (PRD bounds Gc .. Gc + 3r) or the codon options of each
    remaining position (exact bounds from the synonymous choices).
    """
    gc = gc_count(prefix)
    if isinstance(remaining, int):
        r = remaining
        low, high = dp_gc_bounds(gc, r)
    else:
        r = len(remaining)
        lo, hi = suffix_gc_bounds(remaining)
        low, high = gc + lo[0], gc + hi[0]
    constraint = GCConstraint(gc_min, gc_max, len(prefix) + 3 * r)
    if not constraint.satisfiable:
        reason = f"no integer GC count fits [{gc_min}, {gc_max}]% at {constraint.length_nt} nt"
    elif low > constraint.max_count:
        reason = f"{low} GC already exceeds the maximum of {constraint.max_count}"
    elif high < constraint.min_count:
        reason = f"at most {high} GC reachable, below the minimum of {constraint.min_count}"
    else:
        reason = ""
    return PartialGCStatus(gc, low, high, constraint.min_count, constraint.max_count, not reason, reason)


def suffix_gc_bounds(options: Sequence[Sequence[str]]) -> tuple[list[int], list[int]]:
    """Exact (min, max) GC counts achievable from stage i to the end; index n is 0."""
    n = len(options)
    lo, hi = [0] * (n + 1), [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        counts = [gc_count(c) for c in options[i]]
        lo[i] = lo[i + 1] + min(counts)
        hi[i] = hi[i + 1] + max(counts)
    return lo, hi


def sliding_window_gc(seq: str, window: int, step: int = 1) -> np.ndarray:
    """GC% of each window start. A sequence shorter than `window` yields one whole-sequence window."""
    if window <= 0 or step <= 0:
        raise ValueError("window and step must be positive")
    n = len(seq)
    if n == 0:
        return np.empty(0)
    codes = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    is_gc = (codes == ord("G")) | (codes == ord("C"))
    csum = np.concatenate(([0], np.cumsum(is_gc)))
    w = min(window, n)
    counts = csum[w:] - csum[:-w]
    return counts[::step] * 100.0 / w


def window_violations(
    seq: str, window: int, gc_min: float, gc_max: float, step: int = 1
) -> list[tuple[int, float]]:
    """(start index, GC%) for each window outside [gc_min, gc_max]."""
    validate_gc_interval(gc_min, gc_max)
    values = sliding_window_gc(seq, window, step)
    return [
        (int(i) * step, float(v))
        for i, v in enumerate(values)
        if v < gc_min or v > gc_max
    ]


@dataclass(frozen=True)
class WindowViolation:
    start: int  # 0-based
    end: int  # exclusive
    gc_percent: float
    kind: str  # "below" or "above" the configured limits


def find_window_violations(
    seq: str, window: int, gc_min: float, gc_max: float, step: int = 1
) -> list[WindowViolation]:
    """Windows outside [gc_min, gc_max] with their span and direction."""
    validate_gc_interval(gc_min, gc_max)
    span = min(window, len(seq))
    out = []
    for i, v in enumerate(sliding_window_gc(seq, window, step)):
        if v < gc_min or v > gc_max:
            out.append(WindowViolation(i * step, i * step + span, float(v), "below" if v < gc_min else "above"))
    return out


def window_context(context: str, codon: str, window: int) -> str:
    """DP context after appending `codon`: the last window-1 nucleotides."""
    return (context + codon)[-(window - 1):]


def windows_ok_after_codon(context: str, codon: str, window: int, constraint: GCConstraint) -> bool:
    """Do all full windows ending inside `codon` satisfy `constraint` (built for the window length)?

    `context` holds the preceding min(window-1, nucleotides so far) nucleotides.
    """
    text = context + codon
    for k in range(len(codon)):
        start = len(context) + k - window + 1
        if start >= 0:
            w = text[start : start + window]
            if not constraint.satisfied(w.count("G") + w.count("C")):
                return False
    return True


@dataclass
class GCReport:
    gc_percent: float
    in_range: bool
    deviation: float  # distance outside [gc_min, gc_max], 0 if inside
    window_min: Optional[float] = None
    window_max: Optional[float] = None
    window_violation_count: int = 0

    @property
    def windows_ok(self) -> bool:
        return self.window_violation_count == 0


def analyze_gc(
    seq: str,
    gc_min: float,
    gc_max: float,
    window: Optional[int] = None,
    step: int = 1,
) -> GCReport:
    validate_gc_interval(gc_min, gc_max)
    pct = gc_percent(seq)
    report = GCReport(pct, gc_min <= pct <= gc_max, interval_distance(pct, gc_min, gc_max))
    if window:
        values = sliding_window_gc(seq, window, step)
        if values.size:
            report.window_min = float(values.min())
            report.window_max = float(values.max())
            report.window_violation_count = int(((values < gc_min) | (values > gc_max)).sum())
    return report
