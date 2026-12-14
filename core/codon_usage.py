"""Host-specific codon usage tables: log scoring, usage suitability and CAI.

Zero-frequency policy: a zero frequency is never passed to log(). Scores use log(max(freq, epsilon)),
epsilon=1e-6 by default. With zero_policy="floor" (default) such codons stay selectable but are heavily
penalised; with "forbid" they are removed from allowed_codons() unless every synonym is zero.
An amino acid whose codons are all zero or absent falls back to uniform weights, is listed in
`uniform_fallback`, and is excluded from CAI because it carries no host information.
Every table belongs to one host: nothing here assumes hosts share frequencies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from .codon_mapper import split_codons, synonymous_map, to_dna
from .validator import STOP, validate_genetic_code

REQUIRED_COLUMNS = ("host", "amino_acid", "codon", "usage_frequency")
DEFAULT_EPSILON = 1e-6
ZERO_POLICIES = ("floor", "forbid")

Source = Union[str, Path, pd.DataFrame]


@dataclass
class CodonUsageTable:
    """Per-amino-acid normalised codon frequencies for one host and genetic code."""

    host: str
    table_id: int
    frequencies: dict[str, float]  # codon -> frequency among synonymous codons, in [0, 1]
    epsilon: float = DEFAULT_EPSILON
    warnings: list[str] = field(default_factory=list)
    zero_policy: str = "floor"
    missing_codons: tuple[str, ...] = ()  # absent from the source data
    zero_frequency_codons: tuple[str, ...] = ()  # present with frequency 0
    uniform_fallback: tuple[str, ...] = ()  # amino acids with no usable data

    def __post_init__(self) -> None:
        if self.zero_policy not in ZERO_POLICIES:
            raise ValueError(f"zero_policy must be one of {ZERO_POLICIES}, got {self.zero_policy!r}")
        syn = synonymous_map(self.table_id)
        self._synonyms = syn
        self._aa_of = {c: aa for aa, cs in syn.items() for c in cs}
        self._log = {c: math.log(max(f, self.epsilon)) for c, f in self.frequencies.items()}
        self._w: dict[str, float] = {}
        for cs in syn.values():
            top = max(self.frequencies[c] for c in cs)
            for c in cs:
                self._w[c] = max(self.frequencies[c] / top, self.epsilon) if top > 0 else 1.0

    @property
    def incomplete_amino_acids(self) -> tuple[str, ...]:
        """Amino acids (or '*') with an absent codon or no usable frequencies."""
        bad = {self._aa_of[c] for c in self.missing_codons} | set(self.uniform_fallback)
        return tuple(sorted(bad))

    @property
    def is_complete(self) -> bool:
        return not self.incomplete_amino_acids

    def frequency(self, codon: str) -> float:
        return self.frequencies[self._check(codon)]

    def log_frequency(self, codon: str) -> float:
        """log(freq), floored at epsilon so zero-frequency codons never hit log(0)."""
        return self._log[self._check(codon)]

    def score_codons(self, codons: Iterable[str]) -> float:
        """Sum of log codon frequencies."""
        return sum(self._log[self._check(c)] for c in codons)

    def score_dna(self, dna: str) -> float:
        return self.score_codons(split_codons(dna))

    def relative_adaptiveness(self, codon: str) -> float:
        """w = freq / max synonymous freq, floored at epsilon."""
        return self._w[self._check(codon)]

    def usage_suitability(self, dna: str) -> float:
        """Log score rescaled to [0, 1] for this DNA's own protein: 1 = best codon everywhere.

        0 corresponds to the worst non-zero-frequency codon at every position; sequences using
        zero-frequency codons are clamped to 0. NaN for an empty sequence.
        """
        codons = split_codons(dna)
        if not codons:
            return float("nan")
        best = worst = score = 0.0
        for c in codons:
            syn = self._synonyms[self._aa_of[c]]
            nonzero = [self._log[s] for s in syn if self.frequencies[s] > 0] or [self._log[s] for s in syn]
            best += max(self._log[s] for s in syn)
            worst += min(nonzero)
            score += self._log[c]
        if best <= worst:
            return 1.0
        return min(1.0, max(0.0, (score - worst) / (best - worst)))

    def cai(self, dna: str, reference: Optional["CodonUsageTable"] = None) -> float:
        """Codon Adaptation Index against `reference` (default: this table).

        Met, Trp, stop codons and amino acids without usable reference data are excluded.
        NaN if no codon qualifies.
        """
        ref = reference or self
        if ref.table_id != self.table_id:
            raise ValueError(f"reference uses genetic code {ref.table_id}, sequence uses {self.table_id}")
        logs = []
        for c in split_codons(dna):
            aa = self._aa_of[c]
            if aa != STOP and len(self._synonyms[aa]) > 1 and aa not in ref.uniform_fallback:
                logs.append(math.log(ref._w[c]))
        return math.exp(sum(logs) / len(logs)) if logs else float("nan")

    def best_codon(self, amino_acid: str) -> str:
        return max(self._synonyms[amino_acid.upper()], key=lambda c: self.frequencies[c])

    def allowed_codons(self, amino_acid: str, min_relative: float = 0.0) -> tuple[str, ...]:
        """Synonymous codons with freq/max_freq >= min_relative, best first (never empty).

        With zero_policy="forbid", zero-frequency codons are dropped too.
        """
        cs = sorted(self._synonyms[amino_acid.upper()], key=lambda c: -self.frequencies[c])
        top = self.frequencies[cs[0]]
        forbid = self.zero_policy == "forbid"
        kept = tuple(
            c for c in cs
            if top <= 0 or (self.frequencies[c] / top >= min_relative and not (forbid and self.frequencies[c] == 0))
        )
        return kept or (cs[0],)

    def as_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "host": self.host,
                "amino_acid": aa,
                "codon": c,
                "usage_frequency": self.frequencies[c],
                "relative_adaptiveness": self._w[c],
            }
            for aa, cs in self._synonyms.items()
            for c in cs
        ]
        return pd.DataFrame(rows)

    def _check(self, codon: str) -> str:
        c = codon.strip().upper().replace("U", "T")
        if c not in self._aa_of:
            raise ValueError(f"unknown codon {codon!r} for genetic code table {self.table_id}")
        return c


def _read_frame(source: Source) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source, comment="#", skipinitialspace=True, dtype=str)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"codon usage data is missing column(s): {missing}")
    return df


def list_hosts(source: Source) -> list[str]:
    hosts = _read_frame(source)["host"].astype(str).str.strip()
    return sorted(set(hosts))


def build_codon_usage(
    source: Source,
    host: str,
    table_id: int = 1,
    epsilon: float = DEFAULT_EPSILON,
    zero_policy: str = "floor",
    require_complete: bool = False,
) -> CodonUsageTable:
    """Build one host's table. `require_complete=True` raises if any codon is absent or an amino acid has no data."""
    if not epsilon > 0:
        raise ValueError("epsilon must be > 0")
    if zero_policy not in ZERO_POLICIES:
        raise ValueError(f"zero_policy must be one of {ZERO_POLICIES}, got {zero_policy!r}")
    tid = validate_genetic_code(table_id)
    df = _read_frame(source)

    hosts = df["host"].astype(str).str.strip()
    sel = df[hosts.str.lower() == host.strip().lower()].copy()
    if sel.empty:
        raise ValueError(f"host {host!r} not found; available hosts: {sorted(set(hosts))}")
    canonical_host = hosts[sel.index].iloc[0]

    sel["codon"] = sel["codon"].astype(str).str.strip().str.upper().str.replace("U", "T")
    sel["amino_acid"] = sel["amino_acid"].astype(str).str.strip().str.upper()
    freq = pd.to_numeric(sel["usage_frequency"], errors="coerce").astype(float)
    bad = ~np.isfinite(freq) | (freq < 0)
    if bad.any():
        raise ValueError(f"invalid usage_frequency (non-numeric or negative) for codons: {list(sel.loc[bad, 'codon'])}")
    sel["usage_frequency"] = freq

    dupes = sorted(set(sel.loc[sel["codon"].duplicated(), "codon"]))
    if dupes:
        raise ValueError(f"duplicate codon rows for host {canonical_host!r}: {dupes}")

    synonyms = synonymous_map(tid)
    aa_of = {c: aa for aa, cs in synonyms.items() for c in cs}
    unknown = sorted(set(sel["codon"]) - set(aa_of))
    if unknown:
        raise ValueError(f"codons not valid for genetic code table {tid}: {unknown}")
    mismatch = [
        f"{c} is {aa_of[c]!r} in table {tid}, file says {aa!r}"
        for c, aa in zip(sel["codon"], sel["amino_acid"])
        if aa_of[c] != aa
    ]
    if mismatch:
        raise ValueError("amino_acid/codon mismatch: " + "; ".join(mismatch))

    warnings: list[str] = []
    raw = {c: 0.0 for c in aa_of}
    raw.update(zip(sel["codon"], sel["usage_frequency"]))
    absent = sorted(set(aa_of) - set(sel["codon"]))
    if absent:
        warnings.append(f"codons missing from data, treated as frequency 0: {absent}")

    freqs: dict[str, float] = {}
    fallback: list[str] = []
    for aa, cs in synonyms.items():
        total = sum(raw[c] for c in cs)
        if total <= 0:
            fallback.append(aa)
            warnings.append(f"all synonymous codons of {aa!r} have zero frequency; using uniform weights")
            freqs.update({c: 1.0 / len(cs) for c in cs})
        else:
            freqs.update({c: raw[c] / total for c in cs})

    zero = sorted(c for c, f in freqs.items() if f == 0 and c not in absent)
    if zero:
        warnings.append(f"zero-frequency codons scored with epsilon={epsilon:g} floor: {zero}")

    if require_complete and (absent or fallback):
        incomplete = sorted({aa_of[c] for c in absent} | set(fallback))
        raise ValueError(f"codon usage for host {canonical_host!r} is incomplete for amino acid(s) {incomplete}")

    return CodonUsageTable(
        canonical_host, tid, freqs, epsilon, warnings, zero_policy,
        tuple(absent), tuple(zero), tuple(fallback),
    )


def load_codon_usage(
    path: Source,
    host: str,
    table_id: int = 1,
    epsilon: float = DEFAULT_EPSILON,
    **options,
) -> CodonUsageTable:
    return build_codon_usage(path, host, table_id, epsilon, **options)


def load_all_hosts(
    source: Source,
    table_id: int = 1,
    epsilon: float = DEFAULT_EPSILON,
    **options,
) -> dict[str, CodonUsageTable]:
    """One independent table per host in the file; an invalid host raises with the host named."""
    df = _read_frame(source)
    profiles: dict[str, CodonUsageTable] = {}
    for host in list_hosts(df):
        try:
            profiles[host] = build_codon_usage(df, host, table_id, epsilon, **options)
        except ValueError as exc:
            raise ValueError(f"host {host!r}: {exc}") from exc
    return profiles


def load_project_hosts(
    codon_usage_path: Union[str, Path],
    hosts_dir: Optional[Union[str, Path]] = None,
    table_id: int = 1,
    epsilon: float = DEFAULT_EPSILON,
    **options,
) -> dict[str, CodonUsageTable]:
    """Load the primary codon usage table plus any additional host CSVs under `hosts_dir`."""
    primary = Path(codon_usage_path)
    profiles = load_all_hosts(primary, table_id=table_id, epsilon=epsilon, **options)
    extra_dir = Path(hosts_dir) if hosts_dir is not None else primary.parent / "hosts"
    if extra_dir.is_dir():
        for csv_path in sorted(extra_dir.glob("*.csv")):
            for host, table in load_all_hosts(csv_path, table_id=table_id, epsilon=epsilon, **options).items():
                if host not in profiles:
                    profiles[host] = table
    return profiles
