"""Feature extraction shared by model training and inference.

One code path produces every feature vector: `FeatureExtractor.extract` (and the frame helpers built on it).
Training data, candidate sequences and single sequences all go through it, so the two phases cannot drift.

Feature groups, in the fixed order in which their features appear
    basic            length_nt, length_codons
    gc               gc_percent, gc3_percent (GC at third codon positions)
    usage            mean_log_usage, usage_suitability, mean_relative_adaptiveness, min_relative_adaptiveness,
                     rare_codon_fraction, cai
    host             host_<name>: one-hot over the supported hosts (the sorted host names of the usage tables)
    codon_frequency  codon_freq_<XXX> for all 64 codons in A,C,G,T order: share of each codon in the sequence
    codon_pair       codon_pair_score_mean, codon_pair_coverage; only with a CodonPairReference
    rna              rna_mfe, rna_mfe_per_nt, rna_paired_fraction, rna_five_prime_paired_fraction,
                     rna_pair_count, rna_max_stem_length; only when ViennaRNA is available

Definitions
    * A terminal stop codon is kept for length, GC and codon_freq_*, but excluded from the usage features
      (usage, CAI and rare-codon metrics are about sense codons). An internal stop codon is rejected.
    * Rare codon: relative adaptiveness w = frequency / best synonymous frequency is below `rare_threshold`
      (default 0.2, the same threshold the optimizer uses). rare_codon_fraction is rare codons / sense codons.
    * cai is computed against the host's own usage table as reference. It is NaN when no codon qualifies
      (e.g. only Met/Trp). codon_pair_* are NaN when no adjacent pair appears in the reference.
    * Host-specific features always use the usage table of the sequence's own host; hosts are never pooled.

Missing optional groups are decided once, at construction (see `groups`), and recorded in the FeatureSchema,
so a model trained with RNA features is never silently fed vectors without them.
No biological values are built in: usage tables and codon-pair references come from the caller's data.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import pandas as pd

from core.candidate_manager import Candidate
from core.codon_mapper import normalize_codon, split_codons, stop_codons, to_dna, verify_translation
from core.codon_usage import CodonUsageTable
from core.gc_analyzer import gc_percent
from core.validator import normalize_sequence
from services import rna_structure

FEATURE_SCHEMA_VERSION = 1
DEFAULT_RARE_THRESHOLD = 0.2

ALL_CODONS = tuple("".join(p) for p in itertools.product("ACGT", repeat=3))
GROUPS = ("basic", "gc", "usage", "host", "codon_frequency", "codon_pair", "rna")
DEFAULT_GROUPS = ("basic", "gc", "usage", "host", "codon_frequency")

_FIXED_FEATURES = {
    "basic": ("length_nt", "length_codons"),
    "gc": ("gc_percent", "gc3_percent"),
    "usage": (
        "mean_log_usage", "usage_suitability", "mean_relative_adaptiveness", "min_relative_adaptiveness",
        "rare_codon_fraction", "cai",
    ),
    "codon_frequency": tuple(f"codon_freq_{c}" for c in ALL_CODONS),
    "codon_pair": ("codon_pair_score_mean", "codon_pair_coverage"),
    "rna": (
        "rna_mfe", "rna_mfe_per_nt", "rna_paired_fraction", "rna_five_prime_paired_fraction",
        "rna_pair_count", "rna_max_stem_length",
    ),
}
# Features that are legitimately undefined for some sequences; every other feature must be finite.
NULLABLE_FEATURES = frozenset({"cai", "codon_pair_score_mean", "codon_pair_coverage"})


class FeatureError(ValueError):
    """Invalid input sequence, host, configuration or feature table."""


def _slug(host: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", host.lower()).strip("_")


# ---------------------------------------------------------------- codon-pair reference

class CodonPairReference:
    """Codon-pair scores supplied by the user (e.g. a published or measured table). Nothing is built in."""

    def __init__(self, scores: Mapping[tuple[str, str], float], name: str):
        if not name:
            raise FeatureError("a codon-pair reference needs a name, so the feature schema can record it")
        clean: dict[tuple[str, str], float] = {}
        for (a, b), score in scores.items():
            try:
                key = (normalize_codon(a), normalize_codon(b))
            except ValueError as exc:
                raise FeatureError(f"invalid codon pair ({a!r}, {b!r}): {exc}") from exc
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise FeatureError(f"score for pair {key} must be a finite number, got {score!r}")
            if key in clean:
                raise FeatureError(f"duplicate codon pair {key}")
            clean[key] = float(score)
        if not clean:
            raise FeatureError("a codon-pair reference must contain at least one pair")
        self.name = name
        self._scores = clean

    @classmethod
    def from_table(cls, source: Union[str, Path, pd.DataFrame], name: Optional[str] = None) -> "CodonPairReference":
        """Load a table with columns codon1, codon2, score."""
        df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, comment="#", dtype=str)
        df.columns = [str(c).strip().lower() for c in df.columns]
        missing = [c for c in ("codon1", "codon2", "score") if c not in df.columns]
        if missing:
            raise FeatureError(f"codon-pair table is missing column(s): {missing}")
        scores: dict[tuple[str, str], float] = {}
        for i, row in enumerate(df.itertuples(index=False), 1):
            try:
                value = float(row.score)
            except (TypeError, ValueError):
                raise FeatureError(f"codon-pair table row {i}: score {row.score!r} is not a number") from None
            pair = tuple(str(c).strip().upper().replace("U", "T") for c in (row.codon1, row.codon2))
            if pair in scores:
                raise FeatureError(f"codon-pair table row {i}: duplicate pair {pair}")
            scores[pair] = value
        label = name or ("" if isinstance(source, pd.DataFrame) else Path(source).stem)
        return cls(scores, label)

    def get(self, first: str, second: str) -> Optional[float]:
        return self._scores.get((first, second))

    def __len__(self) -> int:
        return len(self._scores)


# ---------------------------------------------------------------- schema

@dataclass(frozen=True)
class FeatureSchema:
    """Everything that determines the meaning and order of a feature vector. Store it with the model."""

    version: int
    names: tuple[str, ...]
    groups: tuple[str, ...]
    hosts: tuple[str, ...]
    table_id: int
    rare_threshold: float
    rna_window: Optional[int]
    rna_five_prime_nt: int
    pair_reference: Optional[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version, "names": list(self.names), "groups": list(self.groups),
            "hosts": list(self.hosts), "table_id": self.table_id, "rare_threshold": self.rare_threshold,
            "rna_window": self.rna_window, "rna_five_prime_nt": self.rna_five_prime_nt,
            "pair_reference": self.pair_reference,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "FeatureSchema":
        try:
            return cls(
                int(data["version"]), tuple(data["names"]), tuple(data["groups"]), tuple(data["hosts"]),
                int(data["table_id"]), float(data["rare_threshold"]), data["rna_window"],
                int(data["rna_five_prime_nt"]), data["pair_reference"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FeatureError(f"invalid feature schema: {exc!r}") from exc

    def differences(self, other: "FeatureSchema") -> list[str]:
        """Human-readable differences from another schema (empty list: identical)."""
        out = []
        for name in ("version", "table_id", "rare_threshold", "rna_window", "rna_five_prime_nt", "pair_reference"):
            a, b = getattr(self, name), getattr(other, name)
            if a != b:
                out.append(f"{name}: {a!r} != {b!r}")
        for name in ("groups", "hosts"):
            a, b = getattr(self, name), getattr(other, name)
            if a != b:
                out.append(f"{name}: {list(a)} != {list(b)}")
        if self.names != other.names:
            missing = [n for n in self.names if n not in other.names]
            extra = [n for n in other.names if n not in self.names]
            detail = f"missing {missing[:5]}, extra {extra[:5]}" if missing or extra else "same names, different order"
            out.append(f"feature names differ ({detail})")
        return out


# ---------------------------------------------------------------- validation of feature tables

def validate_feature_frame(df: pd.DataFrame, schema: Union[FeatureSchema, Sequence[str]]) -> list[str]:
    """Problems with a feature table: missing/unexpected/duplicate columns, non-numeric, infinite or NaN values."""
    names = schema.names if isinstance(schema, FeatureSchema) else tuple(schema)
    problems: list[str] = []
    cols = list(df.columns)
    if len(set(cols)) != len(cols):
        problems.append(f"duplicate column(s): {sorted({c for c in cols if cols.count(c) > 1})}")
    missing = [n for n in names if n not in cols]
    extra = [c for c in cols if c not in names]
    if missing:
        problems.append(f"missing feature(s): {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    if extra:
        problems.append(f"unsupported feature(s): {extra[:8]}{' ...' if len(extra) > 8 else ''}")
    for name in names:
        if cols.count(name) != 1:
            continue
        column = pd.to_numeric(df[name], errors="coerce")
        non_numeric = df[name].notna() & column.isna()
        if non_numeric.any():
            problems.append(f"feature {name!r} has non-numeric value(s) in row(s) {list(df.index[non_numeric])[:5]}")
            continue
        if (column.abs() == float("inf")).any():
            problems.append(f"feature {name!r} contains infinite value(s)")
        if name not in NULLABLE_FEATURES and column.isna().any():
            problems.append(f"feature {name!r} has missing value(s) in row(s) {list(df.index[column.isna()])[:5]}")
    return problems


def check_feature_frame(df: pd.DataFrame, schema: Union[FeatureSchema, Sequence[str]]) -> None:
    problems = validate_feature_frame(df, schema)
    if problems:
        raise FeatureError("invalid feature table: " + "; ".join(problems))


def align_frame(df: pd.DataFrame, schema: Union[FeatureSchema, Sequence[str]]) -> pd.DataFrame:
    """Validated copy with columns in the schema's order, as floats."""
    check_feature_frame(df, schema)
    names = schema.names if isinstance(schema, FeatureSchema) else tuple(schema)
    return df[list(names)].apply(pd.to_numeric).astype(float)


def check_requested_features(requested: Iterable[str], schema: FeatureSchema) -> None:
    unsupported = [r for r in requested if r not in schema.names]
    if unsupported:
        raise FeatureError(f"unsupported feature(s): {unsupported}")


# ---------------------------------------------------------------- the extractor

class FeatureExtractor:
    def __init__(
        self,
        usage: Union[CodonUsageTable, Mapping[str, CodonUsageTable], Iterable[CodonUsageTable]],
        groups: Optional[Sequence[str]] = None,
        rare_threshold: float = DEFAULT_RARE_THRESHOLD,
        pair_reference: Optional[CodonPairReference] = None,
        rna_window: Optional[int] = None,
        rna_five_prime_nt: int = 30,
    ):
        """`groups=None` selects the default groups plus codon_pair (if a reference is given) and rna (if
        ViennaRNA is available now). Pass groups explicitly to fix the schema independently of the machine."""
        if isinstance(usage, CodonUsageTable):
            tables = [usage]
        elif isinstance(usage, Mapping):
            tables = list(usage.values())
        else:
            tables = list(usage)
        if not tables:
            raise FeatureError("at least one host codon usage table is required")
        self._tables: dict[str, CodonUsageTable] = {}
        for t in tables:
            key = t.host.strip().lower()
            if key in self._tables:
                raise FeatureError(f"duplicate host {t.host!r}")
            self._tables[key] = t
        table_ids = {t.table_id for t in tables}
        if len(table_ids) != 1:
            raise FeatureError(f"all host tables must use one genetic code, got {sorted(table_ids)}")
        self.table_id = table_ids.pop()
        hosts = tuple(sorted(t.host for t in tables))
        slugs = [_slug(h) for h in hosts]
        if len(set(slugs)) != len(slugs) or "" in slugs:
            raise FeatureError(f"host names cannot be turned into distinct feature names: {list(hosts)}")
        self._slugs = dict(zip(hosts, slugs))

        if not 0 <= rare_threshold <= 1:
            raise FeatureError("rare_threshold must be in [0, 1]")
        if rna_five_prime_nt < 1 or (rna_window is not None and rna_window < 1):
            raise FeatureError("rna_window and rna_five_prime_nt must be positive")
        self.rare_threshold = rare_threshold
        self.pair_reference = pair_reference
        self.rna_window = rna_window
        self.rna_five_prime_nt = rna_five_prime_nt
        self._stops = frozenset(stop_codons(self.table_id))
        self.groups = self._resolve_groups(groups)

        names: list[str] = []
        for group in self.groups:
            if group == "host":
                names.extend(f"host_{self._slugs[h]}" for h in hosts)
            else:
                names.extend(_FIXED_FEATURES[group])
        use_rna = "rna" in self.groups
        self.schema = FeatureSchema(
            FEATURE_SCHEMA_VERSION, tuple(names), self.groups, hosts, self.table_id, rare_threshold,
            rna_window if use_rna else None, rna_five_prime_nt if use_rna else 0,
            pair_reference.name if "codon_pair" in self.groups else None,
        )

    def _resolve_groups(self, groups: Optional[Sequence[str]]) -> tuple[str, ...]:
        status = rna_structure.get_status()
        if groups is None:
            chosen = set(DEFAULT_GROUPS)
            if self.pair_reference is not None:
                chosen.add("codon_pair")
            if status.available:
                chosen.add("rna")
        else:
            unknown = [g for g in groups if g not in GROUPS]
            if unknown:
                raise FeatureError(f"unsupported feature group(s) {unknown}; choose from {list(GROUPS)}")
            chosen = set(groups)
            if "codon_pair" in chosen and self.pair_reference is None:
                raise FeatureError("feature group 'codon_pair' needs a CodonPairReference")
            if "rna" in chosen and not status.available:
                raise FeatureError("feature group 'rna' needs ViennaRNA: " + status.message)
        if not chosen:
            raise FeatureError("at least one feature group is required")
        return tuple(g for g in GROUPS if g in chosen)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.schema.names

    @property
    def supported_hosts(self) -> tuple[str, ...]:
        return self.schema.hosts

    def _table(self, host: str) -> CodonUsageTable:
        table = self._tables.get(str(host).strip().lower())
        if table is None:
            raise FeatureError(f"unsupported host {host!r}; supported hosts: {list(self.supported_hosts)}")
        return table

    def _prepare(self, dna: str) -> tuple[str, list[str], list[str]]:
        try:
            seq = to_dna(dna)
            codons = split_codons(seq)
        except ValueError as exc:
            raise FeatureError(f"invalid DNA sequence: {exc}") from exc
        if not codons:
            raise FeatureError("invalid DNA sequence: it is empty")
        internal = [i + 1 for i, c in enumerate(codons[:-1]) if c in self._stops]
        if internal:
            raise FeatureError(f"internal stop codon at codon position(s) {internal[:5]}")
        sense = codons[:-1] if codons[-1] in self._stops else codons
        if not sense:
            raise FeatureError("the sequence has no sense codons")
        return seq, codons, sense

    def extract(self, dna: str, host: str, protein: Optional[str] = None) -> dict[str, float]:
        """The feature dictionary, keys in schema order. `protein`, if given, must match the translation."""
        table = self._table(host)
        seq, codons, sense = self._prepare(dna)
        if protein is not None and not verify_translation(seq, protein, self.table_id):
            raise FeatureError(f"the DNA does not translate to the given protein {normalize_sequence(protein)!r}")
        sense_dna = "".join(sense)
        out: dict[str, float] = {}

        if "basic" in self.groups:
            out["length_nt"], out["length_codons"] = float(len(seq)), float(len(codons))
        if "gc" in self.groups:
            out["gc_percent"] = gc_percent(seq)
            out["gc3_percent"] = 100.0 * sum(c[2] in "GC" for c in codons) / len(codons)
        if "usage" in self.groups:
            weights = [table.relative_adaptiveness(c) for c in sense]
            out["mean_log_usage"] = sum(table.log_frequency(c) for c in sense) / len(sense)
            out["usage_suitability"] = table.usage_suitability(sense_dna)
            out["mean_relative_adaptiveness"] = sum(weights) / len(weights)
            out["min_relative_adaptiveness"] = min(weights)
            out["rare_codon_fraction"] = sum(w < self.rare_threshold for w in weights) / len(weights)
            out["cai"] = table.cai(sense_dna)
        if "host" in self.groups:
            for h in self.supported_hosts:
                out[f"host_{self._slugs[h]}"] = 1.0 if h == table.host else 0.0
        if "codon_frequency" in self.groups:
            counts = dict.fromkeys(ALL_CODONS, 0)
            for c in codons:
                counts[c] += 1
            for c in ALL_CODONS:
                out[f"codon_freq_{c}"] = counts[c] / len(codons)
        if "codon_pair" in self.groups:
            pairs = list(zip(codons, codons[1:]))
            found = [s for s in (self.pair_reference.get(a, b) for a, b in pairs) if s is not None]
            out["codon_pair_score_mean"] = sum(found) / len(found) if found else float("nan")
            out["codon_pair_coverage"] = len(found) / len(pairs) if pairs else float("nan")
        if "rna" in self.groups:
            res = rna_structure.fold_dna(seq, self.rna_window, self.rna_five_prime_nt)
            if res is None:
                raise FeatureError("RNA features requested but ViennaRNA is unavailable")
            out.update(
                rna_mfe=res.mfe, rna_mfe_per_nt=res.mfe_per_nt, rna_paired_fraction=res.paired_fraction,
                rna_five_prime_paired_fraction=res.five_prime_paired_fraction,
                rna_pair_count=float(res.pair_count), rna_max_stem_length=float(res.max_stem_length),
            )
        bad = [k for k, v in out.items() if k not in NULLABLE_FEATURES and not math.isfinite(v)]
        if bad:
            raise FeatureError(f"feature(s) {bad} are not finite for this sequence")
        return {name: out[name] for name in self.feature_names}

    def extract_vector(self, dna: str, host: str, protein: Optional[str] = None) -> list[float]:
        return list(self.extract(dna, host, protein).values())

    def extract_frame(
        self,
        rows: pd.DataFrame,
        dna_column: str = "dna_sequence",
        host_column: str = "host",
        protein_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """Features for every row (training data or any table of sequences), index preserved."""
        needed = [dna_column, host_column] + ([protein_column] if protein_column else [])
        missing = [c for c in needed if c not in rows.columns]
        if missing:
            raise FeatureError(f"input table is missing column(s): {missing}")
        records = []
        for idx, row in rows.iterrows():
            try:
                protein = row[protein_column] if protein_column else None
                records.append(self.extract(row[dna_column], row[host_column], protein))
            except FeatureError as exc:
                raise FeatureError(f"row {idx!r}: {exc}") from exc
        return pd.DataFrame(records, index=rows.index, columns=list(self.feature_names), dtype=float)

    def extract_candidates(self, candidates: Iterable[Candidate], host: str) -> pd.DataFrame:
        """Features for pipeline candidates, indexed by candidate id; each DNA is checked against its protein."""
        cands = list(candidates)
        records = [self.extract(c.dna, host, c.protein) for c in cands]
        return pd.DataFrame(records, index=[c.id for c in cands], columns=list(self.feature_names), dtype=float)
