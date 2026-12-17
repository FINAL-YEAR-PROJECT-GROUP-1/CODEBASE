"""Turns DP records into a de-duplicated, size-limited, diverse pool of candidate sequences.

Selection
    1. Exact duplicate DNA is removed when records are added (the first record is kept and counts the merges).
    2. If the pool exceeds `pool_limit`, candidates are chosen by Pareto rank over (log score, rare codons,
       distance of GC from the target-interval midpoint), spreading across the objective space by crowding
       distance, so useful alternatives survive instead of only the top scorers.
    3. With `min_codon_distance` > 0, a candidate that differs from an already chosen one at fewer codon
       positions is skipped while alternatives remain. Skipped near-duplicates are re-admitted ("backfilled")
       only if the pool would otherwise be left short, so the filter never discards the last alternatives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .backtracking import ParetoRecord, reconstruct_path
from .gc_analyzer import gc_percent
from .pareto_optimizer import MAX, MIN, crowding_distances, non_dominated_sort, select_diverse, to_max_form


def codon_distance(a: str, b: str) -> int:
    """Number of codon positions at which two equal-length DNA sequences differ."""
    if len(a) != len(b):
        raise ValueError("sequences must have equal length")
    return sum(a[i : i + 3] != b[i : i + 3] for i in range(0, len(a), 3))


@dataclass
class Candidate:
    id: str
    dna: str
    protein: str
    gc_count: int
    gc_percent: float
    log_score: float
    rare_codons: int
    scores: dict[str, float] = field(default_factory=dict)  # filled by evaluation / RNA / ML stages
    flags: dict[str, object] = field(default_factory=dict)
    # Where the candidate came from: source, dp_record_id, dp_path_ids, dp_objectives, duplicates_merged.
    provenance: dict[str, object] = field(default_factory=dict)


@dataclass
class SelectionReport:
    pool_size: int = 0  # unique candidates considered
    selected: int = 0
    duplicates_removed: int = 0  # exact duplicate DNA merged away while adding
    near_duplicates_skipped: int = 0  # excluded for being too close to a chosen candidate
    backfilled: int = 0  # near-duplicates re-admitted because no further alternatives existed
    truncated: bool = False  # the pool limit dropped candidates


class CandidateManager:
    def __init__(
        self,
        protein: str,
        record_id: str = "seq",
        pool_limit: int = 200,
        gc_target: Optional[tuple[float, float]] = None,
        min_codon_distance: int = 0,
        backfill: bool = True,
        source: str = "dp",
    ):
        if pool_limit < 1:
            raise ValueError("pool_limit must be >= 1")
        if min_codon_distance < 0:
            raise ValueError("min_codon_distance must be >= 0")
        self.protein = protein
        self.record_id = record_id
        self.pool_limit = pool_limit
        self.gc_target = gc_target
        self.min_codon_distance = min_codon_distance
        self.backfill = backfill
        self.source = source
        self.truncated = False  # True if the pool limit dropped candidates
        self.duplicates_removed = 0
        self.report = SelectionReport()
        self._pool: dict[str, Candidate] = {}

    def __len__(self) -> int:
        return len(self._pool)

    def add_labels(self, labels: Iterable[ParetoRecord]) -> int:
        """Reconstruct and add DP records; returns how many new unique sequences were added."""
        added = 0
        for record in labels:
            path = reconstruct_path(record)  # shared nodes; the DNA is built once from them
            dna = "".join(node.codon for node in path)
            existing = self._pool.get(dna)
            if existing is not None:
                self.duplicates_removed += 1
                existing.provenance["duplicates_merged"] = int(existing.provenance.get("duplicates_merged", 0)) + 1
                continue
            scores = {}
            if record.five_prime_mfe is not None:
                scores["dp_five_prime_mfe"] = record.five_prime_mfe
                scores["five_prime_mfe"] = record.five_prime_mfe
            if record.log_score_host2 is not None:
                scores["log_score_host2"] = record.log_score_host2
            self._pool[dna] = Candidate(
                id="", dna=dna, protein=self.protein, gc_count=record.gc,
                gc_percent=gc_percent(dna), log_score=record.log_score, rare_codons=record.rare_codons,
                scores=scores,
                flags={"dp_record_id": record.candidate_id},
                provenance={
                    "source": self.source,
                    "dp_record_id": record.candidate_id,
                    "dp_path_ids": tuple(node.candidate_id for node in path),
                    "dp_objectives": tuple(record.objectives),
                    "duplicates_merged": 0,
                },
            )
            added += 1
        return added

    @property
    def _has_five_prime_mfe(self) -> bool:
        return bool(self._pool) and all("dp_five_prime_mfe" in c.scores for c in self._pool.values())

    @property
    def _has_host2(self) -> bool:
        return bool(self._pool) and all("log_score_host2" in c.scores for c in self._pool.values())

    @property
    def _senses(self) -> tuple[str, ...]:
        senses = [MAX, MIN]
        if self._has_five_prime_mfe:
            senses.append(MAX)
        if self._has_host2:
            senses.append(MAX)
        if self.gc_target is not None:
            senses.append(MIN)
        return tuple(senses)

    def _objectives(self, c: Candidate) -> tuple[float, ...]:
        """(log score: max, rare codons: min[, dp_five_prime_mfe: max][, log_score_host2: max][, GC distance: min])."""
        obj = [c.log_score, float(c.rare_codons)]
        if self._has_five_prime_mfe:
            obj.append(c.scores["dp_five_prime_mfe"])
        if self._has_host2:
            obj.append(c.scores["log_score_host2"])
        if self.gc_target is not None:
            obj.append(abs(c.gc_percent - sum(self.gc_target) / 2))
        return tuple(obj)

    def _diverse_order(self, items: list[Candidate]) -> list[Candidate]:
        """Pareto rank first; inside a front, the least crowded (most distinctive) candidates first."""
        ordered: list[Candidate] = []
        for front in non_dominated_sort(items, self._objectives, self._senses):
            dist = crowding_distances([to_max_form(self._objectives(c), self._senses) for c in front])
            ranked = sorted(zip(front, dist), key=lambda p: (-p[1], -p[0].log_score, p[0].dna))
            ordered.extend(c for c, _ in ranked)
        return ordered

    def select(self) -> list[Candidate]:
        """Up to pool_limit candidates, best log score first, with ids assigned."""
        items = list(self._pool.values())
        report = SelectionReport(pool_size=len(items), duplicates_removed=self.duplicates_removed)
        if self.min_codon_distance == 0:
            chosen, _ = select_diverse(items, self.pool_limit, self._objectives, self._senses)
        else:
            chosen, skipped = [], []
            for cand in self._diverse_order(items):
                if len(chosen) >= self.pool_limit:
                    break
                if any(codon_distance(cand.dna, k.dna) < self.min_codon_distance for k in chosen):
                    skipped.append(cand)
                else:
                    chosen.append(cand)
            if self.backfill:
                room = self.pool_limit - len(chosen)
                report.backfilled = min(room, len(skipped))
                chosen.extend(skipped[:report.backfilled])
            report.near_duplicates_skipped = len(skipped) - report.backfilled
        chosen.sort(key=lambda c: (-c.log_score, c.dna))
        for rank, c in enumerate(chosen, 1):
            c.id = f"{self.record_id}_c{rank:03d}"
        report.selected = len(chosen)
        report.truncated = len(items) - len(chosen) - report.near_duplicates_skipped > 0  # dropped by the limit
        self.truncated, self.report = report.truncated, report
        return chosen
