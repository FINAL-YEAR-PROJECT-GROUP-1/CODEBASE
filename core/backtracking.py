"""Reconstruct DNA from predecessor pointers.

A ParetoRecord stores only its own codon and a pointer to the previous record, so records that share a
prefix share the same predecessor objects and no per-state DNA string exists. A sequence is built on demand:
walk the pointers collecting codons last-to-first, reverse the list once, and join it once.
"""
from __future__ import annotations

from typing import Iterable, Optional


class ParetoRecord:
    """One DP path ending in a state. Records sharing a prefix share the predecessor objects."""

    __slots__ = (
        "codon", "parent", "position", "gc", "log_score", "rare_codons", "five_prime_mfe",
        "log_score_host2", "candidate_id", "objectives",
    )

    def __init__(
        self,
        codon: str,
        parent: Optional["ParetoRecord"],
        position: int,
        gc: int,
        log_score: float,
        rare_codons: int,
        candidate_id: int = -1,
        objectives: Optional[tuple[float, ...]] = None,
        five_prime_mfe: Optional[float] = None,
        log_score_host2: Optional[float] = None,
    ):
        self.codon = codon  # the codon selected at this record's position ("" for the root)
        self.parent = parent  # predecessor pointer
        self.position = position  # number of codons placed so far
        self.gc = gc  # GC nucleotides so far
        self.log_score = log_score  # sum of log codon frequencies
        self.rare_codons = rare_codons
        self.five_prime_mfe = five_prime_mfe  # 5' mRNA folding MFE (kcal/mol) once opening window is placed
        self.log_score_host2 = log_score_host2  # optional second-host cumulative log codon-usage score
        self.candidate_id = candidate_id  # unique id within one DP run; -1 if unassigned
        # Maximisation-form vector used for Pareto dominance (rare codons negated by default).
        self.objectives = objectives if objectives is not None else (log_score, -float(rare_codons))

    @property
    def predecessor(self) -> Optional["ParetoRecord"]:
        return self.parent

    def __repr__(self) -> str:
        return (
            f"ParetoRecord(id={self.candidate_id}, pos={self.position}, codon={self.codon!r}, "
            f"gc={self.gc}, objectives={self.objectives})"
        )


Label = ParetoRecord  # earlier name, kept for compatibility


def root_record() -> ParetoRecord:
    return ParetoRecord("", None, 0, 0, 0.0, 0, candidate_id=0, objectives=(0.0, 0.0))


root_label = root_record


def _walk(record: ParetoRecord, check: bool) -> list[ParetoRecord]:
    """Records from `record` back to (and excluding) the root, last position first."""
    nodes: list[ParetoRecord] = []
    node: Optional[ParetoRecord] = record
    expected = record.position
    while node is not None and node.parent is not None:
        if check and node.position != expected:
            raise ValueError(
                f"corrupt predecessor chain: record at position {node.position} where {expected} was expected"
            )
        nodes.append(node)
        node, expected = node.parent, expected - 1
    if check and expected != 0:
        raise ValueError(f"corrupt predecessor chain: it ends {expected} position(s) before the root")
    return nodes


def reconstruct_codons(record: ParetoRecord, check: bool = True) -> list[str]:
    """Codons in sequence order. `check` verifies the positions along the chain are consecutive."""
    codons = [node.codon for node in _walk(record, check)]  # recovered in reverse order
    codons.reverse()  # reverse into sequence order
    return codons


def reconstruct_dna(record: ParetoRecord, check: bool = True) -> str:
    return "".join(reconstruct_codons(record, check))  # concatenate


def reconstruct_many(records: Iterable[ParetoRecord], check: bool = True) -> list[str]:
    """DNA for each record. Only the final strings are built: no intermediate prefix strings are kept."""
    return [reconstruct_dna(r, check) for r in records]


def reconstruct_path(record: ParetoRecord, check: bool = True) -> list[ParetoRecord]:
    """The records along the DP path in sequence order (the root excluded). These are the shared nodes."""
    path = _walk(record, check)
    path.reverse()
    return path


def path_ids(record: ParetoRecord, check: bool = True) -> tuple[int, ...]:
    """candidate_id of every record on the DP path, in sequence order."""
    return tuple(node.candidate_id for node in reconstruct_path(record, check))
