"""Prohibited-motif detection with an Aho-Corasick automaton (DNA, ACGT only)."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd

_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_TRUE = {"1", "true", "t", "yes", "y"}


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _clean_motif(raw: str) -> str:
    s = re.sub(r"\s+", "", str(raw)).upper().replace("U", "T")
    if not s:
        raise ValueError("empty motif")
    bad = sorted(set(s) - set(_INDEX))
    if bad:
        raise ValueError(f"motif {raw!r} contains non-ACGT character(s): {bad}")
    return s


@dataclass(frozen=True)
class Motif:
    name: str
    sequence: str
    category: str = "custom"
    both_strands: bool = False

    def patterns(self) -> list[tuple[str, str]]:
        """(sequence, label) pairs; adds the reverse complement when both_strands and not palindromic."""
        pats = [(self.sequence, self.name)]
        rc = reverse_complement(self.sequence)
        if self.both_strands and rc != self.sequence:
            pats.append((rc, f"{self.name} (rc)"))
        return pats


@dataclass(frozen=True)
class MotifHit:
    start: int  # 0-based
    end: int  # exclusive
    label: str


@dataclass(frozen=True)
class MotifMatch:
    """A reportable hit: which motif, where, and on which strand."""

    name: str
    category: str
    sequence: str  # motif as defined
    matched: str  # text found in the DNA (reverse complement on the '-' strand)
    start: int  # 0-based
    end: int  # exclusive
    strand: str  # '+' or '-'

    @property
    def position(self) -> int:
        """1-based start, for user-facing reports."""
        return self.start + 1


class AhoCorasick:
    """Full DFA over ACGT. States are ints, so they can be part of a DP state key."""

    START = 0

    def __init__(self, patterns: Iterable[tuple[str, str]]):
        goto: list[list[int]] = [[-1] * 4]
        out: list[list[tuple[str, int]]] = [[]]
        for seq, label in patterns:
            node = 0
            for ch in seq:
                i = _INDEX[ch]
                if goto[node][i] == -1:
                    goto.append([-1] * 4)
                    out.append([])
                    goto[node][i] = len(goto) - 1
                node = goto[node][i]
            out[node].append((label, len(seq)))

        fail = [0] * len(goto)
        queue: deque[int] = deque()
        for i in range(4):
            nxt = goto[0][i]
            if nxt == -1:
                goto[0][i] = 0
            else:
                queue.append(nxt)
        while queue:  # BFS: fail[u] is shallower, so its output set is already final
            u = queue.popleft()
            out[u] = list(dict.fromkeys(out[u] + out[fail[u]]))
            for i in range(4):
                v = goto[u][i]
                if v == -1:
                    goto[u][i] = goto[fail[u]][i]
                else:
                    fail[v] = goto[fail[u]][i]
                    queue.append(v)

        self._goto = goto
        self._out = [tuple(o) for o in out]

    @property
    def num_states(self) -> int:
        return len(self._goto)

    def step(self, state: int, nucleotide: str) -> int:
        try:
            return self._goto[state][_INDEX[nucleotide]]
        except KeyError:
            raise ValueError(f"invalid nucleotide {nucleotide!r}") from None

    def is_match(self, state: int) -> bool:
        return bool(self._out[state])

    def matches_at(self, state: int) -> tuple[str, ...]:
        return tuple(label for label, _ in self._out[state])

    def advance_codon(self, state: int, codon: str) -> Optional[int]:
        """New state after consuming `codon`, or None if any prohibited motif ends within it."""
        for ch in codon:
            state = self.step(state, ch)
            if self._out[state]:
                return None
        return state

    def blocking_motifs(self, state: int, codon: str) -> tuple[str, ...]:
        """Labels of every motif that would end inside `codon` from `state` (empty if the transition is allowed)."""
        found: list[str] = []
        for ch in codon:
            state = self.step(state, ch)
            found.extend(label for label, _ in self._out[state])
        return tuple(dict.fromkeys(found))

    def find_all(self, dna: str) -> list[MotifHit]:
        state, hits = self.START, []
        for pos, ch in enumerate(dna.upper().replace("U", "T")):
            state = self.step(state, ch)
            for label, length in self._out[state]:
                hits.append(MotifHit(pos + 1 - length, pos + 1, label))
        return hits


class MotifDetector:
    def __init__(self, motifs: Iterable[Motif] = ()):
        unique: dict[tuple[str, bool], Motif] = {}
        for m in motifs:
            unique.setdefault((m.sequence, m.both_strands), m)
        self.motifs: tuple[Motif, ...] = tuple(unique.values())
        patterns = []
        self._info: dict[tuple[str, str], tuple[Motif, str]] = {}
        for m in self.motifs:
            for seq, label in m.patterns():
                patterns.append((seq, label))
                self._info[(seq, label)] = (m, "+" if seq == m.sequence else "-")
        self.automaton = AhoCorasick(patterns)

    @property
    def start_state(self) -> int:
        return AhoCorasick.START

    def advance_codon(self, state: int, codon: str) -> Optional[int]:
        """Next automaton state, or None if the codon completes a prohibited motif (reject the DP transition)."""
        return self.automaton.advance_codon(state, codon)

    def advance_codons(self, state: int, codons: Iterable[str]) -> Optional[int]:
        """Feed codons one by one; None as soon as one is rejected."""
        for codon in codons:
            state = self.automaton.advance_codon(state, codon)
            if state is None:
                return None
        return state

    def blocking_motifs(self, state: int, codon: str) -> tuple[str, ...]:
        return self.automaton.blocking_motifs(state, codon)

    def find(self, dna: str) -> list[MotifHit]:
        return self.automaton.find_all(dna)

    def report(self, dna: str) -> list[MotifMatch]:
        """All prohibited motifs in `dna` with names, categories, positions and strands."""
        seq = dna.upper().replace("U", "T")
        matches = []
        for h in self.find(seq):
            motif, strand = self._info[(seq[h.start : h.end], h.label)]
            matches.append(MotifMatch(motif.name, motif.category, motif.sequence, seq[h.start : h.end], h.start, h.end, strand))
        return sorted(matches, key=lambda m: (m.start, m.end, m.name))

    def is_clean(self, dna: str) -> bool:
        return not self.find(dna)


def parse_custom_motifs(text: str, both_strands: bool = False) -> list[Motif]:
    """Motifs separated by commas, whitespace or newlines."""
    motifs = []
    for token in re.split(r"[,\s;]+", text.strip()):
        if token:
            seq = _clean_motif(token)
            motifs.append(Motif(name=seq, sequence=seq, category="custom", both_strands=both_strands))
    return motifs


def load_motifs(
    source: Union[str, Path, pd.DataFrame],
    categories: Optional[Iterable[str]] = None,
) -> list[Motif]:
    """Load motifs from `undesirable_motifs.csv` (columns: name, motif, category, both_strands)."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(
        source, comment="#", skipinitialspace=True, dtype=str
    )
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "motif" not in df.columns:
        raise ValueError("motif data is missing the 'motif' column")
    wanted = {c.lower() for c in categories} if categories is not None else None

    motifs = []
    for n, (_, row) in enumerate(df.iterrows(), 1):
        if pd.isna(row["motif"]):
            continue
        try:
            seq = _clean_motif(row["motif"])
        except ValueError as exc:
            raise ValueError(f"motif row {n}: {exc}") from exc
        category = str(row.get("category", "custom")).strip() if pd.notna(row.get("category")) else "custom"
        if wanted is not None and category.lower() not in wanted:
            continue
        name = str(row["name"]).strip() if "name" in df.columns and pd.notna(row["name"]) else seq
        both = "both_strands" in df.columns and str(row["both_strands"]).strip().lower() in _TRUE
        motifs.append(Motif(name, seq, category, both))
    return motifs


def list_categories(source: Union[str, Path, pd.DataFrame]) -> list[str]:
    return sorted({m.category for m in load_motifs(source)})
