"""Genetic-code lookups, synonymous codons and translation (Biopython-backed).

All mappings come from the selected NCBI genetic code table, never from hard-coded codon lists.
Stop codons are configurable: `translate(stop_policy=...)` accepts "keep" (default), "strip_terminal",
"truncate" or "error", and `codon_to_amino_acid(allow_stop=False)` rejects stop codons.
A few NCBI tables (e.g. 27, 28, 31) give some codons both a stop and an amino-acid meaning; those are
treated as amino-acid (sense) codons everywhere, matching Biopython's translation.
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from math import prod
from types import MappingProxyType
from typing import Mapping

from Bio import BiopythonWarning
from Bio.Data import CodonTable
from Bio.Seq import Seq

from .validator import STOP, normalize_sequence, validate_genetic_code

_DNA_ALPHABET = frozenset("ACGT")
STOP_POLICIES = ("keep", "strip_terminal", "truncate", "error")


@lru_cache(maxsize=None)
def get_table(table_id: int = 1):
    return CodonTable.unambiguous_dna_by_id[validate_genetic_code(table_id)]


@lru_cache(maxsize=None)
def synonymous_map(table_id: int = 1) -> Mapping[str, tuple[str, ...]]:
    """Amino acid -> sorted synonymous codons; '*' maps to the stop codons."""
    table = get_table(table_id)
    groups: dict[str, list[str]] = {}
    for codon, aa in table.forward_table.items():
        groups.setdefault(aa, []).append(codon)
    stops = [c for c in table.stop_codons if c not in table.forward_table]
    if stops:  # tables whose stop codons all double as amino acids have no '*' group
        groups[STOP] = stops
    return MappingProxyType({aa: tuple(sorted(cs)) for aa, cs in groups.items()})


def synonymous_codons(amino_acid: str, table_id: int = 1) -> tuple[str, ...]:
    aa = str(amino_acid).strip().upper()
    mapping = synonymous_map(table_id)
    if aa not in mapping:
        raise ValueError(
            f"amino acid {amino_acid!r} is not encoded by genetic code table {table_id}; "
            f"supported symbols: {''.join(sorted(mapping))}"
        )
    return mapping[aa]


def normalize_codon(codon: str) -> str:
    """Upper-case a single codon (U -> T) and require exactly three of A/C/G/T."""
    c = str(codon).strip().upper().replace("U", "T")
    if len(c) != 3:
        raise ValueError(f"codon must have exactly 3 nucleotides, got {codon!r} ({len(c)})")
    bad = sorted(set(c) - _DNA_ALPHABET)
    if bad:
        raise ValueError(f"codon {codon!r} contains invalid nucleotide(s) {bad}; only A, C, G, T (or U) are allowed")
    return c


def stop_codons(table_id: int = 1) -> tuple[str, ...]:
    return synonymous_map(table_id).get(STOP, ())


def is_stop_codon(codon: str, table_id: int = 1) -> bool:
    return normalize_codon(codon) in stop_codons(table_id)


def codon_to_amino_acid(codon: str, table_id: int = 1, allow_stop: bool = True) -> str:
    """Amino acid for a codon; stop codons give '*' unless allow_stop is False (then ValueError)."""
    c = normalize_codon(codon)
    table = get_table(table_id)
    if c in table.forward_table:
        return table.forward_table[c]
    if not allow_stop:
        raise ValueError(f"{c} is a stop codon in genetic code table {table_id}")
    return STOP


def to_dna(seq: str) -> str:
    """Upper-case, strip whitespace, convert RNA 'U' to 'T', and require ACGT only."""
    dna = normalize_sequence(seq).replace("U", "T")
    bad = sorted(set(dna) - _DNA_ALPHABET)
    if bad:
        raise ValueError(f"invalid nucleotide character(s): {bad}")
    return dna


def split_codons(dna: str) -> list[str]:
    s = to_dna(dna)
    if len(s) % 3:
        raise ValueError(f"sequence length {len(s)} is not a multiple of 3")
    return [s[i : i + 3] for i in range(0, len(s), 3)]


def translate(dna: str, table_id: int = 1, to_stop: bool = False, stop_policy: str = "keep") -> str:
    """Translate DNA. stop_policy: keep '*' | strip_terminal | truncate at first stop | error on any stop.

    `to_stop=True` is shorthand for stop_policy="truncate".
    """
    if stop_policy not in STOP_POLICIES:
        raise ValueError(f"stop_policy must be one of {STOP_POLICIES}, got {stop_policy!r}")
    if to_stop:
        stop_policy = "truncate"
    s = to_dna(dna)
    if len(s) % 3:
        raise ValueError(f"sequence length {len(s)} is not a multiple of 3")
    with warnings.catch_warnings():  # dual stop/amino-acid codons are handled explicitly (sense wins)
        warnings.simplefilter("ignore", BiopythonWarning)
        protein = str(Seq(s).translate(table=validate_genetic_code(table_id)))
    first = protein.find(STOP)
    if stop_policy == "keep":
        return protein
    if stop_policy == "truncate":
        return protein if first < 0 else protein[:first]
    if stop_policy == "strip_terminal":
        return protein[:-1] if protein.endswith(STOP) else protein
    if first >= 0:
        raise ValueError(f"stop codon {s[3 * first:3 * first + 3]} at codon position {first + 1}")
    return protein


def verify_translation(dna: str, protein: str, table_id: int = 1) -> bool:
    """True iff translating `dna` reproduces `protein` exactly (a trailing '*' must match too)."""
    try:
        return translate(dna, table_id) == normalize_sequence(protein)
    except ValueError:
        return False


def codon_options(protein: str, table_id: int = 1, include_stop: bool = False) -> list[tuple[str, ...]]:
    """Per-position synonymous codon choices, i.e. the DP stages. Optionally append a stop stage."""
    prot = normalize_sequence(protein)
    if prot.endswith(STOP):
        prot, include_stop = prot[:-1], True
    options = [synonymous_codons(aa, table_id) for aa in prot]
    if include_stop:
        options.append(synonymous_codons(STOP, table_id))
    return options


def search_space_size(options: list[tuple[str, ...]]) -> int:
    """Number of distinct DNA sequences encoding the protein."""
    return prod(len(o) for o in options)
