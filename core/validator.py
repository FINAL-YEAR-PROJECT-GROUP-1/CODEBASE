"""Input normalisation and validation for protein sequences (raw text or FASTA)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from Bio.Data import CodonTable

STOP = "*"
# terminal: keep a trailing '*' as an explicit stop stage; strip: drop it; reject: error.
STOP_POLICIES = ("terminal", "strip", "reject")

_WHITESPACE = re.compile(r"\s+")
_AMBIGUOUS = {
    "X": "unknown",
    "B": "Asx",
    "Z": "Glx",
    "J": "Xle",
    "U": "selenocysteine",
    "O": "pyrrolysine",
}


@dataclass(frozen=True)
class SequenceRecord:
    id: str
    sequence: str
    description: str = ""


@dataclass
class ValidationResult:
    record_id: str
    table_id: int
    protein: str = ""  # normalised, without the terminal stop
    terminal_stop: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def protein_with_stop(self) -> str:
        return self.protein + (STOP if self.terminal_stop else "")


def available_genetic_codes() -> dict[int, str]:
    """NCBI genetic-code table ids supported by Biopython, with display names."""
    codes = {}
    for tid, table in CodonTable.unambiguous_dna_by_id.items():
        codes[tid] = next((n for n in table.names if n), f"Table {tid}")
    return dict(sorted(codes.items()))


def validate_genetic_code(table_id: int) -> int:
    try:
        tid = int(table_id)
    except (TypeError, ValueError):
        raise ValueError(f"genetic code table id must be an integer, got {table_id!r}") from None
    if tid not in CodonTable.unambiguous_dna_by_id:
        valid = sorted(CodonTable.unambiguous_dna_by_id)
        raise ValueError(f"unknown NCBI genetic code table {tid}; valid ids: {valid}")
    return tid


def has_stop_codon(table_id: int = 1) -> bool:
    """False for tables (e.g. 27, 28, 31) where every stop codon also encodes an amino acid."""
    table = CodonTable.unambiguous_dna_by_id[validate_genetic_code(table_id)]
    return any(c not in table.forward_table for c in table.stop_codons)


def valid_amino_acids(table_id: int = 1) -> frozenset[str]:
    """Amino acids encoded by the table (stop '*' excluded)."""
    tid = validate_genetic_code(table_id)
    return frozenset(CodonTable.unambiguous_dna_by_id[tid].forward_table.values())


def normalize_sequence(text: str) -> str:
    """Upper-case, drop FASTA header lines and all whitespace."""
    lines = [ln for ln in str(text).splitlines() if not ln.lstrip().startswith(">")]
    return _WHITESPACE.sub("", "".join(lines)).upper()


def parse_fasta(text: str, default_id: str = "sequence_1") -> list[SequenceRecord]:
    """Parse FASTA; text without any '>' header is treated as one record."""
    records: list[SequenceRecord] = []
    rid, desc, chunks, started = default_id, "", [], False

    def flush() -> None:
        if started:
            records.append(SequenceRecord(rid, _WHITESPACE.sub("", "".join(chunks)).upper(), desc))

    for line in str(text).splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            flush()
            parts = stripped[1:].strip().split(None, 1)
            rid = parts[0] if parts else f"sequence_{len(records) + 1}"
            desc = parts[1] if len(parts) > 1 else ""
            chunks, started = [], True
        elif stripped:
            chunks.append(stripped)
            started = True
    flush()
    return records


def _fmt_positions(positions: list[int], limit: int = 10) -> str:
    shown = ", ".join(map(str, positions[:limit]))
    extra = len(positions) - limit
    return shown + (f" (+{extra} more)" if extra > 0 else "")


def validate_protein(
    sequence: str,
    table_id: int = 1,
    stop_policy: str = "terminal",
    record_id: str = "sequence_1",
) -> ValidationResult:
    if stop_policy not in STOP_POLICIES:
        raise ValueError(f"stop_policy must be one of {STOP_POLICIES}, got {stop_policy!r}")
    tid = validate_genetic_code(table_id)
    result = ValidationResult(record_id=record_id, table_id=tid)

    seq = normalize_sequence(sequence)
    if not seq:
        result.errors.append("sequence is empty")
        return result

    body = seq
    if body.endswith(STOP):
        if stop_policy == "reject":
            result.errors.append("terminal stop '*' is not allowed (stop_policy='reject')")
        elif stop_policy == "strip":
            result.warnings.append("terminal stop '*' removed")
        else:
            result.terminal_stop = True
            if not has_stop_codon(tid):
                result.errors.append(f"genetic code table {tid} has no dedicated stop codon, so a terminal '*' cannot be encoded")
        body = body[:-1]

    result.protein = body
    if not body:
        result.errors.append("sequence contains no amino acids")
        return result

    internal = [i for i, c in enumerate(body, 1) if c == STOP]
    if internal:
        result.errors.append(f"internal stop '*' at position(s) {_fmt_positions(internal)}")

    valid = valid_amino_acids(tid)
    invalid: dict[str, list[int]] = {}
    for i, c in enumerate(body, 1):
        if c != STOP and c not in valid:
            invalid.setdefault(c, []).append(i)
    for c, pos in sorted(invalid.items()):
        label = f" ({_AMBIGUOUS[c]})" if c in _AMBIGUOUS else ""
        result.errors.append(f"invalid amino acid '{c}'{label} at position(s) {_fmt_positions(pos)}")

    if not result.errors:
        if len(body) >= 9 and set(body) <= set("ACGTU"):
            result.warnings.append("sequence consists only of A/C/G/T/U; it may be nucleotides, not protein")
        if body[0] != "M":
            result.warnings.append("sequence does not start with Met (M)")
    return result


def validate_records(
    records: list[SequenceRecord],
    table_id: int = 1,
    stop_policy: str = "terminal",
) -> list[ValidationResult]:
    results, seen = [], set()
    for rec in records:
        res = validate_protein(rec.sequence, table_id, stop_policy, record_id=rec.id)
        if rec.id in seen:
            res.errors.append(f"duplicate record id '{rec.id}'")
        seen.add(rec.id)
        results.append(res)
    return results


def validate_text(text: str, table_id: int = 1, stop_policy: str = "terminal") -> list[ValidationResult]:
    """Parse raw/FASTA text and validate every record."""
    records = parse_fasta(text)
    if not records:
        empty = ValidationResult(record_id="sequence_1", table_id=validate_genetic_code(table_id))
        empty.errors.append("no sequence provided")
        return [empty]
    return validate_records(records, table_id, stop_policy)
