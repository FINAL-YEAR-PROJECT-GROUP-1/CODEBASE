"""Export ranked candidates to CSV (metrics) and FASTA (validated sequences), and format sequences for display.

CSV: one row per candidate, in the order given (normally the ranked order), with a fixed set of columns:
identifier, rank and Pareto status, validity and every hard-constraint result, host and genetic code, GC and
usage metrics, RNA metrics, the ML score with its usability flags, DP provenance, and the protein and DNA
sequences. Numbers are written at full precision, so reading the file back gives the original values. Empty
cells mean "not available" (for example no RNA data), never zero. Booleans are `true` / `false`.

FASTA: only candidates that were evaluated and passed every hard constraint are written (the rest are listed in
the result with the reason). The header is `>candidate_id key=value ...` with rounded display fields; the
sequence is wrapped at `line_width` without spaces, so any FASTA reader accepts it.

Display: `format_blocks` groups nucleotides in blocks of ten with position numbers for reading on screen. It is
for display only; exported files never contain blocks or numbers.

Safety: text cells beginning with = + - @ (and tab/CR) are prefixed with an apostrophe so spreadsheet programs
do not run them as formulas (CSV injection); the reader removes that prefix. Output names are restricted to a
plain file name pattern, so a caller cannot write outside the chosen directory.
"""
from __future__ import annotations

import csv
import math
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

import pandas as pd

from core.candidate_manager import Candidate
from core.codon_mapper import to_dna
from core.gc_analyzer import gc_count, gc_percent
from core.sequence_evaluator import HARD_CONSTRAINTS

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# (column, kind) in file order. kind: str | int | float | bool
CSV_COLUMNS: tuple[tuple[str, str], ...] = (
    ("candidate_id", "str"), ("rank", "int"), ("pareto_front", "bool"), ("pareto_rank", "int"),
    ("dominated_by_count", "int"), ("weighted_score", "float"),
    ("valid", "bool"), ("failed_constraints", "str"),
    *((f"constraint_{name}", "str") for name in HARD_CONSTRAINTS),
    ("host", "str"), ("second_host", "str"), ("genetic_code_table", "int"),
    ("length_nt", "int"), ("length_codons", "int"), ("gc_count", "int"), ("gc_percent", "float"),
    ("log_score", "float"), ("usage_suitability", "float"), ("cai", "float"),
    ("log_score_host2", "float"), ("usage_suitability_host2", "float"), ("cai_host2", "float"),
    ("rare_codons", "int"), ("rare_fraction", "float"),
    ("gc_suitability", "float"), ("gc_deviation", "float"), ("window_gc_min", "float"), ("window_gc_max", "float"),
    ("rna_mfe", "float"), ("rna_mfe_per_nt", "float"), ("rna_paired_fraction", "float"),
    ("rna_five_prime_paired_fraction", "float"), ("five_prime_mfe", "float"), ("dp_five_prime_mfe", "float"),
    ("rna_suitability", "float"), ("rna_structure", "str"),
    ("ml_score", "float"), ("ml_score_raw", "float"), ("ml_usable", "bool"), ("ml_supported_host", "bool"),
    ("ml_in_domain", "bool"), ("ml_target_semantics", "str"), ("ml_model_version", "str"), ("ml_warnings", "str"),
    ("dp_record_id", "int"), ("duplicates_merged", "int"), ("source", "str"),
    ("protein_sequence", "str"), ("dna_sequence", "str"),
)
CSV_COLUMN_NAMES = tuple(name for name, _ in CSV_COLUMNS)


@dataclass
class ExportResult:
    path: Path
    n_written: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (candidate id, reason)


@dataclass(frozen=True)
class FastaRecord:
    id: str
    description: str
    sequence: str

    @property
    def fields(self) -> dict[str, str]:
        return parse_description(self.description)


# ---------------------------------------------------------------- helpers

def _check_path(path: Union[str, Path], overwrite: bool) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists (pass overwrite=True to replace it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _safe_text(value: str) -> str:
    return "'" + value if value.startswith(_FORMULA_PREFIXES) else value


def _unsafe_text(value: str) -> str:
    return value[1:] if len(value) > 1 and value[0] == "'" and value[1] in _FORMULA_PREFIXES else value


def _number(value) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _fmt(value, kind: str) -> str:
    """Cell text for a value; empty for missing/non-finite. Floats keep full precision."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    if kind == "bool":
        return "true" if value else "false"
    if kind == "int":
        return str(int(value))
    if kind == "float":
        return repr(float(value))
    return _safe_text(str(value))


def _constraint_text(constraints: Optional[Mapping[str, Optional[bool]]], name: str) -> str:
    if constraints is None:
        return "not_evaluated"
    value = constraints.get(name)
    return "n/a" if value is None else ("pass" if value else "fail")


def candidate_row(c: Candidate, host: Optional[str] = None, genetic_code_table: Optional[int] = None) -> dict[str, object]:
    """The CSV values of one candidate. GC figures are recomputed from the DNA, not copied from bookkeeping."""
    s, f, p = c.scores, c.flags, c.provenance
    constraints = f.get("constraints")
    row: dict[str, object] = {
        "candidate_id": c.id, "rank": f.get("rank"), "pareto_front": f.get("pareto_front"),
        "pareto_rank": f.get("pareto_rank"), "dominated_by_count": f.get("dominated_by_count"),
        "weighted_score": _number(s.get("weighted_score")), "valid": f.get("valid"),
        "failed_constraints": ";".join(f.get("failed_constraints") or []) if "valid" in f else None,
        "host": host, "second_host": f.get("second_host") or "", "genetic_code_table": genetic_code_table,
        "length_nt": len(c.dna), "length_codons": len(c.dna) // 3,
        "gc_count": gc_count(c.dna), "gc_percent": gc_percent(c.dna),
        "log_score": _number(s.get("log_score", c.log_score)), "usage_suitability": _number(s.get("usage_suitability")),
        "cai": _number(s.get("cai")),
        "log_score_host2": _number(s.get("log_score_host2")),
        "usage_suitability_host2": _number(s.get("usage_suitability_host2")),
        "cai_host2": _number(s.get("cai_host2")),
        "rare_codons": c.rare_codons, "rare_fraction": _number(s.get("rare_fraction")),
        "gc_suitability": _number(s.get("gc_suitability")), "gc_deviation": _number(s.get("gc_deviation")),
        "window_gc_min": _number(s.get("window_gc_min")), "window_gc_max": _number(s.get("window_gc_max")),
        "rna_mfe": _number(s.get("mfe")), "rna_mfe_per_nt": _number(s.get("mfe_per_nt")),
        "rna_paired_fraction": _number(s.get("paired_fraction")),
        "rna_five_prime_paired_fraction": _number(s.get("five_prime_paired_fraction")),
        "five_prime_mfe": _number(s.get("five_prime_mfe")),
        "dp_five_prime_mfe": _number(s.get("dp_five_prime_mfe")),
        "rna_suitability": _number(s.get("rna_suitability")), "rna_structure": f.get("rna_structure"),
        "ml_score": _number(s.get("ml_score")), "ml_score_raw": _number(s.get("ml_score_raw")),
        "ml_usable": f.get("ml_usable"), "ml_supported_host": f.get("ml_supported_host"),
        "ml_in_domain": f.get("ml_in_domain"), "ml_target_semantics": f.get("ml_target_semantics"),
        "ml_model_version": f.get("ml_model_version"),
        "ml_warnings": " | ".join(f.get("ml_warnings") or []) if "ml_warnings" in f else None,
        "dp_record_id": p.get("dp_record_id", f.get("dp_record_id")), "duplicates_merged": p.get("duplicates_merged"),
        "source": p.get("source"), "protein_sequence": c.protein, "dna_sequence": c.dna,
    }
    for name in HARD_CONSTRAINTS:
        row[f"constraint_{name}"] = _constraint_text(constraints, name)
    return row


# ---------------------------------------------------------------- CSV

def export_csv(
    candidates: Iterable[Candidate],
    path: Union[str, Path],
    host: Optional[str] = None,
    genetic_code_table: Optional[int] = None,
    overwrite: bool = True,
) -> ExportResult:
    """Write every candidate (valid or not, so rejections stay visible) with all metrics and statuses."""
    path = _check_path(path, overwrite)
    kinds = dict(CSV_COLUMNS)
    result = ExportResult(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMN_NAMES)
        for c in candidates:
            row = candidate_row(c, host, genetic_code_table)
            writer.writerow([_fmt(row[name], kinds[name]) for name in CSV_COLUMN_NAMES])
            result.n_written += 1
    return result


def read_candidates_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Read an exported CSV back with proper types (nullable ints and booleans, NaN for empty numbers)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in CSV_COLUMN_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"not a candidate export: missing column(s) {missing}")
    out = pd.DataFrame(index=df.index)
    for name, kind in CSV_COLUMNS:
        col = df[name]
        if kind == "float":
            out[name] = pd.to_numeric(col.where(col != ""), errors="raise").astype(float)
        elif kind == "int":
            out[name] = pd.array([int(v) if v != "" else None for v in col], dtype="Int64")
        elif kind == "bool":
            lowered = [v.lower() for v in col]
            bad = sorted({v for v in lowered if v not in ("true", "false", "")})
            if bad:
                raise ValueError(f"column {name!r} has non-boolean value(s): {bad[:3]}")
            out[name] = pd.array([{"true": True, "false": False}.get(v) for v in lowered], dtype="boolean")
        else:
            out[name] = col.map(_unsafe_text)
    return out


# ---------------------------------------------------------------- FASTA

def _header_value(value: object) -> str:
    text = re.sub(r"[\x00-\x1f\x7f\"']", " ", str(value)).strip()
    return f'"{text}"' if re.search(r"\s", text) else text


def fasta_header(c: Candidate, host: Optional[str] = None) -> str:
    """`>id key=value ...` on one line. Rounded display values; the CSV holds the exact numbers."""
    cid = re.sub(r"\s+", "_", c.id.strip()) or "candidate"
    fields: list[tuple[str, object]] = [("length_nt", len(c.dna)), ("gc", f"{gc_percent(c.dna):.2f}")]
    if host:
        fields.append(("host", host))
    fields.append(("valid", "true" if c.flags.get("valid") is True else "false"))
    if c.flags.get("pareto_front") is not None:
        fields.append(("pareto_front", "true" if c.flags["pareto_front"] else "false"))
    if c.flags.get("rank") is not None:
        fields.append(("rank", c.flags["rank"]))
    for key, score in (("usage_suitability", "usage_suitability"), ("cai", "cai"), ("rna_mfe", "mfe"),
                       ("ml_score", "ml_score")):
        v = _number(c.scores.get(score))
        if v is not None:
            fields.append((key, f"{v:.4g}"))
    return ">" + cid + " " + " ".join(f"{k}={_header_value(v)}" for k, v in fields)


def export_fasta(
    candidates: Iterable[Candidate],
    path: Union[str, Path],
    host: Optional[str] = None,
    line_width: int = 60,
    overwrite: bool = True,
) -> ExportResult:
    """Write the validated candidates. Others are skipped and listed in `result.skipped` with the reason."""
    if line_width < 1:
        raise ValueError("line_width must be at least 1")
    path = _check_path(path, overwrite)
    result = ExportResult(path)
    seen: set[str] = set()
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        for c in candidates:
            if c.flags.get("valid") is not True:
                reason = "failed a hard constraint" if c.flags.get("valid") is False else "not evaluated"
                result.skipped.append((c.id, reason))
                continue
            try:
                dna = to_dna(c.dna)
                if not dna or len(dna) % 3:
                    raise ValueError("length is not a multiple of 3")
            except ValueError as exc:
                result.skipped.append((c.id, f"invalid DNA: {exc}"))
                continue
            header = fasta_header(c, host)
            record_id = header[1:].split(" ", 1)[0]
            if record_id in seen:
                result.skipped.append((c.id, "duplicate identifier"))
                continue
            seen.add(record_id)
            fh.write(header + "\n")
            for i in range(0, len(dna), line_width):
                fh.write(dna[i : i + line_width] + "\n")
            result.n_written += 1
    return result


def parse_description(description: str) -> dict[str, str]:
    """The key=value fields of a header description written by `fasta_header`."""
    try:
        parts = shlex.split(description)
    except ValueError:
        return {}
    return {k: v for k, _, v in (p.partition("=") for p in parts) if k}


def read_fasta(path: Union[str, Path]) -> list[FastaRecord]:
    """Parse a FASTA file into records (id, description, sequence)."""
    records: list[FastaRecord] = []
    header: Optional[str] = None
    chunks: list[str] = []

    def flush() -> None:
        if header is not None:
            ident, _, desc = header.partition(" ")
            records.append(FastaRecord(ident, desc.strip(), "".join(chunks)))

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(">"):
            flush()
            header, chunks = line[1:], []
        elif line:
            if header is None:
                raise ValueError("sequence data before the first '>' header")
            chunks.append(line)
    flush()
    return records


# ---------------------------------------------------------------- display and bundles

def format_blocks(dna: str, block_size: int = 10, blocks_per_line: int = 6, numbered: bool = True) -> str:
    """Nucleotides in blocks for reading on screen, e.g. `    1 ATGAAAACCG CGTATATTGC ...`. Display only."""
    if block_size < 1 or blocks_per_line < 1:
        raise ValueError("block_size and blocks_per_line must be at least 1")
    seq = re.sub(r"\s+", "", dna).upper()
    per_line = block_size * blocks_per_line
    width = len(str(len(seq))) if seq else 1
    lines = []
    for start in range(0, len(seq), per_line):
        line = seq[start : start + per_line]
        blocks = " ".join(line[i : i + block_size] for i in range(0, len(line), block_size))
        lines.append(f"{start + 1:>{width}} {blocks}" if numbered else blocks)
    return "\n".join(lines)


def format_candidate(c: Candidate, host: Optional[str] = None, **block_options) -> str:
    """A candidate's key facts followed by its blocked sequence, for on-screen display."""
    status = {True: "valid", False: "REJECTED"}.get(c.flags.get("valid"), "not evaluated")
    front = c.flags.get("pareto_front")
    bits = [c.id, status, f"{len(c.dna)} nt", f"GC {gc_percent(c.dna):.1f}%"]
    if host:
        bits.append(host)
    if front is not None:
        bits.append("non-dominated" if front else f"dominated by {c.flags.get('dominated_by_count', '?')}")
    if _number(c.scores.get("ml_score")) is not None:
        bits.append(f"ML {c.scores['ml_score']:.4g}")
    return " | ".join(bits) + "\n" + format_blocks(c.dna, **block_options)


def export_all(
    candidates: Iterable[Candidate],
    directory: Union[str, Path],
    basename: str = "candidates",
    host: Optional[str] = None,
    genetic_code_table: Optional[int] = None,
    overwrite: bool = True,
) -> dict[str, ExportResult]:
    """Write `<basename>.csv` and `<basename>.fasta` into a directory."""
    if not _SAFE_NAME.match(basename):
        raise ValueError("basename may contain only letters, digits, '.', '_' and '-', and must start with a letter or digit")
    cands = list(candidates)
    directory = Path(directory)
    return {
        "csv": export_csv(cands, directory / f"{basename}.csv", host, genetic_code_table, overwrite),
        "fasta": export_fasta(cands, directory / f"{basename}.fasta", host, overwrite=overwrite),
    }
