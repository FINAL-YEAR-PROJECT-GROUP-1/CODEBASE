"""Column schemas and validation rules for the four project CSV files.

Validation never raises on bad data: problems are collected in a SchemaReport.
Row numbers in messages count data rows from 1 (the header is not counted).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

import pandas as pd

from .codon_mapper import synonymous_map, translate
from .validator import validate_genetic_code, validate_protein

Source = Union[str, Path, pd.DataFrame]

TARGET_SEMANTICS = ("measured_expression", "sequence_quality")
_TRUE = {"1", "true", "t", "yes", "y"}
_FALSE = {"0", "false", "f", "no", "n"}


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # "str" | "int" | "float" | "bool"
    required: bool
    description: str


@dataclass(frozen=True)
class Schema:
    name: str
    filename: str
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def required_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns if c.required)

    def header(self) -> str:
        return ",".join(self.column_names)


SCHEMAS: dict[str, Schema] = {
    "input_sequences": Schema("input_sequences", "input_sequences.csv", (
        Column("id", "str", True, "Unique record identifier"),
        Column("protein_sequence", "str", True, "Amino acid sequence (one-letter codes, optional terminal '*')"),
        Column("host", "str", False, "Host organism name; must exist in codon_usage.csv to be optimised"),
        Column("genetic_code_table", "int", False, "NCBI genetic code table id (default 1)"),
        Column("description", "str", False, "Free text"),
    )),
    "codon_usage": Schema("codon_usage", "codon_usage.csv", (
        Column("host", "str", True, "Host organism name"),
        Column("amino_acid", "str", True, "One-letter amino acid, '*' for stop"),
        Column("codon", "str", True, "DNA codon (U accepted)"),
        Column("usage_frequency", "float", True, "Non-negative; any scale, normalised per amino acid on load"),
    )),
    "undesirable_motifs": Schema("undesirable_motifs", "undesirable_motifs.csv", (
        Column("name", "str", False, "Motif label"),
        Column("motif", "str", True, "DNA motif, ACGT only"),
        Column("category", "str", False, "Grouping used by the UI presets"),
        Column("both_strands", "bool", False, "Also forbid the reverse complement"),
    )),
    "ml_training_data": Schema("ml_training_data", "ml_training_data.csv", (
        Column("sequence_id", "str", True, "Unique row identifier"),
        Column("group_id", "str", True, "Grouping key for leakage-free splits (e.g. the protein)"),
        Column("host", "str", True, "Host organism name"),
        Column("dna_sequence", "str", True, "Coding DNA, ACGT only, length multiple of 3"),
        Column("protein_sequence", "str", True, "Protein that dna_sequence must translate to"),
        Column("target_value", "float", True, "Measured value to predict"),
        Column("target_semantics", "str", True, f"What target_value means: one of {TARGET_SEMANTICS}"),
        Column("source", "str", True, "Provenance: where the measurement came from"),
        Column("reference", "str", False, "Citation, accession or DOI"),
        Column("genetic_code_table", "int", False, "NCBI genetic code table id (default 1)"),
    )),
}


@dataclass
class SchemaReport:
    schema: str
    row_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _fmt(msg: str, rows: Optional[list[int]]) -> str:
    if not rows:
        return msg
    shown = ", ".join(map(str, rows[:5]))
    extra = len(rows) - 5
    return f"{msg} (row {shown}{f' +{extra} more' if extra > 0 else ''})"


def _examples(values, limit: int = 5) -> str:
    uniq = list(dict.fromkeys(values))
    return ", ".join(repr(v) for v in uniq[:limit]) + (" ..." if len(uniq) > limit else "")


def _is_int(v: str) -> bool:
    return re.fullmatch(r"[+-]?\d+", v) is not None


def _is_float(v: str) -> bool:
    try:
        return math.isfinite(float(v))
    except ValueError:
        return False


def _is_bool(v: str) -> bool:
    return v.lower() in _TRUE | _FALSE


_PARSERS: dict[str, Callable[[str], bool]] = {"int": _is_int, "float": _is_float, "bool": _is_bool}


def _read(source: Source, report: SchemaReport) -> Optional[pd.DataFrame]:
    try:
        if isinstance(source, pd.DataFrame):
            df = source.copy().fillna("").astype(str)
        else:
            df = pd.read_csv(source, dtype=str, keep_default_na=False, comment="#", skipinitialspace=True)
    except FileNotFoundError:
        report.errors.append(f"file not found: {source}")
    except pd.errors.EmptyDataError:
        report.errors.append("file is empty (no header row)")
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        report.errors.append(f"cannot parse CSV: {exc}")
    else:
        df.columns = [str(c).strip().lower() for c in df.columns]
        return df.apply(lambda col: col.astype(str).str.strip()).reset_index(drop=True)
    return None


def _check_columns_and_types(df: pd.DataFrame, schema: Schema, report: SchemaReport) -> bool:
    """Header and per-column type checks. Returns False if row-level rules cannot run."""
    if df.columns.duplicated().any():
        report.errors.append(f"duplicate column name(s): {sorted(set(df.columns[df.columns.duplicated()]))}")
        return False
    missing = [c for c in schema.required_names if c not in df.columns]
    if missing:
        report.errors.append(f"missing required column(s): {missing}; expected header: {schema.header()}")
        return False
    unknown = [c for c in df.columns if c not in schema.column_names]
    if unknown:
        report.warnings.append(f"unknown column(s) ignored: {unknown}")

    for col in schema.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        empty = [i + 1 for i, v in s.items() if v == ""]
        if col.required and empty:
            report.errors.append(_fmt(f"required column '{col.name}' has empty value(s)", empty))
        parser = _PARSERS.get(col.dtype)
        if parser:
            bad = [(i, v) for i, v in s.items() if v != "" and not parser(v)]
            if bad:
                report.errors.append(_fmt(
                    f"column '{col.name}' must be {col.dtype}; invalid value(s): {_examples(v for _, v in bad)}",
                    [i + 1 for i, _ in bad],
                ))
    return True


def _duplicates(values: list[str]) -> list[int]:
    seen, dup = set(), []
    for n, v in enumerate(values, 1):
        if v and v in seen:
            dup.append(n)
        seen.add(v)
    return dup


def _table_for(row: dict, report: SchemaReport, n: int) -> int:
    raw = row.get("genetic_code_table", "")
    if not raw or not _is_int(raw):
        return 1
    try:
        return validate_genetic_code(int(raw))
    except ValueError as exc:
        report.errors.append(_fmt(f"genetic_code_table: {exc}", [n]))
        return 1


def _check_input_sequences(rows: list[dict], report: SchemaReport) -> None:
    dup = _duplicates([r["id"] for r in rows])
    if dup:
        report.errors.append(_fmt("duplicate id", dup))
    for n, r in enumerate(rows, 1):
        res = validate_protein(r["protein_sequence"], _table_for(r, report, n), record_id=r["id"])
        report.errors += [f"row {n} ({r['id']}): {e}" for e in res.errors]
        report.warnings += [f"row {n} ({r['id']}): {w}" for w in res.warnings]


def _check_codon_usage(rows: list[dict], report: SchemaReport, table_id: int) -> None:
    aa_of = {c: aa for aa, cs in synonymous_map(table_id).items() for c in cs}
    bad_aa, bad_codon, dup = [], [], []
    seen: set[tuple[str, str]] = set()
    per_host: dict[str, dict[str, float]] = {}
    for n, r in enumerate(rows, 1):
        codon = r["codon"].upper().replace("U", "T")
        aa = r["amino_acid"].upper()
        if r["amino_acid"] and len(aa) != 1:
            bad_aa.append((n, r["amino_acid"]))
            continue
        if r["codon"] and codon not in aa_of:
            bad_codon.append((n, r["codon"]))
            continue
        if not codon:
            continue
        if aa and aa_of[codon] != aa:
            report.errors.append(_fmt(f"codon {codon} encodes {aa_of[codon]!r} in genetic code {table_id}, file says {aa!r}", [n]))
        key = (r["host"].lower(), codon)
        if key in seen:
            dup.append(n)
        seen.add(key)
        freq = float(r["usage_frequency"]) if _is_float(r["usage_frequency"]) else float("nan")
        if freq < 0:
            report.errors.append(_fmt(f"usage_frequency must be >= 0, got {freq:g}", [n]))
        per_host.setdefault(r["host"], {})[codon] = freq
    if bad_aa:
        report.errors.append(_fmt(f"amino_acid must be one character: {_examples(v for _, v in bad_aa)}", [n for n, _ in bad_aa]))
    if bad_codon:
        report.errors.append(_fmt(
            f"codon not valid for genetic code {table_id}: {_examples(v for _, v in bad_codon)}", [n for n, _ in bad_codon]))
    if dup:
        report.errors.append(_fmt("duplicate (host, codon)", dup))
    for host, freqs in per_host.items():
        absent = sorted(set(aa_of) - set(freqs))
        if absent:
            report.warnings.append(f"host {host!r}: {len(absent)} codon(s) missing (treated as 0): {absent[:8]}")
        for aa, cs in synonymous_map(table_id).items():
            if all(freqs.get(c, 0.0) == 0 or math.isnan(freqs.get(c, 0.0)) for c in cs):
                report.warnings.append(f"host {host!r}: all codons of {aa!r} have zero/missing frequency")


def _check_motifs(rows: list[dict], report: SchemaReport) -> None:
    motifs = []
    for n, r in enumerate(rows, 1):
        m = r["motif"].upper().replace("U", "T")
        motifs.append(m)
        if m and re.fullmatch(r"[ACGT]+", m) is None:
            report.errors.append(_fmt(f"motif {r['motif']!r} must contain only A, C, G, T", [n]))
        elif len(m) == 1:
            report.warnings.append(_fmt(f"motif {m!r} is a single nucleotide", [n]))
    dup = _duplicates(motifs)
    if dup:
        report.warnings.append(_fmt("duplicate motif sequence", dup))
    dup_names = _duplicates([r.get("name", "") for r in rows])
    if dup_names:
        report.warnings.append(_fmt("duplicate motif name", dup_names))


def _check_ml_training(rows: list[dict], report: SchemaReport) -> None:
    dup = _duplicates([r["sequence_id"] for r in rows])
    if dup:
        report.errors.append(_fmt("duplicate sequence_id", dup))
    for n, r in enumerate(rows, 1):
        tid = _table_for(r, report, n)
        tag = f"row {n} ({r['sequence_id']})"
        if r["target_semantics"] and r["target_semantics"] not in TARGET_SEMANTICS:
            report.errors.append(f"{tag}: target_semantics {r['target_semantics']!r} must be one of {TARGET_SEMANTICS}")
        dna = r["dna_sequence"].upper().replace("U", "T")
        dna_ok = bool(dna) and re.fullmatch(r"[ACGT]+", dna) is not None and len(dna) % 3 == 0
        if dna and not dna_ok:
            report.errors.append(f"{tag}: dna_sequence must be ACGT only with length a multiple of 3 (length {len(dna)})")
        prot = validate_protein(r["protein_sequence"], tid, record_id=r["sequence_id"])
        report.errors += [f"{tag}: protein_sequence: {e}" for e in prot.errors]
        if dna_ok and prot.ok:
            translated = translate(dna, tid)
            if translated not in (prot.protein, prot.protein_with_stop):
                report.errors.append(
                    f"{tag}: dna_sequence translates to {translated!r}, which differs from protein_sequence {prot.protein_with_stop!r}")
    groups = {r["group_id"] for r in rows if r["group_id"]}
    if rows and len(groups) < 2:
        report.warnings.append("fewer than 2 distinct group_id values: a grouped train/test split is not possible")


def validate_csv(source: Source, schema_name: str, table_id: int = 1) -> SchemaReport:
    """Validate a CSV file path or DataFrame against a named schema. `table_id` applies to codon_usage."""
    if schema_name not in SCHEMAS:
        raise ValueError(f"unknown schema {schema_name!r}; choose from {sorted(SCHEMAS)}")
    schema = SCHEMAS[schema_name]
    report = SchemaReport(schema_name)
    df = _read(source, report)
    if df is None or not _check_columns_and_types(df, schema, report):
        return report

    report.row_count = len(df)
    if df.empty:
        report.warnings.append("file has a valid header but no data rows")
        return report
    for col in schema.columns:  # optional columns may be absent; give rows a default
        if col.name not in df.columns:
            df[col.name] = ""
    rows = df.to_dict("records")
    if schema_name == "input_sequences":
        _check_input_sequences(rows, report)
    elif schema_name == "codon_usage":
        _check_codon_usage(rows, report, validate_genetic_code(table_id))
    elif schema_name == "undesirable_motifs":
        _check_motifs(rows, report)
    else:
        _check_ml_training(rows, report)
    return report


def validate_data_dir(data_dir: Union[str, Path]) -> dict[str, SchemaReport]:
    """Validate all four CSVs in a data directory."""
    base = Path(data_dir)
    return {name: validate_csv(base / s.filename, name) for name, s in SCHEMAS.items()}
