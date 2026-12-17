"""Batch multi-sequence codon optimization built on `services.pipeline.run_pipeline`.

Reads either CSV inputs matching `core.csv_schemas.SCHEMAS["input_sequences"]` or
multi-record FASTA text via `core.validator.parse_fasta`, validates each record
independently using its row-specific host and genetic code, continues past failures,
and exports combined candidate tables containing both `sequence_id` and `candidate_id`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Optional, Sequence, Union

import pandas as pd

from core.csv_schemas import SCHEMAS
from core.validator import parse_fasta, validate_genetic_code
from services.exporter import CSV_COLUMN_NAMES, candidate_row
from services.pipeline import PipelineResult, PipelineSettings, run_pipeline

BATCH_CSV_COLUMNS: tuple[str, ...] = ("sequence_id", "description", "run_id", *CSV_COLUMN_NAMES)


@dataclass(frozen=True)
class BatchInputRecord:
    """One sequence item queued for batch optimization."""

    sequence_id: str
    protein_sequence: str
    host: str = "Escherichia coli K-12"
    genetic_code_table: Any = 1  # kept flexible until per-row validation
    description: str = ""
    row_number: Optional[int] = None


@dataclass
class BatchItemResult:
    """Outcome of optimizing one batch record."""

    sequence_id: str
    ok: bool
    host: str
    genetic_code_table: Any
    description: str = ""
    row_number: Optional[int] = None
    pipeline_result: Optional[PipelineResult] = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class BatchResult:
    """Aggregate result across all items in a batch optimization run."""

    records: list[BatchItemResult] = field(default_factory=list)
    total_runtime_s: float = 0.0

    @property
    def succeeded(self) -> list[BatchItemResult]:
        return [r for r in self.records if r.ok]

    @property
    def failed(self) -> list[BatchItemResult]:
        return [r for r in self.records if not r.ok]


def load_batch_csv(
    source: Union[str, Path, pd.DataFrame],
    default_host: str = "Escherichia coli K-12",
    default_table_id: int = 1,
) -> list[BatchInputRecord]:
    """Load batch records from a CSV path or DataFrame conforming to `input_sequences` columns."""
    validate_genetic_code(default_table_id)
    if isinstance(source, pd.DataFrame):
        df = source.copy()
        for col in df.columns:
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v).strip())
    else:
        df = pd.read_csv(source, comment="#", dtype=str, keep_default_na=False, encoding="utf-8")
        df.columns = [str(c).strip() for c in df.columns]
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    required = set(SCHEMAS["input_sequences"].required_names)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"batch CSV missing required input_sequences column(s): {missing}")

    records: list[BatchInputRecord] = []
    for idx, row in enumerate(df.to_dict("records"), start=1):
        seq_id = str(row.get("id", "")).strip() or f"row_{idx}"
        prot = str(row.get("protein_sequence", "")).strip()
        host = str(row.get("host", "")).strip() or default_host
        raw_tid = str(row.get("genetic_code_table", "")).strip()
        tid: Any = default_table_id if raw_tid == "" else raw_tid
        desc = str(row.get("description", "")).strip()
        records.append(
            BatchInputRecord(
                sequence_id=seq_id,
                protein_sequence=prot,
                host=host,
                genetic_code_table=tid,
                description=desc,
                row_number=idx,
            )
        )
    return records


def load_batch_fasta(
    text: str,
    default_host: str = "Escherichia coli K-12",
    default_table_id: int = 1,
) -> list[BatchInputRecord]:
    """Load multiple FASTA/raw records using `core.validator.parse_fasta`."""
    validate_genetic_code(default_table_id)
    parsed = parse_fasta(text)
    return [
        BatchInputRecord(
            sequence_id=rec.id,
            protein_sequence=rec.sequence,
            host=default_host,
            genetic_code_table=default_table_id,
            description=rec.description,
            row_number=idx,
        )
        for idx, rec in enumerate(parsed, start=1)
    ]


def run_batch(
    items: Sequence[BatchInputRecord],
    base_settings: Optional[PipelineSettings] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> BatchResult:
    """Optimize each batch item independently via `run_pipeline`, continuing on failures."""
    t_start = perf_counter()
    base = base_settings or PipelineSettings()
    total = len(items)
    results: list[BatchItemResult] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(items, start=1):
        seq_id = str(item.sequence_id).strip() or f"row_{idx}"
        if progress_callback is not None:
            progress_callback(idx - 1, total, seq_id)

        if seq_id in seen_ids:
            results.append(
                BatchItemResult(
                    sequence_id=seq_id,
                    ok=False,
                    host=item.host,
                    genetic_code_table=item.genetic_code_table,
                    description=item.description,
                    row_number=item.row_number,
                    errors=[f"duplicate sequence_id {seq_id!r}"],
                )
            )
            if progress_callback is not None:
                progress_callback(idx, total, seq_id)
            continue
        seen_ids.add(seq_id)

        try:
            tid = validate_genetic_code(item.genetic_code_table)
        except Exception as exc:
            results.append(
                BatchItemResult(
                    sequence_id=seq_id,
                    ok=False,
                    host=item.host,
                    genetic_code_table=item.genetic_code_table,
                    description=item.description,
                    row_number=item.row_number,
                    errors=[f"invalid genetic_code_table {item.genetic_code_table!r}: {exc}"],
                )
            )
            if progress_callback is not None:
                progress_callback(idx, total, seq_id)
            continue

        row_settings = replace(base, genetic_code_table=tid, record_id=seq_id)
        try:
            res = run_pipeline(item.protein_sequence, host=item.host, settings=row_settings)
            results.append(
                BatchItemResult(
                    sequence_id=seq_id,
                    ok=res.ok,
                    host=res.host,
                    genetic_code_table=tid,
                    description=item.description,
                    row_number=item.row_number,
                    pipeline_result=res,
                    errors=list(res.errors),
                    warnings=list(res.warnings),
                )
            )
        except Exception as exc:
            results.append(
                BatchItemResult(
                    sequence_id=seq_id,
                    ok=False,
                    host=item.host,
                    genetic_code_table=tid,
                    description=item.description,
                    row_number=item.row_number,
                    errors=[f"pipeline execution error: {exc}"],
                )
            )
        if progress_callback is not None:
            progress_callback(idx, total, seq_id)

    return BatchResult(records=results, total_runtime_s=perf_counter() - t_start)


def batch_results_dataframe(batch: BatchResult) -> pd.DataFrame:
    """Flatten all valid candidates from successful batch records with `sequence_id` and `candidate_id`."""
    rows: list[dict[str, object]] = []
    for item in batch.succeeded:
        res = item.pipeline_result
        if res is None:
            continue
        for cand in res.candidates:
            row = candidate_row(cand, host=res.host, genetic_code_table=res.genetic_code_table)
            row["sequence_id"] = item.sequence_id
            row["description"] = item.description
            row["run_id"] = res.run_id
            rows.append({col: row.get(col) for col in BATCH_CSV_COLUMNS})
    return pd.DataFrame(rows, columns=BATCH_CSV_COLUMNS)


def export_batch_csv(
    batch: BatchResult,
    path: Union[str, Path],
    overwrite: bool = True,
) -> Path:
    """Write combined batch candidate metrics to CSV with `sequence_id` and `candidate_id`."""
    out = Path(path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"file already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = batch_results_dataframe(batch)
    df.to_csv(out, index=False, encoding="utf-8")
    return out
