"""Bounded extraction of CSV and PDF tables into row-aligned numeric series.

Original upload bytes are discarded after extraction, so every downstream
consumer reads normalized text (for CSV) or sandbox-extracted text (for PDF).
Row alignment is preserved across columns by storing ``None`` for excluded
cells; pairwise correlation drops only rows missing either variable rather than
shifting values out of order.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

__all__ = [
    "MAX_CELL_CHARS",
    "MAX_TABULAR_COLUMNS",
    "MAX_TABULAR_ROWS",
    "ColumnDiagnostics",
    "NumericSeries",
    "TabularDataset",
    "TabularExtractionError",
    "extract_pdf_tables",
    "extract_tabular_from_document",
    "parse_cell_float",
    "parse_csv_tabular",
]

MAX_TABULAR_ROWS: Final[int] = 100_000
MAX_TABULAR_COLUMNS: Final[int] = 200
MAX_CELL_CHARS: Final[int] = 1024

_MISSING_TOKENS: Final[frozenset[str]] = frozenset(
    {"", "na", "n/a", "null", "none", "-", "."}
)
_NAN_TOKENS: Final[frozenset[str]] = frozenset({"nan", "+nan", "-nan"})
_INF_TOKENS: Final[frozenset[str]] = frozenset(
    {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)
_PIPE_DIVIDER_RE = re.compile(r"^[\s|+:\-=]+$")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


class TabularExtractionError(ValueError):
    """Typed refusal for malformed, empty, or over-limit tabular inputs."""

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class ColumnDiagnostics:
    """Row count and exclusion breakdown for a single table column."""

    name: str
    row_count: int
    valid_count: int
    excluded_count: int
    excluded_reasons: dict[str, int]
    is_numeric: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "row_count": self.row_count,
            "valid_count": self.valid_count,
            "excluded_count": self.excluded_count,
            "excluded_reasons": dict(self.excluded_reasons),
            "is_numeric": self.is_numeric,
        }


@dataclass(frozen=True)
class NumericSeries:
    """One row-aligned numeric column; ``None`` marks an excluded cell."""

    name: str
    values: tuple[float | None, ...]
    diagnostics: ColumnDiagnostics

    @property
    def finite_values(self) -> tuple[float, ...]:
        return tuple(v for v in self.values if v is not None)


@dataclass(frozen=True)
class TabularDataset:
    """Typed numeric series extracted from a CSV or PDF table."""

    source_format: Literal["csv", "pdf_table"]
    column_names: tuple[str, ...]
    row_count: int
    numeric_series: dict[str, NumericSeries]
    column_diagnostics: dict[str, ColumnDiagnostics]
    non_numeric_columns: tuple[str, ...]
    table_index: int = 0

    def aligned_pair(
        self, col_x: str, col_y: str
    ) -> tuple[list[float], list[float], int]:
        """Return finite paired observations for two columns and excluded row count."""
        if col_x not in self.numeric_series or col_y not in self.numeric_series:
            missing = [c for c in (col_x, col_y) if c not in self.numeric_series]
            raise KeyError(f"Numeric series not found: {missing}")
        xs = self.numeric_series[col_x].values
        ys = self.numeric_series[col_y].values
        out_x: list[float] = []
        out_y: list[float] = []
        excluded = 0
        for vx, vy in zip(xs, ys, strict=True):
            if vx is None or vy is None:
                excluded += 1
            else:
                out_x.append(vx)
                out_y.append(vy)
        return out_x, out_y, excluded

    def as_series_map(
        self, columns: Sequence[str] | None = None
    ) -> dict[str, list[float | None]]:
        """Project selected (or all) numeric columns as row-aligned lists."""
        selected = (
            list(columns) if columns is not None else list(self.numeric_series.keys())
        )
        if len(set(selected)) != len(selected):
            raise ValueError("Duplicate column names are not allowed")
        missing = [c for c in selected if c not in self.numeric_series]
        if missing:
            raise KeyError(f"Unknown or non-numeric columns: {missing}")
        return {name: list(self.numeric_series[name].values) for name in selected}

    def to_summary(self) -> dict[str, Any]:
        """Return dataset structure and exclusion diagnostics without raw cell data."""
        return {
            "source_format": self.source_format,
            "table_index": self.table_index,
            "row_count": self.row_count,
            "column_names": list(self.column_names),
            "numeric_columns": list(self.numeric_series.keys()),
            "non_numeric_columns": list(self.non_numeric_columns),
            "column_diagnostics": {
                name: diag.to_dict() for name, diag in self.column_diagnostics.items()
            },
        }


def parse_cell_float(raw: str) -> tuple[float | None, str | None]:
    """Parse one cell into a finite float, or ``(None, reason)`` when excluded."""
    stripped = raw.strip()
    lowered = stripped.lower()
    if lowered in _MISSING_TOKENS:
        return None, "empty"
    if lowered in _NAN_TOKENS:
        return None, "nan"
    if lowered in _INF_TOKENS:
        return None, "non_finite"
    # Reject Python numeric-literal underscores ("1_000") that are not valid CSV floats.
    if "_" in stripped:
        return None, "non_numeric"
    try:
        value = float(stripped)
    except ValueError:
        return None, "non_numeric"
    if math.isnan(value):
        return None, "nan"
    if not math.isfinite(value):
        return None, "non_finite"
    return value, None


def _normalize_headers(raw_headers: Sequence[str]) -> tuple[str, ...]:
    used: set[str] = set()
    headers: list[str] = []
    for idx, cell in enumerate(raw_headers, start=1):
        base = cell.strip() or f"column_{idx}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        headers.append(candidate)
    return tuple(headers)


def _check_cell_lengths(row: Sequence[str], code: str) -> None:
    if any(len(cell) > MAX_CELL_CHARS for cell in row):
        raise TabularExtractionError("cell_too_long", f"{code}: cell exceeds limit")


def _build_dataset(
    raw_headers: Sequence[str],
    data_rows: Iterable[Sequence[str]],
    *,
    source_format: Literal["csv", "pdf_table"],
    max_rows: int,
    max_columns: int,
    table_index: int = 0,
) -> TabularDataset:
    if not raw_headers:
        raise TabularExtractionError("no_tabular_data")
    if len(raw_headers) > max_columns:
        raise TabularExtractionError("too_many_columns")

    _check_cell_lengths(raw_headers, source_format)
    headers = _normalize_headers(raw_headers)
    width = len(headers)

    columns_values: list[list[float | None]] = [[] for _ in range(width)]
    columns_reasons: list[dict[str, int]] = [{} for _ in range(width)]
    valid_counts = [0] * width
    row_count = 0

    for row in data_rows:
        row_count += 1
        if row_count > max_rows:
            raise TabularExtractionError("too_many_rows")
        if len(row) > width:
            raise TabularExtractionError("malformed_csv")
        _check_cell_lengths(row, source_format)
        for col_idx in range(width):
            cell = row[col_idx] if col_idx < len(row) else ""
            value, reason = parse_cell_float(cell)
            columns_values[col_idx].append(value)
            if reason is None:
                valid_counts[col_idx] += 1
            else:
                columns_reasons[col_idx][reason] = (
                    columns_reasons[col_idx].get(reason, 0) + 1
                )

    if row_count == 0:
        raise TabularExtractionError("no_tabular_data")

    numeric_series: dict[str, NumericSeries] = {}
    diagnostics: dict[str, ColumnDiagnostics] = {}
    non_numeric: list[str] = []

    for col_idx, name in enumerate(headers):
        valid = valid_counts[col_idx]
        excluded = row_count - valid
        is_numeric = valid > 0
        diag = ColumnDiagnostics(
            name=name,
            row_count=row_count,
            valid_count=valid,
            excluded_count=excluded,
            excluded_reasons=dict(sorted(columns_reasons[col_idx].items())),
            is_numeric=is_numeric,
        )
        diagnostics[name] = diag
        if is_numeric:
            numeric_series[name] = NumericSeries(
                name=name,
                values=tuple(columns_values[col_idx]),
                diagnostics=diag,
            )
        else:
            non_numeric.append(name)

    return TabularDataset(
        source_format=source_format,
        column_names=headers,
        row_count=row_count,
        numeric_series=numeric_series,
        column_diagnostics=diagnostics,
        non_numeric_columns=tuple(non_numeric),
        table_index=table_index,
    )


def parse_csv_tabular(
    text: str,
    *,
    max_rows: int = MAX_TABULAR_ROWS,
    max_columns: int = MAX_TABULAR_COLUMNS,
) -> TabularDataset:
    """Parse normalized UTF-8 CSV text into a bounded ``TabularDataset``."""
    reader = csv.reader(io.StringIO(text, newline=None))
    raw_headers: list[str] | None = None
    try:
        for row in reader:
            if len(row) > max_columns:
                raise TabularExtractionError("too_many_columns")
            if any(cell.strip() for cell in row):
                raw_headers = row
                break
    except csv.Error as error:
        raise TabularExtractionError("malformed_csv", str(error)) from None

    if raw_headers is None:
        raise TabularExtractionError("no_tabular_data")

    header_width = len(raw_headers)

    def _stream_data_rows() -> Iterator[list[str]]:
        try:
            for row in reader:
                if len(row) > header_width:
                    raise TabularExtractionError("malformed_csv")
                if any(cell.strip() for cell in row):
                    yield row
        except csv.Error as error:
            raise TabularExtractionError("malformed_csv", str(error)) from None

    return _build_dataset(
        raw_headers,
        _stream_data_rows(),
        source_format="csv",
        max_rows=max_rows,
        max_columns=max_columns,
    )


def _split_pipe_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if "|" not in stripped or _PIPE_DIVIDER_RE.match(stripped):
        return None
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    cells = [cell.strip() for cell in stripped.split("|")]
    return cells if len(cells) >= 2 else None


def _is_header_like(cells: Sequence[str]) -> bool:
    """Headers must contain at least one non-numeric column label."""
    return any(parse_cell_float(cell)[0] is None and cell.strip() for cell in cells)


def _row_has_numeric(cells: Sequence[str]) -> bool:
    return any(parse_cell_float(cell)[0] is not None for cell in cells)


def _split_line_by_mode(line: str, mode: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped:
        return None
    if mode == "pipe":
        return _split_pipe_row(stripped)
    if mode == "tab":
        if "\t" not in line:
            return None
        cells = [cell.strip() for cell in line.strip("\n").split("\t")]
        return cells if len(cells) >= 2 else None
    if mode == "multispace":
        if not _MULTI_SPACE_RE.search(stripped):
            return None
        cells = [cell.strip() for cell in _MULTI_SPACE_RE.split(stripped)]
        return cells if len(cells) >= 2 else None
    # Single-space tokenization matches pypdf's default cell emission.
    cells = stripped.split()
    return cells if len(cells) >= 2 else None


def _extract_blocks_for_mode(
    lines: Sequence[str],
    consumed: set[int],
    mode: str,
    *,
    min_data_rows: int,
    max_rows: int,
    max_columns: int,
) -> list[tuple[int, list[str], list[list[str]]]]:
    blocks: list[tuple[int, list[str], list[list[str]]]] = []
    idx = 0
    total = len(lines)
    while idx < total:
        if idx in consumed:
            idx += 1
            continue
        header = _split_line_by_mode(lines[idx], mode)
        if header is None or not _is_header_like(header) or len(header) > max_columns:
            idx += 1
            continue
        width = len(header)
        data_rows: list[list[str]] = []
        used_indices = [idx]
        cursor = idx + 1
        while cursor < total and cursor not in consumed:
            line = lines[cursor]
            if mode == "pipe" and _PIPE_DIVIDER_RE.match(line.strip()):
                used_indices.append(cursor)
                cursor += 1
                continue
            row = _split_line_by_mode(line, mode)
            if row is None or len(row) != width:
                break
            if mode == "space" and not _row_has_numeric(row):
                break
            data_rows.append(row)
            used_indices.append(cursor)
            if len(data_rows) > max_rows:
                raise TabularExtractionError("too_many_rows")
            cursor += 1
        if len(data_rows) >= min_data_rows and any(
            _row_has_numeric(row) for row in data_rows
        ):
            consumed.update(used_indices)
            blocks.append((idx, header, data_rows))
            idx = cursor
        else:
            idx += 1
    return blocks


def extract_pdf_tables(
    text: str,
    *,
    max_rows: int = MAX_TABULAR_ROWS,
    max_columns: int = MAX_TABULAR_COLUMNS,
) -> list[TabularDataset]:
    """Extract structured tables from sandbox-extracted PDF text."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    consumed: set[int] = set()
    raw_blocks: list[tuple[int, list[str], list[list[str]]]] = []

    # Try explicit delimiters first so pipe/tab/column-aligned tables take priority
    # over the stricter single-space fallback.
    for mode, min_rows in (
        ("pipe", 1),
        ("tab", 1),
        ("multispace", 2),
        ("space", 2),
    ):
        raw_blocks.extend(
            _extract_blocks_for_mode(
                lines,
                consumed,
                mode,
                min_data_rows=min_rows,
                max_rows=max_rows,
                max_columns=max_columns,
            )
        )

    raw_blocks.sort(key=lambda item: item[0])
    datasets: list[TabularDataset] = []
    for table_index, (_, headers, data_rows) in enumerate(raw_blocks):
        dataset = _build_dataset(
            headers,
            data_rows,
            source_format="pdf_table",
            max_rows=max_rows,
            max_columns=max_columns,
            table_index=table_index,
        )
        if dataset.numeric_series:
            datasets.append(dataset)
    return datasets


def extract_tabular_from_document(text: str, media_type: str) -> list[TabularDataset]:
    """Extract tabular datasets from an uploaded CSV or PDF document's text."""
    if media_type == "csv":
        return [parse_csv_tabular(text)]
    if media_type == "pdf":
        return extract_pdf_tables(text)
    raise TabularExtractionError(
        "unsupported_tabular_media_type",
        f"Tabular extraction supports csv and pdf documents, got {media_type!r}",
    )
