"""Tests for bounded tabular ingestion (CSV and PDF tables) into typed numeric series."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from fpdf import FPDF
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.core.acquisition.pdf_text import extract_pdf_text
from src.core.acquisition.tabular import (
    TabularExtractionError,
    extract_pdf_tables,
    extract_tabular_from_document,
    parse_csv_tabular,
)
from src.core.config import settings
from src.models.db.base import Base
from src.models.db.user import User  # noqa: F401
from src.repositories.uploaded_document_repository import UploadedDocumentRepository
from src.services import document_ingestion as di
from src.services.document_ingestion import (
    DocumentIngestionError,
    ingest,
    sniff_media_type,
)

ORG = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
USER = uuid.UUID("00000000-0000-0000-0000-00000000000a")
KEY = Fernet.generate_key().decode()


def _table_pdf(rows: list[list[str]], *, heading: str = "Experiment Results") -> bytes:
    doc = FPDF()
    doc.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    doc.add_page()
    doc.set_font("Helvetica", size=10)
    doc.cell(text=heading)
    doc.ln(8)
    with doc.table() as table:
        for row in rows:
            pdf_row = table.row()
            for cell in row:
                pdf_row.cell(cell)
    return bytes(doc.output())


@pytest.fixture(autouse=True)
def _document_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)


@pytest_asyncio.fixture(name="session")
async def session_fixture() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


def test_parse_csv_preserves_columns_row_counts_and_exclusion_diagnostics() -> None:
    csv_text = (
        "label,dose,response,notes\n"
        "s1,1.0,2.5,ok\n"
        "s2,2.0,NaN,missing\n"
        "s3,NA,7.5,blank\n"
        "s4,4.0,inf,overflow\n"
        "s5,5.0,bad,text\n"
        "s6,6.0,15.0,ok\n"
    )
    dataset = parse_csv_tabular(csv_text)

    assert dataset.source_format == "csv"
    assert dataset.column_names == ("label", "dose", "response", "notes")
    assert dataset.row_count == 6
    assert set(dataset.numeric_series) == {"dose", "response"}
    assert dataset.non_numeric_columns == ("label", "notes")

    dose_diag = dataset.column_diagnostics["dose"]
    assert dose_diag.row_count == 6
    assert dose_diag.valid_count == 5
    assert dose_diag.excluded_count == 1
    assert dose_diag.excluded_reasons == {"empty": 1}

    resp_diag = dataset.column_diagnostics["response"]
    assert resp_diag.row_count == 6
    assert resp_diag.valid_count == 3
    assert resp_diag.excluded_count == 3
    assert resp_diag.excluded_reasons == {"nan": 1, "non_finite": 1, "non_numeric": 1}

    # Pairwise alignment drops rows where EITHER column is missing (s2, s3, s4, s5)
    # without shifting remaining rows out of alignment.
    x, y, excluded = dataset.aligned_pair("dose", "response")
    assert x == [1.0, 6.0]
    assert y == [2.5, 15.0]
    assert excluded == 4


def test_parse_csv_enforces_structural_and_size_bounds() -> None:
    with pytest.raises(TabularExtractionError) as empty:
        parse_csv_tabular("a,b\n")
    assert empty.value.code == "no_tabular_data"

    with pytest.raises(TabularExtractionError) as ragged:
        parse_csv_tabular("a,b\n1,2,3\n")
    assert ragged.value.code == "malformed_csv"

    with pytest.raises(TabularExtractionError) as too_wide:
        parse_csv_tabular("a,b,c\n1,2,3\n", max_columns=2)
    assert too_wide.value.code == "too_many_columns"

    with pytest.raises(TabularExtractionError) as too_tall:
        parse_csv_tabular("a,b\n1,2\n3,4\n5,6\n", max_rows=2)
    assert too_tall.value.code == "too_many_rows"


def test_parse_csv_disambiguates_colliding_headers_without_dropping_columns() -> None:
    dataset = parse_csv_tabular("a,a,a_2\n1,2,3\n4,5,6\n")
    assert len(set(dataset.column_names)) == 3
    assert len(dataset.numeric_series) == 3
    assert len(dataset.column_diagnostics) == 3
    assert [dataset.numeric_series[name].values for name in dataset.column_names] == [
        (1.0, 4.0),
        (2.0, 5.0),
        (3.0, 6.0),
    ]

    blank_collision = parse_csv_tabular(",column_1\n1,2\n3,4\n")
    assert len(set(blank_collision.column_names)) == 2
    assert [
        blank_collision.numeric_series[name].values
        for name in blank_collision.column_names
    ] == [(1.0, 3.0), (2.0, 4.0)]

    reordered = parse_csv_tabular("a,a_2,a\n1,2,3\n4,5,6\n")
    assert reordered.column_names == ("a", "a_2", "a_3")
    assert [
        reordered.numeric_series[name].values for name in reordered.column_names
    ] == [(1.0, 4.0), (2.0, 5.0), (3.0, 6.0)]


def test_parse_csv_streams_rows_and_aborts_before_materializing_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv

    from src.core.acquisition import tabular
    from src.core.acquisition.tabular import MAX_CELL_CHARS

    real_reader = csv.reader
    yielded = 0

    def _counting_reader(stream: object, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        nonlocal yielded
        for row in real_reader(stream, *args, **kwargs):  # type: ignore[arg-type]
            yielded += 1
            yield row

    monkeypatch.setattr(tabular.csv, "reader", _counting_reader)

    many_rows = "a,b\n" + "".join(f"{i},{i * 2}\n" for i in range(1, 5000))
    yielded = 0
    with pytest.raises(TabularExtractionError) as too_tall:
        parse_csv_tabular(many_rows, max_rows=5)
    assert too_tall.value.code == "too_many_rows"
    assert yielded <= 7

    oversized_cell = f"a,b\n1,{'x' * (MAX_CELL_CHARS + 1)}\n" + "".join(
        f"{i},{i}\n" for i in range(2, 2000)
    )
    yielded = 0
    with pytest.raises(TabularExtractionError) as too_long:
        parse_csv_tabular(oversized_cell)
    assert too_long.value.code == "cell_too_long"
    assert yielded <= 2

    too_wide = "a,b,c,d\n" + "".join("1,2,3,4\n" for _ in range(2000))
    yielded = 0
    with pytest.raises(TabularExtractionError) as wide_err:
        parse_csv_tabular(too_wide, max_columns=3)
    assert wide_err.value.code == "too_many_columns"
    assert yielded == 1


def test_extract_pdf_tables_from_real_pypdf_extracted_text() -> None:
    rows = [
        ["sample", "dose", "response", "latency"],
        *[[f"s{i}", str(i), f"{i * 2.5:.1f}", str(100 - i * 3)] for i in range(1, 13)],
    ]
    extracted = extract_pdf_text(_table_pdf(rows))
    tables = extract_pdf_tables(extracted.text)

    assert len(tables) == 1
    dataset = tables[0]
    assert dataset.source_format == "pdf_table"
    assert dataset.column_names == ("sample", "dose", "response", "latency")
    assert dataset.row_count == 12
    assert set(dataset.numeric_series) == {"dose", "response", "latency"}
    assert dataset.non_numeric_columns == ("sample",)
    x, y, excluded = dataset.aligned_pair("dose", "response")
    assert len(x) == 12
    assert excluded == 0
    assert x[0] == 1.0 and y[0] == 2.5
    assert x[-1] == 12.0 and y[-1] == 30.0


def test_extract_pdf_tables_handles_pipe_tables_and_diagnostics() -> None:
    text = (
        "Summary paragraph before table.\n\n"
        "| id | metric_a | metric_b |\n"
        "|---|---|---|\n"
        "| r1 | 10.0 | 20.0 |\n"
        "| r2 | NaN | 25.0 |\n"
        "| r3 | 30.0 | N/A |\n"
        "| r4 | 40.0 | 80.0 |\n\n"
        "Closing remarks."
    )
    tables = extract_pdf_tables(text)
    assert len(tables) == 1
    dataset = tables[0]
    assert dataset.column_names == ("id", "metric_a", "metric_b")
    assert dataset.row_count == 4
    assert dataset.column_diagnostics["metric_a"].excluded_reasons == {"nan": 1}
    assert dataset.column_diagnostics["metric_b"].excluded_reasons == {"empty": 1}
    x, y, excluded = dataset.aligned_pair("metric_a", "metric_b")
    assert x == [10.0, 40.0]
    assert y == [20.0, 80.0]
    assert excluded == 2


def test_extract_pdf_tables_returns_empty_for_plain_prose() -> None:
    prose = "This paper discusses qualitative findings across several interviews.\nNo tables appear."
    assert extract_pdf_tables(prose) == []


def test_csv_media_type_sniffing_and_rejection() -> None:
    assert sniff_media_type(b"a,b\n1,2\n", "text/csv") == "csv"
    assert sniff_media_type(b"a,b\n1,2\n", "text/csv; charset=utf-8") == "csv"

    with pytest.raises(DocumentIngestionError) as mismatch:
        sniff_media_type(b"%PDF-1.7\n...", "text/csv")
    assert mismatch.value.code == "type_mismatch"

    with pytest.raises(DocumentIngestionError) as binary:
        sniff_media_type(b"a,b\x001,2", "text/csv")
    assert binary.value.code == "unsupported_type"


@pytest.mark.asyncio
async def test_csv_ingest_stores_encrypted_and_extractable_dataset(
    session: AsyncSession,
) -> None:
    raw = b"x,y\n1,2\n2,4\n3,6\n"
    row = await ingest(
        raw,
        "text/csv",
        "experiment.csv",
        [],
        organization_id=ORG,
        user_id=USER,
        session=session,
    )
    assert row.media_type == "csv"
    assert row.page_count is None
    assert row.extractor_version.startswith("csv-utf8/")
    assert "1,2" not in row.text_enc

    repo = UploadedDocumentRepository(session, di.document_cipher())
    extracted = await repo.get_text(row.id, organization_id=ORG, user_id=USER)
    assert extracted is not None
    datasets = extract_tabular_from_document(extracted.text, row.media_type)
    assert len(datasets) == 1
    assert datasets[0].row_count == 3
    assert datasets[0].aligned_pair("x", "y") == ([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], 0)


@pytest.mark.asyncio
async def test_csv_ingest_refuses_empty_or_malformed_csv(
    session: AsyncSession,
) -> None:
    with pytest.raises(DocumentIngestionError) as no_rows:
        await ingest(
            b"x,y\n",
            "text/csv",
            "header_only.csv",
            [],
            organization_id=ORG,
            user_id=USER,
            session=session,
        )
    assert no_rows.value.code == "no_tabular_data"

    with pytest.raises(DocumentIngestionError) as ragged:
        await ingest(
            b"x,y\n1,2,3\n",
            "text/csv",
            "bad.csv",
            [],
            organization_id=ORG,
            user_id=USER,
            session=session,
        )
    assert ragged.value.code == "malformed_csv"
