"""J11: tabular correlation (P21) — method switch, closed-form Spearman, Holm, refusals, tenant isolation."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import asyncpg
import httpx
import pytest

from tests.e2e.journeys.harness import Account

NewAccount = Callable[[str], Awaitable[Account]]

pytestmark = pytest.mark.e2e

_EXPECTED_PAIR_FIELDS = frozenset(
    {
        "x_column",
        "y_column",
        "n",
        "excluded_pairs",
        "method",
        "r",
        "p_value",
        "p_adjusted",
        "ci_low",
        "ci_high",
        "confidence_level",
        "ci_method",
        "alpha",
        "significant",
        "disclaimer",
        "interpretation",
    }
)
_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _csv_bytes(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    lines = [",".join(headers)]
    lines.extend(",".join(str(cell) for cell in row) for row in rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _monotone_csv() -> bytes:
    rows = [(x, x**3, -x) for x in range(1, 13)]
    return _csv_bytes(("x", "cube", "neg"), rows)


def _imperfect_rank_csv() -> bytes:
    a_ranks = list(range(1, 13))
    b_ranks = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]
    c_ranks = [5, 3, 9, 1, 12, 7, 2, 10, 4, 8, 6, 11]
    # Monotone non-linear scaling keeps the exact untied ranks (1..12) so Spearman
    # still equals 1 - 6*sum(d^2)/(n*(n^2-1)), while ensuring Pearson differs.
    rows = [(a, b**2, c**3) for a, b, c in zip(a_ranks, b_ranks, c_ranks, strict=True)]
    return _csv_bytes(("a", "b", "c"), rows)


def _xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        )
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"/>',
        )
    return buf.getvalue()


def _holm_adjust_three(
    raw_by_pair: dict[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    assert len(raw_by_pair) == 3, raw_by_pair
    (k0, p0), (k1, p1), (k2, p2) = sorted(raw_by_pair.items(), key=lambda item: item[1])
    q0 = min(1.0, 3.0 * p0)
    q1 = min(1.0, max(q0, 2.0 * p1))
    q2 = min(1.0, max(q1, p2))
    return {k0: q0, k1: q1, k2: q2}


async def _upload_csv(
    client: httpx.AsyncClient, account: Account, filename: str, payload: bytes
) -> str:
    response = await client.post(
        "/api/v1/documents",
        headers=account.headers,
        files={"file": (filename, payload, "text/csv")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["media_type"] == "csv", body
    return str(body["id"])


async def _correlate(
    client: httpx.AsyncClient,
    account: Account,
    document_id: str,
    payload: dict[str, Any] | None = None,
) -> httpx.Response:
    return await client.post(
        f"/api/v1/documents/{document_id}/correlations",
        headers=account.headers,
        json=payload or {},
    )


def _pairs_by_key(body: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    pairs = body["pairs"]
    by_key = {(pair["x_column"], pair["y_column"]): pair for pair in pairs}
    assert len(by_key) == len(pairs), pairs
    return by_key


async def test_method_parameter_is_honoured(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    document_id = await _upload_csv(client, alice, "monotone.csv", _monotone_csv())

    spearman_res = await _correlate(client, alice, document_id, {"method": "spearman"})
    assert spearman_res.status_code == 200, spearman_res.text
    spearman_body = spearman_res.json()
    assert spearman_body["source_format"] == "csv"
    assert spearman_body["method"] == "spearman"
    assert spearman_body["pair_count"] == 3
    for pair in spearman_body["pairs"]:
        assert set(pair) >= _EXPECTED_PAIR_FIELDS, pair
        assert pair["n"] == 12
        assert pair["excluded_pairs"] == 0
        assert pair["method"] == "spearman"

    spearman_pairs = _pairs_by_key(spearman_body)
    assert spearman_pairs[("x", "cube")]["r"] == pytest.approx(1.0, abs=1e-12)
    assert spearman_pairs[("x", "neg")]["r"] == pytest.approx(-1.0, abs=1e-12)

    pearson_res = await _correlate(client, alice, document_id, {"method": "pearson"})
    assert pearson_res.status_code == 200, pearson_res.text
    pearson_body = pearson_res.json()
    assert pearson_body["method"] == "pearson"
    assert pearson_body["pair_count"] == 3
    pearson_pairs = _pairs_by_key(pearson_body)
    assert 0.9 < pearson_pairs[("x", "cube")]["r"] < 1.0
    assert pearson_pairs[("x", "cube")]["n"] == 12
    assert pearson_pairs[("x", "cube")]["method"] == "pearson"
    assert pearson_pairs[("x", "neg")]["r"] == pytest.approx(-1.0, abs=1e-12)


async def test_spearman_matches_the_closed_form(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    document_id = await _upload_csv(
        client, alice, "imperfect_ranks.csv", _imperfect_rank_csv()
    )

    response = await _correlate(client, alice, document_id, {"method": "spearman"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["method"] == "spearman"
    assert body["pair_count"] == 3

    pairs = _pairs_by_key(body)
    assert pairs[("a", "b")]["r"] == pytest.approx(137 / 143, abs=1e-9)
    assert pairs[("a", "c")]["r"] == pytest.approx(45 / 143, abs=1e-9)
    assert pairs[("b", "c")]["r"] == pytest.approx(43 / 143, abs=1e-9)
    for pair in pairs.values():
        assert pair["n"] == 12
        assert pair["method"] == "spearman"


async def test_holm_adjustment_is_applied_across_the_three_pairs(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    document_id = await _upload_csv(
        client, alice, "imperfect_ranks.csv", _imperfect_rank_csv()
    )

    response = await _correlate(
        client,
        alice,
        document_id,
        {"method": "spearman", "columns": ["c", "b", "a"]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["correction"] == "holm_bonferroni"
    pairs = body["pairs"]
    assert len(pairs) == 3

    by_key = _pairs_by_key(body)
    assert list(by_key) == [("c", "b"), ("c", "a"), ("b", "a")]

    raw_by_pair = {key: float(pair["p_value"]) for key, pair in by_key.items()}
    for p_value in raw_by_pair.values():
        assert 0.0 < p_value < 1.0, pairs
    # ["c", "b", "a"] puts the smallest raw p-value last so returning adjusted
    # values in sorted order violates pair-identity matching.
    assert raw_by_pair[("b", "a")] < raw_by_pair[("c", "a")] < raw_by_pair[("c", "b")]

    expected_by_pair = _holm_adjust_three(raw_by_pair)
    for key, expected in expected_by_pair.items():
        assert by_key[key]["p_adjusted"] == pytest.approx(expected, abs=1e-12)

    smallest = by_key[("b", "a")]
    assert smallest["p_adjusted"] == pytest.approx(
        min(1.0, 3.0 * float(smallest["p_value"])), abs=1e-12
    )
    assert any(float(pair["p_adjusted"]) > float(pair["p_value"]) for pair in pairs)


async def test_too_few_points_is_refused(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    nine_rows = _csv_bytes(("a", "b"), [(i, i * 2) for i in range(1, 10)])
    document_id = await _upload_csv(client, alice, "nine.csv", nine_rows)

    response = await _correlate(client, alice, document_id)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "insufficient_sample_size"


async def test_a_constant_column_is_refused(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    constant_csv = _csv_bytes(("a", "b"), [(i, 5.0) for i in range(1, 13)])
    document_id = await _upload_csv(client, alice, "constant.csv", constant_csv)

    response = await _correlate(client, alice, document_id)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "constant_series"


async def test_a_text_document_is_not_tabular(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    uploaded = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={
            "file": (
                "notes.txt",
                b"Plain prose document with no tabular columns.\n",
                "text/plain",
            )
        },
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = str(uploaded.json()["id"])

    response = await _correlate(client, alice, document_id)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "unsupported_tabular_media_type"


async def test_excel_upload_is_refused(
    client: httpx.AsyncClient, db: asyncpg.Connection, new_account: NewAccount
) -> None:
    alice = await new_account("alice")
    response = await client.post(
        "/api/v1/documents",
        headers=alice.headers,
        files={"file": ("sheet.xlsx", _xlsx_bytes(), _XLSX_MEDIA_TYPE)},
    )
    assert response.status_code == 415, response.text
    assert response.json()["error"]["code"] == "unsupported_type"

    stored_count = await db.fetchval(
        "SELECT COUNT(*) FROM uploaded_documents WHERE organization_id = $1::uuid",
        alice.org_id,
    )
    assert stored_count == 0


async def test_correlations_are_invisible_across_organizations(
    client: httpx.AsyncClient, new_account: NewAccount
) -> None:
    alice, bob = await new_account("alice"), await new_account("bob")
    document_id = await _upload_csv(client, alice, "monotone.csv", _monotone_csv())

    owner_res = await _correlate(client, alice, document_id)
    assert owner_res.status_code == 200, owner_res.text

    foreign_res = await _correlate(client, bob, document_id)
    assert foreign_res.status_code == 404, foreign_res.text
