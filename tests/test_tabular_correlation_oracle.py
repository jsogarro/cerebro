"""Numerical oracle and end-to-end correlation tests for tabular ingestion (P21).

Uploads real CSVs (and PDF tables) through the document upload endpoint, runs
statistical correlation through the mediated MCP statistics boundary and the
comparative analysis agent, and verifies r, confidence intervals, Holm-Bonferroni
adjusted p-values, n >= 10 refusal, and "association, not causation" labelling
against exact scipy.stats and analytical oracles.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import numpy as np
import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from fpdf import FPDF
from scipy import stats
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.agents.comparative_analysis_agent import ComparativeAnalysisAgent
from src.agents.integrations.mcp_integration import MCPIntegration
from src.agents.models import AgentTask
from src.api.main import app
from src.auth.models import TokenPayload
from src.core.acquisition.pdf_text import extract_pdf_text
from src.core.config import settings
from src.mcp.tools.statistics_tool import CORRELATION_DISCLAIMER, StatisticsTool
from src.middleware.auth_middleware import get_jwt_service
from src.middleware.tenant_context import TenantContext, get_tenant_context
from src.models.db.base import Base
from src.models.db.session import get_session
from src.models.report import Report, ReportConfiguration, ReportType
from src.services import document_ingestion as di
from src.services.report_config import (
    ReportQualityConfig,
    ReportSettings,
    ReportTemplateConfig,
)
from src.services.report_structure_builder import ReportStructureBuilder

TOKEN = "test-token"
KEY = Fernet.generate_key().decode()
ORG_A, USER_A = uuid.uuid4(), uuid.uuid4()
ORG_B, USER_B = uuid.uuid4(), uuid.uuid4()


class _AuditLogger:
    async def log_event(self, **event: Any) -> str:
        return "audit"

    async def flush_buffer(self) -> None:
        return None


class _JWTService:
    async def validate_token(self, token: str) -> TokenPayload:
        now = datetime.now(UTC)
        return TokenPayload(
            sub=str(USER_A),
            email="a@example.com",
            organization_id=str(ORG_A),
            jti="jti",
            iat=now,
            exp=now + timedelta(minutes=5),
        )


class Caller:
    user, org = USER_A, ORG_A


@pytest_asyncio.fixture(name="factory")
async def factory_fixture(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    monkeypatch.setattr(settings, "DOCUMENT_UPLOADS_ENABLED", True)
    monkeypatch.setattr(settings, "DOCUMENT_ENCRYPTION_KEY", KEY)
    monkeypatch.setattr(settings, "MULTI_PROVIDER_ROUTING_ENABLED", False)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/p21.db")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest_asyncio.fixture(name="client")
async def client_fixture(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[httpx.AsyncClient]:
    Caller.user, Caller.org = USER_A, ORG_A

    async def override_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session
            await session.commit()

    async def override_tenant() -> TenantContext:
        return TenantContext(user_id=str(Caller.user), organization_id=str(Caller.org))

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_tenant_context] = override_tenant
    app.dependency_overrides[get_jwt_service] = _JWTService
    missing = object()
    previous = getattr(app.state, "audit_logger", missing)
    app.state.audit_logger = _AuditLogger()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as http:
        yield http
    for dependency in (get_session, get_tenant_context, get_jwt_service):
        app.dependency_overrides.pop(dependency, None)
    if previous is missing:
        del app.state.audit_logger
    else:
        app.state.audit_logger = previous


def _holm_oracle(raw_p: list[float]) -> list[float]:
    """Exact analytical Holm-Bonferroni step-down adjusted p-values."""
    m = len(raw_p)
    order = sorted(range(m), key=lambda idx: raw_p[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * raw_p[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def _spearman_ci_oracle(
    r: float, n: int, confidence_level: float = 0.95
) -> tuple[float, float]:
    """Bonett-Wright (2000) Fisher-z confidence interval for Spearman's rho."""
    if abs(r) >= 1.0 - 1e-15:
        return (float(r), float(r))
    z = math.atanh(r)
    z_crit = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    se = math.sqrt((1.0 + (r**2) / 2.0) / (n - 3))
    return (max(-1.0, math.tanh(z - z_crit * se)), min(1.0, math.tanh(z + z_crit * se)))


# 14-row multi-column dataset engineered so:
# - (x, y_exp) is strongly monotonic non-linear (Spearman != Pearson)
# - (x, z_mod) has a borderline raw p < 0.05 that becomes non-significant after
#   Holm-Bonferroni across all 6 pairs (critical for mutation detection!)
# - (x, w_noise) is weak / non-significant
# - row 14 has a NaN in w_noise to test pairwise alignment + exclusion diagnostics
ORACLE_ROWS: list[tuple[str, str, str, str, str]] = [
    ("r01", "1", "2.72", "3.1", "9.0"),
    ("r02", "2", "7.39", "1.4", "2.0"),
    ("r03", "3", "20.09", "4.8", "7.5"),
    ("r04", "4", "54.60", "2.9", "4.0"),
    ("r05", "5", "148.41", "5.2", "8.1"),
    ("r06", "6", "403.43", "3.0", "1.2"),
    ("r07", "7", "1096.63", "6.4", "6.5"),
    ("r08", "8", "2980.96", "4.1", "3.3"),
    ("r09", "9", "8103.08", "7.0", "5.8"),
    ("r10", "10", "22026.47", "5.5", "2.1"),
    ("r11", "11", "59874.14", "6.8", "9.4"),
    ("r12", "12", "162754.79", "4.9", "4.7"),
    ("r13", "13", "442413.39", "8.2", "6.0"),
    ("r14", "14", "1202604.28", "6.1", "NaN"),
]


def _oracle_csv_bytes() -> bytes:
    lines = ["id,x,y_exp,z_mod,w_noise"]
    lines.extend(",".join(row) for row in ORACLE_ROWS)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _oracle_series() -> dict[str, list[float | None]]:
    cols: dict[str, list[float | None]] = {
        "x": [],
        "y_exp": [],
        "z_mod": [],
        "w_noise": [],
    }
    for _, x, y, z, w in ORACLE_ROWS:
        cols["x"].append(float(x))
        cols["y_exp"].append(float(y))
        cols["z_mod"].append(float(z))
        cols["w_noise"].append(None if w == "NaN" else float(w))
    return cols


def _aligned(
    a: list[float | None], b: list[float | None]
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [
        (u, v) for u, v in zip(a, b, strict=True) if u is not None and v is not None
    ]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


@pytest.mark.asyncio
async def test_csv_upload_to_spearman_correlation_matches_numerical_oracle(
    client: httpx.AsyncClient,
) -> None:
    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("metrics.csv", _oracle_csv_bytes(), "text/csv")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]
    assert upload.json()["media_type"] == "csv"

    response = await client.post(f"/api/v1/documents/{doc_id}/correlations", json={})
    assert response.status_code == 200
    body = response.json()

    # Raw CSV rows must never leak in the API response.
    assert "1202604.28" not in response.text
    assert body["source_format"] == "csv"
    assert body["method"] == "spearman"
    assert body["correction"] == "holm_bonferroni"
    assert body["disclaimer"] == CORRELATION_DISCLAIMER
    assert CORRELATION_DISCLAIMER in body["narrative"].lower()

    # Dataset diagnostics reflect column names, row count, and NaN exclusion.
    assert body["dataset"]["row_count"] == 14
    assert body["dataset"]["column_names"] == ["id", "x", "y_exp", "z_mod", "w_noise"]
    assert body["dataset"]["non_numeric_columns"] == ["id"]
    assert body["dataset"]["column_diagnostics"]["w_noise"]["excluded_reasons"] == {
        "nan": 1
    }

    # Build exact oracle across all 6 pairs in column order.
    series = _oracle_series()
    col_names = ["x", "y_exp", "z_mod", "w_noise"]
    expected_pairs = [
        (col_names[i], col_names[j])
        for i in range(len(col_names))
        for j in range(i + 1, len(col_names))
    ]
    raw_p_oracle: list[float] = []
    stats_oracle: dict[tuple[str, str], tuple[float, float, int, float, float]] = {}
    for c1, c2 in expected_pairs:
        ax, ay = _aligned(series[c1], series[c2])
        sr = stats.spearmanr(ax, ay)
        r_val, p_val = float(sr.statistic), float(sr.pvalue)
        ci_lo, ci_hi = _spearman_ci_oracle(r_val, len(ax), 0.95)
        raw_p_oracle.append(p_val)
        stats_oracle[(c1, c2)] = (r_val, p_val, len(ax), ci_lo, ci_hi)
    holm_oracle = dict(zip(expected_pairs, _holm_oracle(raw_p_oracle), strict=True))

    assert len(body["pairs"]) == 6
    by_pair = {(p["x_column"], p["y_column"]): p for p in body["pairs"]}
    assert set(by_pair) == set(expected_pairs)

    # Confirm our dataset actually exercises Holm adjustment (at least one pair
    # has p_adjusted strictly greater than raw p_value).
    holm_shifted = False
    for key in expected_pairs:
        got = by_pair[key]
        r_exp, p_exp, n_exp, lo_exp, hi_exp = stats_oracle[key]
        p_adj_exp = holm_oracle[key]

        assert got["method"] == "spearman"
        assert got["n"] == n_exp
        assert got["r"] == pytest.approx(r_exp, abs=1e-9)
        assert got["p_value"] == pytest.approx(p_exp, abs=1e-9)
        assert got["p_adjusted"] == pytest.approx(p_adj_exp, abs=1e-9)
        assert got["ci_low"] == pytest.approx(lo_exp, abs=1e-9)
        assert got["ci_high"] == pytest.approx(hi_exp, abs=1e-9)
        assert got["ci_low"] <= got["r"] <= got["ci_high"]
        assert got["significant"] is (p_adj_exp < 0.05)
        assert got["disclaimer"] == CORRELATION_DISCLAIMER
        if p_adj_exp > p_exp + 1e-6:
            holm_shifted = True
    assert holm_shifted, "Oracle dataset must exercise non-trivial Holm adjustment"

    # Cross-tenant isolation: another caller gets 404.
    Caller.user, Caller.org = USER_B, ORG_B
    foreign = await client.post(f"/api/v1/documents/{doc_id}/correlations", json={})
    assert foreign.status_code == 404


@pytest.mark.asyncio
async def test_pearson_opt_in_matches_scipy_pearsonr_and_ci_oracle(
    client: httpx.AsyncClient,
) -> None:
    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("metrics.csv", _oracle_csv_bytes(), "text/csv")},
    )
    doc_id = upload.json()["id"]

    response = await client.post(
        f"/api/v1/documents/{doc_id}/correlations",
        json={"method": "pearson", "columns": ["x", "y_exp", "z_mod"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "pearson"
    assert len(body["pairs"]) == 3

    series = _oracle_series()
    pairs = [("x", "y_exp"), ("x", "z_mod"), ("y_exp", "z_mod")]
    raw_p: list[float] = []
    oracle: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for c1, c2 in pairs:
        ax, ay = _aligned(series[c1], series[c2])
        pr = stats.pearsonr(ax, ay)
        ci = pr.confidence_interval(confidence_level=0.95)
        raw_p.append(float(pr.pvalue))
        oracle[(c1, c2)] = (
            float(pr.statistic),
            float(pr.pvalue),
            float(ci.low),
            float(ci.high),
        )
    holm = dict(zip(pairs, _holm_oracle(raw_p), strict=True))

    by_pair = {(p["x_column"], p["y_column"]): p for p in body["pairs"]}
    # Confirm Pearson differs from Spearman on the exponential curve (x, y_exp).
    assert by_pair[("x", "y_exp")]["r"] < 0.85
    for key in pairs:
        got = by_pair[key]
        r_exp, p_exp, lo_exp, hi_exp = oracle[key]
        assert got["r"] == pytest.approx(r_exp, abs=1e-9)
        assert got["p_value"] == pytest.approx(p_exp, abs=1e-9)
        assert got["p_adjusted"] == pytest.approx(holm[key], abs=1e-9)
        assert got["ci_low"] == pytest.approx(lo_exp, abs=1e-9)
        assert got["ci_high"] == pytest.approx(hi_exp, abs=1e-9)


@pytest.mark.asyncio
async def test_nine_rows_is_refused_everywhere_and_ten_is_accepted(
    client: httpx.AsyncClient,
) -> None:
    nine_csv = "a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(1, 10)) + "\n"
    up9 = await client.post(
        "/api/v1/documents",
        files={"file": ("nine.csv", nine_csv.encode(), "text/csv")},
    )
    assert up9.status_code == 201
    refused = await client.post(
        f"/api/v1/documents/{up9.json()['id']}/correlations", json={}
    )
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "insufficient_sample_size"

    # 11 raw rows with 2 NaNs -> only 9 valid pairs -> also refused.
    nan_nine = (
        "a,b\n" + "\n".join(f"{i},{i * 3}" for i in range(1, 10)) + "\n10,NaN\nNaN,33\n"
    )
    up_nan = await client.post(
        "/api/v1/documents",
        files={"file": ("nan_nine.csv", nan_nine.encode(), "text/csv")},
    )
    assert up_nan.status_code == 201
    refused_nan = await client.post(
        f"/api/v1/documents/{up_nan.json()['id']}/correlations", json={}
    )
    assert refused_nan.status_code == 422
    assert refused_nan.json()["error"]["code"] == "insufficient_sample_size"

    # Direct StatisticsTool with series of length 9 is refused.
    tool = StatisticsTool()
    tool_res = await tool.execute(
        operation="correlation",
        series={"a": list(range(1, 10)), "b": [i * 2 for i in range(1, 10)]},
    )
    assert tool_res["success"] is False
    assert "10" in tool_res["error"]

    # ComparativeAnalysisAgent with n = 9 is refused.
    agent = ComparativeAnalysisAgent(
        config={"mcp_integration": MCPIntegration(enable_fallback=False)}
    )
    with pytest.raises(ValueError, match="at least 10"):
        await agent._perform_statistical_comparison(
            {
                "items": ["A", "B"],
                "criteria": ["a", "b"],
                "comparison_data": {
                    "a": [float(i) for i in range(1, 10)],
                    "b": [float(i * 2) for i in range(1, 10)],
                },
            }
        )

    # 10 rows succeeds cleanly.
    ten_csv = "a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(1, 11)) + "\n"
    up10 = await client.post(
        "/api/v1/documents",
        files={"file": ("ten.csv", ten_csv.encode(), "text/csv")},
    )
    assert up10.status_code == 201
    ok = await client.post(
        f"/api/v1/documents/{up10.json()['id']}/correlations", json={}
    )
    assert ok.status_code == 200
    assert ok.json()["pairs"][0]["n"] == 10


@pytest.mark.asyncio
async def test_pdf_table_upload_to_correlation_pipeline(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run pypdf extraction in-process in this test so it works even in venvs
    # where `python -I` cannot locate the repo root without editable install.
    async def _extract_in_process(data: bytes) -> tuple[Any, int]:
        return extract_pdf_text(data), 0

    monkeypatch.setattr(di, "extract_pdf_sandboxed", _extract_in_process)

    doc = FPDF()
    doc.add_page()
    doc.set_font("Helvetica", size=10)
    doc.cell(text="Benchmark Table")
    doc.ln(8)
    with doc.table() as table:
        for row in [
            ["run", "throughput", "latency", "memory"],
            *[
                [
                    f"r{i}",
                    str(i * 10),
                    f"{120 - i * 4.5 + (i % 3) * 2:.1f}",
                    f"{50 + i * 1.5 + (i % 2) * 3:.1f}",
                ]
                for i in range(1, 13)
            ],
        ]:
            r = table.row()
            for cell in row:
                r.cell(cell)
    pdf_bytes = bytes(doc.output())

    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("bench.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]

    res = await client.post(f"/api/v1/documents/{doc_id}/correlations", json={})
    assert res.status_code == 200
    body = res.json()
    assert body["source_format"] == "pdf_table"
    assert body["method"] == "spearman"
    assert len(body["pairs"]) == 3
    assert body["disclaimer"] == CORRELATION_DISCLAIMER
    assert all(p["n"] == 12 for p in body["pairs"])


@pytest.mark.asyncio
async def test_comparative_agent_and_report_projection_carry_disclaimer_and_holm_stats() -> (
    None
):
    integration = MCPIntegration(enable_fallback=False)
    agent = ComparativeAnalysisAgent(config={"mcp_integration": integration})

    async def _no_search(input_data: dict[str, Any]) -> dict[str, Any]:
        return {"success": False, "sources": [], "total_found": 0}

    async def _no_graph(
        input_data: dict[str, Any], research_data: dict[str, Any], task: Any = None
    ) -> dict[str, Any]:
        return {"success": False, "entities": [], "relationships": []}

    agent._search_comparative_studies = _no_search  # type: ignore[method-assign]
    agent._build_comparison_knowledge_graph = _no_graph  # type: ignore[method-assign]

    series = _oracle_series()
    # Use the 3 complete numeric columns (all 14 rows finite).
    task = AgentTask(
        id="p21-comp",
        agent_type="comparative_analysis",
        input_data={
            "items": ["Model A", "Model B"],
            "criteria": ["x", "y_exp", "z_mod"],
            "comparison_data": {
                "x": [v for v in series["x"] if v is not None],
                "y_exp": [v for v in series["y_exp"] if v is not None],
                "z_mod": [v for v in series["z_mod"] if v is not None],
            },
        },
        context={},
    )
    result = await agent.execute(task)
    assert result.status == "success"
    corr = result.output["statistical_analysis"]["correlation_analysis"]
    assert corr["method"] == "spearman"
    assert corr["correction"] == "holm_bonferroni"
    assert corr["disclaimer"] == CORRELATION_DISCLAIMER
    assert len(corr["pairs"]) == 3
    assert CORRELATION_DISCLAIMER in result.output["correlation_summary"].lower()

    # Report projection includes r, CI, Holm-adjusted p, and disclaimer.
    report_settings = ReportSettings()
    builder = ReportStructureBuilder(
        ReportTemplateConfig(report_settings), ReportQualityConfig(report_settings)
    )
    report = Report(
        id="rep-p21-1",
        title="Tabular Correlation Report",
        query="Compare x, y_exp, and z_mod",
        domains=["research"],
        configuration=ReportConfiguration(type=ReportType.COMPREHENSIVE),
    )
    section = await builder.build_analysis_section(
        report,
        {
            "comparisons": {
                "statistical_analysis": result.output["statistical_analysis"],
            }
        },
    )
    assert section is not None
    assert "Spearman" in section.content
    assert "Holm-Bonferroni" in section.content
    assert "CI" in section.content
    assert CORRELATION_DISCLAIMER in section.content.lower()


@pytest.mark.asyncio
async def test_constant_series_unknown_columns_and_non_tabular_docs_are_refused(
    client: httpx.AsyncClient,
) -> None:
    # Constant column yields 422 constant_series rather than NaN JSON failure.
    const_csv = "a,b\n" + "\n".join(f"{i},5.0" for i in range(1, 13)) + "\n"
    up_const = await client.post(
        "/api/v1/documents",
        files={"file": ("const.csv", const_csv.encode(), "text/csv")},
    )
    assert up_const.status_code == 201
    res_const = await client.post(
        f"/api/v1/documents/{up_const.json()['id']}/correlations", json={}
    )
    assert res_const.status_code == 422
    assert res_const.json()["error"]["code"] == "constant_series"

    # Unknown requested column yields 422 invalid_columns.
    res_col = await client.post(
        f"/api/v1/documents/{up_const.json()['id']}/correlations",
        json={"columns": ["a", "missing"]},
    )
    assert res_col.status_code == 422
    assert res_col.json()["error"]["code"] == "invalid_columns"

    # Plain-text document yields 422 unsupported_tabular_media_type.
    up_txt = await client.post(
        "/api/v1/documents",
        files={"file": ("notes.txt", b"plain prose document", "text/plain")},
    )
    assert up_txt.status_code == 201
    res_txt = await client.post(
        f"/api/v1/documents/{up_txt.json()['id']}/correlations", json={}
    )
    assert res_txt.status_code == 422
    assert res_txt.json()["error"]["code"] == "unsupported_tabular_media_type"


@pytest.mark.asyncio
async def test_xy_and_series_paths_enforce_min_n_and_alpha_bounds() -> None:
    tool = StatisticsTool()
    nine_x = list(range(1, 10))
    nine_y = [i * 2 for i in range(1, 10)]

    # Default min_n=10 must refuse n=9 on the legacy x/y path and through MCPIntegration.
    xy_nine = await tool.execute(operation="correlation", x=nine_x, y=nine_y)
    assert xy_nine["success"] is False
    assert "10" in xy_nine["error"]

    integration = MCPIntegration(enable_fallback=False)
    mcp_nine = await integration.analyze_statistics(
        operation="correlation", x=nine_x, y=nine_y
    )
    assert mcp_nine["success"] is False

    # Caller-supplied min_n < 10 must be refused on both x/y and series paths.
    low_min_xy = await tool.execute(
        operation="correlation", x=[1, 2, 3], y=[2, 4, 6], min_n=2
    )
    assert low_min_xy["success"] is False
    assert "10" in low_min_xy["error"]

    ten_x = list(range(1, 11))
    ten_y = [i * 2 for i in range(1, 11)]
    low_min_series = await tool.execute(
        operation="correlation", series={"a": ten_x, "b": ten_y}, min_n=5
    )
    assert low_min_series["success"] is False
    assert "10" in low_min_series["error"]

    # Invalid alpha must be refused on both x/y and series paths.
    for bad_alpha in (0.0, -0.1, 1.0, 2.0, float("nan")):
        bad_xy = await tool.execute(
            operation="correlation", x=ten_x, y=ten_y, alpha=bad_alpha
        )
        assert bad_xy["success"] is False
        assert "alpha" in bad_xy["error"].lower()

        bad_series = await tool.execute(
            operation="correlation",
            series={"a": ten_x, "b": ten_y},
            alpha=bad_alpha,
        )
        assert bad_series["success"] is False
        assert "alpha" in bad_series["error"].lower()


@pytest.mark.asyncio
async def test_duplicate_columns_are_rejected_with_invalid_columns_not_deduped(
    client: httpx.AsyncClient,
) -> None:
    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("metrics.csv", _oracle_csv_bytes(), "text/csv")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]

    dup_pair = await client.post(
        f"/api/v1/documents/{doc_id}/correlations",
        json={"columns": ["x", "x"]},
    )
    assert dup_pair.status_code == 422
    assert dup_pair.json()["error"]["code"] == "invalid_columns"

    dup_triple = await client.post(
        f"/api/v1/documents/{doc_id}/correlations",
        json={"columns": ["x", "x", "y_exp"]},
    )
    assert dup_triple.status_code == 422
    assert dup_triple.json()["error"]["code"] == "invalid_columns"

    from src.core.acquisition.tabular import parse_csv_tabular

    dataset = parse_csv_tabular(_oracle_csv_bytes().decode("utf-8"))
    agent = ComparativeAnalysisAgent(
        config={"mcp_integration": MCPIntegration(enable_fallback=False)}
    )
    for bad_cols in (["x", "x"], ["x", "x", "y_exp"]):
        with pytest.raises(ValueError, match=r"(?i)duplicate"):
            await agent.analyze_tabular_correlation(dataset, columns=bad_cols)


@pytest.mark.asyncio
async def test_correlation_bounds_columns_and_offloads_cpu_without_holding_db_connection(
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from src.api.routes import documents as doc_routes
    from src.mcp.tools import statistics_tool as stats_mod

    # 30 numeric columns x 12 rows exceeds the per-request correlation column cap (25).
    cols = [f"c{i}" for i in range(30)]
    wide_lines = [",".join(cols)]
    for r in range(1, 13):
        wide_lines.append(",".join(str(r * (i + 1) + (r % 3)) for i in range(30)))
    wide_csv = ("\n".join(wide_lines) + "\n").encode("utf-8")

    upload = await client.post(
        "/api/v1/documents",
        files={"file": ("wide.csv", wide_csv, "text/csv")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["id"]

    too_many_all = await client.post(
        f"/api/v1/documents/{doc_id}/correlations", json={}
    )
    assert too_many_all.status_code == 422
    assert too_many_all.json()["error"]["code"] == "too_many_columns"

    too_many_explicit = await client.post(
        f"/api/v1/documents/{doc_id}/correlations",
        json={"columns": cols[:26]},
    )
    assert too_many_explicit.status_code == 422
    assert too_many_explicit.json()["error"]["code"] == "too_many_columns"

    # Direct StatisticsTool also enforces MAX_CORRELATION_COLUMNS.
    tool = StatisticsTool()
    too_many_tool = await tool.execute(
        operation="correlation",
        series={f"c{i}": list(range(1, 12)) for i in range(26)},
    )
    assert too_many_tool["success"] is False

    # Selecting a bounded subset succeeds, offloads parsing & correlation off the
    # event-loop thread, and holds 0 checked-out DB connections while doing CPU work.
    loop_thread = threading.get_ident()
    pool = factory.kw["bind"].pool
    extract_obs: list[tuple[int, int]] = []
    corr_obs: list[tuple[int, int]] = []

    real_extract = doc_routes.extract_tabular_from_document
    real_corr = stats_mod.StatisticsTool._correlation_analysis

    def spy_extract(*args: Any, **kwargs: Any) -> Any:
        extract_obs.append((threading.get_ident(), pool.checkedout()))
        return real_extract(*args, **kwargs)

    def spy_corr(self: Any, *args: Any, **kwargs: Any) -> Any:
        corr_obs.append((threading.get_ident(), pool.checkedout()))
        return real_corr(self, *args, **kwargs)

    monkeypatch.setattr(doc_routes, "extract_tabular_from_document", spy_extract)
    monkeypatch.setattr(stats_mod.StatisticsTool, "_correlation_analysis", spy_corr)

    ok = await client.post(
        f"/api/v1/documents/{doc_id}/correlations",
        json={"columns": ["c0", "c1", "c2"]},
    )
    assert ok.status_code == 200
    assert len(ok.json()["pairs"]) == 3
    assert extract_obs and extract_obs[0][0] != loop_thread
    assert extract_obs[0][1] == 0
    assert corr_obs and corr_obs[0][0] != loop_thread
    assert corr_obs[0][1] == 0
