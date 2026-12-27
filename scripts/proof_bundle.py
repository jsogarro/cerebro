#!/usr/bin/env python3
"""Collect, sanitize, verify, and publish Cerebro E2E proof artifacts."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET  # nosec B405 - parses our own test artifacts
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "cerebro" / "web"

SCHEMA_VERSION = 2

API_ONLY_IDENTITY = "backend is reachable"
GOLDEN_RUN_PAGE_IDENTITY = "starts and inspects the fixture-backed Golden Run without intercepted workbench APIs"
PRICED_PROVIDER_IDENTITY = "submits the browser form default fractional-cent ceiling to a positive-priced recording provider"

SIGN_IN_CREDENTIAL_IDENTITY = "password sign-in lands on the workflow catalogue"
SIGN_IN_WRONG_CREDENTIAL_IDENTITY = (
    "a wrong password shows an error and stores no token"
)
SIGN_IN_TOTP_IDENTITY = "TOTP sign-in requires and accepts a code"
WORKFLOWS_LAUNCHED_IDENTITY = (
    "a launched run appears in the list and opens with its ledgers"
)
WORKFLOWS_OTHER_TENANT_IDENTITY = "another tenant sees no runs and cannot open the run"
COSTS_SEEDED_IDENTITY = "the seeded spend row is shown with its run and amount"
MEMORY_LISTED_IDENTITY = "a stored entry is listed and filtered"
MEMORY_OTHER_TENANT_IDENTITY = "another tenant never sees the entry"

EXPECTED_PLAYWRIGHT_IDENTITIES: tuple[str, ...] = (
    API_ONLY_IDENTITY,
    GOLDEN_RUN_PAGE_IDENTITY,
    PRICED_PROVIDER_IDENTITY,
    SIGN_IN_CREDENTIAL_IDENTITY,
    SIGN_IN_WRONG_CREDENTIAL_IDENTITY,
    SIGN_IN_TOTP_IDENTITY,
    WORKFLOWS_LAUNCHED_IDENTITY,
    WORKFLOWS_OTHER_TENANT_IDENTITY,
    COSTS_SEEDED_IDENTITY,
    MEMORY_LISTED_IDENTITY,
    MEMORY_OTHER_TENANT_IDENTITY,
)

PAGE_DRIVEN_COMPOSE_IDENTITIES: tuple[str, ...] = tuple(
    t
    for t in EXPECTED_PLAYWRIGHT_IDENTITIES
    if t not in {API_ONLY_IDENTITY, PRICED_PROVIDER_IDENTITY}
)

AUTH_SEQUENCE_IDENTITIES: tuple[str, ...] = (
    GOLDEN_RUN_PAGE_IDENTITY,
    SIGN_IN_CREDENTIAL_IDENTITY,
    SIGN_IN_WRONG_CREDENTIAL_IDENTITY,
    SIGN_IN_TOTP_IDENTITY,
)

MUST_PUBLISH_TRACE_IDENTITIES: tuple[str, ...] = (
    WORKFLOWS_LAUNCHED_IDENTITY,
    WORKFLOWS_OTHER_TENANT_IDENTITY,
    COSTS_SEEDED_IDENTITY,
    MEMORY_LISTED_IDENTITY,
    MEMORY_OTHER_TENANT_IDENTITY,
)

TRACE_SLUG_BY_TITLE: dict[str, str] = {
    GOLDEN_RUN_PAGE_IDENTITY: "golden-run-page.zip",
    SIGN_IN_CREDENTIAL_IDENTITY: "sign-in-password.zip",
    SIGN_IN_WRONG_CREDENTIAL_IDENTITY: "sign-in-wrong-password.zip",
    SIGN_IN_TOTP_IDENTITY: "sign-in-totp.zip",
    WORKFLOWS_LAUNCHED_IDENTITY: "workflows-runs-launched.zip",
    WORKFLOWS_OTHER_TENANT_IDENTITY: "workflows-runs-other-tenant.zip",
    COSTS_SEEDED_IDENTITY: "costs-seeded-row.zip",
    MEMORY_LISTED_IDENTITY: "memory-listed-filtered.zip",
    MEMORY_OTHER_TENANT_IDENTITY: "memory-other-tenant.zip",
    PRICED_PROVIDER_IDENTITY: "golden-run-priced-provider.zip",
}

MUST_PUBLISH_TRACE_SLUGS: frozenset[str] = frozenset(
    TRACE_SLUG_BY_TITLE[t] for t in MUST_PUBLISH_TRACE_IDENTITIES
)
AUTH_TRACE_SLUGS: frozenset[str] = frozenset(
    TRACE_SLUG_BY_TITLE[t] for t in AUTH_SEQUENCE_IDENTITIES
)

EXPECTED_SCREENSHOTS: tuple[str, ...] = (
    "sign-in-success.png",
    "sign-in-rejected.png",
    "totp-challenge.png",
    "totp-success.png",
    "workflows.png",
    "runs-list.png",
    "run-detail.png",
    "runs-empty-other-tenant.png",
    "costs.png",
    "memory-list.png",
    "memory-empty.png",
)

EXPECTED_HTTP_FAILURES: dict[str, list[str]] = {
    SIGN_IN_WRONG_CREDENTIAL_IDENTITY: ["POST /api/v1/auth/login — 401"],
}

EXPECTED_API_HEALTH_RECEIPT: dict[str, Any] = {
    "method": "GET",
    "path": "/health",
    "status": 200,
}

SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "proxy-authorization",
        "x-csrf-token",
        "x-e2e-control-token",
        "x-live-control-token",
    }
)

AUTH_SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "password",
        "confirm_password",
        "totp_code",
        "refresh_token",
        "recovery_code",
    }
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpeg", ".jpg", ".webp"})
TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".json", ".jsonl", ".xml", ".md", ".html", ".log", ".txt"}
)
TRACE_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".trace", ".network", ".json", ".html", ".js", ".css", ".txt"}
)

GENERIC_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pat_prefix", re.compile(r"crb_pat_")),
    ("jwt_shape", re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.")),
    ("bearer_token", re.compile(r"Bearer [A-Za-z0-9._-]{20,}")),
    ("pem_block", re.compile(r"-----BEGIN")),
    ("otpauth_uri", re.compile(r"otpauth://")),
)

_EXPECTED_EXTERNAL_EGRESS: frozenset[tuple[str, int]] = frozenset(
    {
        ("1.1.1.1", 443),
        ("example.com", 443),
        ("generativelanguage.googleapis.com", 443),
    }
)
_EXPECTED_INTERNAL_EGRESS: frozenset[tuple[str, int]] = frozenset(
    {
        ("languagetool-e2e", 8010),
        ("otlp-sink", 4318),
    }
)

_ALLOWLISTED_STATIC_PATHS: tuple[str, ...] = (
    "junit/python-e2e.xml",
    "junit/playwright.xml",
    "report/research-brief.html",
    "report/research-brief.json",
    "report/citation-digest-verification.json",
    "snapshots/ready.json",
    "snapshots/costs.json",
    "snapshots/egress-probe.json",
    "otel/spans.jsonl",
    "otel/summary.json",
    "db/rls-receipt.json",
    "db/alembic-head.json",
    "backup/restore-receipt.json",
    "backup/verify_restore.log",
    "logs/docker-compose.log",
)

_PACKAGING_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    RuntimeError,
    zipfile.BadZipFile,
    subprocess.SubprocessError,
    shutil.Error,
)


@dataclass(frozen=True)
class SubsystemSpec:
    id: str
    pytest_matchers: tuple[str, ...] = ()
    playwright_titles: tuple[str, ...] = ()


OFFLINE_SUBSYSTEM_SPECS: tuple[SubsystemSpec, ...] = (
    SubsystemSpec(
        "auth_sign_in",
        pytest_matchers=("tests.e2e.test_auth_e2e",),
        playwright_titles=(
            SIGN_IN_CREDENTIAL_IDENTITY,
            SIGN_IN_WRONG_CREDENTIAL_IDENTITY,
        ),
    ),
    SubsystemSpec("mfa_totp", playwright_titles=(SIGN_IN_TOTP_IDENTITY,)),
    SubsystemSpec(
        "tenant_isolation",
        pytest_matchers=(
            "tests.e2e.journeys.test_j2_tenant_isolation.test_projects_are_invisible_across_organizations",
        ),
    ),
    SubsystemSpec(
        "rls_runtime_role",
        pytest_matchers=(
            "tests.e2e.journeys.test_j2_tenant_isolation.test_application_database_role_is_subject_to_row_level_security",
        ),
    ),
    SubsystemSpec(
        "workflow_catalog",
        pytest_matchers=(
            "tests.e2e.journeys.test_j1_golden_run.test_workflow_catalogue_is_served",
        ),
    ),
    SubsystemSpec(
        "run_lifecycle",
        pytest_matchers=(
            "tests.e2e.journeys.test_j1_golden_run.test_live_run_can_be_started",
        ),
    ),
    SubsystemSpec(
        "verifier_rounds",
        pytest_matchers=(
            "tests.e2e.journeys.test_j1_golden_run.test_run_detail_shows_verifier_rounds",
        ),
    ),
    SubsystemSpec(
        "claim_support",
        pytest_matchers=(
            "tests.e2e.journeys.test_j1_golden_run.test_claim_verdicts_are_exposed",
        ),
    ),
    SubsystemSpec(
        "report_citations",
        pytest_matchers=(
            "tests.e2e.journeys.test_j1_golden_run.test_report_is_generated_and_downloadable",
        ),
    ),
    SubsystemSpec(
        "crash_restart",
        pytest_matchers=("tests.e2e.journeys.test_j3_crash_restart",),
    ),
    SubsystemSpec(
        "readiness",
        pytest_matchers=("tests.e2e.journeys.test_j4_degraded_dependencies",),
    ),
    SubsystemSpec(
        "grammar",
        pytest_matchers=(
            "tests.e2e.journeys.test_j5_uploads_grammar_critique.test_grammar_findings_have_correct_slices",
        ),
    ),
    SubsystemSpec(
        "uploads_critique",
        pytest_matchers=(
            "tests.e2e.journeys.test_j5_uploads_grammar_critique.test_critique_runs_on_a_fixture_model",
        ),
    ),
    SubsystemSpec(
        "upload_evidence",
        pytest_matchers=(
            "tests.e2e.journeys.test_j5_uploads_grammar_critique.test_upload_is_usable_as_run_evidence",
        ),
    ),
    SubsystemSpec(
        "security_audit",
        pytest_matchers=("tests.e2e.journeys.test_j6_security_audit",),
    ),
    SubsystemSpec("cli", pytest_matchers=("tests.e2e.journeys.test_j7_cli",)),
    SubsystemSpec(
        "spend_cap_costs",
        pytest_matchers=("tests.e2e.journeys.test_j8_spend_cap",),
        playwright_titles=(PRICED_PROVIDER_IDENTITY,),
    ),
    SubsystemSpec(
        "memory_recall_erasure",
        pytest_matchers=("tests.e2e.journeys.test_j9_memory_recall_erasure",),
    ),
    SubsystemSpec(
        "revision_deletion_fence",
        pytest_matchers=("tests.e2e.journeys.test_j10_revision_deletion_fence",),
    ),
    SubsystemSpec(
        "tabular_correlation",
        pytest_matchers=("tests.e2e.journeys.test_j11_tabular_correlation",),
    ),
    SubsystemSpec(
        "online_ab",
        pytest_matchers=("tests.e2e.journeys.test_j12_online_ab",),
    ),
    SubsystemSpec(
        "model_catalog_reload",
        pytest_matchers=("tests.e2e.journeys.test_j13_model_catalog_reload",),
    ),
    SubsystemSpec(
        "otel_spans",
        pytest_matchers=("tests.e2e.journeys.test_j14_otel_spans",),
    ),
    SubsystemSpec("mcp", pytest_matchers=("tests.e2e.journeys.test_j15_mcp",)),
    SubsystemSpec(
        "web_workflows_runs",
        playwright_titles=(
            API_ONLY_IDENTITY,
            GOLDEN_RUN_PAGE_IDENTITY,
            WORKFLOWS_LAUNCHED_IDENTITY,
            WORKFLOWS_OTHER_TENANT_IDENTITY,
        ),
    ),
    SubsystemSpec("web_costs", playwright_titles=(COSTS_SEEDED_IDENTITY,)),
    SubsystemSpec(
        "web_memory",
        playwright_titles=(MEMORY_LISTED_IDENTITY, MEMORY_OTHER_TENANT_IDENTITY),
    ),
)


@dataclass(frozen=True)
class TierRequirements:
    subsystems: tuple[str, ...]
    receipts: tuple[str, ...]
    phases: tuple[str, ...]
    require_playwright: bool = True


REQUIRED: dict[str, TierRequirements] = {
    "offline": TierRequirements(
        subsystems=tuple(spec.id for spec in OFFLINE_SUBSYSTEM_SPECS),
        receipts=(
            "citations",
            "browser_runtime",
            "browser_artifacts",
            "ready",
            "costs",
            "run",
            "otel",
            "egress",
            "rls",
            "alembic",
            "backup_restore",
            "secret_scan",
        ),
        phases=(
            "python_e2e",
            "playwright",
            "collect",
            "restore_drill",
            "compose_logs",
        ),
        require_playwright=True,
    ),
    "live": TierRequirements(
        subsystems=(),
        receipts=(
            "live_research",
            "live_critique",
            "live_spend",
            "ready",
            "otel",
            "secret_scan",
        ),
        phases=("live_smoke",),
        require_playwright=False,
    ),
}


@dataclass(frozen=True)
class Receipt:
    status: Literal["pass", "fail", "missing"]
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"status": self.status, "detail": self.detail}


OutcomeKind = Literal["passed", "failed", "error", "skipped", "xfailed", "xpassed"]


@dataclass(frozen=True)
class JUnitCase:
    classname: str
    name: str
    outcome: OutcomeKind
    is_journey: bool

    @property
    def full_name(self) -> str:
        return f"{self.classname}.{self.name}" if self.classname else self.name


@dataclass(frozen=True)
class JUnitReport:
    status: Literal["ok", "missing"]
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    xfailed: int = 0
    xpassed: int = 0
    journey_skipped: int = 0
    journey_xfailed: int = 0
    journey_xpassed: int = 0
    cases: tuple[JUnitCase, ...] = ()
    error: str | None = None

    def to_manifest_dict(self) -> dict[str, Any]:
        if self.status != "ok":
            return {"status": "missing", "error": self.error or "junit unavailable"}
        return {
            "status": "ok",
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "skipped": self.skipped,
            "xfailed": self.xfailed,
            "xpassed": self.xpassed,
            "journey_skipped": self.journey_skipped,
            "journey_xfailed": self.journey_xfailed,
            "journey_xpassed": self.journey_xpassed,
        }


@dataclass(frozen=True)
class PlaywrightSpecResult:
    title: str
    status: Literal["passed", "failed", "skipped", "flaky"]
    attachments: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class PlaywrightReport:
    status: Literal["ok", "missing"]
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    flaky: int = 0
    specs: tuple[PlaywrightSpecResult, ...] = ()
    error: str | None = None

    def by_title(self) -> dict[str, PlaywrightSpecResult]:
        return {spec.title: spec for spec in self.specs}

    def to_manifest_dict(self) -> dict[str, Any]:
        if self.status != "ok":
            return {
                "status": "missing",
                "error": self.error or "playwright report unavailable",
            }
        return {
            "status": "ok",
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "flaky": self.flaky,
        }


@dataclass(frozen=True)
class TraceRewriteResult:
    written: bool
    redactions: int = 0
    dropped_images: int = 0
    withheld_reason: str | None = None


def _parse_xml_root(path: Path) -> ET.Element:
    parser = ET.XMLPullParser(["end"])
    parser.feed(path.read_bytes())
    parser.close()
    events = list(parser.read_events())
    if not events:
        raise ET.ParseError("empty xml document")
    return events[-1][1]


def _classify_testcase_outcome(tc: ET.Element) -> OutcomeKind:
    if tc.find("error") is not None:
        return "error"
    fail_el = tc.find("failure")
    if fail_el is not None:
        msg = fail_el.get("message", "") or (fail_el.text or "")
        typ = (fail_el.get("type") or "").lower()
        return "xpassed" if ("xpass" in typ or "[XPASS" in msg) else "failed"
    skip_el = tc.find("skipped")
    if skip_el is not None:
        typ = (skip_el.get("type") or "").lower()
        if "xfail" in typ:
            return "xfailed"
        return "xpassed" if "xpass" in typ else "skipped"
    return "passed"


def parse_junit(path: Path) -> JUnitReport:
    """Parse a pytest JUnit XML file; missing or malformed XML is never zero."""
    try:
        root = _parse_xml_root(path)
    except (OSError, ET.ParseError) as exc:
        return JUnitReport(status="missing", error=f"{path.name}: {exc}")

    if not list(root.iter("testsuite")):
        return JUnitReport(status="missing", error=f"{path.name}: no testsuite element")

    cases: list[JUnitCase] = []
    counts: dict[str, int] = {
        "passed": 0,
        "failed": 0,
        "error": 0,
        "skipped": 0,
        "xfailed": 0,
        "xpassed": 0,
    }
    journey_counts = {"skipped": 0, "xfailed": 0, "xpassed": 0}

    for tc in root.iter("testcase"):
        classname = tc.get("classname", "")
        name = tc.get("name", "")
        file_attr = tc.get("file", "")
        is_journey = (
            classname.startswith("tests.e2e.journeys")
            or "tests/e2e/journeys" in file_attr
        )
        outcome = _classify_testcase_outcome(tc)
        counts[outcome] += 1
        if is_journey and outcome in journey_counts:
            journey_counts[outcome] += 1
        cases.append(
            JUnitCase(
                classname=classname,
                name=name,
                outcome=outcome,
                is_journey=is_journey,
            )
        )

    return JUnitReport(
        status="ok",
        total=len(cases),
        passed=counts["passed"],
        failed=counts["failed"],
        errors=counts["error"],
        skipped=counts["skipped"],
        xfailed=counts["xfailed"],
        xpassed=counts["xpassed"],
        journey_skipped=journey_counts["skipped"],
        journey_xfailed=journey_counts["xfailed"],
        journey_xpassed=journey_counts["xpassed"],
        cases=tuple(cases),
    )


def _spec_result_from_dict(spec: Mapping[str, Any]) -> PlaywrightSpecResult | None:
    tests = spec.get("tests") or []
    if not tests:
        return None
    t = tests[-1]
    results = t.get("results") or []
    last_result = results[-1] if results else {}
    test_status = str(t.get("status", ""))
    result_status = str(last_result.get("status", ""))
    expected_status = str(t.get("expectedStatus", "passed"))

    status: Literal["passed", "failed", "skipped", "flaky"]
    if "skipped" in {test_status, expected_status, result_status}:
        status = "skipped"
    elif test_status == "flaky" or (len(results) > 1 and result_status == "passed"):
        status = "flaky"
    elif test_status == "expected" and result_status == "passed":
        status = "passed"
    else:
        status = "failed"

    attachments = tuple(
        att
        for res in results
        for att in (res.get("attachments") or [])
        if isinstance(att, dict)
    )
    return PlaywrightSpecResult(
        title=str(spec.get("title", "")), status=status, attachments=attachments
    )


def _walk_playwright_suites(
    suites: Sequence[dict[str, Any]], out: list[PlaywrightSpecResult]
) -> None:
    for suite in suites:
        if not isinstance(suite, dict):
            continue
        for spec in suite.get("specs") or []:
            if isinstance(spec, dict):
                parsed = _spec_result_from_dict(spec)
                if parsed is not None:
                    out.append(parsed)
        _walk_playwright_suites(suite.get("suites") or [], out)


def parse_playwright_json(path: Path) -> PlaywrightReport:
    """Parse Playwright JSON reporter output; missing or malformed is never zero."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return PlaywrightReport(status="missing", error=f"{path.name}: {exc}")

    if not isinstance(raw, dict) or not isinstance(raw.get("suites"), list):
        return PlaywrightReport(
            status="missing", error=f"{path.name}: missing suites list"
        )

    specs: list[PlaywrightSpecResult] = []
    _walk_playwright_suites(raw["suites"], specs)

    return PlaywrightReport(
        status="ok",
        total=len(specs),
        passed=sum(1 for s in specs if s.status == "passed"),
        failed=sum(1 for s in specs if s.status == "failed"),
        skipped=sum(1 for s in specs if s.status == "skipped"),
        flaky=sum(1 for s in specs if s.status == "flaky"),
        specs=tuple(specs),
    )


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _decode_attachment_json(att: Mapping[str, Any]) -> dict[str, Any] | None:
    body = att.get("body")
    if isinstance(body, str):
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            decoded = base64.b64decode(body, validate=True).decode("utf-8")
            parsed = _parse_json_dict(decoded)
            if parsed is not None:
                return parsed
        return _parse_json_dict(body)
    att_path = att.get("path")
    if isinstance(att_path, str):
        return _read_json_if_present(Path(att_path))
    return None


def _matches_pytest_prefix(case: JUnitCase, matcher: str) -> bool:
    full = case.full_name
    base_name = case.name.split("[", 1)[0]
    base_full = f"{case.classname}.{base_name}" if case.classname else base_name
    return (
        case.classname == matcher
        or case.classname.startswith(f"{matcher}.")
        or matcher in {full, base_full}
    )


def classify_subsystems(
    junit: JUnitReport, playwright: PlaywrightReport, tier: str = "offline"
) -> list[dict[str, Any]]:
    """Map JUnit cases and Playwright identities to per-subsystem pass/fail/missing records."""
    if tier != "offline":
        return []

    pw_by_title = playwright.by_title() if playwright.status == "ok" else {}
    junit_cases = junit.cases if junit.status == "ok" else ()
    entries: list[dict[str, Any]] = []

    for spec in OFFLINE_SUBSYSTEM_SPECS:
        matched_cases = [
            c
            for c in junit_cases
            if any(_matches_pytest_prefix(c, m) for m in spec.pytest_matchers)
        ]
        expected_py = max(len(matched_cases), len(spec.pytest_matchers))
        passed_py = sum(1 for c in matched_cases if c.outcome == "passed")
        failed_py = sum(
            1
            for c in matched_cases
            if c.outcome in {"failed", "error", "xfailed", "xpassed"}
        )

        pw_results = [
            pw_by_title[t] for t in spec.playwright_titles if t in pw_by_title
        ]
        passed_pw = sum(1 for r in pw_results if r.status == "passed")
        failed_pw = sum(1 for r in pw_results if r.status in {"failed", "flaky"})

        expected = expected_py + len(spec.playwright_titles)
        passed = passed_py + passed_pw

        if failed_py > 0 or failed_pw > 0:
            status = "fail"
        elif expected == 0 or passed < expected:
            status = "missing"
        else:
            status = "pass"

        entries.append(
            {
                "id": spec.id,
                "status": status,
                "expected": expected,
                "passed": passed,
            }
        )

    return entries


def _check_single_citation(
    idx: int,
    cit: Any,
    excerpt_map: Mapping[str, Mapping[str, Any]],
    html: str,
) -> list[str]:
    if not isinstance(cit, Mapping):
        return [f"citation[{idx}] malformed"]
    ev_id = str(cit.get("evidence_id") or "")
    if not ev_id:
        return [f"citation[{idx}] missing evidence_id"]
    excerpt = excerpt_map.get(ev_id)
    if not isinstance(excerpt, Mapping):
        return [f"unknown evidence {ev_id}"]

    issues: list[str] = []
    if excerpt.get("availability") != "available":
        issues.append(f"evidence {ev_id} availability={excerpt.get('availability')!r}")
    expected_sha = cit.get("evidence_sha256")
    actual_sha = excerpt.get("content_sha256")
    if not expected_sha or actual_sha != expected_sha:
        issues.append(
            f"evidence {ev_id} digest mismatch (report={expected_sha!r}, excerpt={actual_sha!r})"
        )
    if excerpt.get("locator") != cit.get("locator"):
        issues.append(
            f"evidence {ev_id} locator mismatch (report={cit.get('locator')!r}, excerpt={excerpt.get('locator')!r})"
        )
    in_text = str(cit.get("in_text") or "")
    if not in_text or in_text not in html:
        issues.append(f"evidence {ev_id} in_text {in_text!r} absent from HTML")
    return issues


def verify_citations(
    report: Mapping[str, Any] | None,
    excerpts: Mapping[str, Mapping[str, Any]] | None,
    html_text: str | None,
) -> Receipt:
    """Verify run-bound report citations against digest-checked excerpts and rendered HTML."""
    if not isinstance(report, Mapping):
        return Receipt("missing", "report JSON missing")
    if report.get("citation_binding") != "run_bound":
        return Receipt(
            "fail",
            f"citation_binding is {report.get('citation_binding')!r}, expected 'run_bound'",
        )
    citations = report.get("citations")
    if not isinstance(citations, list) or not citations:
        return Receipt("fail", "report has zero citations")

    excerpt_map = excerpts or {}
    html = html_text or ""
    problems = [
        issue
        for idx, cit in enumerate(citations)
        for issue in _check_single_citation(idx, cit, excerpt_map, html)
    ]
    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt("pass", f"{len(citations)} run-bound citation(s) verified")


def _check_health_identity(
    by_title: Mapping[str, PlaywrightSpecResult],
) -> list[str]:
    spec = by_title.get(API_ONLY_IDENTITY)
    if spec is None:
        return [f"missing identity: {API_ONLY_IDENTITY}"]
    if spec.status != "passed":
        return [f"{API_ONLY_IDENTITY}: status={spec.status}"]
    receipt_att = next(
        (a for a in spec.attachments if a.get("name") == "http-receipt"),
        None,
    )
    if receipt_att is None:
        return [f"{API_ONLY_IDENTITY}: missing http-receipt attachment"]
    parsed = _decode_attachment_json(receipt_att)
    if parsed != EXPECTED_API_HEALTH_RECEIPT:
        return [
            f"{API_ONLY_IDENTITY}: http-receipt={parsed!r}, expected {EXPECTED_API_HEALTH_RECEIPT!r}"
        ]
    return []


def _check_page_driven_identity(
    title: str,
    spec: PlaywrightSpecResult | None,
    registered: Mapping[str, Sequence[str]],
) -> list[str]:
    if spec is None:
        return [f"missing identity: {title}"]
    if spec.status != "passed":
        return [f"{title}: status={spec.status}"]
    ev_att = next(
        (a for a in spec.attachments if a.get("name") == "runtime-evidence"),
        None,
    )
    if ev_att is None:
        return [f"{title}: missing runtime-evidence attachment"]
    ev = _decode_attachment_json(ev_att)
    if not isinstance(ev, dict):
        return [f"{title}: malformed runtime-evidence attachment"]

    issues = [
        f"{title}: non-empty {key}"
        for key in (
            "consoleErrors",
            "pageErrors",
            "requestFailures",
            "unexpectedHttpFailures",
        )
        if not isinstance(ev.get(key), list) or len(ev[key]) != 0
    ]
    expected_list = list(registered.get(title, []))
    actual_list = ev.get("expectedHttpFailures")
    if actual_list != expected_list:
        issues.append(
            f"{title}: expectedHttpFailures={actual_list!r}, registered={expected_list!r}"
        )
    return issues


def browser_runtime_receipt(
    playwright: PlaywrightReport,
    expected_http_failures: Mapping[str, Sequence[str]] | None = None,
) -> Receipt:
    """Validate runtime-evidence for the 9 page-driven compose specs and http-receipt for health."""
    if playwright.status != "ok":
        return Receipt("missing", playwright.error or "playwright JSON missing")

    registered = (
        EXPECTED_HTTP_FAILURES
        if expected_http_failures is None
        else expected_http_failures
    )
    by_title = playwright.by_title()
    problems = _check_health_identity(by_title)
    for title in PAGE_DRIVEN_COMPOSE_IDENTITIES:
        problems.extend(
            _check_page_driven_identity(title, by_title.get(title), registered)
        )

    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt(
        "pass",
        f"all {len(PAGE_DRIVEN_COMPOSE_IDENTITIES)} page-driven compose specs and health receipt clean",
    )


def _default_trace_opener(trace_paths: Sequence[Path]) -> tuple[bool, str]:
    if not trace_paths:
        return True, "no traces"
    cmd = ["node", "scripts/trace_opens.mjs", *(str(p.resolve()) for p in trace_paths)]
    proc = subprocess.run(
        cmd,
        cwd=str(WEB_DIR),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode == 0:
        return True, "ok"
    detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
    return False, detail


def _parse_withheld_map(withheld: Sequence[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for entry in withheld:
        if ": " in entry:
            path_part, reason = entry.rsplit(": ", 1)
            mapping[path_part.strip()] = reason.strip()
    return mapping


def _check_expected_traces(
    traces_dir: Path, withheld_map: Mapping[str, str]
) -> tuple[list[Path], list[str]]:
    to_open: list[Path] = []
    problems: list[str] = []

    for title in MUST_PUBLISH_TRACE_IDENTITIES:
        slug = TRACE_SLUG_BY_TITLE[title]
        trace_path = traces_dir / slug
        rel = f"playwright/traces/{slug}"
        if rel in withheld_map:
            problems.append(
                f"must-publish trace withheld ({withheld_map[rel]}): {slug}"
            )
        elif not trace_path.is_file():
            problems.append(f"missing must-publish trace: {slug}")
        else:
            to_open.append(trace_path)

    for title in AUTH_SEQUENCE_IDENTITIES:
        slug = TRACE_SLUG_BY_TITLE[title]
        trace_path = traces_dir / slug
        rel = f"playwright/traces/{slug}"
        if trace_path.exists():
            problems.append(f"auth-sequence trace was published: {slug}")
        elif withheld_map.get(rel) != "auth_sequence":
            problems.append(
                f"auth-sequence trace not listed as withheld(auth_sequence): {slug}"
            )

    return to_open, problems


def browser_artifacts_receipt(
    sanitized_dir: Path,
    withheld: Sequence[str],
    opener_fn: Callable[[Sequence[Path]], tuple[bool, str]] | None = None,
) -> Receipt:
    """Verify expected screenshots, must-publish traces (including viewer open), and auth withholding."""
    shots_dir = sanitized_dir / "playwright" / "screenshots"
    problems = [
        f"missing screenshot: {shot_name}"
        for shot_name in EXPECTED_SCREENSHOTS
        if not (shots_dir / shot_name).is_file()
    ]
    withheld_map = _parse_withheld_map(withheld)
    to_open, trace_problems = _check_expected_traces(
        sanitized_dir / "playwright" / "traces", withheld_map
    )
    problems.extend(trace_problems)

    if to_open:
        opener = opener_fn or _default_trace_opener
        try:
            ok, msg = opener(to_open)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            problems.append(f"trace opener error: {exc}")
        else:
            if not ok:
                problems.append(f"trace opener rejected trace(s): {msg}")

    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt(
        "pass",
        f"{len(EXPECTED_SCREENSHOTS)} screenshots, {len(to_open)} traces opened, {len(AUTH_SEQUENCE_IDENTITIES)} auth traces withheld",
    )


def _check_activity_rows(
    runtime: Mapping[str, Any],
    activity_rows: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    if activity_rows is None:
        return ["pg_stat_activity missing"]

    backend_pid = runtime.get("backend_pid")
    current_user = runtime.get("current_user")
    client_addr = runtime.get("client_addr")
    problems: list[str] = []

    if not any(
        row.get("pid") == backend_pid and row.get("usename") == current_user
        for row in activity_rows
    ):
        problems.append(
            f"backend_pid {backend_pid} not found in pg_stat_activity for {current_user}"
        )

    allowed_roles = {"cerebro_app", "cerebro_maint"}
    for row in activity_rows:
        if row.get("client_addr") != client_addr:
            continue
        usename = row.get("usename")
        if usename not in allowed_roles:
            problems.append(
                f"unexpected API session role {usename!r} from {client_addr}"
            )
        if row.get("rolsuper") or row.get("rolbypassrls"):
            problems.append(
                f"privileged API session pid={row.get('pid')} role={usename!r}"
            )
    return problems


def _check_rls_probe(rls_probe: Mapping[str, Any] | None) -> list[str]:
    if rls_probe is None:
        return []
    problems: list[str] = []
    if rls_probe.get("visible_own", 0) < 1:
        problems.append(f"RLS own-org visibility={rls_probe.get('visible_own')!r}")
    if rls_probe.get("visible_other") != 0:
        problems.append(f"RLS other-org visibility={rls_probe.get('visible_other')!r}")
    if rls_probe.get("visible_unset") != 0:
        problems.append(f"RLS unset-org visibility={rls_probe.get('visible_unset')!r}")
    return problems


def rls_receipt(
    identity: Mapping[str, Any] | None,
    activity_rows: Sequence[Mapping[str, Any]] | None,
    rls_probe: Mapping[str, Any] | None = None,
) -> Receipt:
    """Verify API runtime DB role, pg_stat_activity for API client_addr, and optional RLS visibility probe."""
    if not isinstance(identity, Mapping):
        return Receipt("missing", "db-identity missing")
    runtime = identity.get("runtime")
    if not isinstance(runtime, Mapping):
        return Receipt("missing", "db-identity missing runtime block")

    problems: list[str] = []
    if runtime.get("current_user") != "cerebro_app":
        problems.append(
            f"current_user={runtime.get('current_user')!r}, expected 'cerebro_app'"
        )
    if runtime.get("rolsuper") is not False:
        problems.append(f"rolsuper={runtime.get('rolsuper')!r}")
    if runtime.get("rolbypassrls") is not False:
        problems.append(f"rolbypassrls={runtime.get('rolbypassrls')!r}")
    if not isinstance(runtime.get("backend_pid"), int):
        problems.append("missing backend_pid")
    if not runtime.get("client_addr"):
        problems.append("missing client_addr")

    problems.extend(_check_activity_rows(runtime, activity_rows))
    problems.extend(_check_rls_probe(rls_probe))

    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt(
        "pass",
        f"runtime role cerebro_app verified at {runtime['client_addr']} (pid={runtime['backend_pid']})",
    )


def alembic_receipt(
    expected_heads: Sequence[str] | None, db_heads: Sequence[str] | None
) -> Receipt:
    if not expected_heads or not db_heads:
        return Receipt("missing", "alembic head information missing")
    if sorted(expected_heads) != sorted(db_heads):
        return Receipt(
            "fail",
            f"alembic head mismatch: expected={sorted(expected_heads)}, db={sorted(db_heads)}",
        )
    return Receipt("pass", f"alembic head {sorted(db_heads)}")


def _index_egress_targets(
    targets: Sequence[Any],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    by_pair: dict[tuple[str, int], Mapping[str, Any]] = {}
    for item in targets:
        if isinstance(item, Mapping):
            host = item.get("host")
            port = item.get("port")
            if isinstance(host, str) and isinstance(port, int):
                by_pair[(host, port)] = item
    return by_pair


def egress_receipt(probe_body: Mapping[str, Any] | None) -> Receipt:
    if not isinstance(probe_body, Mapping):
        return Receipt("missing", "egress probe missing")
    targets = probe_body.get("targets")
    if not isinstance(targets, list):
        return Receipt("missing", "egress probe missing targets")

    by_pair = _index_egress_targets(targets)
    problems: list[str] = []

    for host, port in sorted(_EXPECTED_EXTERNAL_EGRESS):
        entry = by_pair.get((host, port))
        if entry is None:
            problems.append(f"missing external target {host}:{port}")
        elif entry.get("reachable") is not False:
            problems.append(f"external target reachable: {host}:{port}")

    for host, port in sorted(_EXPECTED_INTERNAL_EGRESS):
        entry = by_pair.get((host, port))
        if entry is None:
            problems.append(f"missing in-stack target {host}:{port}")
        elif entry.get("reachable") is not True:
            problems.append(f"in-stack target unreachable: {host}:{port}")

    problems.extend(
        f"unexpected reachable external target {host}:{port}"
        for (host, port), entry in by_pair.items()
        if (host, port) not in _EXPECTED_INTERNAL_EGRESS
        and entry.get("reachable") is not False
    )

    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt("pass", "external targets unreachable; in-stack targets reachable")


def ready_receipt(body: Mapping[str, Any] | None, tier: str) -> Receipt:
    if not isinstance(body, Mapping):
        return Receipt("missing", "ready snapshot missing")
    http_status = body.get("http_status", 200)
    if http_status != 200:
        return Receipt("fail", f"/ready returned HTTP {http_status}")
    checks = body.get("checks")
    if not isinstance(checks, Mapping):
        return Receipt("fail", "/ready missing checks map")

    required_ok = (
        "database",
        "redis",
        "audit_logger",
        "jwt_keys",
        "snapshot_store",
        "qdrant",
    )
    problems = [
        f"{name}={checks.get(name)!r}"
        for name in required_ok
        if checks.get(name) != "ok"
    ]
    grammar_val = checks.get("grammar")
    if tier == "offline":
        if grammar_val != "ok":
            problems.append(f"grammar={grammar_val!r} (offline requires 'ok')")
    elif tier == "live":
        if grammar_val not in {"ok", "disabled"}:
            problems.append(f"grammar={grammar_val!r}")
    else:
        problems.append(f"unknown tier {tier!r}")

    if problems:
        return Receipt("fail", "; ".join(problems))
    return Receipt("pass", f"all {tier} readiness checks ok")


def otel_receipt(spans: Sequence[Mapping[str, Any]] | None, run_id: str) -> Receipt:
    if spans is None or not run_id:
        return Receipt("missing", "otel spans or run_id missing")
    matching = [
        s
        for s in spans
        if isinstance(s, Mapping)
        and isinstance(s.get("attributes"), Mapping)
        and (
            s["attributes"].get("cerebro.run_id") == run_id
            or s["attributes"].get("run_id") == run_id
        )
    ]
    wf_count = sum(
        1 for s in matching if str(s.get("name", "")).startswith("invoke_workflow")
    )
    agent_count = sum(
        1 for s in matching if str(s.get("name", "")).startswith("invoke_agent")
    )
    if wf_count < 1 or agent_count < 1:
        return Receipt(
            "fail",
            f"run {run_id}: invoke_workflow={wf_count}, invoke_agent={agent_count}",
        )
    return Receipt(
        "pass",
        f"run {run_id}: {wf_count} workflow span(s), {agent_count} agent span(s)",
    )


def backup_restore_receipt(exit_code: int | None, log_text: str | None) -> Receipt:
    if exit_code is None or log_text is None:
        return Receipt("missing", "restore drill output missing")
    if exit_code != 0:
        return Receipt("fail", f"restore drill exited {exit_code}")
    if "Disposable restore verification PASSED" not in log_text:
        return Receipt("fail", "restore drill log missing PASSED marker")
    return Receipt("pass", "Disposable restore verification PASSED")


def load_needles(needles_dir: Path, *, extra_needles: Sequence[str] = ()) -> list[str]:
    """Load raw needles from needles_dir/*.txt plus URL-encoded and base64 variants."""
    raw: list[str] = []
    if needles_dir.is_dir():
        for path in sorted(needles_dir.glob("*.txt")):
            with contextlib.suppress(OSError):
                raw.extend(
                    line.strip()
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
    raw.extend(item.strip() for item in extra_needles if item.strip())

    expanded: set[str] = set()
    for needle in raw:
        expanded.add(needle)
        url_enc = urllib.parse.quote(needle, safe="")
        if url_enc != needle:
            expanded.add(url_enc)
        expanded.add(base64.b64encode(needle.encode("utf-8")).decode("ascii"))
        expanded.add(base64.urlsafe_b64encode(needle.encode("utf-8")).decode("ascii"))

    return sorted(expanded, key=len, reverse=True)


def redact_text(text: str, needles: Sequence[str]) -> tuple[str, int]:
    """Replace every needle occurrence with [redacted] and return (new_text, count)."""
    count = 0
    result = text
    for needle in needles:
        if not needle:
            continue
        hits = result.count(needle)
        if hits:
            result = result.replace(needle, "[redacted]")
            count += hits
    return result, count


def strip_sensitive_headers(record: Any) -> tuple[Any, int]:
    """Recursively redact values of sensitive HTTP headers in trace records."""
    redactions = 0

    def _walk(obj: Any) -> Any:
        nonlocal redactions
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, dict):
            name_val = obj.get("name")
            if (
                isinstance(name_val, str)
                and "value" in obj
                and name_val.lower() in SENSITIVE_HEADER_NAMES
            ):
                if obj["value"] != "[redacted]":
                    redactions += 1
                return {**obj, "value": "[redacted]"}

            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k.lower() in SENSITIVE_HEADER_NAMES and isinstance(v, str):
                    if v != "[redacted]":
                        redactions += 1
                    out[k] = "[redacted]"
                else:
                    out[k] = _walk(v)
            return out
        return obj

    return _walk(record), redactions


def _contains_sensitive_auth_field(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(
            (isinstance(k, str) and k.lower() in AUTH_SENSITIVE_FIELD_NAMES)
            or _contains_sensitive_auth_field(v)
            for k, v in obj.items()
        )
    if isinstance(obj, list):
        return any(_contains_sensitive_auth_field(item) for item in obj)
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped.startswith(("{", "[")):
            with contextlib.suppress(json.JSONDecodeError):
                return _contains_sensitive_auth_field(json.loads(stripped))
    return False


def _request_has_auth_sequence(req: Mapping[str, Any]) -> bool:
    method = str(req.get("method", "GET")).upper()
    path = urlsplit(str(req.get("url", ""))).path
    if method != "GET" and path.startswith("/api/v1/auth/"):
        return True
    post_data = req.get("postData")
    if not isinstance(post_data, Mapping):
        return False
    if _contains_sensitive_auth_field(post_data.get("text")):
        return True
    return any(
        isinstance(p, Mapping)
        and str(p.get("name", "")).lower() in AUTH_SENSITIVE_FIELD_NAMES
        for p in (post_data.get("params") or [])
    )


def has_auth_sequence(trace_records: Sequence[Mapping[str, Any]]) -> bool:
    """Decide by trace content whether a trace contains an authentication sequence."""
    for rec in trace_records:
        if not isinstance(rec, Mapping):
            continue
        snapshot = rec.get("snapshot")
        req = snapshot.get("request") if isinstance(snapshot, Mapping) else None
        if isinstance(req, Mapping) and _request_has_auth_sequence(req):
            return True
        params = rec.get("params")
        if isinstance(params, Mapping) and _contains_sensitive_auth_field(params):
            return True
    return False


def _parse_trace_ndjson(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                records.append(parsed)
    return records


def _sanitize_ndjson_text(text: str, needles: Sequence[str]) -> tuple[str, int]:
    total = 0
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            redacted_line, n = redact_text(line, needles)
            total += n
            out_lines.append(redacted_line)
        else:
            cleaned, h_count = strip_sensitive_headers(rec)
            total += h_count
            serialized = json.dumps(cleaned, separators=(",", ":"))
            redacted_line, n = redact_text(serialized, needles)
            total += n
            out_lines.append(redacted_line)
    return "\n".join(out_lines) + ("\n" if out_lines else ""), total


def _sanitize_trace_member(
    filename: str, raw_bytes: bytes, needles: Sequence[str]
) -> tuple[bytes, int]:
    ext = Path(filename).suffix.lower()
    if ext not in TRACE_TEXT_EXTENSIONS:
        return raw_bytes, 0
    text = raw_bytes.decode("utf-8", errors="replace")
    if ext in {".trace", ".network"}:
        cleaned_text, count = _sanitize_ndjson_text(text, needles)
        return cleaned_text.encode("utf-8"), count
    total = 0
    if ext == ".json":
        with contextlib.suppress(json.JSONDecodeError):
            cleaned_json, h_count = strip_sensitive_headers(json.loads(text))
            total += h_count
            text = json.dumps(cleaned_json)
    text, n = redact_text(text, needles)
    return text.encode("utf-8"), total + n


def rewrite_trace_zip(
    src: Path, dst: Path, needles: Sequence[str]
) -> TraceRewriteResult:
    """Rewrite a Playwright trace zip: withhold auth traces, drop images, strip headers & needles."""
    all_records: list[dict[str, Any]] = []
    with zipfile.ZipFile(src, "r") as zin:
        infos = zin.infolist()
        for info in infos:
            if info.filename.lower().endswith((".trace", ".network")):
                text = zin.read(info.filename).decode("utf-8", errors="replace")
                all_records.extend(_parse_trace_ndjson(text))

        if has_auth_sequence(all_records):
            return TraceRewriteResult(written=False, withheld_reason="auth_sequence")

        dst.parent.mkdir(parents=True, exist_ok=True)
        total_redactions = 0
        dropped_images = 0

        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for info in infos:
                if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS:
                    dropped_images += 1
                    continue
                payload, count = _sanitize_trace_member(
                    info.filename, zin.read(info.filename), needles
                )
                total_redactions += count
                zout.writestr(info.filename, payload)

    return TraceRewriteResult(
        written=True,
        redactions=total_redactions,
        dropped_images=dropped_images,
    )


def _scan_text_blob(
    label: str, text: str, needles: Sequence[str], hits: list[str]
) -> None:
    hits.extend(
        f"{label}: needle[{idx}]"
        for idx, needle in enumerate(needles)
        if needle and needle in text
    )
    hits.extend(
        f"{label}: pattern:{pattern_name}"
        for pattern_name, regex in GENERIC_SECRET_PATTERNS
        if regex.search(text)
    )


def scan_tree(root: Path, needles: Sequence[str]) -> list[str]:
    """Scan every file under root (descending into zips) for needles and generic secret patterns."""
    hits: list[str] = []
    if not root.exists():
        return hits

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        ext = path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            continue
        if ext == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS:
                        hits.append(f"{rel}!{info.filename}: unexpected_image_in_zip")
                        continue
                    content = zf.read(info.filename).decode("utf-8", errors="ignore")
                    _scan_text_blob(f"{rel}!{info.filename}", content, needles, hits)
        else:
            content = path.read_bytes().decode("utf-8", errors="ignore")
            _scan_text_blob(rel, content, needles, hits)

    return hits


def _phase_failures(
    phases: Mapping[str, Any], required_phases: Sequence[str]
) -> list[str]:
    failures: list[str] = []
    for phase in required_phases:
        info = phases.get(phase)
        if not isinstance(info, Mapping) or info.get("exit_code") is None:
            failures.append(f"phase {phase}: missing exit code")
        elif info.get("timed_out"):
            failures.append(f"phase {phase}: timed out (exit {info.get('exit_code')})")
        elif info.get("exit_code") != 0:
            failures.append(f"phase {phase}: exit code {info.get('exit_code')}")
    return failures


def _test_failures(tests: Mapping[str, Any], require_playwright: bool) -> list[str]:
    failures: list[str] = []
    py = tests.get("python")
    if not isinstance(py, Mapping) or py.get("status") != "ok":
        failures.append("python junit: missing or malformed")
    else:
        for key, label in (
            ("failed", "python tests failed"),
            ("errors", "python tests errored"),
            ("journey_skipped", "journey tests skipped"),
            ("journey_xfailed", "journey tests xfailed"),
            ("journey_xpassed", "journey tests xpassed"),
        ):
            if py.get(key, 0) > 0:
                failures.append(f"{label}: {py[key]}")

    if require_playwright:
        pw = tests.get("playwright")
        if not isinstance(pw, Mapping) or pw.get("status") != "ok":
            failures.append("playwright results: missing or malformed")
        else:
            failures.extend(
                f"playwright tests {key}: {pw[key]}"
                for key in ("failed", "skipped", "flaky")
                if pw.get(key, 0) > 0
            )
    return failures


def _subsystem_failures(
    subsystems: Sequence[Any], required_ids: Sequence[str]
) -> list[str]:
    by_id = {s["id"]: s for s in subsystems if isinstance(s, Mapping) and "id" in s}
    failures: list[str] = []
    for sub_id in required_ids:
        entry = by_id.get(sub_id)
        if entry is None:
            failures.append(f"subsystem {sub_id}: missing")
        elif entry.get("status") != "pass" or entry.get("passed", 0) < entry.get(
            "expected", 1
        ):
            failures.append(
                f"subsystem {sub_id}: status={entry.get('status')} ({entry.get('passed', 0)}/{entry.get('expected', 0)})"
            )
    return failures


def _receipt_failures(
    receipts: Mapping[str, Any], required_names: Sequence[str]
) -> list[str]:
    failures: list[str] = []
    for name in required_names:
        rec = receipts.get(name)
        if not isinstance(rec, Mapping) or rec.get("status") != "pass":
            status = rec.get("status") if isinstance(rec, Mapping) else "missing"
            detail = rec.get("detail", "") if isinstance(rec, Mapping) else ""
            failures.append(f"receipt {name}: {status} ({detail})")
    return failures


def decide(
    manifest: Mapping[str, Any],
    required: TierRequirements,
    *,
    expect_clean_tree: bool = False,
) -> tuple[Literal["pass", "fail"], list[str]]:
    """Pure verdict function from a manifest and its tier requirements."""
    failures: list[str] = []
    failures.extend(_phase_failures(manifest.get("phases") or {}, required.phases))
    failures.extend(
        _test_failures(manifest.get("tests") or {}, required.require_playwright)
    )
    failures.extend(
        _subsystem_failures(manifest.get("subsystems") or (), required.subsystems)
    )
    failures.extend(
        _receipt_failures(manifest.get("receipts") or {}, required.receipts)
    )
    if expect_clean_tree and manifest.get("git_dirty"):
        failures.append("git working tree is dirty (--expect-clean-tree)")

    verdict: Literal["pass", "fail"] = "pass" if not failures else "fail"
    return verdict, failures


def render_summary(manifest: Mapping[str, Any]) -> str:
    """Render SUMMARY.md from a finalized manifest."""
    tier = manifest.get("tier", "offline")
    verdict = manifest.get("verdict", "fail")
    py = (manifest.get("tests") or {}).get("python") or {}
    pw = (manifest.get("tests") or {}).get("playwright") or {}

    lines = [
        f"# E2E Verification Summary ({tier})",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **Git SHA:** `{manifest.get('git_sha', 'unknown')}` (dirty: `{manifest.get('git_dirty', False)}`)",
        f"- **Schema Version:** `{manifest.get('schema_version', SCHEMA_VERSION)}`",
    ]
    if py.get("status") == "ok":
        lines.append(
            f"- **Python E2E:** {py.get('passed', 0)}/{py.get('total', 0)} passed, "
            f"{py.get('failed', 0)} failed, {py.get('errors', 0)} errors, "
            f"{py.get('skipped', 0)} skipped, {py.get('xfailed', 0)} xfailed, "
            f"{py.get('xpassed', 0)} xpassed"
        )
    else:
        lines.append("- **Python E2E:** missing")

    if pw.get("status") == "ok":
        lines.append(
            f"- **Playwright:** {pw.get('passed', 0)}/{pw.get('total', 0)} passed, "
            f"{pw.get('failed', 0)} failed, {pw.get('skipped', 0)} skipped, {pw.get('flaky', 0)} flaky"
        )

    lines.extend(["", "## Receipts", ""])
    receipts = manifest.get("receipts") or {}
    lines.extend(
        f"- `{name}`: **{(receipts.get(name) or {'status': 'missing'}).get('status')}** — "
        f"{(receipts.get(name) or {}).get('detail', '')}"
        for name in REQUIRED.get(tier, REQUIRED["offline"]).receipts
    )

    subsystems = manifest.get("subsystems") or []
    if subsystems:
        lines.extend(["", "## Subsystems", ""])
        lines.extend(
            f"- `{sub['id']}`: **{sub['status']}** ({sub['passed']}/{sub['expected']})"
            for sub in subsystems
        )

    failures = manifest.get("failures") or []
    if failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {item}" for item in failures)

    return "\n".join(lines) + "\n"


def select_upload_dir(publish: Path) -> Path:
    """Select publish/bundle if its manifest exists, otherwise publish/diagnostic."""
    bundle_dir = publish / "bundle"
    if (bundle_dir / "verification-manifest.json").is_file():
        return bundle_dir
    diag_dir = publish / "diagnostic"
    if diag_dir.is_dir():
        return diag_dir
    raise FileNotFoundError(f"neither {bundle_dir} nor {diag_dir} exists")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        tmp_path.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def write_diagnostic_bootstrap(
    publish: Path, *, tier: str = "offline", git_sha: str = ""
) -> Path:
    """Create publish/diagnostic/diagnostic-manifest.json once before any producer runs."""
    diag_dir = publish / "diagnostic"
    diag_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = diag_dir / "diagnostic-manifest.json"
    _atomic_write_json(
        manifest_path,
        {
            "schema_version": SCHEMA_VERSION,
            "tier": tier,
            "git_sha": git_sha,
            "verdict": "fail",
            "status": "incomplete",
            "reason": "finalization did not complete",
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    return manifest_path


def _write_finalize_failure(
    publish: Path, reason: str, files: Sequence[dict[str, Any]] = ()
) -> None:
    diag_dir = publish / "diagnostic"
    diag_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        diag_dir / "finalize-failure.json",
        {
            "schema_version": SCHEMA_VERSION,
            "verdict": "fail",
            "reason": reason,
            "files": list(files),
            "created_at": datetime.now(UTC).isoformat(),
        },
    )


def _promote(src: Path, dst: Path) -> None:
    # Single atomic rename on the same filesystem; never touches publish/diagnostic.
    src.rename(dst)


def _git_info_from_repo() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        return "0" * 40, True
    else:
        return sha, dirty


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_phases(staging: Path) -> dict[str, dict[str, Any]]:
    phases: dict[str, dict[str, Any]] = {}
    exit_dir = staging / "exit"
    if not exit_dir.is_dir():
        return phases
    for code_file in sorted(exit_dir.glob("*.code")):
        try:
            code = int(code_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            phases[code_file.stem] = {"exit_code": None, "timed_out": False}
        else:
            phases[code_file.stem] = {"exit_code": code, "timed_out": code == 124}
    return phases


def _discover_candidate_traces(
    staging: Path, pw_report: PlaywrightReport
) -> dict[str, Path]:
    candidates: dict[str, Path] = {}
    traces_dir = staging / "playwright" / "traces"
    if traces_dir.is_dir():
        for zip_path in sorted(traces_dir.glob("*.zip")):
            candidates[zip_path.name] = zip_path
    if pw_report.status == "ok":
        for spec in pw_report.specs:
            slug = TRACE_SLUG_BY_TITLE.get(spec.title)
            if not slug or slug in candidates:
                continue
            for att in spec.attachments:
                if att.get("name") == "trace" and isinstance(att.get("path"), str):
                    p = Path(att["path"])
                    if p.is_file():
                        candidates[slug] = p
                        break
    return candidates


def _build_runtime_errors_payload(pw_report: PlaywrightReport) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    if pw_report.status != "ok":
        return {"status": "missing", "identities": entries}
    for spec in pw_report.specs:
        item: dict[str, Any] = {"status": spec.status}
        for att in spec.attachments:
            name = att.get("name")
            if name in {"runtime-evidence", "http-receipt"}:
                item[name] = _decode_attachment_json(att)
        entries[spec.title] = item
    return {"status": "ok", "identities": entries}


def _otel_receipt_from_staging(staging: Path) -> dict[str, str]:
    otel_summary = _read_json_if_present(staging / "otel" / "summary.json")
    spans_path = staging / "otel" / "spans.jsonl"
    spans: list[dict[str, Any]] | None = None
    if spans_path.is_file():
        spans = []
        for line in spans_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if not line.strip():
                continue
            with contextlib.suppress(json.JSONDecodeError):
                item = json.loads(line)
                if isinstance(item, dict):
                    spans.append(item)
    run_id = str((otel_summary or {}).get("run_id") or "")
    return otel_receipt(spans, run_id).to_dict()


def _costs_and_run_receipts(staging: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    costs_data = _read_json_if_present(staging / "snapshots" / "costs.json")
    if costs_data is None:
        out["costs"] = Receipt("missing", "costs snapshot missing").to_dict()
    elif costs_data.get("http_status", 200) != 200:
        out["costs"] = Receipt(
            "fail", f"/api/v1/costs returned HTTP {costs_data.get('http_status')}"
        ).to_dict()
    else:
        out["costs"] = Receipt("pass", "/api/v1/costs 200").to_dict()

    snaps_dir = staging / "snapshots"
    run_snaps = sorted(snaps_dir.glob("run-*.json")) if snaps_dir.is_dir() else []
    if not run_snaps:
        out["run"] = Receipt("missing", "run snapshot missing").to_dict()
    else:
        run_data = _read_json_if_present(run_snaps[-1])
        if run_data is None or run_data.get("http_status", 200) != 200:
            out["run"] = Receipt("fail", "run snapshot unreadable or non-200").to_dict()
        elif run_data.get("status") != "succeeded":
            out["run"] = Receipt(
                "fail", f"bundle run status={run_data.get('status')!r}"
            ).to_dict()
        else:
            out["run"] = Receipt(
                "pass", f"run {run_data.get('run_id', '')} succeeded"
            ).to_dict()
    return out


def _offline_staging_receipts(
    staging: Path,
    phases: Mapping[str, Mapping[str, Any]],
    pw_report: PlaywrightReport,
    alembic_block: dict[str, Any],
) -> dict[str, dict[str, str]]:
    receipts: dict[str, dict[str, str]] = {}
    cit_verif = _read_json_if_present(
        staging / "report" / "citation-digest-verification.json"
    )
    report_json = (cit_verif or {}).get("report") or _read_json_if_present(
        staging / "report" / "research-brief.json"
    )
    excerpts = (
        (cit_verif or {}).get("excerpts") if isinstance(cit_verif, dict) else None
    )
    html_path = staging / "report" / "research-brief.html"
    html_text = html_path.read_text(encoding="utf-8") if html_path.is_file() else None
    receipts["citations"] = verify_citations(report_json, excerpts, html_text).to_dict()
    receipts["browser_runtime"] = browser_runtime_receipt(pw_report).to_dict()
    receipts.update(_costs_and_run_receipts(staging))
    receipts["egress"] = egress_receipt(
        _read_json_if_present(staging / "snapshots" / "egress-probe.json")
    ).to_dict()

    rls_data = _read_json_if_present(staging / "db" / "rls-receipt.json")
    receipts["rls"] = (
        Receipt("missing", "rls-receipt.json missing").to_dict()
        if rls_data is None
        else rls_receipt(
            rls_data.get("identity"),
            rls_data.get("activity_rows"),
            rls_data.get("rls_probe"),
        ).to_dict()
    )

    alembic_rec = alembic_receipt(alembic_block["expected"], alembic_block["database"])
    alembic_block["match"] = alembic_rec.status == "pass"
    receipts["alembic"] = alembic_rec.to_dict()

    restore_exit = (phases.get("restore_drill") or {}).get("exit_code")
    restore_log_path = staging / "backup" / "verify_restore.log"
    restore_log = (
        restore_log_path.read_text(encoding="utf-8", errors="replace")
        if restore_log_path.is_file()
        else None
    )
    receipts["backup_restore"] = backup_restore_receipt(
        restore_exit, restore_log
    ).to_dict()
    return receipts


def _live_staging_receipts(staging: Path) -> dict[str, dict[str, str]]:
    receipts: dict[str, dict[str, str]] = {}
    for live_name in ("live_research", "live_critique", "live_spend"):
        live_data = _read_json_if_present(staging / "live" / f"{live_name}.json")
        if live_data is None:
            receipts[live_name] = Receipt(
                "missing", f"live/{live_name}.json missing"
            ).to_dict()
        else:
            raw_status = live_data.get("status", "fail")
            status: Literal["pass", "fail", "missing"] = (
                raw_status if raw_status in {"pass", "fail", "missing"} else "fail"
            )
            receipts[live_name] = Receipt(
                status, str(live_data.get("detail", ""))
            ).to_dict()
    return receipts


def _build_staging_receipts(
    staging: Path,
    *,
    tier: str,
    phases: Mapping[str, Mapping[str, Any]],
    pw_report: PlaywrightReport,
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    receipts: dict[str, dict[str, str]] = {
        "ready": ready_receipt(
            _read_json_if_present(staging / "snapshots" / "ready.json"), tier=tier
        ).to_dict(),
        "otel": _otel_receipt_from_staging(staging),
    }
    alembic_data = _read_json_if_present(staging / "db" / "alembic-head.json")
    alembic_block: dict[str, Any] = {
        "expected": (alembic_data or {}).get("expected", []),
        "database": (alembic_data or {}).get("database", []),
        "match": False,
    }
    if tier == "offline":
        receipts.update(
            _offline_staging_receipts(staging, phases, pw_report, alembic_block)
        )
    else:
        receipts.update(_live_staging_receipts(staging))
    return receipts, alembic_block


def _list_tree_sizes(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    return [
        {"path": str(p.relative_to(root)), "size": p.stat().st_size}
        for p in sorted(root.rglob("*"))
        if p.is_file()
    ]


def _sanitize_allowlisted_files(
    staging: Path, sanitized_tmp: Path, needles: Sequence[str], tier: str
) -> int:
    allowlisted: list[str] = list(_ALLOWLISTED_STATIC_PATHS)
    snaps_dir = staging / "snapshots"
    if snaps_dir.is_dir():
        allowlisted.extend(
            f"snapshots/{p.name}" for p in sorted(snaps_dir.glob("run-*.json"))
        )
    if tier == "live" and (staging / "live").is_dir():
        allowlisted.extend(
            f"live/{p.name}" for p in sorted((staging / "live").glob("*.json"))
        )

    total_redactions = 0
    for rel in allowlisted:
        src = staging / rel
        if not src.is_file():
            continue
        dst = sanitized_tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in TEXT_EXTENSIONS:
            raw_text = src.read_text(encoding="utf-8", errors="replace")
            redacted, count = redact_text(raw_text, needles)
            total_redactions += count
            dst.write_text(redacted, encoding="utf-8")
        else:
            shutil.copy2(src, dst)
    return total_redactions


def _sanitize_offline_browser_artifacts(
    staging: Path,
    sanitized_tmp: Path,
    pw_report: PlaywrightReport,
    needles: Sequence[str],
) -> tuple[int, list[str]]:
    total_redactions = 0
    withheld: list[str] = []

    rt_payload = json.dumps(
        _build_runtime_errors_payload(pw_report), indent=2, sort_keys=True
    )
    rt_redacted, rt_count = redact_text(rt_payload, needles)
    total_redactions += rt_count
    rt_dst = sanitized_tmp / "playwright" / "runtime-errors.json"
    rt_dst.parent.mkdir(parents=True, exist_ok=True)
    rt_dst.write_text(rt_redacted + "\n", encoding="utf-8")

    shots_src = staging / "playwright" / "screenshots"
    shots_dst = sanitized_tmp / "playwright" / "screenshots"
    expected_shot_set = set(EXPECTED_SCREENSHOTS)
    if shots_src.is_dir():
        for shot in sorted(shots_src.iterdir()):
            if not shot.is_file():
                continue
            if shot.name in expected_shot_set:
                shots_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shot, shots_dst / shot.name)
            else:
                withheld.append(f"playwright/screenshots/{shot.name}: not_allowlisted")

    traces_dst = sanitized_tmp / "playwright" / "traces"
    for slug, trace_src in sorted(
        _discover_candidate_traces(staging, pw_report).items()
    ):
        if slug in MUST_PUBLISH_TRACE_SLUGS:
            res = rewrite_trace_zip(trace_src, traces_dst / slug, needles)
            total_redactions += res.redactions
            if res.withheld_reason:
                withheld.append(f"playwright/traces/{slug}: {res.withheld_reason}")
        else:
            probe_tmp = sanitized_tmp / f".probe-{slug}"
            res = rewrite_trace_zip(trace_src, probe_tmp, needles)
            if probe_tmp.exists():
                probe_tmp.unlink()
            reason = res.withheld_reason or "not_allowlisted"
            withheld.append(f"playwright/traces/{slug}: {reason}")

    return total_redactions, withheld


def _write_manifest_and_promote(
    sanitized_tmp: Path,
    publish: Path,
    manifest: dict[str, Any],
    needles: Sequence[str],
) -> int:
    manifest_path = sanitized_tmp / "verification-manifest.json"
    summary_path = sanitized_tmp / "SUMMARY.md"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary_path.write_text(render_summary(manifest), encoding="utf-8")

    meta_hits: list[str] = []
    for meta_file in (manifest_path, summary_path):
        _scan_text_blob(
            meta_file.name,
            meta_file.read_text(encoding="utf-8"),
            needles,
            meta_hits,
        )
    if meta_hits:
        files_info = _list_tree_sizes(sanitized_tmp)
        shutil.rmtree(sanitized_tmp)
        _write_finalize_failure(
            publish,
            f"secret scan failed on manifest/summary: {', '.join(meta_hits)}",
            files=files_info,
        )
        return 4

    _promote(sanitized_tmp, publish / "bundle")
    return 0 if manifest["verdict"] == "pass" else 1


def _validate_finalize_preconditions(
    staging: Path, publish: Path, tier: str
) -> str | None:
    if tier not in REQUIRED:
        return f"unknown tier: {tier}"
    bundle_dst = publish / "bundle"
    if bundle_dst.exists():
        return f"publish/bundle already exists at {bundle_dst}"
    control_needle_file = staging / "needles" / "control.txt"
    if (
        not control_needle_file.is_file()
        or not control_needle_file.read_text(encoding="utf-8").strip()
    ):
        return "missing or empty staging/needles/control.txt"
    return None


def _finalize_inner(
    staging: Path,
    publish: Path,
    *,
    tier: str,
    expect_clean_tree: bool,
    opener_fn: Callable[[Sequence[Path]], tuple[bool, str]] | None,
) -> int:
    sanitized_tmp = staging / "sanitized.tmp"
    extra_needles = (
        [os.environ["GEMINI_API_KEY"].strip()]
        if tier == "live" and os.environ.get("GEMINI_API_KEY", "").strip()
        else []
    )
    needles = load_needles(staging / "needles", extra_needles=extra_needles)

    phases = _read_phases(staging)
    junit_report = parse_junit(staging / "junit" / "python-e2e.xml")
    pw_report = (
        parse_playwright_json(staging / "playwright" / "results.json")
        if tier == "offline"
        else PlaywrightReport(status="missing", error="not_required")
    )
    receipts, alembic_block = _build_staging_receipts(
        staging, tier=tier, phases=phases, pw_report=pw_report
    )

    sanitized_tmp.mkdir(parents=True, exist_ok=True)
    total_redactions = _sanitize_allowlisted_files(
        staging, sanitized_tmp, needles, tier
    )
    withheld: list[str] = []
    if tier == "offline":
        bw_redactions, withheld = _sanitize_offline_browser_artifacts(
            staging, sanitized_tmp, pw_report, needles
        )
        total_redactions += bw_redactions

    hits = scan_tree(sanitized_tmp, needles)
    if hits:
        files_info = _list_tree_sizes(sanitized_tmp)
        shutil.rmtree(sanitized_tmp)
        _write_finalize_failure(
            publish,
            f"secret scan failed on sanitized tree ({len(hits)} hit(s)): {', '.join(hits[:10])}",
            files=files_info,
        )
        return 4

    if tier == "offline":
        receipts["browser_artifacts"] = browser_artifacts_receipt(
            sanitized_tmp, withheld, opener_fn=opener_fn
        ).to_dict()
    receipts["secret_scan"] = Receipt("pass", "clean").to_dict()

    git_sha, git_dirty = _git_info_from_repo()
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tier": tier,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "alembic_head": alembic_block,
        "phases": phases,
        "tests": {
            "python": junit_report.to_manifest_dict(),
            "playwright": (
                pw_report.to_manifest_dict()
                if tier == "offline"
                else {"status": "not_required"}
            ),
        },
        "subsystems": classify_subsystems(junit_report, pw_report, tier=tier),
        "receipts": receipts,
        "sanitization": {
            "needles": len(needles),
            "redactions": total_redactions,
            "withheld": sorted(withheld),
            "scan": "clean",
        },
    }
    verdict, failures = decide(
        manifest, REQUIRED[tier], expect_clean_tree=expect_clean_tree
    )
    manifest["verdict"] = verdict
    manifest["failures"] = failures
    return _write_manifest_and_promote(sanitized_tmp, publish, manifest, needles)


def finalize(
    staging: Path,
    publish: Path,
    *,
    tier: str = "offline",
    expect_clean_tree: bool = False,
    opener_fn: Callable[[Sequence[Path]], tuple[bool, str]] | None = None,
) -> int:
    """Sanitize, verify, decide verdict, and atomically promote publish/bundle."""
    refusal = _validate_finalize_preconditions(staging, publish, tier)
    if refusal is not None:
        _write_finalize_failure(publish, refusal)
        return 4

    sanitized_tmp = staging / "sanitized.tmp"
    if sanitized_tmp.exists():
        shutil.rmtree(sanitized_tmp)

    try:
        rc = _finalize_inner(
            staging,
            publish,
            tier=tier,
            expect_clean_tree=expect_clean_tree,
            opener_fn=opener_fn,
        )
    except _PACKAGING_ERRORS as exc:
        files_info = _list_tree_sizes(sanitized_tmp) if sanitized_tmp.exists() else []
        if sanitized_tmp.exists():
            shutil.rmtree(sanitized_tmp, ignore_errors=True)
        _write_finalize_failure(
            publish,
            f"packaging error ({exc.__class__.__name__}): {exc}",
            files=files_info,
        )
        return 4
    else:
        return rc


def _append_needle(staging: Path, value: str) -> None:
    if not value:
        return
    target = staging / "needles" / "collect.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(value + "\n")


def _alembic_expected_heads() -> list[str]:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    return sorted(ScriptDirectory.from_config(cfg).get_heads())


async def _collect_ready_and_egress(
    client: Any, control_headers: Mapping[str, str], staging: Path
) -> None:
    import httpx

    try:
        resp = await client.get("/ready")
        ct = resp.headers.get("content-type", "")
        body = resp.json() if ct.startswith("application/json") else {}
        (staging / "snapshots" / "ready.json").write_text(
            json.dumps({"http_status": resp.status_code, **body}, indent=2) + "\n",
            encoding="utf-8",
        )
    except (httpx.HTTPError, ValueError, OSError) as exc:
        (staging / "snapshots" / "ready.json").write_text(
            json.dumps({"http_status": 0, "error": str(exc)}) + "\n",
            encoding="utf-8",
        )

    try:
        resp = await client.get("/__e2e__/egress-probe", headers=control_headers)
        (staging / "snapshots" / "egress-probe.json").write_text(
            resp.text + "\n", encoding="utf-8"
        )
    except (httpx.HTTPError, OSError) as exc:
        (staging / "snapshots" / "egress-probe.json").write_text(
            json.dumps({"error": str(exc)}) + "\n", encoding="utf-8"
        )


async def _collect_register_and_costs(
    client: Any, staging: Path, password: str
) -> tuple[dict[str, str], str]:
    import httpx

    suffix = uuid.uuid4().hex[:8]
    auth_headers: dict[str, str] = {}
    org_id = ""
    try:
        reg = await client.post(
            "/api/v1/auth/register",
            json={
                "email": f"proof_{suffix}@example.com",
                "username": f"proof_{suffix}",
                "password": password,
                "confirm_password": password,
                "accept_terms": True,
            },
        )
        tokens = reg.json().get("tokens") or {}
        access_token = str(tokens.get("access_token") or "")
        refresh_token = str(tokens.get("refresh_token") or "")
        _append_needle(staging, access_token)
        _append_needle(staging, refresh_token)
        if access_token:
            auth_headers = {"Authorization": f"Bearer {access_token}"}
            payload_b64 = access_token.split(".")[1]
            claims = json.loads(
                base64.urlsafe_b64decode(payload_b64 + "=" * (-len(payload_b64) % 4))
            )
            org_id = str(claims.get("organization_id") or "")
    except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
        (staging / "snapshots" / "costs.json").write_text(
            json.dumps({"http_status": 0, "error": f"register failed: {exc}"}) + "\n",
            encoding="utf-8",
        )
        return auth_headers, org_id

    if auth_headers:
        try:
            costs_resp = await client.get("/api/v1/costs", headers=auth_headers)
            ct = costs_resp.headers.get("content-type", "")
            costs_body = costs_resp.json() if ct.startswith("application/json") else {}
            (staging / "snapshots" / "costs.json").write_text(
                json.dumps(
                    {"http_status": costs_resp.status_code, **costs_body}, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        except (httpx.HTTPError, ValueError, OSError) as exc:
            (staging / "snapshots" / "costs.json").write_text(
                json.dumps({"http_status": 0, "error": str(exc)}) + "\n",
                encoding="utf-8",
            )
    return auth_headers, org_id


async def _seed_rls_probe_row(su_conn: Any, probe_org_a: str) -> str:
    probe_run_id = f"proof-rls-run-{uuid.uuid4().hex[:12]}"
    probe_task_id = f"proof-rls-task-{uuid.uuid4().hex[:12]}"
    probe_art_id = f"proof-rls-art-{uuid.uuid4().hex[:12]}"
    probe_ev_id = f"proof-rls-ev-{uuid.uuid4().hex[:12]}"
    probe_digest = uuid.uuid4().hex * 2
    async with su_conn.transaction():
        await su_conn.execute(
            """INSERT INTO agent_runs (id, run_id, tenant_id, organization_id,
                 workflow_definition_id, workflow_definition_version,
                 routing_policy_id, routing_policy_version, idempotency_key,
                 requested_by, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, 'proof', '1', 'proof', '1',
                 $1, 'proof', 'succeeded', now(), now())""",
            probe_run_id,
            probe_org_a,
            probe_org_a,
        )
        await su_conn.execute(
            """INSERT INTO agent_run_tasks (id, task_id, run_id, organization_id,
                 task_key, task_type, objective, idempotency_key, dependency_ids,
                 input, status, created_at, updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3::uuid, 'k', 't', 'o', $1,
                 '[]'::json, '{}'::json, 'succeeded', now(), now())""",
            probe_task_id,
            probe_run_id,
            probe_org_a,
        )
        await su_conn.execute(
            """INSERT INTO agent_artifacts (id, artifact_id, run_id, task_id,
                 organization_id, kind, media_type, storage_uri, content_sha256,
                 status, trust, producer, metadata, producer_kind, created_at,
                 updated_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, 'source_snapshot',
                 'text/plain', 'proof://rls', $5, 'final', 'external_untrusted', 'proof',
                 '{}'::json, 'system', now(), now())""",
            probe_art_id,
            probe_run_id,
            probe_task_id,
            probe_org_a,
            probe_digest,
        )
        await su_conn.execute(
            """INSERT INTO agent_evidence (id, evidence_id, run_id, task_id,
                 organization_id, source_type, source_uri, snapshot_artifact_id,
                 content_sha256, locator, locator_scheme, locator_start,
                 locator_end, trust, producer_kind, parent_evidence_ids,
                 acquired_at)
               VALUES (gen_random_uuid(), $1, $2, $3, $4::uuid, 'web', 'proof://rls', $5,
                 $6, 'char:0-4', 'char', 0, 4, 'external_untrusted', 'system',
                 '[]'::json, now())""",
            probe_ev_id,
            probe_run_id,
            probe_task_id,
            probe_org_a,
            probe_art_id,
            probe_digest,
        )
    return probe_ev_id


async def _measure_rls_visibility(
    app_dsn: str, probe_ev_id: str, probe_org_a: str, probe_org_b: str
) -> dict[str, int]:
    import asyncpg

    app_conn = await asyncpg.connect(app_dsn)
    try:
        results: dict[str, int] = {}
        for label, org_val in (
            ("visible_own", probe_org_a),
            ("visible_other", probe_org_b),
            ("visible_unset", ""),
        ):
            async with app_conn.transaction():
                await app_conn.execute(
                    "SELECT set_config('app.current_org_id', $1, true)", org_val
                )
                results[label] = int(
                    await app_conn.fetchval(
                        "SELECT count(*) FROM agent_evidence WHERE evidence_id = $1",
                        probe_ev_id,
                    )
                )
        return results
    finally:
        await app_conn.close()


async def _collect_db_receipts(
    client: Any,
    control_headers: Mapping[str, str],
    args: argparse.Namespace,
    staging: Path,
    org_id: str,
) -> None:
    import asyncpg
    import httpx

    try:
        db_id_resp = await client.get("/__e2e__/db-identity", headers=control_headers)
        identity = db_id_resp.json() if db_id_resp.status_code == 200 else None
        su_conn = await asyncpg.connect(args.database_url)
        try:
            rows = await su_conn.fetch(
                """SELECT a.pid, a.usename, a.client_addr::text AS client_addr,
                          r.rolsuper, r.rolbypassrls
                   FROM pg_stat_activity a
                   LEFT JOIN pg_roles r ON r.rolname = a.usename"""
            )
            activity_rows = [dict(r) for r in rows]
            db_heads = sorted(
                str(r["version_num"])
                for r in await su_conn.fetch("SELECT version_num FROM alembic_version")
            )
            expected_heads = _alembic_expected_heads()
            (staging / "db" / "alembic-head.json").write_text(
                json.dumps(
                    {
                        "expected": expected_heads,
                        "database": db_heads,
                        "match": expected_heads == db_heads,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            probe_org_a = org_id or str(uuid.uuid4())
            probe_org_b = str(uuid.uuid4())
            probe_ev_id = await _seed_rls_probe_row(su_conn, probe_org_a)
        finally:
            await su_conn.close()

        rls_probe = await _measure_rls_visibility(
            args.app_database_url, probe_ev_id, probe_org_a, probe_org_b
        )
        (staging / "db" / "rls-receipt.json").write_text(
            json.dumps(
                {
                    "identity": identity,
                    "activity_rows": activity_rows,
                    "rls_probe": rls_probe,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except (httpx.HTTPError, asyncpg.PostgresError, OSError, ValueError) as exc:
        (staging / "db" / "rls-receipt.json").write_text(
            json.dumps({"error": str(exc)}) + "\n", encoding="utf-8"
        )


async def _wait_for_run_and_claims(
    client: Any, auth_headers: Mapping[str, str], run_id: str, staging: Path
) -> None:
    deadline = time.monotonic() + 90.0
    run_body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        r = await client.get(f"/api/v1/runs/{run_id}", headers=auth_headers)
        if r.status_code == 200:
            run_body = r.json()
            if run_body.get("status") in {"succeeded", "failed", "cancelled"}:
                break
        await asyncio.sleep(0.5)
    (staging / "snapshots" / f"run-{run_id}.json").write_text(
        json.dumps({"http_status": 200, **run_body}, indent=2) + "\n",
        encoding="utf-8",
    )

    claim_deadline = time.monotonic() + 30.0
    while time.monotonic() < claim_deadline:
        ev_resp = await client.get(
            f"/api/v1/runs/{run_id}/evaluations", headers=auth_headers
        )
        if ev_resp.status_code == 200:
            claims = ev_resp.json().get("claim_supports") or []
            if any(
                c.get("status") == "supported" and c.get("evidence_ids") for c in claims
            ):
                break
        await asyncio.sleep(0.5)


async def _collect_report_and_citations(
    client: Any,
    auth_headers: Mapping[str, str],
    database_url: str,
    run_id: str,
    staging: Path,
) -> None:
    import asyncpg

    rep_resp = await client.post(
        "/api/v1/reports/generate",
        headers=auth_headers,
        json={
            "title": "Proof Research Brief",
            "query": "Summarize recent literature on sleep and memory",
            "run_id": run_id,
            "formats": ["html", "json", "markdown"],
        },
    )
    if rep_resp.status_code != 202:
        return
    report_id = str(rep_resp.json()["id"])
    su_conn = await asyncpg.connect(database_url)
    try:
        rep_deadline = time.monotonic() + 60.0
        while time.monotonic() < rep_deadline:
            st = await su_conn.fetchval(
                "SELECT generation_status FROM generated_reports WHERE id = $1::uuid",
                report_id,
            )
            if str(st) in {"completed", "failed"}:
                break
            await asyncio.sleep(0.5)
    finally:
        await su_conn.close()

    rep_get = await client.get(f"/api/v1/reports/{report_id}", headers=auth_headers)
    if rep_get.status_code != 200:
        return
    report_json = rep_get.json()
    (staging / "report" / "research-brief.json").write_text(
        json.dumps(report_json, indent=2) + "\n", encoding="utf-8"
    )
    html_get = await client.get(
        f"/api/v1/reports/{report_id}/download/html", headers=auth_headers
    )
    html_text = html_get.text if html_get.status_code == 200 else ""
    (staging / "report" / "research-brief.html").write_text(html_text, encoding="utf-8")

    excerpts: dict[str, Any] = {}
    for cit in report_json.get("citations") or []:
        ev_id = str(cit.get("evidence_id") or "")
        if ev_id and ev_id not in excerpts:
            ex_resp = await client.get(
                f"/api/v1/runs/{run_id}/evidence/{ev_id}/excerpt", headers=auth_headers
            )
            if ex_resp.status_code == 200:
                excerpts[ev_id] = ex_resp.json()
    cit_rec = verify_citations(report_json, excerpts, html_text)
    (staging / "report" / "citation-digest-verification.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "report_id": report_id,
                "report": report_json,
                "excerpts": excerpts,
                "receipt": cit_rec.to_dict(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


async def _collect_otel_spans(sink_url: str, run_id: str, staging: Path) -> None:
    import httpx

    try:
        async with httpx.AsyncClient(base_url=sink_url, timeout=10.0) as sink:
            spans_list: list[dict[str, Any]] = []
            otel_deadline = time.monotonic() + 15.0
            while time.monotonic() < otel_deadline:
                sp = await sink.get(
                    "/spans", params={"run_id": run_id} if run_id else None
                )
                if sp.status_code == 200:
                    data = sp.json()
                    if isinstance(data, list):
                        spans_list = data
                        if otel_receipt(spans_list, run_id).status == "pass":
                            break
                await asyncio.sleep(0.5)
            (staging / "otel" / "spans.jsonl").write_text(
                "".join(json.dumps(s, sort_keys=True) + "\n" for s in spans_list),
                encoding="utf-8",
            )
            (staging / "otel" / "summary.json").write_text(
                json.dumps({"run_id": run_id, "span_count": len(spans_list)}, indent=2)
                + "\n",
                encoding="utf-8",
            )
    except (httpx.HTTPError, ValueError, OSError) as exc:
        (staging / "otel" / "summary.json").write_text(
            json.dumps({"run_id": run_id, "error": str(exc)}) + "\n",
            encoding="utf-8",
        )


async def _run_collect(args: argparse.Namespace) -> None:
    import asyncpg
    import httpx

    staging = Path(args.staging)
    for sub in ("report", "snapshots", "otel", "db", "needles"):
        (staging / sub).mkdir(parents=True, exist_ok=True)

    control_headers = {"X-E2E-Control-Token": args.control_token}
    _append_needle(staging, args.control_token)
    password = f"Proof!{uuid.uuid4().hex[:12]}"
    _append_needle(staging, password)

    run_id = ""
    async with httpx.AsyncClient(base_url=args.base_url, timeout=30.0) as client:
        await _collect_ready_and_egress(client, control_headers, staging)
        auth_headers, org_id = await _collect_register_and_costs(
            client, staging, password
        )
        await _collect_db_receipts(client, control_headers, args, staging, org_id)

        if auth_headers:
            try:
                launch = await client.post(
                    "/api/v1/runs",
                    headers={
                        **auth_headers,
                        "Idempotency-Key": f"proof-{uuid.uuid4().hex[:12]}",
                    },
                    json={
                        "workflow_id": "research.single-worker",
                        "objective": "Summarize recent literature on sleep and memory",
                        "dry_run": False,
                    },
                )
                if launch.status_code == 201:
                    run_id = str(launch.json()["run_id"])
                    await _wait_for_run_and_claims(
                        client, auth_headers, run_id, staging
                    )
                    await _collect_report_and_citations(
                        client, auth_headers, args.database_url, run_id, staging
                    )
            except (
                httpx.HTTPError,
                asyncpg.PostgresError,
                KeyError,
                ValueError,
                OSError,
            ) as exc:
                (staging / "report" / "citation-digest-verification.json").write_text(
                    json.dumps({"error": str(exc)}) + "\n", encoding="utf-8"
                )

    if args.sink_url:
        await _collect_otel_spans(args.sink_url, run_id, staging)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cerebro E2E proof bundle tool.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Write bootstrap diagnostic manifest.")
    p_prep.add_argument("--publish", required=True)
    p_prep.add_argument("--tier", choices=("offline", "live"), default="offline")

    p_col = sub.add_parser("collect", help="Collect live-stack evidence into staging.")
    p_col.add_argument("--base-url", required=True)
    p_col.add_argument("--database-url", required=True)
    p_col.add_argument("--app-database-url", required=True)
    p_col.add_argument("--sink-url", required=True)
    p_col.add_argument("--control-token", required=True)
    p_col.add_argument("--staging", required=True)

    p_fin = sub.add_parser(
        "finalize", help="Sanitize, verify, decide verdict, and promote publish/bundle."
    )
    p_fin.add_argument("--staging", required=True)
    p_fin.add_argument("--publish", required=True)
    p_fin.add_argument("--tier", choices=("offline", "live"), required=True)
    p_fin.add_argument("--expect-clean-tree", action="store_true")

    p_sel = sub.add_parser("select", help="Print the uploadable publish subdirectory.")
    p_sel.add_argument("--publish", required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "prepare":
        sha, _ = _git_info_from_repo()
        write_diagnostic_bootstrap(Path(args.publish), tier=args.tier, git_sha=sha)
        return 0
    if args.command == "collect":
        asyncio.run(_run_collect(args))
        return 0
    if args.command == "finalize":
        return finalize(
            Path(args.staging),
            Path(args.publish),
            tier=args.tier,
            expect_clean_tree=bool(args.expect_clean_tree),
        )
    if args.command == "select":
        try:
            chosen = select_upload_dir(Path(args.publish))
        except FileNotFoundError as exc:
            sys.stderr.write(f"{exc}\n")
            return 2
        sys.stdout.write(f"{chosen}\n")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
