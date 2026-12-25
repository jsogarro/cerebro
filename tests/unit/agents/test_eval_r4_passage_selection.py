"""Tests for scripts/eval_r4_passage_selection.py evaluation logic."""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from scripts import eval_r4_passage_selection as eval_mod
from src.agents.llm_worker_base import _GenerationRoute
from src.agents.models import AgentTask
from src.ai_brain.providers.base_provider import ModelResponse
from src.core.budget import estimate_prompt_tokens
from src.core.capabilities import PINNED_VERSIONS_CONTEXT_KEY


def _ft_pair(
    idx: int,
    *,
    fulltext_sources: int = 2,
    passages_shown: int = 4,
    before_tokens: int = 500,
    after_tokens: int = 480,
) -> eval_mod.PairedQueryResult:
    before = eval_mod.ArmMetrics(
        sources_shown=3,
        fulltext_sources=0,
        passages_shown=0,
        findings_returned=2,
        findings_grounded=2,
        input_tokens=before_tokens,
        status="success",
        reason=None,
    )
    after = eval_mod.ArmMetrics(
        sources_shown=3,
        fulltext_sources=fulltext_sources,
        passages_shown=passages_shown,
        findings_returned=2,
        findings_grounded=2,
        input_tokens=after_tokens,
        status="success",
        reason=None,
    )
    return eval_mod.PairedQueryResult(
        query=f"query-{idx}",
        fulltext_acquired=fulltext_sources,
        before=before,
        after=after,
    )


def _no_sources_pair(idx: int) -> eval_mod.PairedQueryResult:
    empty = eval_mod.ArmMetrics(
        sources_shown=0,
        fulltext_sources=0,
        passages_shown=0,
        findings_returned=0,
        findings_grounded=0,
        input_tokens=0,
        status="failed",
        reason="no_sources_retrieved",
    )
    return eval_mod.PairedQueryResult(
        query=f"empty-{idx}",
        fulltext_acquired=0,
        before=empty,
        after=empty,
    )


def test_live_gate_requires_ten_fulltext_shown_pairs_and_counts_no_sources_separately() -> (
    None
):
    one_ft_nine_empty = [_ft_pair(1), *(_no_sources_pair(i) for i in range(2, 11))]
    passed, summary = eval_mod._evaluate_gate(one_ft_nine_empty, live=True)
    assert passed is False
    assert summary["gate_passed"] is False
    assert summary["fulltext_pairs_shown"] == 1
    assert summary["no_sources_pairs"] == 9

    nine_ft_one_abstract = [
        *(_ft_pair(i) for i in range(1, 10)),
        _ft_pair(10, fulltext_sources=0, passages_shown=0),
    ]
    passed_nine, summary_nine = eval_mod._evaluate_gate(nine_ft_one_abstract, live=True)
    assert passed_nine is False
    assert summary_nine["fulltext_pairs_shown"] == 9
    assert summary_nine["no_sources_pairs"] == 0

    ten_ft_two_empty = [
        *(_ft_pair(i) for i in range(1, 11)),
        _no_sources_pair(11),
        _no_sources_pair(12),
    ]
    passed_ten, summary_ten = eval_mod._evaluate_gate(ten_ft_two_empty, live=True)
    assert passed_ten is True
    assert summary_ten["fulltext_pairs_shown"] == 10
    assert summary_ten["no_sources_pairs"] == 2
    table = eval_mod._format_table(
        ten_ft_two_empty,
        summary_ten,
        provider="openrouter",
        model="deepseek/deepseek-chat",
        cost_usd=None,
    )
    assert "fulltext_pairs_shown=10" in table
    assert "no_sources_pairs=2" in table


class _UsageStubProvider:
    def estimate_cost(
        self, prompt_tokens: int, completion_tokens: int, model_name: str
    ) -> float:
        del model_name
        return ((prompt_tokens + completion_tokens) / 1000.0) * 0.01


class _UsageStubRouter:
    def __init__(self, responses: list[tuple[int | None, int | None, bool]]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.registry = type(
            "_Reg", (), {"providers": {"stub": _UsageStubProvider()}}
        )()

    async def route_and_generate(
        self, request: Any, routing_decision: dict[str, Any] | None = None
    ) -> ModelResponse:
        del routing_decision
        self.prompts.append(request.prompt)
        prompt_tokens, total_tokens, usage_estimated = self._responses.pop(0)
        refs = eval_mod._extract_shown_refs(request.prompt)
        content = json.dumps(
            {
                "literature_analysis": {
                    "key_findings": [
                        {"finding": "Reported usage test finding.", "refs": refs[:1]}
                    ],
                    "research_gaps": ["Gap"],
                    "methodologies_used": ["Method"],
                    "quality_assessment": "Stub",
                }
            }
        )
        return ModelResponse(
            request_id="req-usage",
            model_name="stub-model",
            provider="stub",
            success=True,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=100 if total_tokens else None,
            total_tokens=total_tokens,
            usage_estimated=usage_estimated,
            cost_estimate=0.01 if total_tokens else None,
            confidence_score=0.9,
        )


@pytest.mark.asyncio
async def test_run_arm_uses_provider_reported_prompt_tokens_and_marks_fallback_estimate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = _UsageStubRouter(
        [
            (1142, 1242, False),  # provider-reported usage (differs from len//3+1)
            (None, 0, True),  # missing usage -> fallback to estimate
        ]
    )
    route = _GenerationRoute(
        router=router,
        routing_decision={
            "primary_model": {"provider": "stub", "name": "stub-model"},
            "fallback_models": [],
        },
        fail_closed=True,
    )
    monkeypatch.setattr(
        eval_mod.LiteratureReviewAgent,
        "_build_plan_route",
        lambda self, policy: route,
    )

    spec = eval_mod.QuerySpec(
        query="cryogenic qubit coherence",
        domains=("physics",),
        max_sources=3,
    )
    sources = eval_mod._stub_arxiv_sources(spec, 1)
    monkeypatch.setattr(
        eval_mod,
        "_fetch_live_sources",
        AsyncMock(return_value={"sources": sources}),
    )
    ids = eval_mod._EvalRunIds(
        org_id=uuid.uuid4(),
        run_id="run-usage",
        task_id="task-usage",
        attempt_id="att-usage",
    )
    pins = eval_mod._pinned_versions()
    env = eval_mod._EvalEnv(
        ids=ids,
        session_factory=AsyncMock(),
        grants=eval_mod._eval_grants(ids.run_id, ids.task_id),
        pins=pins,
        tmp_dir=tmp_path,
    )
    agent = await eval_mod._build_eval_agent(
        spec,
        1,
        eval_mod.EvalConfig(
            live=True, provider="stub", model="stub-model", ledger=None
        ),
        env,
    )
    academic_sources = {"sources": sources, "source_evidence": {"enabled": False}}
    input_data: dict[str, Any] = {
        "query": spec.query,
        "domains": list(spec.domains),
        "max_sources": spec.max_sources,
        "provider_model_policy": {
            "primary": {"provider": "stub", "model": "stub-model"},
            "fallback_mode": "fail_closed",
            "fallbacks": [],
            "provider_allowlist": ["stub"],
            "model_allowlist": ["stub-model"],
        },
    }
    task = AgentTask(
        id="task-usage",
        agent_type="literature_review",
        input_data=input_data,
        context={PINNED_VERSIONS_CONTEXT_KEY: pins},
    )
    selection = agent._select_bounded_sources(input_data, academic_sources, task)

    reported_metrics = await eval_mod._run_arm(
        agent,
        task=task,
        academic_sources=academic_sources,
        selection=selection,
    )
    assert reported_metrics.status == "success"
    assert reported_metrics.input_tokens == 1142
    assert reported_metrics.input_tokens_estimated is False

    fallback_metrics = await eval_mod._run_arm(
        agent,
        task=task,
        academic_sources=academic_sources,
        selection=selection,
    )
    assert fallback_metrics.status == "success"
    assert fallback_metrics.input_tokens_estimated is True
    assert fallback_metrics.input_tokens == estimate_prompt_tokens(router.prompts[1])
    assert fallback_metrics.input_tokens != 1142

    pair = eval_mod.PairedQueryResult(
        query=spec.query,
        fulltext_acquired=1,
        before=reported_metrics,
        after=fallback_metrics,
    )
    _passed, summary = eval_mod._evaluate_gate([pair], live=False)
    assert summary["estimated_input_token_arms"] == 1
    table = eval_mod._format_table(
        [pair], summary, provider="stub", model="stub-model", cost_usd=None
    )
    assert f"1142 / {fallback_metrics.input_tokens} (est.)" in table
    assert "1142 (est.)" not in table


@pytest.mark.asyncio
async def test_run_eval_refuses_tmpdir_inside_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    queries_file = tmp_path / "q.txt"
    queries_file.write_text("cryogenic qubit coherence\n", encoding="utf-8")

    # Test both direct repo path and a symlink pointing into the repo.
    symlink_to_repo = tmp_path / "repo-link"
    symlink_to_repo.symlink_to(eval_mod.PROJECT_ROOT)

    called: list[Path] = []

    async def _fail_if_called(
        _spec: Any, _idx: int, _cfg: Any, work_dir: Path
    ) -> eval_mod.PairedQueryResult:
        called.append(work_dir)
        return _ft_pair(1)

    monkeypatch.setattr(eval_mod, "_run_paired_query", _fail_if_called)

    for bad_tmp in (
        eval_mod.PROJECT_ROOT,
        eval_mod.PROJECT_ROOT / "src",
        symlink_to_repo,
    ):
        monkeypatch.setenv("TMPDIR", str(bad_tmp))
        monkeypatch.setattr(tempfile, "tempdir", None)
        args = eval_mod._build_parser().parse_args(["--queries", str(queries_file)])
        code = await eval_mod._run_eval(args)
        stderr = capsys.readouterr().err
        assert code == 2, f"expected exit 2 for TMPDIR={bad_tmp}, got {code}"
        assert "outside the repository" in stderr
        assert not called

    # A TMPDIR outside the repository is accepted.
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    args_ok = eval_mod._build_parser().parse_args(["--queries", str(queries_file)])
    code_ok = await eval_mod._run_eval(args_ok)
    assert code_ok == 0
    assert len(called) == 1
    assert not called[0].resolve().is_relative_to(eval_mod.PROJECT_ROOT.resolve())
