import hashlib
import inspect
import json
import runpy
from unittest.mock import AsyncMock

import pytest

from src.agents.llm_worker_base import (
    TOOL_CALL_RESPONSE_INSTRUCTIONS,
    LLMWorkerAgentBase,
)
from src.agents.models import AgentTask
from src.agents.schemas import CitationSchema
from src.api.services.component_catalog import (
    AGENT_KEYS,
    build_application_component_registry,
)
from src.core.contracts.pinning import PinnedVersions
from src.core.tools.errors import PromptBindingRefusedError
from src.core.tools.prompts import PromptRegistry, PromptTemplate
from src.core.tools.secrets import NullSecretProvider
from src.services.prompts import agent_prompts, base_prompts


def test_every_llm_agent_has_a_catalog_entry():
    registry = build_application_component_registry()
    expected = {
        name
        for name, key in AGENT_KEYS.items()
        if issubclass(registry.resolve(key), LLMWorkerAgentBase)
    }
    pins = [
        pin
        for pin in agent_prompts.collect_worker_prompt_pins(expected)
        if pin.component_id != "worker.tool_call_instructions"
    ]
    assert len(expected) == len(pins) == 16
    assert {pin.component_id.split(":")[0] for pin in pins} == expected


@pytest.fixture(autouse=True)
def fresh_catalog():
    agent_prompts.get_agent_prompt_pin.cache_clear()
    agent_prompts.build_agent_prompt_registry.cache_clear()
    yield
    agent_prompts.get_agent_prompt_pin.cache_clear()
    agent_prompts.build_agent_prompt_registry.cache_clear()


def test_version_label_is_the_digest_prefix():
    for name in agent_prompts.AGENT_PROMPT_TEMPLATE_METADATA:
        pin = agent_prompts.get_agent_prompt_pin(name)
        assert (
            pin.version
            == pin.content_sha256[:12]
            == agent_prompts.get_agent_prompt_version(name)
        )


def test_digest_includes_transitive_template_helpers(monkeypatch):
    pin = agent_prompts.get_agent_prompt_pin("comparative_analysis")
    template = agent_prompts.build_agent_prompt_registry().get(pin.component_id)
    assert (
        inspect.getsource(base_prompts._format_schema)
        in json.loads(template.source).values()
    )
    assert hashlib.sha256(template.source.encode()).hexdigest() == pin.content_sha256

    def edited_schema(schema, indent=0):
        return "Edited schema instructions"

    monkeypatch.setattr(base_prompts, "_format_schema", edited_schema)
    agent_prompts.get_agent_prompt_pin.cache_clear()
    assert agent_prompts.get_agent_prompt_pin("comparative_analysis") != pin


@pytest.mark.parametrize("name", ["data_analysis", "financial_analysis"])
async def test_editing_a_prompt_changes_its_pin(name, monkeypatch, tmp_path):
    pin = agent_prompts.get_agent_prompt_pin(name)
    assert pin is not None
    worker = build_application_component_registry().resolve(AGENT_KEYS[name])()
    task = AgentTask("probe", name, {"query": "probe"})
    send = AsyncMock(return_value=("response", 0.9))
    monkeypatch.setattr(worker, "_generate_with_routing", send)
    await worker.execute(task)
    original_text = send.await_args.args[0]

    template_name = pin.component_id.split(":")[1]
    original = getattr(agent_prompts, template_name)
    source = inspect.getsource(original)
    path = tmp_path / "agent_prompts.py"
    path.write_text(
        source.replace("    return ", '    return "Edited instructions. " + ', 1)
    )
    edited_prompt = runpy.run_path(
        str(path), init_globals=vars(agent_prompts), run_name=original.__module__
    )[template_name]
    monkeypatch.setattr(agent_prompts, template_name, edited_prompt)
    agent_prompts.get_agent_prompt_pin.cache_clear()
    await worker.execute(task)
    edited_text = send.await_args.args[0]
    assert edited_text == "Edited instructions. " + original_text
    assert agent_prompts.get_agent_prompt_pin(name).content_sha256 != pin.content_sha256


async def test_execute_pins_the_worker_override(monkeypatch):
    worker = build_application_component_registry().resolve(
        AGENT_KEYS["data_analysis"]
    )()
    task = AgentTask("probe", "data_analysis", {"query": "probe"})
    original = agent_prompts.get_agent_prompt_pin("data_analysis")

    def override(self, query, task):
        return f"Override {query}"

    monkeypatch.setattr(type(worker), "_build_prompt", override)
    send = AsyncMock(return_value=("response", 0.9))
    monkeypatch.setattr(worker, "_generate_with_routing", send)
    await worker.execute(task)
    assert send.await_args.args[0].startswith("Override probe")
    agent_prompts.get_agent_prompt_pin.cache_clear()
    assert agent_prompts.get_agent_prompt_pin("data_analysis") != original


@pytest.mark.parametrize("name", ["methodology", "citation", "synthesis"])
async def test_unused_template_does_not_change_worker_pin(name, monkeypatch):
    worker = build_application_component_registry().resolve(AGENT_KEYS[name])()
    send = AsyncMock(return_value=CitationSchema())
    monkeypatch.setattr(worker, "_generate_structured_with_routing", send)

    async def render():
        if name == "citation":
            await worker._format_citations_with_gemini([], "APA")
            return send.await_args.args[0]
        return worker._build_prompt({})

    original_text = await render()
    original_pin = agent_prompts.get_agent_prompt_pin(name)

    def unused(*args):
        return "unused"

    monkeypatch.setattr(agent_prompts, original_pin.component_id.split(":")[1], unused)
    agent_prompts.get_agent_prompt_pin.cache_clear()
    assert await render() == original_text
    assert agent_prompts.get_agent_prompt_pin(name) == original_pin


@pytest.mark.parametrize("dependency", ["OPT_INDENT_2", "dumps"])
async def test_pin_tracks_attribute_used_by_worker(dependency, monkeypatch):
    worker = build_application_component_registry().resolve(AGENT_KEYS["citation"])()
    send = AsyncMock(return_value=CitationSchema())
    monkeypatch.setattr(worker, "_generate_structured_with_routing", send)
    sources = [{"title": "Probe"}]
    await worker._format_citations_with_gemini(sources, "APA")
    original_text = send.await_args.args[0]

    original_pin = agent_prompts.get_agent_prompt_pin("citation")

    def formatter(*args, **kwargs):
        return b"edited formatter"

    unrelated = agent_prompts.get_agent_prompt_pin("valuation")
    monkeypatch.setattr(
        agent_prompts.orjson,
        dependency,
        0 if dependency == "OPT_INDENT_2" else formatter,
    )
    agent_prompts.get_agent_prompt_pin.cache_clear()
    await worker._format_citations_with_gemini(sources, "APA")
    assert send.await_args.args[0] != original_text
    assert agent_prompts.get_agent_prompt_pin("citation") != original_pin
    assert agent_prompts.get_agent_prompt_pin("valuation") == unrelated


def test_pin_tracks_helper_defaults(monkeypatch):
    def helper(query, task, instruction="First"):
        return f"{instruction}: {query}"

    worker = build_application_component_registry().resolve(
        AGENT_KEYS["data_analysis"]
    )()
    monkeypatch.setattr(agent_prompts, "generate_data_analysis_agent_prompt", helper)
    task = AgentTask("probe", "data_analysis", {})
    original = agent_prompts.get_agent_prompt_pin("data_analysis")
    assert worker._build_prompt("probe", task) == "First: probe"
    helper.__defaults__ = ("Second",)
    agent_prompts.get_agent_prompt_pin.cache_clear()
    assert worker._build_prompt("probe", task) == "Second: probe"
    assert agent_prompts.get_agent_prompt_pin("data_analysis") != original


@pytest.mark.parametrize("name", ["data_analysis", "financial_analysis"])
def test_default_render_verifies_against_worker_catalog(name):
    task = AgentTask("probe", name, {})
    text, template = agent_prompts.render_agent_prompt_with_source(name, "probe", task)
    rendered = agent_prompts.bind_agent_prompt(
        name, text, secret_provider=NullSecretProvider(), template=template
    )
    verified = agent_prompts.build_prompt_identity_verifier().verify(rendered)
    worker = build_application_component_registry().resolve(AGENT_KEYS[name])()
    assert verified.text == worker._build_prompt("probe", task)


def test_registry_refuses_same_version_different_body():
    pin = agent_prompts.get_agent_prompt_pin("valuation")
    assert pin is not None
    registry = PromptRegistry()
    registry.register(agent_prompts.build_agent_prompt_registry().get(pin.component_id))
    with pytest.raises(ValueError, match="different body"):
        registry.register(
            PromptTemplate(
                prompt_id=pin.component_id, version=pin.version, source="edited"
            )
        )


def test_the_verifier_refuses_an_edited_prompt():
    pin = agent_prompts.get_agent_prompt_pin("data_analysis")
    assert pin is not None
    admitted = PinnedVersions(
        workflow_definition_id="w",
        workflow_definition_version="1",
        routing_policy_id="r",
        routing_policy_version="1",
        event_envelope_version="1",
        components=(pin,),
    )
    rendered = agent_prompts.bind_agent_prompt(
        "data_analysis",
        "edited",
        secret_provider=NullSecretProvider(),
        template=PromptTemplate(
            prompt_id=pin.component_id, version=pin.version, source="edited"
        ),
    )
    with pytest.raises(PromptBindingRefusedError, match="changed after admission"):
        agent_prompts.build_prompt_identity_verifier().verify(rendered, pinned=admitted)


def test_tool_call_instructions_are_pinned():
    digest = hashlib.sha256(TOOL_CALL_RESPONSE_INSTRUCTIONS.encode()).hexdigest()
    template = agent_prompts.build_agent_prompt_registry().get(
        "worker.tool_call_instructions"
    )
    worker_pins = agent_prompts.collect_worker_prompt_pins(
        iter(["valuation", "valuation"])
    )
    assert {pin.component_id for pin in worker_pins} == {
        "valuation:generate_valuation_agent_prompt",
        "verification:generate_verification_agent_prompt",
        "worker.tool_call_instructions",
    }
    assert len(worker_pins) == 3
    assert agent_prompts.collect_worker_prompt_pins([]) == ()
    assert template.source == TOOL_CALL_RESPONSE_INSTRUCTIONS
    assert template.version == digest[:12]
    pin = agent_prompts.get_tool_call_instructions_pin()
    assert (pin.component_id, pin.version, pin.content_sha256) == (
        template.prompt_id,
        template.version,
        digest,
    )


def test_editing_verification_instructions_only_changes_the_verifier_pin(monkeypatch):
    before = agent_prompts.collect_worker_prompt_pins(["drafting", "verification"])
    monkeypatch.setattr(
        agent_prompts, "VERIFICATION_INSTRUCTIONS", "Revised instructions"
    )
    agent_prompts.get_agent_prompt_pin.cache_clear()
    after = agent_prompts.collect_worker_prompt_pins(["drafting", "verification"])
    assert before[0] == after[0]
    assert before[1].content_sha256 != after[1].content_sha256


@pytest.mark.parametrize("name", ["methodology", "synthesis", "citation"])
async def test_pin_covers_the_structured_worker_template(name, monkeypatch):
    previous_pin = agent_prompts.get_agent_prompt_pin(name)

    def edited_template(*args):
        return "Edited structured instructions"

    monkeypatch.setattr(agent_prompts, f"build_{name}_worker_prompt", edited_template)
    agent_prompts.get_agent_prompt_pin.cache_clear()
    assert (
        agent_prompts.get_agent_prompt_pin(name).content_sha256
        != previous_pin.content_sha256
    )

    worker = build_application_component_registry().resolve(AGENT_KEYS[name])()
    if name == "citation":
        send = AsyncMock(return_value=CitationSchema())
        monkeypatch.setattr(worker, "_generate_structured_with_routing", send)
        await worker._format_citations_with_gemini([], "APA")
        assert send.await_args.args[0] == "Edited structured instructions"
    else:
        assert worker._build_prompt({}) == "Edited structured instructions"
