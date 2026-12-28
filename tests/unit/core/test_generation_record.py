import json

import pytest

from src.core.generation_record import GenerationObserver, GenerationRecord


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("seed", 2**31),
        ("seed", True),
        ("temperature", float("nan")),
        ("top_p", 1.1),
        ("reasoning_effort", "private prompt"),
        ("model_requested", "a" * 300),
        ("generation_id_sha256", "gen-42"),
        ("generation_id_sha256", "g" * 64),
        ("finish_reason", "private prompt"),
        ("upstream_cache_hit", 1),
    ],
)
def test_malformed_optional_field_is_null(record, key, invalid):
    fields = record.model_dump()
    fields[key] = invalid
    record = GenerationRecord.model_validate(fields)
    assert record.model_dump()[key] is None
    assert record.call_id == "first"


@pytest.fixture
def record():
    return GenerationRecord(
        call_id="first",
        seed=7,
        strict=True,
        cache_bypass=True,
        temperature=None,
        top_p=None,
        reasoning_effort="low",
        model_requested="requested",
        model_observed=None,
        upstream_provider=None,
        generation_id_sha256=None,
        upstream_cache_hit=None,
        prompt_sha256="a" * 64,
        finish_reason="stop",
    )


def test_payload_round_trips_and_stamps_workflow_attempts(record):
    observer = GenerationObserver()
    observer.record(record)
    observer.start_attempt(2)
    observer.record(record.model_copy(update={"call_id": "second"}))
    payload = json.loads(json.dumps(observer.payload()))
    assert payload == {
        "attempt": 2,
        "records": [
            record.model_dump(),
            dict(record.model_dump(), attempt=2, call_id="second"),
        ],
        "truncated": False,
    }
    assert GenerationRecord.model_validate(payload["records"][0]) == record

    for i in range(2, 200):
        observer.record(record.model_copy(update={"call_id": str(i)}))
    full = observer.payload()
    assert len(full["records"]) == 200
    assert not full["truncated"]
    observer.record(record.model_copy(update={"call_id": "overflow"}))
    assert observer.payload() == dict(full, truncated=True)
