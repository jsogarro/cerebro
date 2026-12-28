import json

from src.core.generation_record import GenerationObserver, GenerationRecord


def test_payload_round_trips_and_stamps_workflow_attempts():
    observer = GenerationObserver()
    record = GenerationRecord(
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
        generation_id=None,
        upstream_cache_hit=None,
        prompt_sha256="a" * 64,
        finish_reason="stop",
    )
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
