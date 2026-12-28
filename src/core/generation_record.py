"""Generation evidence retained in the terminal event of a research run."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from src.core.contracts.base import ContentSha256


class GenerationRecord(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, hide_input_in_errors=True
    )

    call_id: str
    attempt: int = 1
    seed: int | None
    strict: bool
    cache_bypass: bool
    temperature: float | None
    top_p: float | None
    reasoning_effort: str | None
    model_requested: str | None
    model_observed: str | None
    upstream_provider: str | None
    generation_id: str | None
    upstream_cache_hit: bool | None
    prompt_sha256: ContentSha256
    finish_reason: str | None


class GenerationObserver:
    def __init__(self) -> None:
        self._records: list[GenerationRecord] = []
        self._attempt = 1
        self._truncated = False

    def start_attempt(self, attempt: int) -> None:
        self._attempt = attempt

    def record(self, record: GenerationRecord) -> None:
        if len(self._records) >= 200:
            self._truncated = True
            return
        self._records.append(record.model_copy(update={"attempt": self._attempt}))

    def payload(self) -> dict[str, Any]:
        return {
            "attempt": self._attempt,
            "records": [r.model_dump(mode="json") for r in self._records],
            "truncated": self._truncated,
        }
