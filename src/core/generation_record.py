"""Generation evidence retained in the terminal event of a research run."""

from asyncio import CancelledError
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)
from structlog import get_logger

from src.core.contracts.base import ContentSha256

COMPLETE_REASONS = {"completed", "complete", "stop", "end_turn", "STOP"}
TRUNCATED_REASONS = {"length", "max_tokens", "MAX_TOKENS"}
FILTERED_REASONS = {
    "content_filter",
    "filtered",
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
}
_FINISH_REASONS = COMPLETE_REASONS | TRUNCATED_REASONS | FILTERED_REASONS
Identifier = Annotated[
    str, Field(max_length=255, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
]


def exported_finish_reason(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in _FINISH_REASONS else "unknown"


class ObserverFailureBoundary(AbstractContextManager["ObserverFailureBoundary"]):
    """Contain synchronous observer hooks without logging provider text or locals."""

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        if error_type is None or not issubclass(
            error_type, (Exception, CancelledError)
        ):
            return False
        get_logger().warning(
            "generation_observation_failed", error_type=error_type.__name__
        )
        return True


class GenerationRecord(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, hide_input_in_errors=True
    )

    call_id: Identifier
    attempt: int = Field(default=1, ge=1, lt=2**31)
    seed: Annotated[int, Field(ge=0, lt=2**31)] | None
    strict: bool
    cache_bypass: bool
    temperature: Annotated[float, Field(ge=0, le=2)] | None
    top_p: Annotated[float, Field(gt=0, le=1)] | None
    reasoning_effort: Annotated[str, Field(pattern="^(low|medium|high)$")] | None
    model_requested: Identifier | None
    model_observed: Identifier | None
    upstream_provider: Identifier | None
    generation_id: (
        Annotated[str, Field(pattern=r"^gen-[0-9]{1,10}(?:-[A-Za-z0-9]{12,32})?$")]
        | None
    )
    upstream_cache_hit: bool | None
    prompt_sha256: ContentSha256
    finish_reason: Annotated[Identifier | None, AfterValidator(exported_finish_reason)]

    @field_validator(
        "seed",
        "temperature",
        "top_p",
        "reasoning_effort",
        "model_requested",
        "model_observed",
        "upstream_provider",
        "generation_id",
        "upstream_cache_hit",
        "finish_reason",
        mode="wrap",
    )
    @classmethod
    def null_if_invalid(cls, value: Any, validate: ValidatorFunctionWrapHandler) -> Any:
        try:
            return validate(value)
        except ValidationError:
            return None


class GenerationObserver:
    def __init__(self) -> None:
        self._records: list[GenerationRecord] = []
        self.attempt = 1
        self._truncated = False

    def start_attempt(self, attempt: int) -> None:
        self.attempt = attempt

    def record(self, record: GenerationRecord) -> None:
        if len(self._records) >= 200:
            self._truncated = True
            return
        if "attempt" not in record.model_fields_set:
            record = record.model_copy(update={"attempt": self.attempt})
        self._records.append(record)

    def payload(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "records": [r.model_dump(mode="json") for r in self._records],
            "truncated": self._truncated,
        }
