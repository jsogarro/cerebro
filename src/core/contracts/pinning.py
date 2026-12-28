"""Version pins captured when a run is admitted.

A run's observable semantics depend on more than its workflow definition and
routing policy: prompts, evaluators, artifact schemas, and policies all evolve
independently. Persisting the exact versions a run was admitted under lets a
run that outlives a deployment be replayed, resumed, and audited against the
components it actually used rather than whatever is current.
"""

from enum import StrEnum
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import Field, ValidationInfo, field_validator, model_validator

from .base import ContentSha256, ContractId, ContractModel, Version, canonical_sha256


class PinnedComponentKind(StrEnum):
    """The component families whose versions a run pins individually."""

    PROMPT = "prompt"
    EVALUATOR = "evaluator"
    ARTIFACT_SCHEMA = "artifact_schema"
    POLICY = "policy"
    TOOL = "tool"
    MODEL = "model"


class PinnedCoreKind(StrEnum):
    """The top-level pins every snapshot carries outside its component list."""

    WORKFLOW_DEFINITION = "workflow_definition"
    ROUTING_POLICY = "routing_policy"
    EVENT_ENVELOPE = "event_envelope"


JoinedVersions = Annotated[str, Field(pattern=r"^[\s\S]{1,100}(?:,[\s\S]{1,100})+$")]


class PinnedComponentVersion(ContractModel):
    """One component identity pinned to the version a run was admitted with.

    ``content_sha256`` is what makes the pin *verifiable*. A declared version is
    a hand-maintained assertion: editing a prompt body leaves its version string
    untouched, so a version alone cannot detect that an admitted run is now
    executing different content. The digest can. It is optional because not
    every component family has content to hash, and a pin without one is honest
    about being unverifiable rather than pretending otherwise.
    """

    kind: PinnedComponentKind
    component_id: ContractId
    version: Version | JoinedVersions
    content_sha256: ContentSha256 | None = None

    @field_validator("version")
    @classmethod
    def validate_grouped_version(cls, version: str, info: ValidationInfo) -> str:
        if (
            len(version) > 100
            and info.data.get("kind") != PinnedComponentKind.EVALUATOR
        ):
            raise ValueError("Only evaluator pins can group registered versions")
        return version


ChangeKind = Literal["added", "removed", "version", "content"]


class _PinValue(NamedTuple):
    version: Version
    content_sha256: ContentSha256 | None = None


class ComponentChange(ContractModel):
    """One component that differs between two pinned run configurations."""

    kind: PinnedComponentKind | PinnedCoreKind
    component_id: ContractId
    change: ChangeKind


class PinnedVersions(ContractModel):
    """The complete version pin recorded on a run's configuration snapshot.

    ``workflow_definition`` and ``routing_policy`` are pinned on the run record
    itself as well; they are repeated here so a snapshot is self-describing and
    can be validated without joining back to the run.
    """

    workflow_definition_id: ContractId
    workflow_definition_version: Version
    routing_policy_id: ContractId
    routing_policy_version: Version
    event_envelope_version: Version
    components: tuple[PinnedComponentVersion, ...] = ()

    @model_validator(mode="after")
    def validate_components(self) -> Self:
        identities = [
            (component.kind, component.component_id) for component in self.components
        ]
        if len(identities) != len(set(identities)):
            raise ValueError("A component may be pinned to only one version")
        return self

    def version_of(
        self, kind: PinnedComponentKind, component_id: str
    ) -> Version | None:
        """Return the pinned version for one component, or None if unpinned."""

        for component in self.components:
            if component.kind is kind and component.component_id == component_id:
                return component.version
        return None

    def content_hash_of(
        self, kind: PinnedComponentKind, component_id: str
    ) -> ContentSha256 | None:
        """Return the pinned content digest for one component, if it has one.

        A caller compares this against the digest of the content it is about to
        execute. A mismatch means the component changed after the run was
        admitted; ``None`` means the pin was recorded without a digest and the
        comparison cannot be made.
        """

        for component in self.components:
            if component.kind is kind and component.component_id == component_id:
                return component.content_sha256
        return None

    def versions_for(self, kind: PinnedComponentKind) -> dict[str, Version]:
        """Return every pinned ``component_id -> version`` for one kind."""

        return {
            component.component_id: component.version
            for component in self.components
            if component.kind is kind
        }

    def pins_sha256(self) -> ContentSha256:
        """Return the run-level identity of everything this snapshot pins.

        Unlike the snapshot's ``content_sha256`` it ignores run-specific fields
        such as the run id, and it does not depend on component order, so two
        runs admitted under identical pins share one digest.
        """

        payload = self.model_dump(mode="json")
        payload["components"] = sorted(
            payload["components"], key=lambda item: (item["kind"], item["component_id"])
        )
        return canonical_sha256(payload)

    def _pins_by_identity(
        self,
    ) -> dict[tuple[PinnedComponentKind | PinnedCoreKind, ContractId], _PinValue]:
        workflow_key = (PinnedCoreKind.WORKFLOW_DEFINITION, self.workflow_definition_id)
        pins: dict[tuple[PinnedCoreKind | PinnedComponentKind, str], _PinValue] = {
            workflow_key: _PinValue(self.workflow_definition_version),
            (PinnedCoreKind.ROUTING_POLICY, self.routing_policy_id): _PinValue(
                self.routing_policy_version
            ),
            (PinnedCoreKind.EVENT_ENVELOPE, "event_envelope"): _PinValue(
                self.event_envelope_version
            ),
        }
        for pin in self.components:
            pins[pin.kind, pin.component_id] = _PinValue(
                pin.version, pin.content_sha256
            )
        return pins

    def diff(self, other: Self) -> tuple[ComponentChange, ...]:
        """Report one change per pin identity, with content taking precedence over version."""

        baseline = self._pins_by_identity()
        current = other._pins_by_identity()
        changes: list[ComponentChange] = []
        for key in sorted(baseline.keys() | current.keys()):
            before, after = baseline.get(key), current.get(key)
            change: ChangeKind
            if before is None:
                change = "added"
            elif after is None:
                change = "removed"
            elif before.content_sha256 != after.content_sha256:
                change = "content"
            elif before.version != after.version:
                change = "version"
            else:
                continue
            changes.append(
                ComponentChange(kind=key[0], component_id=key[1], change=change)
            )
        return tuple(changes)
