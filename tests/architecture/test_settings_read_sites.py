"""Every setting declared in ``src/core/config.py`` must be read somewhere.

A declared-but-unread setting is worse than a missing one when it looks like an
operational control: ``MASR_ENABLED``, ``TALKHIER_ENABLED`` and
``MEMORY_SYSTEM_ENABLED`` appear in the production env example, so an operator
would reasonably reach for one during an incident, and it would do nothing.

A setting counts as read when its name appears in ``src/`` outside
``config.py``, or when it feeds a top-level section of ``get_ai_brain_config()``
that some caller actually indexes (``get_ai_brain_config()["providers"]``).
Sections nobody indexes do not count: assembling a value into a dictionary that
is never consulted is not a read.

It is a **ratchet**: ``KNOWN_UNREAD`` may only shrink. Wire a setting or delete
it, then delete its line here.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
CONFIG = SRC / "core" / "config.py"
AGGREGATE = "get_ai_brain_config"

KNOWN_UNREAD: frozenset[str] = frozenset()


def _declared_settings(tree: ast.Module) -> set[str]:
    settings_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Settings"
    )
    return {
        node.target.id
        for node in settings_class.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id.isupper()
    }


def _aggregate_sections(tree: ast.Module) -> dict[str, set[str]]:
    """Map each top-level key of ``get_ai_brain_config()`` to the settings in it."""
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == AGGREGATE
    )
    returned = next(
        node.value for node in ast.walk(method) if isinstance(node, ast.Return)
    )
    assert isinstance(returned, ast.Dict)
    return {
        key.value: {
            node.attr
            for node in ast.walk(value)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        }
        for key, value in zip(returned.keys, returned.values, strict=True)
        if isinstance(key, ast.Constant)
    }


def unread_settings() -> set[str]:
    tree = ast.parse(CONFIG.read_text())
    others = "\n".join(path.read_text() for path in SRC.rglob("*.py") if path != CONFIG)
    read = _declared_settings(tree) & set(re.findall(r"\b[A-Z][A-Z0-9_]*\b", others))
    for section, names in _aggregate_sections(tree).items():
        if re.search(rf"{AGGREGATE}\(\)\[[\"']{section}[\"']\]", others):
            read |= names
    return _declared_settings(tree) - read


def test_no_new_unread_settings() -> None:
    new = sorted(unread_settings() - KNOWN_UNREAD)
    assert not new, (
        f"{len(new)} setting(s) in src/core/config.py have no read site: {new}. "
        "Read them where they take effect or delete them. (Baseline: "
        f"{len(KNOWN_UNREAD)} known unread settings.)"
    )


def test_unread_baseline_only_shrinks() -> None:
    stale = sorted(KNOWN_UNREAD - unread_settings())
    assert not stale, (
        f"{len(stale)} baseline entr(ies) are now read or deleted: {stale}. "
        "Remove them from KNOWN_UNREAD so the ratchet keeps its ground."
    )
