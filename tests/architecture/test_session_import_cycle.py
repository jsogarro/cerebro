"""``src.models.db.session`` is imported first by many entry points."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    ["src.models.db.session", "src.services.document_ingestion"],
)
def test_module_imports_cleanly_in_a_fresh_interpreter(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
