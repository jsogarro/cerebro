import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from src.cli.main import cli

GOLDEN = Path(__file__).resolve().parents[3] / "datasets/golden"


def test_verify_golden_manifest() -> None:
    result = CliRunner().invoke(
        cli, ["evals", "dataset", "verify", str(GOLDEN / "manifest.json")]
    )
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["verify", "show"])
def test_verify_corrupt_dataset(tmp_path: Path, command: str) -> None:
    shutil.copytree(GOLDEN, tmp_path, dirs_exist_ok=True)
    with (tmp_path / "cases.json").open("ab") as stream:
        stream.write(b" ")
    result = CliRunner().invoke(
        cli, ["evals", "dataset", command, str(tmp_path / "manifest.json")]
    )
    assert result.exit_code == 1
    assert "I1" in result.output


def test_show_manifest_as_json() -> None:
    result = CliRunner().invoke(
        cli,
        ["--format", "json", "evals", "dataset", "show", str(GOLDEN / "manifest.json")],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == json.loads(
        (GOLDEN / "manifest.json").read_text()
    )
