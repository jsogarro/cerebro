"""Offline evaluation dataset commands."""

from pathlib import Path

import click

from src.evals.datasets import DatasetManifest, ManifestError, verify_manifest


@click.group(name="evals")
def evals_group() -> None:
    """Work with local evaluations."""


@evals_group.group()
def dataset() -> None:
    """Inspect and verify dataset manifests."""


def _verified(path: Path) -> DatasetManifest:
    try:
        return verify_manifest(path)
    except ManifestError as exc:
        raise click.ClickException(str(exc)) from exc


@dataset.command()
@click.argument("manifest", type=click.Path(path_type=Path))
def verify(manifest: Path) -> None:
    """Verify file and case digests and split membership."""
    checked = _verified(manifest)
    click.echo(f"Verified {checked.name} ({len(checked.cases)} cases)")


@dataset.command()
@click.argument("manifest", type=click.Path(path_type=Path))
@click.pass_context
def show(ctx: click.Context, manifest: Path) -> None:
    """Show the verified manifest."""
    checked = _verified(manifest)
    click.echo(
        ctx.obj["formatter"].format_results(checked.model_dump(exclude_unset=True))
    )
