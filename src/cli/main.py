"""
Main CLI entry point for Research Platform.
"""

from typing import Any

import click
from click.core import Context
from click.exceptions import Exit
from rich.console import Console

from src.cli import __version__
from src.cli.commands.agents import agents_group
from src.cli.commands.authority import authority_group
from src.cli.commands.evals import evals_group
from src.cli.commands.library import library_group
from src.cli.commands.projects import projects_group
from src.cli.commands.runs import runs_group
from src.cli.commands.tokens import tokens_group
from src.cli.config import config
from src.cli.formatters import OutputFormatter


@click.group()
@click.version_option(version=__version__, prog_name="research-cli")
@click.option(
    "--api-url",
    envvar="RESEARCH_API_URL",
    help="API base URL",
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["table", "json", "yaml", "csv"]),
    default=None,
    help="Output format",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose output",
)
@click.option(
    "--no-color",
    is_flag=True,
    help="Disable colored output",
)
@click.pass_context
def cli(
    ctx: Context,
    api_url: str | None,
    output_format: str | None,
    verbose: bool,
    no_color: bool,
) -> None:
    """Research Platform CLI - Manage research projects from the command line."""
    if api_url:
        config.api_url = api_url

    effective_format = output_format or config.output_format

    if verbose:
        config.verbose = True

    if no_color:
        config.color = False

    formatter = OutputFormatter(
        format_type=effective_format,
        color=config.color,
    )

    # Store in context for subcommands
    ctx.ensure_object(dict)
    ctx.obj["config"] = config
    ctx.obj["formatter"] = formatter
    ctx.obj["verbose"] = config.verbose
    ctx.obj["console"] = Console(no_color=no_color)


def _display_config_value(key: str, value: Any) -> Any:
    if key == "auth_token" and isinstance(value, str) and value:
        if len(value) <= 4:
            return "***"
        return f"***{value[-4:]}"
    return value


def _is_public_config_key(cli_config: Any, key: str) -> bool:
    field = type(cli_config).model_fields.get(key)
    return field is not None and not field.exclude and key != "api_key_configured"


@cli.command(name="config")
@click.argument("action", type=click.Choice(["show", "set", "save"]))
@click.argument("key", required=False)
@click.argument("value", required=False)
@click.pass_context
def config_command(
    ctx: Context, action: str, key: str | None, value: str | None
) -> None:
    """Manage CLI configuration."""
    cli_config = ctx.obj["config"]

    if action == "show":
        # Show configuration
        if key:
            # Show specific key
            if _is_public_config_key(cli_config, key):
                shown = _display_config_value(key, getattr(cli_config, key))
                click.echo(f"{key}: {shown}")
            else:
                click.echo(f"Unknown configuration key: {key}")
        else:
            # Show all configuration
            click.echo("Current Configuration:")
            for field_name, field_value in cli_config.model_dump().items():
                if field_value is not None:
                    shown = _display_config_value(field_name, field_value)
                    click.echo(f"  {field_name}: {shown}")

    elif action == "set":
        if not key or not value:
            click.echo("Usage: research-cli config set <key> <value>")
            raise Exit(1)

        if key == "api_key":
            click.echo(
                "RESEARCH_API_KEY / api_key is no longer supported; set auth_token (RESEARCH_AUTH_TOKEN) instead."
            )
            raise Exit(1)

        if not _is_public_config_key(cli_config, key):
            click.echo(f"Unknown configuration key: {key}")
            raise Exit(1)

        try:
            value_to_set: Any
            if key in ["verbose", "color"]:
                value_to_set = value.lower() in ["true", "1", "yes"]
            elif key in ["api_timeout", "max_retries"]:
                value_to_set = int(value)
                if key == "max_retries" and value_to_set < 0:
                    raise ValueError("max_retries must be >= 0")
            else:
                value_to_set = value

            setattr(cli_config, key, value_to_set)
            click.echo(f"Set {key} = {_display_config_value(key, value_to_set)}")
        except Exception as e:
            click.echo(f"Error setting configuration: {e}")
            raise Exit(1) from e

    elif action == "save":
        try:
            cli_config.save_to_file()
            click.echo("Configuration saved to ~/.research-cli.env")
        except Exception as e:
            click.echo(f"Error saving configuration: {e}")
            raise Exit(1) from e


@cli.command(name="health")
@click.pass_context
def health_check(ctx: Context) -> None:
    """Check API health status."""
    import asyncio

    from src.cli.client import APIError, ResearchAPIClient
    from src.cli.formatters import print_error, print_success

    verbose = ctx.obj["verbose"]

    async def _check_health() -> None:
        async with ResearchAPIClient(verbose=verbose) as client:
            try:
                health = await client.health_check()
                print_success(f"API is healthy: {health['status']}")

                ready = await client.readiness_check()
                print_success(f"API is ready: {ready['status']}")

                if verbose:
                    click.echo("\nService checks:")
                    for service, status in ready.get("checks", {}).items():
                        symbol = "✓" if status == "ok" else "✗"
                        click.echo(f"  {symbol} {service}: {status}")

            except APIError as e:
                print_error(f"API health check failed: {e.detail}")
                raise Exit(1) from e
            except Exception as e:
                print_error(f"Failed to connect to API: {e}")
                raise Exit(1) from e

    asyncio.run(_check_health())


cli.add_command(agents_group)
cli.add_command(authority_group)
cli.add_command(evals_group)
cli.add_command(library_group)
cli.add_command(projects_group)
cli.add_command(runs_group)
cli.add_command(tokens_group)


# Shell completion
@cli.command(name="completion")
@click.argument("shell", type=click.Choice(["bash", "zsh", "fish"]))
def show_completion(shell: str) -> None:
    """Show shell completion script."""
    if shell == "bash":
        click.echo(
            """
# Add this to your ~/.bashrc or ~/.bash_profile:
eval "$(_RESEARCH_CLI_COMPLETE=bash_source research-cli)"
        """
        )
    elif shell == "zsh":
        click.echo(
            """
# Add this to your ~/.zshrc:
eval "$(_RESEARCH_CLI_COMPLETE=zsh_source research-cli)"
        """
        )
    elif shell == "fish":
        click.echo(
            """
# Add this to your ~/.config/fish/config.fish:
eval (env _RESEARCH_CLI_COMPLETE=fish_source research-cli)
        """
        )


if __name__ == "__main__":
    cli()
