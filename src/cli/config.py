"""
Configuration management for Research Platform CLI.
"""

import os
import secrets
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

API_KEY_DEPRECATION_ERROR = (
    "RESEARCH_API_KEY is no longer supported; the API accepts bearer "
    "tokens only. Set RESEARCH_AUTH_TOKEN instead."
)


class CLIConfig(BaseModel):
    """CLI configuration model."""

    api_url: str = Field(
        default="http://localhost:8000",
        description="Base URL of the Research Platform API",
    )
    api_timeout: int = Field(
        default=30,
        description="API request timeout in seconds",
    )
    output_format: str = Field(
        default="table",
        description="Default output format (table, json, yaml)",
    )
    verbose: bool = Field(
        default=False,
        description="Enable verbose output",
    )
    color: bool = Field(
        default=True,
        description="Enable colored output",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of retries for failed requests",
    )

    # Authentication
    auth_token: str | None = Field(
        default=None,
        description="JWT authentication token",
    )
    api_key_configured: bool = Field(
        default=False,
        exclude=True,
        description="Whether deprecated RESEARCH_API_KEY was detected in environment",
    )

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        valid_formats = ["table", "json", "yaml", "csv"]
        if v not in valid_formats:
            raise ValueError(f"Invalid output format. Must be one of: {valid_formats}")
        return v

    @field_validator("api_url")
    @classmethod
    def validate_api_url(cls, v: str) -> str:
        """Validate and normalize API URL."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("API URL must start with http:// or https://")
        # Remove trailing slash
        return v.rstrip("/")

    @classmethod
    def from_env(cls) -> "CLIConfig":
        """Load configuration from environment variables."""
        env_file = Path.home() / ".research-cli.env"
        if env_file.exists():
            load_dotenv(env_file)
        else:
            # Try loading from current directory
            load_dotenv(".env.cli")

        config_dict: dict[str, Any] = {}

        if api_url := os.getenv("RESEARCH_API_URL"):
            config_dict["api_url"] = api_url

        if api_timeout := os.getenv("RESEARCH_API_TIMEOUT"):
            config_dict["api_timeout"] = int(api_timeout)

        if output_format := os.getenv("RESEARCH_OUTPUT_FORMAT"):
            config_dict["output_format"] = output_format

        if verbose := os.getenv("RESEARCH_VERBOSE"):
            config_dict["verbose"] = verbose.lower() in ("true", "1", "yes")

        if color := os.getenv("RESEARCH_COLOR"):
            config_dict["color"] = color.lower() in ("true", "1", "yes")

        if max_retries := os.getenv("RESEARCH_MAX_RETRIES"):
            config_dict["max_retries"] = int(max_retries)

        if auth_token := os.getenv("RESEARCH_AUTH_TOKEN"):
            config_dict["auth_token"] = auth_token

        if os.getenv("RESEARCH_API_KEY"):
            config_dict["api_key_configured"] = True

        return cls(**config_dict)

    def save_to_file(self, path: Path | None = None) -> None:
        """Save configuration to file with owner-only (0600) permissions.

        The 0600 permission guarantee applies on POSIX platforms (macOS/Linux).
        """
        if path is None:
            path = Path.home() / ".research-cli.env"

        target = Path(path)
        if target.is_symlink():
            raise ValueError(
                f"Refusing to save configuration to symlink destination: {target}"
            )
        tmp_path = target.parent / f".{target.name}.{secrets.token_hex(8)}.tmp"
        fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write("# Research Platform CLI Configuration\n")
                f.write(f"RESEARCH_API_URL={self.api_url}\n")
                f.write(f"RESEARCH_API_TIMEOUT={self.api_timeout}\n")
                f.write(f"RESEARCH_OUTPUT_FORMAT={self.output_format}\n")
                f.write(f"RESEARCH_VERBOSE={str(self.verbose).lower()}\n")
                f.write(f"RESEARCH_COLOR={str(self.color).lower()}\n")
                f.write(f"RESEARCH_MAX_RETRIES={self.max_retries}\n")

                if self.auth_token:
                    f.write(f"RESEARCH_AUTH_TOKEN={self.auth_token}\n")
            tmp_path.replace(target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


# Global configuration instance
config = CLIConfig.from_env()
