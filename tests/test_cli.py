"""
Tests for Research Platform CLI.
"""

import csv
import io
import json
import os
import stat
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import httpx
import pytest
import yaml
from click.testing import CliRunner

from src.cli.client import APIError, ResearchAPIClient
from src.cli.config import CLIConfig
from src.cli.main import cli
from src.models.research_project import (
    ResearchProgress,
    ResearchProject,
    ResearchStatus,
)


@pytest.fixture
def runner():
    """Create CLI test runner."""
    return CliRunner()


@pytest.fixture
def mock_config():
    """Create mock configuration."""
    return CLIConfig(
        api_url="http://test-api.local",
        output_format="json",
        verbose=False,
        color=False,
    )


@pytest.fixture
def sample_project():
    """Create sample project."""
    return ResearchProject(
        id=UUID("550e8400-e29b-41d4-a716-446655440000"),
        title="Test Research Project",
        query={
            "text": "Test query",
            "domains": ["AI", "Ethics"],
            "depth_level": "comprehensive",
        },
        user_id="test-user",
        status=ResearchStatus.IN_PROGRESS,
    )


@pytest.fixture
def sample_progress():
    """Create sample progress."""
    return ResearchProgress(
        project_id=UUID("550e8400-e29b-41d4-a716-446655440000"),
        total_tasks=10,
        completed_tasks=5,
        in_progress_tasks=2,
        pending_tasks=3,
        failed_tasks=0,
        progress_percentage=50.0,
    )


class TestCLICommands:
    """Test CLI commands."""

    def test_cli_version(self, runner):
        """Test version command."""
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_cli_help(self, runner):
        """Test help command."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Research Platform CLI" in result.output

    @patch("src.cli.client.ResearchAPIClient")
    def test_health_command(self, mock_client_class, runner):
        """Test health check command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.health_check.return_value = {"status": "healthy"}
        mock_client.readiness_check.return_value = {
            "status": "ready",
            "checks": {"database": "ok", "redis": "ok"},
        }
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ["health"])
        assert result.exit_code == 0
        assert "API is healthy" in result.output
        assert "API is ready" in result.output

    def test_config_show(self, runner):
        """Test config show command."""
        result = runner.invoke(cli, ["config", "show"])
        assert result.exit_code == 0
        assert "Current Configuration" in result.output

    def test_config_set(self, runner):
        """Test config set command."""
        result = runner.invoke(
            cli, ["config", "set", "api_url", "http://new-api.local"]
        )
        assert result.exit_code == 0
        assert "Set api_url = http://new-api.local" in result.output

    def test_config_show_hides_internal_api_key_flag(self, runner) -> None:
        result = runner.invoke(cli, ["config", "show", "api_key_configured"])
        assert result.exit_code == 0
        assert "Unknown configuration key: api_key_configured" in result.output

    def test_config_show_and_set_mask_auth_token(self, runner, monkeypatch) -> None:
        token = "secret-bearer-token-9876"
        fresh_config = CLIConfig(auth_token=token)
        monkeypatch.setattr("src.cli.main.config", fresh_config)

        show_all = runner.invoke(cli, ["config", "show"])
        assert show_all.exit_code == 0, show_all.output
        assert token not in show_all.output
        assert "auth_token: ***9876" in show_all.output

        show_key = runner.invoke(cli, ["config", "show", "auth_token"])
        assert show_key.exit_code == 0, show_key.output
        assert token not in show_key.output
        assert show_key.output.strip() == "auth_token: ***9876"

        new_token = "rotated-secret-value-4321"
        set_res = runner.invoke(cli, ["config", "set", "auth_token", new_token])
        assert set_res.exit_code == 0, set_res.output
        assert new_token not in set_res.output
        assert "Set auth_token = ***4321" in set_res.output
        assert fresh_config.auth_token == new_token

        short_token = "abcd"
        set_short = runner.invoke(cli, ["config", "set", "auth_token", short_token])
        assert set_short.exit_code == 0, set_short.output
        assert short_token not in set_short.output
        assert "Set auth_token = ***" in set_short.output
        assert fresh_config.auth_token == short_token

    @pytest.mark.parametrize("key", ["__dict__", "model_dump", "save_to_file"])
    def test_config_show_rejects_non_field_attributes(
        self, runner, monkeypatch, key: str
    ) -> None:
        token = "secret-bearer-token-9876"
        fresh_config = CLIConfig(auth_token=token)
        monkeypatch.setattr("src.cli.main.config", fresh_config)

        result = runner.invoke(cli, ["config", "show", key])
        assert result.exit_code == 0, result.output
        assert token not in result.output
        assert f"Unknown configuration key: {key}" in result.output

    @pytest.mark.parametrize("key", ["save_to_file", "model_dump", "__dict__"])
    def test_config_set_rejects_non_field_attributes(
        self, runner, monkeypatch, key: str
    ) -> None:
        fresh_config = CLIConfig(auth_token="secret-bearer-token-9876")
        monkeypatch.setattr("src.cli.main.config", fresh_config)

        result = runner.invoke(cli, ["config", "set", key, "tampered"])
        assert result.exit_code != 0
        assert f"Unknown configuration key: {key}" in result.output
        assert callable(fresh_config.save_to_file)
        assert callable(fresh_config.model_dump)


class TestProjectCommands:
    """Test project-related commands."""

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_create_project(self, mock_client_class, runner, sample_project):
        """Test create project command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.create_project.return_value = sample_project
        mock_client_class.return_value = mock_client

        result = runner.invoke(
            cli,
            [
                "--format",
                "json",
                "projects",
                "create",
                "--title",
                "Test Project",
                "--query",
                "Test query",
                "--domains",
                "AI,Ethics",
            ],
        )

        assert result.exit_code == 0
        assert "Created project" in result.output

        # Verify API call
        mock_client.create_project.assert_called_once()

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_get_project(self, mock_client_class, runner, sample_project):
        """Test get project command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.get_project.return_value = sample_project
        mock_client_class.return_value = mock_client

        project_id = "550e8400-e29b-41d4-a716-446655440000"
        result = runner.invoke(
            cli,
            [
                "--format",
                "json",
                "projects",
                "get",
                project_id,
            ],
        )

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["id"] == project_id

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_list_projects(self, mock_client_class, runner, sample_project):
        """Test list projects command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.list_projects.return_value = [sample_project]
        mock_client_class.return_value = mock_client

        result = runner.invoke(
            cli,
            [
                "--format",
                "json",
                "projects",
                "list",
            ],
        )

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert len(data) == 1
        assert data[0]["title"] == "Test Research Project"

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_get_progress(self, mock_client_class, runner, sample_progress):
        """Test get progress command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.get_project_progress.return_value = sample_progress
        mock_client_class.return_value = mock_client

        project_id = "550e8400-e29b-41d4-a716-446655440000"
        result = runner.invoke(
            cli,
            [
                "--format",
                "json",
                "projects",
                "progress",
                project_id,
            ],
        )

        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["progress_percentage"] == 50.0

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_cancel_project(self, mock_client_class, runner):
        """Test cancel project command."""
        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.cancel_project.return_value = None
        mock_client_class.return_value = mock_client

        project_id = "550e8400-e29b-41d4-a716-446655440000"
        result = runner.invoke(
            cli,
            [
                "projects",
                "cancel",
                project_id,
                "--force",
            ],
        )

        assert result.exit_code == 0
        assert "cancelled" in result.output

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_create_project_from_file(
        self, mock_client_class, runner, sample_project, tmp_path
    ):
        """Test creating projects from file."""
        test_file = tmp_path / "test_projects.yaml"
        test_data = [
            {
                "title": "Test Project",
                "query_text": "Test query",
                "domains": ["AI", "Ethics"],
                "user_id": "test-user",
            }
        ]

        with open(test_file, "w") as f:
            yaml.dump(test_data, f)

        # Setup mock
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.create_project.return_value = sample_project
        mock_client_class.return_value = mock_client

        result = runner.invoke(
            cli,
            [
                "projects",
                "create",
                "--file",
                str(test_file),
            ],
        )

        assert result.exit_code == 0
        assert "Creating 1 project(s)" in result.output
        assert "Summary: 1 created, 0 failed" in result.output

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_create_from_file_counts_api_failures(
        self, mock_client_class, runner, tmp_path
    ):
        test_file = tmp_path / "projects.yaml"
        test_file.write_text(
            yaml.dump([{"title": "T", "query_text": "q", "domains": ["AI"]}])
        )
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.create_project.side_effect = APIError(500, "boom")
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ["projects", "create", "--file", str(test_file)])

        assert "Summary: 0 created, 1 failed" in result.output

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_create_from_file_unexpected_error_aborts_batch(
        self, mock_client_class, runner, tmp_path
    ):
        test_file = tmp_path / "projects.yaml"
        test_file.write_text(
            yaml.dump([{"title": "T", "query_text": "q", "domains": ["AI"]}])
        )
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.create_project.side_effect = RuntimeError("bug")
        mock_client_class.return_value = mock_client

        result = runner.invoke(cli, ["projects", "create", "--file", str(test_file)])

        assert "Summary" not in result.output
        assert result.exit_code != 0


class TestCLIConfig:
    """Test CLI configuration."""

    def test_config_from_env(self, monkeypatch):
        """Test loading config from environment."""
        monkeypatch.setenv("RESEARCH_API_URL", "http://env-api.local")
        monkeypatch.setenv("RESEARCH_OUTPUT_FORMAT", "json")
        monkeypatch.setenv("RESEARCH_VERBOSE", "true")

        config = CLIConfig.from_env()

        assert config.api_url == "http://env-api.local"
        assert config.output_format == "json"
        assert config.verbose is True

    def test_config_save_to_file(self, tmp_path):
        """Test saving config to file."""
        config = CLIConfig(
            api_url="http://test-api.local",
            output_format="yaml",
        )

        config_file = tmp_path / "test_config.env"
        config.save_to_file(config_file)

        assert config_file.exists()
        content = config_file.read_text()
        assert "RESEARCH_API_URL=http://test-api.local" in content
        assert "RESEARCH_OUTPUT_FORMAT=yaml" in content

    def test_config_save_sets_0600_mode_on_new_file(self, tmp_path):
        """New config files containing bearer tokens must be owner-only (0600)."""
        cfg = CLIConfig(
            api_url="http://test-api.local",
            auth_token="secret-bearer-token",
        )
        config_file = tmp_path / ".research-cli.env"

        old_umask = os.umask(0o022)
        try:
            cfg.save_to_file(config_file)
        finally:
            os.umask(old_umask)

        mode = stat.S_IMODE(config_file.stat().st_mode)
        assert mode == 0o600
        assert "RESEARCH_AUTH_TOKEN=secret-bearer-token\n" in config_file.read_text()

    def test_config_save_tightens_preexisting_permissive_file_to_0600(self, tmp_path):
        """Overwriting a pre-existing 0666 config file must replace it with mode 0600."""
        cfg = CLIConfig(
            api_url="http://test-api.local",
            auth_token="secret-bearer-token",
        )
        config_file = tmp_path / ".research-cli.env"
        config_file.write_text("RESEARCH_API_URL=http://old.local\n")
        config_file.chmod(0o666)
        assert stat.S_IMODE(config_file.stat().st_mode) == 0o666

        old_umask = os.umask(0o022)
        try:
            cfg.save_to_file(config_file)
        finally:
            os.umask(old_umask)

        mode = stat.S_IMODE(config_file.stat().st_mode)
        assert mode == 0o600
        assert "RESEARCH_AUTH_TOKEN=secret-bearer-token\n" in config_file.read_text()

    def test_config_save_rejects_symlink_destination(self, tmp_path):
        """Saving to a symlink must fail clearly without writing or replacing the link."""
        cfg = CLIConfig(
            api_url="http://test-api.local",
            auth_token="secret-bearer-token",
        )
        real_target = tmp_path / "real.env"
        real_target.write_text("RESEARCH_API_URL=http://original.local\n")
        symlink_path = tmp_path / ".research-cli.env"
        symlink_path.symlink_to(real_target)

        with pytest.raises(ValueError, match="symlink"):
            cfg.save_to_file(symlink_path)

        assert symlink_path.is_symlink()
        assert real_target.read_text() == "RESEARCH_API_URL=http://original.local\n"
        assert list(tmp_path.glob("*.tmp")) == []

        dangling_target = tmp_path / "missing.env"
        dangling_link = tmp_path / "dangling.env"
        dangling_link.symlink_to(dangling_target)

        with pytest.raises(ValueError, match="symlink"):
            cfg.save_to_file(dangling_link)

        assert dangling_link.is_symlink()
        assert not dangling_target.exists()
        assert list(tmp_path.glob("*.tmp")) == []


class TestAPIClient:
    """Test API client."""

    def test_client_sends_no_x_api_key(self, monkeypatch):
        """The API reads bearer tokens only, so an API key must not be sent."""
        monkeypatch.setenv("RESEARCH_API_KEY", "key")
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "")
        with patch("src.cli.client.config", CLIConfig.from_env()):
            client = ResearchAPIClient()
        assert "X-API-Key" not in client.client.headers

    @pytest.mark.asyncio
    async def test_client_request_success(self):
        """Test successful API request."""
        with patch("httpx.AsyncClient.request") as mock_request:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"status": "ok"}
            mock_request.return_value = mock_response

            client = ResearchAPIClient()
            response = await client._request("GET", "/test")

            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_client_request_error(self):
        """Test API request error."""
        with patch("httpx.AsyncClient.request") as mock_request:
            mock_response = MagicMock()
            mock_response.status_code = 404
            mock_response.json.return_value = {"detail": "Not found"}
            mock_request.return_value = mock_response

            client = ResearchAPIClient()

            with pytest.raises(APIError) as exc_info:
                await client._request("GET", "/test")

            assert exc_info.value.status_code == 404
            assert "Not found" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_client_bearer_token_sends_authorization_header(
        self, monkeypatch
    ) -> None:
        monkeypatch.delenv("RESEARCH_API_KEY", raising=False)
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "bearer-tok-123")
        with patch("src.cli.client.config", CLIConfig.from_env()):
            client = ResearchAPIClient()
        assert client.client.headers.get("Authorization") == "Bearer bearer-tok-123"
        assert "X-API-Key" not in client.client.headers

    @pytest.mark.asyncio
    async def test_client_api_key_only_fails_locally_without_network_call(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("RESEARCH_API_KEY", "legacy-key")
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "")
        with (
            patch("src.cli.client.config", CLIConfig.from_env()),
            patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req,
        ):
            client = ResearchAPIClient()
            assert "Authorization" not in client.client.headers
            assert "X-API-Key" not in client.client.headers
            with pytest.raises(APIError, match="RESEARCH_API_KEY"):
                await client._request("GET", "/api/v1/research/projects")
        mock_req.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_project_api_key_only_reports_deprecation_before_user_id_check(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("RESEARCH_API_KEY", "legacy-key")
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "")
        with (
            patch("src.cli.client.config", CLIConfig.from_env()),
            patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req,
        ):
            client = ResearchAPIClient()
            with pytest.raises(APIError, match="RESEARCH_API_KEY"):
                await client.create_project("T", "Q", ["AI"], user_id=None)
        mock_req.assert_not_called()

    @pytest.mark.asyncio
    async def test_health_works_without_credentials_even_when_api_key_set(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("RESEARCH_API_KEY", "legacy-key")
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "healthy"}
        with (
            patch("src.cli.client.config", CLIConfig.from_env()),
            patch(
                "httpx.AsyncClient.request",
                new_callable=AsyncMock,
                return_value=mock_response,
            ) as mock_req,
        ):
            client = ResearchAPIClient()
            result = await client.health_check()
        assert result == {"status": "healthy"}
        mock_req.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_client_max_retries_controls_transport_retry_attempts(
        self, monkeypatch
    ) -> None:
        monkeypatch.delenv("RESEARCH_API_KEY", raising=False)
        monkeypatch.setenv("RESEARCH_AUTH_TOKEN", "bearer-tok")
        cfg = CLIConfig(
            api_url="http://test-api.local", auth_token="bearer-tok", max_retries=0
        )
        with (
            patch("src.cli.client.config", cfg),
            patch("src.cli.client._retry_wait", return_value=lambda _state: 0),
        ):
            client = ResearchAPIClient()
            with (
                patch.object(
                    client.client,
                    "request",
                    new_callable=AsyncMock,
                    side_effect=httpx.ConnectError("down"),
                ) as mock_req,
                pytest.raises(httpx.ConnectError),
            ):
                await client._request("GET", "/api/v1/runs")
            assert mock_req.await_count == 1

            # Changing config.max_retries after import takes effect immediately.
            cfg.max_retries = 2
            with (
                patch.object(
                    client.client,
                    "request",
                    new_callable=AsyncMock,
                    side_effect=httpx.ConnectError("down"),
                ) as mock_req_retry,
                pytest.raises(httpx.ConnectError),
            ):
                await client._request("GET", "/api/v1/runs")
            assert mock_req_retry.await_count == 3


class TestResultsCSVExport:
    """Test G29 CSV formatting for project results (stdout and --output)."""

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_results_csv_stdout_outputs_valid_csv(
        self, mock_client_class, runner
    ) -> None:
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.get_project_results.return_value = {
            "project_id": "550e8400-e29b-41d4-a716-446655440000",
            "run_id": "run-abc",
            "artifact_id": "art-1",
            "content_sha256": "a" * 64,
            "results": {"summary": 'Findings, with "quotes"', "count": 2},
        }
        mock_client_class.return_value = mock_client

        result = runner.invoke(
            cli,
            [
                "--no-color",
                "-f",
                "csv",
                "projects",
                "results",
                "550e8400-e29b-41d4-a716-446655440000",
            ],
        )
        assert result.exit_code == 0, result.output
        rows = list(csv.reader(io.StringIO(result.output.strip())))
        assert rows[0] == ["field", "value"]
        by_field = dict(rows[1:])
        assert by_field["project_id"] == "550e8400-e29b-41d4-a716-446655440000"
        assert by_field["run_id"] == "run-abc"
        assert by_field["results.summary"] == 'Findings, with "quotes"'
        assert by_field["results.count"] == "2"

    @patch("src.cli.commands.projects.ResearchAPIClient")
    def test_results_csv_output_file_writes_valid_csv_without_type_error(
        self, mock_client_class, runner, tmp_path
    ) -> None:
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.get_project_results.return_value = {
            "project_id": "550e8400-e29b-41d4-a716-446655440000",
            "results": [
                {"agent_type": "literature_review", "summary": "Paper A, 2025"},
                {"agent_type": "synthesis", "summary": "Combined"},
            ],
        }
        mock_client_class.return_value = mock_client

        out_file = tmp_path / "results.csv"
        result = runner.invoke(
            cli,
            [
                "--no-color",
                "-f",
                "csv",
                "projects",
                "results",
                "550e8400-e29b-41d4-a716-446655440000",
                "-o",
                str(out_file),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()
        with out_file.open() as fh:
            parsed = list(csv.DictReader(fh))
        assert len(parsed) == 2
        assert parsed[0]["agent_type"] == "literature_review"
        assert parsed[0]["summary"] == "Paper A, 2025"
        assert parsed[1]["agent_type"] == "synthesis"
