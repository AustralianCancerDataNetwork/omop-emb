"""Tests for the root CLI error boundary."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import typer
from typer.testing import CliRunner

from omop_emb.cli import cli_app

runner = CliRunner()


@pytest.fixture
def failing_command() -> Iterator[None]:
    """Register commands that fail in different ways on the root app."""

    @cli_app.app.command("raises-value-error")
    def _raises_value_error() -> None:
        raise ValueError("bad value")

    @cli_app.app.command("exits-with-two")
    def _exits_with_two() -> None:
        raise typer.Exit(code=2)

    @cli_app.app.command("rejects-parameter")
    def _rejects_parameter() -> None:
        raise typer.BadParameter("nope")

    registered = cli_app.app.registered_commands[-3:]
    yield
    for command in registered:
        cli_app.app.registered_commands.remove(command)


@pytest.mark.usefixtures("failing_command")
def test_any_command_failure_is_one_line_with_exit_code_one() -> None:
    result = runner.invoke(cli_app.app, ["raises-value-error"])

    assert result.exit_code == 1
    assert "Error: bad value" in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, ValueError)


@pytest.mark.usefixtures("failing_command")
def test_debug_verbosity_raises_the_original_exception() -> None:
    result = runner.invoke(cli_app.app, ["-vv", "raises-value-error"])

    assert isinstance(result.exception, ValueError)


@pytest.mark.usefixtures("failing_command")
def test_typer_exit_codes_pass_through() -> None:
    result = runner.invoke(cli_app.app, ["exits-with-two"])

    assert result.exit_code == 2


@pytest.mark.usefixtures("failing_command")
def test_usage_errors_keep_their_usage_exit_code() -> None:
    result = runner.invoke(cli_app.app, ["rejects-parameter"])

    assert result.exit_code == 2
