import logging
from typing import Annotated, Any

import typer
from typer.core import TyperGroup
from typer.exceptions import TyperException

from omop_emb.config import OmopEmbConfig

from . import (
    cli_diagnostics as diagnostics,
)
from . import (
    cli_embeddings as embeddings,
)
from . import (
    cli_maintenance as maintenance,
)
from . import (
    cli_migrate as migrate,
)


class _ErrorReportingGroup(TyperGroup):
    """Root command group that reports any command failure as a one-line message.

    Typer's own exit, abort and usage errors pass through unchanged. At DEBUG
    log level (``-vv``) the original exception is raised so its traceback is shown.
    """

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except (typer.Exit, typer.Abort, TyperException):
            raise
        except Exception as exc:
            if logging.getLogger(__name__).isEnabledFor(logging.DEBUG):
                raise
            typer.secho(f"Error: {exc}", err=True, fg=typer.colors.RED)
            raise typer.Exit(code=1) from exc


app = typer.Typer(
    cls=_ErrorReportingGroup,
    rich_markup_mode="rich",
    help="CLI Manager for OMOP embeddings and utilities.",
)


@app.callback()
def _main(
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            count=True,
            help="Increase log verbosity (-v INFO, -vv DEBUG, which also shows tracebacks). Must come before the subcommand name.",
        ),
    ] = 0,
) -> None:
    OmopEmbConfig.configure_logging(verbosity=verbose)


app.add_typer(embeddings.app, name="embeddings")
app.add_typer(maintenance.app, name="maintenance")
app.add_typer(migrate.app, name="migrate")
app.add_typer(diagnostics.app, name="diagnostics")

if __name__ == "__main__":
    app()
