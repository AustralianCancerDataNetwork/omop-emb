from typing import Annotated

import typer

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

app = typer.Typer(rich_markup_mode="rich", help="CLI Manager for OMOP embeddings and utilities.")


@app.callback()
def _main(
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            count=True,
            help="Increase log verbosity (-v INFO, -vv DEBUG). Must come before the subcommand name.",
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
