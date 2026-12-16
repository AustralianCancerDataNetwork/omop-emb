# Upgrading

## Stores from omop-emb 2.x and earlier

A 1.x stack (config, schema registry and embedding registry, omop-emb 2.x and earlier) is upgraded in two steps. The first brings it to the 2.0 layout, the second records the schema revision.

1. Run the oa-configurator script `to_v2.py`. It carries its own dependencies, including omop-emb 3.x, so nothing needs to be installed first. It is a dry run until `--apply` is passed, and it backs up before changing anything.

    ```bash
    uv run https://raw.githubusercontent.com/AustralianCancerDataNetwork/oa-configurator/main/migrations/to_v2.py
    uv run https://raw.githubusercontent.com/AustralianCancerDataNetwork/oa-configurator/main/migrations/to_v2.py --apply
    ```

    See [oa-configurator: upgrading from 1.x](https://AustralianCancerDataNetwork.github.io/oa-configurator/upgrading-from-1.x/) for its options.

2. Install this omop-emb release and bring each store to the current schema revision.

    ```bash
    omop-emb migrate status
    omop-emb migrate upgrade --dry-run
    omop-emb migrate upgrade
    ```

    The first revision is idempotent, so it can be run again. Back up the store beforehand, because revisions cannot be reversed.

A store that skips the first step is refused: its registry layout is detected and the error names `to_v2.py`.

## Stores from omop-emb 3.x

Run `omop-emb migrate upgrade` once. A store from an earlier release records no revision, so every command refuses it until then. See the [`migrate` group](cli.md#migrate-group).

## Consumers that only read

Reading a store checks its revision too. A reader never records a revision, so an existing store that has not been upgraded stays unreadable until someone with write access runs `omop-emb migrate upgrade`.
