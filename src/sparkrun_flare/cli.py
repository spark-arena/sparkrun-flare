"""Lazy Flare lifecycle commands; all serving goes through Sparkrun's API."""


def build_command():
    import json
    import click
    import yaml
    from sparkrun import api
    from sparkrun.plugins import cli_context
    from . import operations

    def common(function=None, *, multiple=False):
        if function is None:
            return lambda function: common(function, multiple=multiple)
        for option in reversed(
            [
                click.argument("recipes", nargs=-1, required=True) if multiple else click.argument("recipe"),
                click.option("--hosts", help="Comma-separated hosts in rank order."),
                click.option("--cluster", help="Named Sparkrun cluster."),
                click.option("--tensor-parallel", "--tp", type=click.IntRange(min=1)),
                click.option("--port", type=click.IntRange(min=1, max=65535)),
                click.option("--init-port", type=click.IntRange(min=1, max=65535), default=25000),
                click.option(
                    "--set", "settings", multiple=True, metavar="KEY=VALUE", help="Runtime override; YAML scalar values accepted."
                ),
                click.option("--cache-dir", help="Target-host model cache directory."),
                click.option("--transfer-mode", type=click.Choice(["auto", "local", "push", "delegated", "pull"]), default="auto"),
                click.option("--offline", is_flag=True, default=None),
                click.option("--dry-run", is_flag=True),
                click.option("--trust", is_flag=True),
                click.option("--json", "as_json", is_flag=True),
            ]
        ):
            function = option(function)
        return click.pass_context(function)

    def inputs(ctx, values, *, source="auto", rebuild=False, timeout=None):
        values = dict(values)
        as_json = values.pop("as_json")
        overrides = {}
        for text in values.pop("settings"):
            if "=" not in text:
                raise click.BadParameter("--set requires KEY=VALUE")
            key, value = text.split("=", 1)
            if not key:
                raise click.BadParameter("--set requires a nonempty key")
            overrides[key] = yaml.safe_load(value)
        for name in ("tensor_parallel", "port"):
            value = values.pop(name)
            if value is not None:
                overrides[name] = value
        hosts = values.pop("hosts")
        if hosts is not None:
            hosts = tuple(host.strip() for host in hosts.split(",") if host.strip())
            if not hosts:
                raise click.BadParameter("--hosts must contain at least one host")
        options = api.RunOptions(
            **values,
            hosts=hosts,
            overrides=overrides,
            strategy_options={
                "flare_source": source,
                "flare_rebuild": rebuild,
                **({"flare_timeout": timeout} if timeout is not None else {}),
            },
        )
        return cli_context(ctx), options, as_json

    def emit(value, as_json):
        if as_json:
            click.echo(json.dumps(value, sort_keys=True, indent=2))
        elif isinstance(value, dict):
            click.echo(yaml.safe_dump(value, sort_keys=False).rstrip())
        else:
            click.echo(str(value))

    def checked(action):
        import functools

        @functools.wraps(action)
        def invoke(*args, **kwargs):
            try:
                return action(*args, **kwargs)
            except (ValueError, OSError, RuntimeError, api.SparkrunError) as error:
                raise click.ClickException(str(error)) from error

        return invoke

    @click.group()
    def flare():
        """Inspect, prepare, run, export and publish Flare cores."""

    @flare.command()
    @common(multiple=True)
    @click.option("--from-source", is_flag=True, help="Use local capture requirements instead of a published core.")
    @click.option("--rebuild", is_flag=True, help="Capture a fresh immutable local core.")
    @click.option("--timeout", type=click.IntRange(min=1))
    @click.option("--rendezvous", help="Legacy host-tools adapter only; managed recipes discover the head automatically.")
    @checked
    def prepare(ctx, from_source, rebuild, timeout, rendezvous, recipes, **values):
        """Ensure a verified local core is ready, without starting inference."""
        values["recipe"] = recipes[0]
        sctx, options, as_json = inputs(
            ctx, values, source="prepare" if from_source or rebuild else "auto", rebuild=rebuild, timeout=timeout
        )
        if len(recipes) > 1:
            if rendezvous:
                raise ValueError("multi-recipe preparation discovers rendezvous automatically")
            from .multi_prepare import prepare as prepare_many

            return emit(prepare_many(options, recipes, sctx=sctx), as_json)
        from ._compat import resolve_recipe

        recipe = resolve_recipe(options.recipe, sctx=sctx, offline=bool(options.offline))
        if recipe.runtime != "flare":
            raise ValueError("sparkrun flare prepare requires runtime: flare")
        if str(recipe.model).startswith("/") and (
            recipe.plugin_item("ignition") is not None or "prepare" in (recipe.plugin_item("flare") or {})
        ):
            from ._legacy_cli import build_command as legacy_group

            return ctx.invoke(
                legacy_group().get_command(ctx, "prepare"),
                recipe_file=values["recipe"],
                hosts=values["hosts"],
                cluster=values["cluster"],
                rendezvous=rendezvous,
                timeout=timeout or 7200,
                dry_run=options.dry_run,
                as_json=as_json,
            )
        if rendezvous:
            raise ValueError("managed preparation discovers rendezvous automatically; set flare.prepare.port if needed")
        operation, state = operations.prepare(options, sctx=sctx)
        emit(operations.summary(operation, state), as_json)

    @flare.command()
    @common
    @click.option("--source", type=click.Choice(["auto", "published", "local", "prepare"]), default="auto")
    @click.option("--rebuild-core", is_flag=True)
    @click.option("--ensure", is_flag=True)
    @click.option("--foreground", is_flag=True)
    @click.option("--no-ready-wait", is_flag=True)
    @checked
    def run(ctx, source, rebuild_core, ensure, foreground, no_ready_wait, **values):
        """Run a Flare recipe through the normal Sparkrun execution API."""
        from dataclasses import replace

        sctx, options, as_json = inputs(ctx, values, source="prepare" if rebuild_core else source, rebuild=rebuild_core)
        options = replace(options, ensure=ensure, detached=not foreground, follow=foreground)
        result = operations.run(options, sctx=sctx, wait=not no_ready_wait and not foreground)
        emit({"workload_id": result.workload_id, "rc": result.rc, "dry_run": options.dry_run}, as_json)
        if result.rc:
            raise click.ClickException("Flare launch failed with status " + str(result.rc))

    @flare.command()
    @common
    @checked
    def inspect(ctx, **values):
        """Inspect artifact records, provenance and the next acquisition route."""
        sctx, options, as_json = inputs(ctx, values)
        emit(operations.inspect(options, sctx=sctx), as_json)

    @flare.command()
    @common
    @click.option("--output", required=True, help="New absolute portable-bundle directory on the first selected host.")
    @checked
    def export(ctx, output, **values):
        """Export an existing core as a standalone bundle; never capture or upload."""
        sctx, options, as_json = inputs(ctx, values, source="local")
        emit(operations.export(options, output, sctx=sctx), as_json)

    @flare.command()
    @common
    @click.option("--repo", help="Destination HF model repository (ORG/NAME); defaults to flare.download.repository.")
    @click.option("--artifact", help="Existing standalone bundle on the first selected host; otherwise use its local capture record.")
    @click.option(
        "--signing-key", type=click.Path(exists=True, dir_okay=False), help="Override the locally configured publisher signing key."
    )
    @click.option("--namespace", help="Publisher namespace; defaults to flare.download.publisher_namespace.")
    @click.option("--publisher-name", help="Override the locally configured publisher name.")
    @click.option(
        "--passphrase-file",
        type=click.Path(exists=True, dir_okay=False),
        help="Owner-only controller file; otherwise prompt for encrypted keys.",
    )
    @click.option("--create-repo", is_flag=True, help="Create the destination as private if it does not exist.")
    @checked
    def publish(ctx, repo, artifact, signing_key, namespace, publisher_name, passphrase_file, create_repo, **values):
        """Sign and publish an existing core; never capture or start inference."""
        from .publishing import publish as publish_core

        sctx, options, as_json = inputs(ctx, values, source="local")
        emit(
            publish_core(
                options,
                repo=repo,
                artifact=artifact,
                namespace=namespace,
                name=publisher_name,
                signing_key=signing_key,
                passphrase_file=passphrase_file,
                create_repo=create_repo,
                sctx=sctx,
            ),
            as_json,
        )

    @flare.command("ignition-bench", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
    @common
    @click.argument("bench_args", nargs=-1, type=click.UNPROCESSED)
    @click.option("--timeout", type=click.IntRange(min=1), default=7200, show_default=True)
    @checked
    def ignition_bench(ctx, bench_args, timeout, **values):
        """Run Ignition bench on the first selected host. Pass upstream flags after --.

        Example: sparkrun flare ignition-bench recipe.yaml --cluster lab -- --prefill --repetitions 30
        Output paths refer to the preparation container; relative paths persist
        in the host Flare cache's home directory. No core is exported.
        """
        from .benchmark import run as bench

        sctx, options, as_json = inputs(ctx, values)
        result = bench(options, bench_args, sctx=sctx, timeout=timeout)
        if not as_json and not options.dry_run:
            click.echo(result.get("stderr", ""), err=True, nl=False)
            click.echo(result.get("stdout", ""), nl=False)
        else:
            emit(result, as_json)

    return flare
