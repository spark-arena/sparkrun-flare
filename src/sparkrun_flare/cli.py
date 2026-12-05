"""Lazy Click entry point; importing the plugin never imports Click or Ignition."""


def build_command():
    import json
    import click

    @click.group()
    def flare():
        """Prepare signed Flare packages with Ignition."""

    @flare.command()
    @click.argument("recipe_file", type=click.Path(exists=True, dir_okay=False))
    @click.option("--hosts", help="Comma-separated hosts in rank order; one GPU per host.")
    @click.option("--cluster", help="Named Sparkrun cluster (uses its transport and SSH settings).")
    @click.option("--rendezvous", help="Preparation rank-zero IPv4:port, reachable from every peer.")
    @click.option("--timeout", type=click.IntRange(min=1), default=7200, show_default=True, help="Overall preparation budget in seconds.")
    @click.option("--dry-run", is_flag=True, help="Print the plan without contacting hosts or modifying files.")
    @click.option("--json", "as_json", is_flag=True, help="Print the preparation plan as JSON.")
    def prepare(recipe_file, hosts, cluster, rendezvous, timeout, dry_run, as_json):
        """Export, verify and distribute a recipe's immutable package directory.

        Ignition and Flare must already be installed on every host. Preparation
        requires idle GPUs and never stops serving workloads. Configure signing
        and publisher trust beforehand; this command never approves a publisher.
        """
        from sparkrun.application import initialize
        from sparkrun.plugins import Recipe, open_cluster_host_session
        from ._compat import resolve_cluster, scope_operation
        from .preparation import plan_preparation, execute_preparation, format_plan

        try:
            sctx = initialize()
            recipe = Recipe.load(recipe_file)
            host_list = [host.strip() for host in hosts.split(",")] if hosts is not None else None
            cluster_def = resolve_cluster(cluster, host_list, sctx=sctx)
            plan = plan_preparation(recipe, list(cluster_def.hosts), rendezvous=rendezvous)
            if as_json:
                click.echo(json.dumps(plan.describe(), indent=2))
            else:
                click.echo(format_plan(plan))
            if dry_run:
                return
            _, ssh_kwargs = scope_operation(cluster_def, sctx=sctx)
            session = open_cluster_host_session(cluster_def, ssh_kwargs=ssh_kwargs)
            execute_preparation(plan, session, timeout=timeout, report=lambda message: click.echo(message, err=True))
        except (ValueError, OSError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error

    return flare
