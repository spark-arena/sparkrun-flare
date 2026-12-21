"""Small develop-next compatibility boundary for APIs not yet publicly exported."""

from sparkrun.orchestration.executors.docker import DockerExecutor
from sparkrun.api._resolve import resolve_cluster, scope_operation
from sparkrun.api._resolve import resolve_recipe as resolve_recipe


def stop_ranked(executor, hosts, cluster_id, config, dry_run, *, solo=False):
    from sparkrun.orchestration.primitives import build_ssh_kwargs, cleanup_containers_by_host

    for rank, host in enumerate(hosts):
        name = executor.container_name(cluster_id, "solo") if solo else executor.node_container_name(cluster_id, rank)
        results = cleanup_containers_by_host({host: [name]}, executor=executor, dry_run=dry_run, ssh_kwargs=build_ssh_kwargs(config))
        result = results.get(host)
        if result is None or not result.success:
            return result.returncode if result is not None else 1
    return 0


__all__ = ["DockerExecutor", "resolve_cluster", "scope_operation", "stop_ranked"]


def query_flare_status(hosts, *, ssh_kwargs=None, host_hardware=None):
    """Parse only our distinct container suffix through core's Docker parser.

    The stock Docker executor does not recognize this suffix. Consequently
    status/stop-all/eviction attribute these resources solely to flare-docker,
    independent of the cluster's default executor or local job metadata.
    """
    from dataclasses import replace
    import json
    import time
    from sparkrun.core.cluster_status import ClusterStatus, HostOccupancy, with_gpu_allocations
    from sparkrun.core.hardware import resolve_hardware
    from sparkrun.orchestration.executors.docker import _parse_docker_ps_output
    from sparkrun.orchestration.ssh import run_remote_scripts_parallel

    ssh = ssh_kwargs or {}
    results = (
        run_remote_scripts_parallel(
            hosts,
            "docker ps --no-trunc --format '{{json .}}'\n",
            ssh_user=ssh.get("ssh_user"),
            ssh_key=ssh.get("ssh_key"),
            ssh_options=ssh.get("ssh_options"),
            timeout=ssh.get("timeout", 15),
            quiet=True,
            allow_local=True,
        )
        if hosts
        else []
    )
    by_host = {result.host: result for result in results}
    entries, errors = [], {}
    for host in hosts:
        result = by_host.get(host)
        if result is None or result.returncode:
            errors[host] = (getattr(result, "stderr", "") or "unreachable").strip()
            continue
        lines = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = (row.get("Names") or "").split(",", 1)[0]
            if name.endswith("_flare"):
                row["Names"] = name.removesuffix("_flare")
                lines.append(json.dumps(row))
        workloads, used = _parse_docker_ps_output("\n".join(lines), host)
        workloads = tuple(
            replace(
                workload,
                containers=tuple(
                    replace(
                        container,
                        name=container.name + "_flare",
                        role=container.role if container.role == "solo" else container.role + "_flare",
                    )
                    for container in workload.containers
                ),
            )
            for workload in workloads
        )
        hardware = (host_hardware or {}).get(host) or resolve_hardware()
        capacity = hardware.total_gpus
        entries.append(
            with_gpu_allocations(
                HostOccupancy(host=host, workloads=workloads, used_slots=used, free_slots=max(capacity - used, 0)), capacity
            )
        )
    return ClusterStatus(hosts=tuple(entries), executor="flare-docker", queried_at=time.time(), errors=errors)


def resolve_build_host(hosts, transfer_mode, config, ssh_kwargs, dry_run):
    from sparkrun.orchestration.primitives import build_ssh_kwargs
    from sparkrun.orchestration.distribution import resolve_auto_transfer_mode

    ssh = ssh_kwargs if ssh_kwargs is not None else build_ssh_kwargs(config)
    mode = resolve_auto_transfer_mode(transfer_mode, list(hosts), ssh_kwargs=ssh, dry_run=dry_run).mode
    if mode == "pull":
        raise ValueError("source-built images require local, push, or delegated transfer; pull requires an explicit container")
    return (hosts[0], ssh) if mode == "delegated" else ("localhost", {})


def build_session(ssh):
    from sparkrun.transports.session import SshHostSession

    return SshHostSession(**{key: ssh[key] for key in ("ssh_user", "ssh_key", "ssh_options") if key in ssh})


def require_preparation_trust(context):
    from sparkrun.core.launcher import _enforce_recipe_mount_trust, resolve_recipe_trust
    from .builder import build_settings
    from .download import is_published
    from ._image import DEFAULT_GIT_URL, IMAGE_REPOSITORY, LEGACY_PUBLISHED_IMAGE_DIGESTS
    from sparkrun.utils.images import parse_image_ref

    recipe = context.plan.recipe
    if context.options.dry_run or resolve_recipe_trust(recipe, context.options.trust, sctx=context.sctx):
        return
    if is_published(recipe):
        # Image probes run before the shared launcher's isolation check.
        # Publisher consent must not authorize recipe-supplied host mounts.
        _enforce_recipe_mount_trust(recipe, False)
        # Publisher approval covers model cores, not arbitrary verifier
        # images. Exempt only our default image path or our GHCR repository.
        # Restoring a frozen legacy digest uses that same repository.
        if recipe.container:
            standard_image = (
                recipe.container in LEGACY_PUBLISHED_IMAGE_DIGESTS or parse_image_ref(recipe.container).repository == IMAGE_REPOSITORY
            )
        else:
            standard_image = build_settings(recipe)["git_url"] == DEFAULT_GIT_URL
        if standard_image:
            return
    raise ValueError("flare build/preparation requires a trusted recipe source or --trust")


def detect_platform(hosts, config=None, ssh_kwargs=None, dry_run=False):
    import json
    from importlib.resources import files
    from sparkrun.orchestration.primitives import build_ssh_kwargs

    if dry_run:
        return "auto"
    session = build_session(ssh_kwargs if ssh_kwargs is not None else build_ssh_kwargs(config))
    try:
        platforms = set()
        for host in hosts:
            result = session.execute(
                host,
                ["python3", "-c", files("sparkrun_flare").joinpath("_managed_host.py").read_text(), "probe"],
                input_data=b"{}",
                timeout=30,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors="replace"))
            platforms.add(json.loads(result.stdout)["platform"])
        if len(platforms) != 1:
            raise ValueError("Flare ranks require matching host CPU architectures")
        return platforms.pop()
    finally:
        session.close()


def preparation_address(context, ssh_kwargs):
    from sparkrun.orchestration.infiniband import detect_ib_for_hosts

    if context.options.dry_run:
        return "<HEAD_IP>"
    network = detect_ib_for_hosts(
        list(context.plan.host_list),
        ssh_kwargs=ssh_kwargs,
        mgmt_interface=context.plan.cluster.mgmt_interface,
        topology=context.options.topology,
    )
    head = context.plan.host_list[0]
    address = network.ib_ip_map.get(head) or network.mgmt_ip_map.get(head)
    if not address:
        raise ValueError("Sparkrun could not discover a reachable head IPv4 address")
    return address


def resolve_legacy_image_id(context, reference):
    """Restore frozen legacy publication refs, or recover an exact cached ID."""
    import re
    from sparkrun.containers.distribute import _check_remote_image_identities
    from sparkrun.containers.registry import get_image_identity
    from ._image import IMAGE_REPOSITORY, LEGACY_PUBLISHED_IMAGE_DIGESTS

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", reference):
        return reference
    if reference in LEGACY_PUBLISHED_IMAGE_DIGESTS:
        return IMAGE_REPOSITORY + "@" + reference
    if context.options.dry_run:
        return reference
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    identities = _check_remote_image_identities(
        reference,
        list(context.plan.host_list),
        ssh_user=ssh.get("ssh_user"),
        ssh_key=ssh.get("ssh_key"),
        ssh_options=ssh.get("ssh_options"),
    )
    holders = list(identities.values())
    try:
        holders.append(get_image_identity(reference))
    except OSError:
        pass  # The orchestrating machine need not have Docker installed.
    refs = sorted(
        {
            ref
            for image_id, digests in holders
            if image_id == reference
            for ref in digests
            if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref)
        }
    )
    preferred = [ref for ref in refs if ref.startswith(IMAGE_REPOSITORY + "@")]
    if refs:
        return (preferred or refs)[0]
    raise ValueError(
        "Cannot replay Flare container " + reference + ": this bare digest has no registry repository or frozen legacy mapping, "
        "and no cached copy on the launch hosts or orchestrating machine records its registry digest. "
        "Replace container with the original ghcr.io/spark-arena/sparkrun-flare@sha256:<manifest-digest> "
        "from the benchmark host; the Docker image ID cannot be used as that manifest digest."
    )


def stage_auxiliary_image(context, reference, *, serving=False):
    import copy
    from sparkrun.core.image_preparation import prepare_images, stage_prepared_images
    from sparkrun.orchestration.distribution import resolve_auto_transfer_mode

    scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    hosts = list(context.plan.host_list)
    recipe = copy.copy(context.plan.recipe)
    recipe.container, recipe.builder, recipe.containers = reference, "", []
    mode = resolve_auto_transfer_mode(context.options.transfer_mode or "auto", hosts, ssh_kwargs=ssh, dry_run=context.options.dry_run).mode
    prepared = prepare_images(
        recipe,
        context.plan.runtime,
        hosts,
        config=scoped.config,
        run_builder=False,
        images_by_node=(reference,) * len(hosts),
        dry_run=context.options.dry_run,
    )
    stage_prepared_images(
        prepared,
        recipe,
        hosts,
        str(scoped.config.hf_cache_dir),
        scoped.config,
        transfer_mode=mode,
        dry_run=context.options.dry_run,
        stage_models=False,
        mgmt_interface=context.plan.cluster.mgmt_interface,
        offline=bool(context.plan.offline and context.plan.offline.offline),
    )

    if serving and not context.options.dry_run:
        from sparkrun.core.launcher import _verify_image_command_passthrough
        from sparkrun.plugins import resolve_distributed_image

        for host in hosts:
            _verify_image_command_passthrough(
                recipe,
                resolve_distributed_image(reference, host, ssh_kwargs=ssh),
                [host],
                ssh,
                runtime=context.plan.runtime,
                cluster=context.plan.cluster,
                config=scoped.config,
                executor_config=context.options.executor_overrides(),
                rootless=not context.options.rootful,
                auto_user=not context.options.rootful,
                host_hardware=context.plan.host_hardware.get(host),
                v=context.sctx.variables,
            )


def prepare_runtime_activation(context, state):
    """Delegate the strategy's submission to the existing Flare runtime."""
    import copy
    from sparkrun.orchestration.executor import resolve_executor
    from sparkrun.plugins import resolve_distributed_image
    from .managed import PACKAGE_MOUNT, TRUST_MOUNT

    execution = context.execution
    options, plan = execution.options, execution.plan
    selected_recipe = state.get("runtime_recipe", plan.recipe)
    selected_overrides = {**(options.overrides or {}), "port": context.serve_port}
    if state.get("managed"):
        for key in ("dangerously_approve_key", "dangerously_accept_publisher"):
            selected_overrides[key] = None
    scoped, ssh = scope_operation(plan.cluster, sctx=execution.sctx, prepare=False)
    runtime = copy.copy(plan.runtime)
    executors = {}
    for host in context.hosts:
        executor = resolve_executor(
            recipe=plan.recipe,
            cluster=plan.cluster,
            runtime=runtime,
            config=scoped.config,
            cli_overrides=options.executor_overrides(),
            rootless=not options.rootful,
            auto_user=not options.rootful,
            v=execution.sctx.variables,
        )
        if executor.executor_name != "flare-docker":
            raise ValueError("Flare requires executor: flare-docker")
        if len(context.hosts) > 1:
            executor.config.network = "host"
            executor.config.devices = list(dict.fromkeys([*(executor.config.devices or ()), "/dev/infiniband"]))
        if state.get("published"):
            from .download import MOUNT

            volumes = list(executor.config.volumes or ())
            if any((mount.split(":")[1] if ":" in mount else mount) == MOUNT for mount in volumes):
                raise ValueError("executor volumes cannot override Flare's published model-cache mount")
            executor.config.volumes = volumes + [f"{state['cache_dirs'][host]}:{MOUNT}:rw"]
        if state.get("managed"):
            root = state["facts"][host]["root"]
            key = state["key"]
            required = {PACKAGE_MOUNT: f"{root}/packages/{key}", TRUST_MOUNT: f"{root}/public/{key}"}
            volumes = list(executor.config.volumes or ())
            for mount in volumes:
                parts = mount.split(":")
                if (parts[1] if len(parts) > 1 else parts[0]) in required:
                    raise ValueError("executor volumes cannot override Flare's managed package/trust mounts")
            executor.config.volumes = volumes + [f"{source}:{target}:ro" for target, source in required.items()]
        if not options.dry_run:
            ref = context.images_by_node[len(executors)]
            resolved = resolve_distributed_image(ref, host, ssh_kwargs=ssh)
            if resolved.startswith("sha256:"):
                executor.bind_image_references({ref: resolved})
        executor.prepare_launch(extra_opts=list(options.extra_docker_opts or ()))
        executors[host] = executor
    executor = executors[context.hosts[0]]
    executor.bind_host_executors(executors)
    runtime.executor = executor
    # Opt explicit disk-cache paths into the host's normal cache lifecycle.
    # Other paths retain their existing user-supplied mount semantics.
    runtime_cache = None
    prefix_disk = selected_recipe.build_config_chain(selected_overrides).get("prefix_cache_disk")
    if isinstance(prefix_disk, str) and (prefix_disk == "/cache/runtime" or prefix_disk.startswith("/cache/runtime/")):
        from sparkrun.core.launcher import resolve_launch_runtime_cache

        if ".." in prefix_disk.split("/"):
            raise ValueError("managed prefix_cache_disk cannot escape /cache/runtime")
        runtime_cache = resolve_launch_runtime_cache(
            runtime=runtime,
            recipe=selected_recipe,
            overrides=selected_overrides,
            config=scoped.config,
            cluster=plan.cluster,
            host_list=list(context.hosts),
            ssh_kwargs=ssh,
            image=context.container_image,
            cli_override=None if options.runtime_cache is None else {"enabled": options.runtime_cache},
            probe_image=executor.needs_image,
            dry_run=options.dry_run,
        )
        if runtime_cache is None:
            raise ValueError("prefix_cache_disk under /cache/runtime requires an enabled, available runtime cache")
        if not options.dry_run:
            for host, host_executor in executors.items():
                host_executor.ensure_runtime_cache(runtime_cache, [host], ssh_kwargs=ssh)
    cluster_env = plan.cluster.resolve_env() if getattr(plan.cluster, "env", None) else {}
    kwargs = dict(
        hosts=list(context.hosts),
        image=context.container_image,
        serve_command=("" if len(context.hosts) > 1 else runtime.generate_command(selected_recipe, selected_overrides, False))
        if selected_recipe is not plan.recipe
        else context.serve_command,
        recipe=selected_recipe,
        overrides={**selected_overrides, "port": context.serve_port},
        cluster_id=context.cluster_id,
        executor=executor,
        config=scoped.config,
        dry_run=options.dry_run,
        detached=options.detached,
        follow=options.follow,
        init_port=options.init_port,
        env={**cluster_env, **(plan.recipe.env or {})},
        cache_dir=context.effective_cache_dir,
        runtime_cache=runtime_cache,
        comm_env=context.comm_env,
        ib_ip_map=context.ib_ip_map,
        ib_iface_map=context.ib_iface_map,
        cluster=plan.cluster,
        placement=plan.placement,
        trust=True,
        extra_docker_opts=list(options.extra_docker_opts or ()),
        progress=execution.sctx.progress,
    )
    return runtime, kwargs


def preparation_seccomp():
    from sparkrun.orchestration.executors._seccomp import io_uring_profile

    return io_uring_profile()


def preparation_cache_dir(context, ssh):
    """Resolve HF_HOME on the preparation head using the normal cache policy."""
    from sparkrun.core.launcher import resolve_effective_cache_dir

    scoped, _ = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    explicit = context.options.cache_dir or getattr(context.plan.cluster, "cache_dir", None)
    return resolve_effective_cache_dir(explicit, [context.plan.host_list[0]], ssh, scoped.config, dry_run=context.options.dry_run)


def published_cache_dirs(context, ssh):
    from sparkrun.core.launcher import resolve_effective_cache_dir

    scoped, _ = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    explicit = context.options.cache_dir or getattr(context.plan.cluster, "cache_dir", None)
    return {
        host: resolve_effective_cache_dir(explicit, [host], ssh, scoped.config, dry_run=context.options.dry_run)
        for host in context.plan.host_list
    }


def build_flare_image(context, settings):
    """Use Sparkrun's registered builder dispatch for each lifecycle image role."""
    import copy
    import logging
    from sparkrun.core.image_preparation import prepare_images
    from sparkrun.plugins import get_feedback
    from .runtime import FlareRuntime

    scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    recipe = copy.deepcopy(context.plan.recipe)
    recipe.builder = "flare"
    recipe.containers = []
    cluster = context.plan.cluster
    prepared = prepare_images(
        recipe,
        getattr(context.plan, "runtime", None) or FlareRuntime(),
        list(context.plan.host_list),
        config=scoped.config,
        v=getattr(context.sctx, "variables", None),
        cluster=cluster if hasattr(cluster, "hosts") else None,
        dry_run=context.options.dry_run,
        transfer_mode=context.options.transfer_mode or "auto",
        ssh_kwargs=ssh,
        builder_context={
            "build_settings": {key: value for key, value in settings.items() if not key.startswith("_")},
            "offline": bool(context.plan.offline and context.plan.offline.offline),
            "require_capacity_metadata": (
                "download" in (recipe.plugin_item("flare") or {})
                and "prepare" in (recipe.plugin_item("flare") or {})
                and (context.options.strategy_options or {}).get("flare_source", "auto") in {"auto", "published"}
            ),
            "feedback": get_feedback("flare", sctx=context.sctx, logger=logging.getLogger(__name__)),
        },
    )
    if not prepared.head_image:
        raise RuntimeError("Flare builder did not produce a container image")
    return prepared.head_image
