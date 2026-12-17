"""Managed capture containers, host-local caches, and export-scoped trust."""

import copy
import hashlib
from importlib.resources import files
import json
import logging
import re
import shlex
import subprocess
import secrets
import threading
import uuid

from sparkrun.plugins import get_feedback, open_cluster_host_session
from .preparation import _parallel, execute_preparation, plan_preparation
from .builder import build_settings
from .feedback import host_command

logger = logging.getLogger(__name__)
ROOT = "/sparkrun-flare"
PACKAGE_MOUNT = "/opt/sparkrun-flare/package"
TRUST_MOUNT = "/opt/sparkrun-flare/trust"


def is_managed(recipe):
    item = recipe.plugin_item("flare")
    return item is not None and "download" not in item and not str(recipe.model).startswith("/")


def host_call(session, host, operation, settings, timeout=60):
    result = session.execute(
        host,
        ["python3", "-c", files("sparkrun_flare").joinpath("_managed_host.py").read_text(), operation],
        input_data=json.dumps(settings).encode(),
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(f"{host}: {result.stderr.decode(errors='replace').strip()}")
    return json.loads(result.stdout)


def inventory(context):
    from ._compat import scope_operation

    hosts = context.plan.host_list
    if context.options.dry_run:
        return {
            host: {
                "platform": "auto",
                "root": "/<host-home>/.cache/sparkrun/flare",
                "uid": 1000,
                "gid": 1000,
                "gpu": "<GPU0>",
                "rdma": True,
            }
            for host in hosts
        }
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    try:
        facts = _parallel(
            session,
            hosts,
            lambda host, rank: host_call(
                session,
                host,
                "probe",
                {"gpu": is_managed(context.plan.recipe) or "download" in (context.plan.recipe.plugin_item("flare") or {})},
            ),
        )
    finally:
        session.close()
    platforms = {row["platform"] for row in facts.values()}
    if len(platforms) != 1:
        raise ValueError("Flare ranks require matching CPU architectures")
    if len(hosts) > 1:
        if platforms != {"linux/arm64"}:
            raise ValueError("multi-host Flare requires Linux ARM64 hosts")
        if (is_managed(context.plan.recipe) or "download" in (context.plan.recipe.plugin_item("flare") or {})) and not all(
            row["rdma"] for row in facts.values()
        ):
            raise ValueError("multi-host Flare requires /dev/infiniband on every host")
    requested = build_settings(context.plan.recipe)["platform"]
    if requested != "auto" and platforms != {requested}:
        raise ValueError("flare.build.platform does not match the serving hosts")
    return facts


def artifact_key(recipe, facts, image, *, preparation_image, hosts=None, overrides=None, capture_layout=None):
    prepare = (recipe.plugin_item("flare") or {}).get("prepare", {})
    identity = {
        "format": 2,
        "model": recipe.model,
        "revision": recipe.model_revision,
        "image": image,
        "preparation_image": preparation_image,
        "source": {key: value for key, value in build_settings(recipe).items() if key != "timeout"},
        "prepare": {k: v for k, v in prepare.items() if k not in {"timeout", "port", "rendezvous"}},
        "topology": [(row["platform"], row.get("gpu")) for row in (facts[host] for host in (hosts or sorted(facts)))],
        "runtime": {
            key: recipe.build_config_chain(overrides).get(key) for key in ("tensor_parallel", "package_filename", "roce_ring", "roce_chain")
        },
    }
    if capture_layout:
        identity["capture_layout"] = capture_layout
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


class ManagedSession:
    """Map logical cache paths per host and own every temporary Docker container."""

    def __init__(self, session, cluster, ssh, facts, image, key, world, *, env=None):
        self.session, self.cluster, self.ssh = session, cluster, ssh
        self.facts, self.image, self.key, self.world = facts, image, key, world
        self.containers = []
        self.seeded_hosts = set()
        self.lock = threading.Lock()
        self.closed = False
        self.env = dict(env or {})
        self.hub_caches = {}

    def configure_checkpoint_cache(self, context, host):
        from ._compat import preparation_cache_dir

        self.hub_caches[host] = host_call(self.session, host, "checkpoint_cache", {"cache_dir": preparation_cache_dir(context, self.ssh)})

    def checkpoint_options(self, host, target, config):
        return {"target": target, "config": config, **({"legacy_cache": ROOT + "/legacy-hub"} if host in self.hub_caches else {})}

    def checkpoint_result(self, host, result):
        if b"Checkpoint cache: legacy\n" in result.stdout:
            self.hub_caches[host] = self.facts[host]["root"] + "/hub"

    def mapped(self, host, value):
        if isinstance(value, dict):
            return {key: self.mapped(host, item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.mapped(host, item) for item in value]
        if isinstance(value, str) and (value == ROOT or value.startswith(ROOT + "/")):
            return self.facts[host]["root"] + value[len(ROOT) :]
        return value

    def docker(self, host, argv, *, gpu=False):
        row = self.facts[host]
        name = "sparkrun-flare-prepare-" + uuid.uuid4().hex
        with self.lock:
            if self.closed:
                raise RuntimeError("preparation session is closed")
            self.containers.append((host, name))
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--label",
            "io.sparkrun.flare.preparation=true",
            "--network",
            "host",
            "--user",
            f"{row['uid']}:{row['gid']}",
            "--entrypoint",
            "",
            "--mount",
            f"type=bind,src={row['root']},dst={ROOT}",
            # Native Flare resolves its UID through getpwuid, independently of HOME.
            "--mount",
            "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
            "--env",
            "HOME=" + ROOT + "/home",
            "--security-opt",
            "no-new-privileges",
            "--security-opt",
            "seccomp=" + row["root"] + "/private/" + self.key + "/seccomp.json",
            "--env-file",
            row["root"] + "/private/" + self.key + "/hf.env",
        ]
        if host in self.hub_caches:
            command += [
                "--mount",
                f"type=bind,src={self.hub_caches[host]},dst={ROOT}/hub",
                "--mount",
                f"type=bind,src={row['root']}/hub,dst={ROOT}/legacy-hub",
            ]
        if gpu:
            command += ["--gpus", "device=0", "--ulimit", "memlock=-1:-1", "--shm-size", "8g"]
            if self.world > 1:
                command += ["--device", "/dev/infiniband"]
        for key, value in sorted(self.env.items()):
            command += ["--env", key + "=" + value]
        return [*command, self.image, *argv]

    def acquire(self):
        for host in sorted(self.facts):
            row = self.facts[host]
            process = self.session.open_process(
                host,
                [
                    "python3",
                    "-c",
                    files("sparkrun_flare").joinpath("_managed_host.py").read_text(),
                    "lease",
                    json.dumps({"root": row["root"]}),
                ],
            )
            if process.stdout.readline() != b"ready\n":
                raise RuntimeError(
                    f"{host}: another managed preparation is active or its cache is unavailable: "
                    + process.stderr.read().decode(errors="replace")
                )

    def copy_prepared_package(self, source, destination, directory, *, timeout):
        """Prefer existing peer SSH access, with all processes owned by this session."""
        # Custom controller credentials may not be usable from the head. Retain
        # the transport-neutral relay when the connection or paths differ.
        if self.ssh.get("ssh_key") or self.ssh.get("ssh_options"):
            return False
        if self.mapped(source, directory) != self.mapped(destination, directory):
            return False
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", destination):
            return False
        user = self.ssh.get("ssh_user")
        if user and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user):
            return False
        target = (user + "@" if user else "") + destination
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10"]
        try:
            if self.session.execute(source, ["rsync", "--version"], timeout=15).returncode:
                return False
            if self.session.execute(source, [*ssh, target, "command -v rsync"], timeout=15).returncode:
                return False
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return False
        path = self.mapped(source, directory).rstrip("/") + "/"
        arguments = [
            "rsync",
            "--archive",
            "--no-owner",
            "--no-group",
            "--partial",
            "--protect-args",
            "--timeout=600",
            "--rsh",
            shlex.join(ssh),
            "--",
            path,
            target + ":" + path,
        ]
        result = host_command(
            self.session,
            source,
            arguments,
            feedback=get_feedback("flare", logger=logger),
            label=f"Prepared package: {source} → {destination} over existing peer SSH",
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(
                f"{source} → {destination}: prepared package transfer failed: " + result.stderr.decode(errors="replace")[-8192:]
            )
        return True

    def command(self, host, argv):
        if argv[:2] == ["python3", "-c"] and len(argv) == 5:
            settings = json.loads(argv[-1])
            mapped = self.mapped(host, settings)
            if argv[-2] == "run":
                mapped["argv"] = self.docker(host, settings["argv"], gpu=True)
                if settings.get("export_destination"):
                    mapped["export_destination"] = settings["export_destination"]
            return [*argv[:-1], json.dumps(mapped)]
        if argv[0] in ("ignition", "flare"):
            return self.docker(host, argv)
        return self.mapped(host, argv)

    def execute(self, host, argv, **kwargs):
        if (
            argv[:2] == ["python3", "-c"]
            and len(argv) == 4
            and kwargs.get("input_data") is not None
            and argv[2] == files("sparkrun_flare").joinpath("_prepare_host.py").read_text()
        ):
            settings = json.loads(kwargs["input_data"])
            kwargs["input_data"] = json.dumps(self.mapped(host, settings)).encode()
        return self.session.execute(host, self.command(host, argv), **kwargs)

    def open_process(self, host, argv):
        return self.session.open_process(host, self.command(host, argv))

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            containers = tuple(self.containers)
        # Killing an attached docker client does not stop its daemon container.
        # Remove only the unique containers owned by this preparation session.
        cleanup = None
        busy_hosts = set()
        try:
            cleanup = open_cluster_host_session(self.cluster, ssh_kwargs=self.ssh)
            for host, name in containers:
                try:
                    result = cleanup.execute(host, ["docker", "rm", "-f", name], timeout=20)
                except Exception as error:
                    busy_hosts.add(host)
                    logger.warning("Could not clean preparation container %s on %s: %s", name, host, error)
                    continue
                if result.returncode and b"No such container" not in result.stderr:
                    busy_hosts.add(host)
                    logger.warning(
                        "Could not remove preparation container %s on %s: %s", name, host, result.stderr.decode(errors="replace")
                    )
            for host in self.seeded_hosts:
                try:
                    host_call(
                        cleanup,
                        host,
                        "scrub",
                        {"root": self.facts[host]["root"], "key": self.key, "cleanup_checkpoint": host not in busy_hosts},
                    )
                except Exception as error:
                    logger.warning("Could not clear preparation credentials on %s: %s", host, error)
        finally:
            if cleanup is not None:
                cleanup.close()
            self.session.close()


def prepare_managed(context, facts, image, *, source_settings=None):
    from ._compat import scope_operation, preparation_address, stage_auxiliary_image
    from sparkrun.plugins import resolve_hf_token

    recipe = context.plan.recipe
    options = dict(recipe.plugin_item("flare")["prepare"])
    if context.options.strategy_options.get("flare_timeout") is not None:
        options["timeout"] = context.options.strategy_options["flare_timeout"]
    hosts = tuple(context.plan.host_list)
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    platform = facts[hosts[0]]["platform"]
    build = {**(source_settings or build_settings(recipe)), "platform": platform, "kind": "prepare"}
    offline = bool(context.plan.offline and context.plan.offline.offline)
    from ._compat import build_flare_image

    prep_image = build_flare_image(context, build)
    stage_auxiliary_image(context, prep_image)
    layout = (context.options.strategy_options or {}).get("flare_capture_layout")
    key = artifact_key(
        recipe, facts, image, preparation_image=prep_image, hosts=hosts, overrides=context.options.overrides, capture_layout=layout
    )
    state = {"managed": True, "facts": facts, "key": key, "image": image, "preparation_image": prep_image}
    if (context.options.strategy_options or {}).get("flare_rebuild"):
        key = uuid.uuid4().hex
        state["key"] = key
    head_address = preparation_address(context, ssh) if len(hosts) > 1 else None
    if context.options.dry_run:
        logger.info(
            "Flare managed preparation: %s%s; GPU 0 on %s; platform detected on target hosts; package cache %s",
            recipe.model,
            "@" + recipe.model_revision if recipe.model_revision else "",
            ", ".join(hosts),
            key,
        )
        if head_address:
            logger.info("Ignition export/join rendezvous: %s:%s (automatically discovered)", head_address, options.get("port") or 29630)
        if options.get("checkpoint_config"):
            logger.info("Ignition derived checkpoint config: %s", json.dumps(options["checkpoint_config"], sort_keys=True))
        if options.get("env"):
            logger.info("Ignition preparation environment names: %s", ", ".join(sorted(options["env"])))
        if len(hosts) > 1:
            for rank, host in enumerate(hosts):
                logger.info(
                    "%s: %s",
                    host,
                    context.plan.runtime.generate_node_command(
                        recipe, context.options.overrides, "<HEAD_IP>", len(hosts), rank, init_port=context.options.init_port
                    ),
                )
        return state
    base = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    session = ManagedSession(base, context.plan.cluster, ssh, facts, prep_image, key, len(hosts), env=options.get("env"))
    try:
        session.acquire()
        token = secrets.token_hex(32)
        hf_token = resolve_hf_token()
        from ._compat import preparation_seccomp

        seccomp = preparation_seccomp()
        for host in hosts:
            session.seeded_hosts.add(host)
            host_call(
                base, host, "seed", {"root": facts[host]["root"], "key": key, "token": token, "hf_token": hf_token, "seccomp": seccomp}
            )
        config = ROOT + "/private/" + key + "/config.toml"
        # Upstream generates and reuses its local development key on the head.
        # Only its public verification profile crosses the host boundary.
        script = (
            "import json; from ignition.cli.config import Configuration; from ignition.development import publisher, profile; "
            f"c=Configuration.load({config!r}); p=publisher(c); print(profile(c,p).read_text())"
        )
        result = base.execute(hosts[0], session.docker(hosts[0], ["python", "-c", script]), timeout=60)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        profile = json.loads(result.stdout)
        for host in hosts:
            host_call(base, host, "trust", {"root": facts[host]["root"], "key": key, "profile": profile})
        rendezvous = None
        if head_address:
            selected_port = host_call(base, hosts[0], "port", {"address": head_address, "port": options.get("port")})
            rendezvous = f"{head_address}:{selected_port}"
        capture = copy.deepcopy(recipe)
        capture.model = ROOT + "/packages/" + key
        capture.model_revision = None
        capture.container = image
        ignition = {k: v for k, v in options.items() if k not in {"timeout", "port", "rendezvous", "checkpoint_config", "env"}}
        source = recipe.model + ("@" + recipe.model_revision if recipe.model_revision else "")
        checkpoint = ROOT + "/checkpoints/" + key if options.get("checkpoint_config") else None
        ignition.update(
            model=checkpoint or source,
            executable="ignition",
            flare_executable="flare",
            config=config,
        )
        capture.plugin_items["flare"] = {**capture.plugin_item("flare"), "prepare": ignition}
        plan = plan_preparation(
            capture,
            list(hosts),
            rendezvous=rendezvous,
            overrides={
                **(context.options.overrides or {}),
                "publisher_keys": [ROOT + "/public/" + key + "/publisher.json"],
                "trust_store": ROOT + "/public/" + key + "/trust.toml",
            },
        )
        plan.settings["managed"] = True
        if layout:
            from .combined import capture_arguments

            destination = ROOT + "/groups/" + layout["group"] + "/" + key + "/core"
            flags = capture_arguments(layout, destination)
            command = list(plan.commands[0])
            index = command.index("--")
            command[index:index] = flags
            from dataclasses import replace

            plan = replace(plan, commands=(tuple(command), *plan.commands[1:]))
            plan.settings["export_destination"] = destination
            plan.settings["head_only"] = True

        def fetch_checkpoint():
            if layout:
                result = base.execute(
                    hosts[0],
                    session.docker(
                        hosts[0], ["python", "-c", files("sparkrun_flare").joinpath("_combined_container.py").read_text(), "check"]
                    ),
                    timeout=60,
                )
                if result.returncode:
                    raise RuntimeError(
                        "preparation image does not support combined capture: " + result.stderr.decode(errors="replace")[-8192:]
                    )
            session.configure_checkpoint_cache(context, hosts[0])
            logger.info("Ensuring the pinned HF checkpoint is cached on preparation head %s", hosts[0])
            command = session.docker(
                hosts[0],
                [
                    "python",
                    "-c",
                    files("sparkrun_flare").joinpath("_checkpoint.py").read_text(),
                    config,
                    source,
                    json.dumps(session.checkpoint_options(hosts[0], checkpoint, options.get("checkpoint_config", {}))),
                ],
            )
            result = host_command(
                base,
                hosts[0],
                command,
                feedback=get_feedback("flare", sctx=context.sctx, logger=logger),
                label=hosts[0] + ": ensure preparation checkpoint",
                timeout=options["timeout"],
            )
            if result.returncode:
                raise RuntimeError("checkpoint download failed: " + result.stderr.decode(errors="replace"))
            session.checkpoint_result(hosts[0], result)
            logger.info(result.stdout.decode(errors="replace").strip())

        execute_preparation(
            plan,
            session,
            timeout=options["timeout"],
            reuse=True,
            offline=offline,
            report=logger.info,
            before_capture=fetch_checkpoint,
        )
    finally:
        session.close()
    return state
