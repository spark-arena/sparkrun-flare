"""Single- and multi-host serving of pre-placed packages using Flare's Rust executable."""

from __future__ import annotations

import math
from pathlib import PurePosixPath
import shlex

from sparkrun.plugins import RuntimePlugin


# Serving options follow NVIDIA/hyperflare-inference 45e1c1ad, flare-cli/src/cli.rs.
# Preparation settings deliberately have no serving translation.
_FLAGS = {
    "deployment": "--deployment",
    "host": "--host",
    "port": "--port",
    "served_model_name": "--served-model-name",
    "max_num_seqs": "--max-concurrency",
    "memory_limit": "--memory-limit",
    "kv_cache_limit": "--kv-cache-limit",
    "api_key_file": "--api-key-file",
    "trust_store": "--trust-store",
    "scheduler_policy": "--scheduler-policy",
    "mtp_draft_tokens": "--mtp-draft-tokens",
    "mtp_adaptive_verification": "--mtp-adaptive-verification",
    "no_mtp_adaptive_verification": "--no-mtp-adaptive-verification",
    "prefix_cache_memory": "--prefix-cache-memory",
    "prefix_cache_disk": "--prefix-cache-disk",
    "prefix_cache_disk_limit": "--prefix-cache-disk-limit",
    "embedding_table_storage": "--embedding-table-storage",
    "embedding_table_cache_size": "--embedding-table-cache-size",
    "embedding_table_resident_scales": "--embedding-table-resident-scales",
    "verify_weights": "--verify-weights",
    "publisher_keys": "--publisher-keys",
    "dangerously_approve_key": "--dangerously-approve-key",
    "dangerously_accept_publisher": "--dangerously-accept-publisher",
    "pool_vram_memory": "--pool-vram-memory",
    "pool_ram_memory": "--pool-ram-memory",
    "roce_switch_only": "--roce-switch-only",
    "no_advertise": "--no-advertise",
    "bypass_performance_check": "--bypass-performance-check",
    "scheduler_terminal_value": "--scheduler-terminal-value",
    "scheduler_terminal_age_price": "--scheduler-terminal-age-price",
    "scheduler_checkpoint_extra_work_fraction": "--scheduler-checkpoint-extra-work-fraction",
    "no_embedding_table_resident_scales": "--no-embedding-table-resident-scales",
    "no_embedding_table_prefetch": "--no-embedding-table-prefetch",
    "embedding_table_workers": "--embedding-table-workers",
    "mtp_verification_token_budget": "--mtp-verification-token-budget",
    "mtp_max_verification_token_budget": "--mtp-max-verification-token-budget",
    "mtp_adaptive_verification_alpha": "--mtp-adaptive-verification-alpha",
    "lossless_kv_compression": "--lossless-kv-compression",
    "prefix_cache_drain_on_shutdown": "--prefix-cache-drain-on-shutdown",
    "prefix_cache_max_age": "--prefix-cache-max-age",
    "prefix_cache_pool": "--prefix-cache-pool",
    "prefix_cache_pool_ca": "--prefix-cache-pool-ca",
}
_BOOLS = frozenset(
    {
        "verify_weights",
        "mtp_adaptive_verification",
        "no_mtp_adaptive_verification",
        "embedding_table_resident_scales",
        "no_embedding_table_resident_scales",
        "no_embedding_table_prefetch",
        "roce_switch_only",
        "no_advertise",
        "bypass_performance_check",
    }
)
_POSITIVE_INTS = {"max_num_seqs", "mtp_verification_token_budget", "mtp_max_verification_token_budget", "embedding_table_workers"}
_FLOATS = {
    "scheduler_terminal_value",
    "scheduler_terminal_age_price",
    "scheduler_checkpoint_extra_work_fraction",
    "mtp_adaptive_verification_alpha",
}
_SIZES = {
    "memory_limit",
    "pool_vram_memory",
    "pool_ram_memory",
    "prefix_cache_memory",
    "prefix_cache_disk_limit",
    "embedding_table_cache_size",
}
_EQUAL_FLAGS = {"memory_limit", "pool_vram_memory", "pool_ram_memory", "prefix_cache_drain_on_shutdown"}
_HEAD_ONLY = {"host", "port", "served_model_name", "api_key_file", "no_advertise", "scheduler_policy", "bypass_performance_check"} | (
    _FLOATS - {"mtp_adaptive_verification_alpha"}
)
_PARALLELISM = ("tensor_parallel", "pipeline_parallel", "data_parallel", "expert_parallel", "context_parallel", "ep_size")
_UNSUPPORTED = {
    "prefix_cache_disk_transport": "upstream removed this option; omit it to use native disk cache transport",
    "max_model_len": "context capacity comes from the prepared package",
    "kv_cache_dtype": "cache precision comes from the prepared package",
    "dtype": "weight precision comes from the prepared package",
    "api_key": "use api_key_file with a mounted key file",
    "rank": "rank is assigned by the native launcher",
    "rendezvous": "rendezvous is assigned by the native launcher",
    "gpus": "this adapter uses visible GPU 0; select the host GPU through the executor",
    "max_concurrency": "use the portable max_num_seqs setting",
}
_CHOICES = {
    "scheduler_policy": {"balanced", "throughput"},
    "embedding_table_storage": {"disk", "ram"},
    "lossless_kv_compression": {"cpu", "gpu", "off"},
    "embedding_table_workers": {1, 2, 4, 8},
}
_APIS = ("chat_completions", "responses", "messages")


def _text(value, key: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"{key} must be a nonempty single-line string")
    return value


def _integer(value, key: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer >= {minimum}") from exc
    if result < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return result


class FlareRuntime(RuntimePlugin):
    """Serve one visible NVIDIA GPU per host using the native rank lifecycle."""

    runtime_name = "flare"
    requires_capability = frozenset({"cuda"})
    readiness_styles = ("openai-chat-stream-v1",)
    readiness_health_path = "/health"

    def runtime_metrics_spec(self, context):
        from sparkrun.plugins import RuntimeMetricRatio, RuntimeMetricsSpec
        from .metrics import decode_metrics

        return RuntimeMetricsSpec(
            "/metrics?format=json",
            decode_metrics,
            (
                RuntimeMetricRatio("flare.accepted_drafts_per_round", "accepted_drafts_total", "draft_rounds_total", "drafts/round"),
                RuntimeMetricRatio("flare.planned_draft_depth", "verification_drafts_total", "verification_rounds_total", "drafts/round"),
            ),
        )

    def default_executor(self):
        return "flare-docker"

    def default_executor_config(self):
        # The upstream image's executable ENTRYPOINT cannot run sleep/bash.
        return {"network": "host", "entrypoint": "", "gpu_access_mode": "gpus", "ulimit": ["nofile=65535:65535", "memlock=-1:-1"]}

    def default_image_for(self, host_hardware=None):
        from .builder import image_reference, parse_build

        return image_reference(parse_build({}))

    def resolve_container(self, recipe, *, host_hardware=None):
        from .builder import build_settings, image_reference

        return recipe.container or image_reference(build_settings(recipe))

    def get_extra_env(self):
        # Flare uses explicit paths; HF_HOME and XDG_CACHE_HOME do not configure it.
        return {}

    def known_config_keys(self):
        return (
            frozenset(_FLAGS)
            | frozenset(_UNSUPPORTED)
            | frozenset(_PARALLELISM)
            | {
                "package_filename",
                "roce_ring",
                "roce_chain",
                "gpu_memory_utilization",
            }
        )

    def serve_flag_map(self):
        return {**_FLAGS, "gpu_memory_utilization": "--memory-limit"}

    def native_api_options(self):
        return list(_APIS)

    def native_apis(self, recipe):
        if (recipe.metadata or {}).get("native_apis") is None:
            return list(_APIS)
        return super().native_apis(recipe)

    def version_commands(self):
        return {"flare": "flare --version"}

    def _resolve_executor(self):
        executor = super()._resolve_executor()
        if executor.executor_name != "flare-docker":
            raise ValueError("flare requires executor: flare-docker for coordinated shutdown; update the recipe/cluster executor")
        return executor

    def cluster_strategy(self):
        return "native"

    def native_rendezvous_port(self, recipe, overrides=None, *, num_nodes=1, init_port=25000):
        # Peers retry themselves. An empty TCP readiness probe is not a valid
        # Flare rank handshake; start peers immediately instead.
        return None

    def managed_rendezvous_flags(self):
        return ("--rank", "--rendezvous")

    def world_size(self, parallelism, *, recipe, cluster):
        for key in _PARALLELISM[1:]:
            if _integer(getattr(parallelism, key, 1), key) != 1:
                raise ValueError("flare supports tensor parallelism only, with one GPU per host")
        tp = _integer(parallelism.tensor_parallel, "tensor_parallel")
        self._validated_config(recipe, {"tensor_parallel": tp})
        return tp

    def _validated_config(self, recipe, overrides=None):
        config = recipe.build_config_chain(overrides)
        if not recipe.container and recipe.plugin_item("flare") is None and recipe.builder != "flare":
            raise ValueError("omit container with flare: {} (automatic source build), or set builder: flare")
        if recipe.builder == "flare" and set(recipe.builder_config or {}) - {"rebuild"}:
            raise ValueError("use flare.build instead of builder_config")
        if recipe.command:
            raise ValueError("flare uses structured serving options; command templates are not supported")
        tp = _integer(config.get("tensor_parallel") if config.get("tensor_parallel") is not None else 1, "tensor_parallel")
        if recipe.min_nodes > tp:
            raise ValueError("min_nodes cannot exceed tensor_parallel (one GPU per host)")
        if recipe.executor and recipe.executor != "flare-docker":
            raise ValueError("flare requires executor: flare-docker for coordinated shutdown")
        if tp > 16:
            raise ValueError("flare supports at most 16 hosts")
        if recipe.mode == "solo" and tp != 1:
            raise ValueError("single-GPU solo mode requires tensor_parallel: 1; use mode: cluster for multiple hosts")
        if recipe.mode == "cluster" and tp < 2:
            raise ValueError("cluster mode requires tensor_parallel >= 2")
        for key in ("roce_ring", "roce_chain", "roce_switch_only"):
            if config.get(key) is not None and not isinstance(config[key], bool):
                raise ValueError(f"{key} must be a boolean")
            if config.get(key) and tp < 2:
                raise ValueError(f"{key} requires multiple hosts")
        if config.get("roce_ring") and config.get("roce_chain"):
            raise ValueError("roce_ring and roce_chain conflict")
        for key in _PARALLELISM[1:]:
            value = config.get(key)
            if value is not None and _integer(value, key) != 1:
                raise ValueError("flare supports tensor parallelism only, with one GPU per host")
        for key, reason in _UNSUPPORTED.items():
            if config.get(key) is not None:
                raise ValueError(f"{key} is unsupported: {reason}")
        from .managed import is_managed, PACKAGE_MOUNT, TRUST_MOUNT

        from .download import is_published, MOUNT, primary_path

        managed = is_managed(recipe)
        published = is_published(recipe)
        if recipe.model_revision and not managed and not published:
            raise ValueError("model_revision is not used for pre-placed packages; select an immutable package directory")
        directory = (
            PACKAGE_MOUNT
            if managed
            else str(PurePosixPath(primary_path(recipe, 0, tp)).parent)
            if published
            else _text(recipe.model, "model")
        )
        root = PurePosixPath(directory)
        if not root.is_absolute() or root == PurePosixPath("/") or ".." in root.parts or root.suffix == ".safetensors":
            raise ValueError("model must be an absolute package directory; select its primary file with package_filename")
        filename = config.get("package_filename")
        filename = _text("model.safetensors" if filename is None else filename, "package_filename")
        if published and filename != "model.safetensors":
            raise ValueError("published cores use package_filename: model.safetensors")
        relative = PurePosixPath(filename)
        if relative.is_absolute() or ".." in relative.parts or filename in {".", ".."} or relative.suffix not in {"", ".safetensors"}:
            raise ValueError("package_filename must be a relative .safetensors or extensionless packed-core filename inside model")
        # Avoid a host-model-path remap that would invalidate this package's companions.
        path_override = getattr(recipe.cluster_config, "resolved_model_path", None)
        if path_override and path_override != directory:
            raise ValueError("set model to the package directory directly instead of cluster_config.resolved_model_path")

        values = {key: config.get(key) for key in _FLAGS}
        if managed:
            values["publisher_keys"] = values["publisher_keys"] or [TRUST_MOUNT + "/publisher.json"]
            values["trust_store"] = values["trust_store"] or TRUST_MOUNT + "/trust.toml"
            values["served_model_name"] = values["served_model_name"] or recipe.model
        if published:
            if values["served_model_name"] is None:
                values["served_model_name"] = recipe.model
            settings = recipe.plugin_item("flare")["download"]
            if values["deployment"] is not None and values["deployment"] != settings.get("deployment"):
                raise ValueError("published cores select deployment through flare.download.deployment")
            values["deployment"] = settings.get("deployment")
            if values["publisher_keys"] is not None or values["trust_store"] is not None:
                raise ValueError("published cores manage publisher_keys and trust_store inside the configured HF model cache")
            values["publisher_keys"] = values["publisher_keys"] or [
                MOUNT + "/flare/publishers/" + settings["publisher_fingerprint"] + ".json"
            ]
            values["trust_store"] = values["trust_store"] or MOUNT + "/flare/trust.toml"
            first, second = values["dangerously_approve_key"], values["dangerously_accept_publisher"]
            if (first is None) != (second is None):
                raise ValueError("dangerously_approve_key and dangerously_accept_publisher must be supplied together")
            if first is not None and (first != settings["publisher_fingerprint"] or second != settings["publisher_namespace"]):
                raise ValueError("publisher acceptance must match flare.download's expected fingerprint and namespace")
        values["host"] = values["host"] if values["host"] is not None else "0.0.0.0"
        values["port"] = _integer(values["port"] if values["port"] is not None else 8000, "port")
        if values["port"] > 65535:
            raise ValueError("port must be between 1 and 65535")
        for key in _POSITIVE_INTS | {"mtp_draft_tokens"}:
            if values[key] is not None:
                values[key] = _integer(values[key], key, 0 if key == "mtp_draft_tokens" else 1)
        for key in _BOOLS:
            if values[key] is not None and not isinstance(values[key], bool):
                raise ValueError(f"{key} must be a boolean")
        for first, second in (
            ("mtp_adaptive_verification", "no_mtp_adaptive_verification"),
            ("embedding_table_resident_scales", "no_embedding_table_resident_scales"),
            ("mtp_verification_token_budget", "mtp_max_verification_token_budget"),
        ):
            if values[first] and values[second]:
                raise ValueError(f"{first} and {second} conflict")
        if values["prefix_cache_pool_ca"] is not None and not values["prefix_cache_pool"]:
            raise ValueError("prefix_cache_pool_ca requires prefix_cache_pool")
        if values["kv_cache_limit"] is not None:
            limit = values["kv_cache_limit"]
            if isinstance(limit, str) and limit in {"auto", "memory", "context", "concurrency"}:
                pass
            elif (type(limit) is int or isinstance(limit, str) and limit.isascii() and limit.isdecimal()) and 0 < int(limit) < 2**64:
                values["kv_cache_limit"] = str(int(limit))
            else:
                raise ValueError("kv_cache_limit must be one of auto, memory, context, concurrency, or a positive 64-bit token count")
        for key, choices in _CHOICES.items():
            if values[key] is not None and (not isinstance(values[key], (str, int)) or values[key] not in choices):
                raise ValueError(f"{key} must be one of {', '.join(map(str, sorted(choices)))}")
        for key in _FLOATS:
            value = values[key]
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be a finite number") from exc
            if isinstance(value, bool) or not math.isfinite(number) or number < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")
            if key == "mtp_adaptive_verification_alpha" and number == 0:
                raise ValueError(f"{key} must be greater than zero")
            if key == "scheduler_checkpoint_extra_work_fraction" and number > 1:
                raise ValueError(f"{key} must be between zero and one")
            values[key] = number
        fraction = config.get("gpu_memory_utilization")
        if fraction is not None:
            if values["memory_limit"] is not None:
                raise ValueError("choose memory_limit or gpu_memory_utilization, not both")
            if isinstance(fraction, bool):
                raise ValueError("gpu_memory_utilization must be a fraction > 0 and <= 1")
            try:
                fraction = float(fraction)
            except (TypeError, ValueError) as exc:
                raise ValueError("gpu_memory_utilization must be a fraction > 0 and <= 1") from exc
            if not 0 < fraction <= 1:
                raise ValueError("gpu_memory_utilization must be a fraction > 0 and <= 1")
            values["memory_limit"] = str(fraction)
        publishers = values["publisher_keys"]
        if publishers is not None:
            if isinstance(publishers, str):
                publishers = [publishers]
            if not isinstance(publishers, list):
                raise ValueError("publisher_keys must be a path or list of paths")
            values["publisher_keys"] = [_text(path, "publisher_keys") for path in publishers]
        for key, value in values.items():
            if (
                value is not None
                and key not in _BOOLS
                and key not in (_POSITIVE_INTS | _FLOATS | {"port", "mtp_draft_tokens", "publisher_keys"})
            ):
                if key in _SIZES and isinstance(value, (int, float)) and not isinstance(value, bool):
                    values[key] = str(value)
                else:
                    _text(value, key)
        return root / relative, values

    def validate_recipe(self, recipe):
        issues = super().validate_recipe(recipe)
        try:
            self._validated_config(recipe)
        except (TypeError, ValueError) as exc:
            issues.append(self.recipe_error(str(exc)))
        return issues

    def prepare(self, recipe, hosts, config=None, dry_run=False, transfer_mode="auto", overrides=None):
        self._validated_config(recipe, overrides)
        self._validate_topology(recipe, overrides, len(hosts))

    def prepare_build(self, recipe, hosts, config=None, dry_run=False, transfer_mode="auto", overrides=None):
        # Image preparation can target one busy host of a multi-host recipe.
        # Capture/run still validate placement and full TP topology elsewhere.
        self._validated_config(recipe, overrides)

    def _validate_topology(self, recipe, overrides, num_nodes, placement=None):
        config = recipe.build_config_chain(overrides)
        tp = _integer(config.get("tensor_parallel") if config.get("tensor_parallel") is not None else 1, "tensor_parallel")
        if num_nodes != tp:
            raise ValueError(f"flare requires exactly {tp} hosts for tensor_parallel: {tp}, one GPU per host")
        if placement is not None:
            slots = placement.by_rank
            if len(slots) != tp or len({slot.host for slot in slots}) != tp:
                raise ValueError("flare requires one rank on each distinct host")

    def _run_cluster(self, hosts, image, serve_command="", recipe=None, overrides=None, **kwargs):
        executor = self._resolve_executor()
        if executor.config.network != "host":
            raise ValueError("multi-host flare requires executor_config.network: host")
        if not executor.config.privileged and not any(
            str(device).split(":")[0] == "/dev/infiniband" for device in executor.config.devices or ()
        ):
            raise ValueError("multi-host flare requires /dev/infiniband in executor_config.devices")
        return self._run_native_cluster(hosts, image, serve_command, recipe, overrides, **kwargs)

    def _stop_solo(self, host, cluster_id="sparkrun0", config=None, dry_run=False):
        from ._compat import stop_ranked

        return stop_ranked(self._resolve_executor(), [host], cluster_id, config, dry_run, solo=True)

    def _stop_cluster(self, hosts, cluster_id, config=None, dry_run=False, **kwargs):
        # Unlike the base native stop helper, propagate teardown failures.
        from ._compat import stop_ranked

        return stop_ranked(self._resolve_executor(), hosts, cluster_id, config, dry_run)

    def generate_node_command(
        self, recipe, overrides, head_ip, num_nodes, node_rank, init_port=25000, skip_keys=frozenset(), hosts=None, placement=None
    ):
        self._validate_topology(recipe, overrides, num_nodes, placement)
        if not 0 <= node_rank < num_nodes or num_nodes < 2:
            raise ValueError("invalid multi-host rank")
        import re

        address = _text(head_ip, "head_ip")
        # Core's native dry-run uses this sentinel; materialization can supply
        # a hostname, which Flare's TCP rendezvous resolves at execution time.
        if address != "<HEAD_IP>" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", address):
            raise ValueError("head_ip must be an IPv4 address or hostname")
        port = _integer(init_port, "init_port")
        if port > 65535:
            raise ValueError("init_port must be <= 65535")
        command = self._command(recipe, overrides, skip_keys, peer=node_rank > 0, rank=node_rank)
        command += " " + shlex.join(["--rank", str(node_rank), "--rendezvous", f"{address}:{port}"])
        for key in ("roce_ring", "roce_chain"):
            if recipe.build_config_chain(overrides).get(key):
                command += " --" + key.replace("_", "-")
        return command

    def generate_command(self, recipe, overrides, is_cluster, num_nodes=1, head_ip=None, skip_keys=frozenset()):
        self._validate_topology(recipe, overrides, num_nodes)
        if is_cluster:
            return self.generate_node_command(recipe, overrides, head_ip or "127.0.0.1", num_nodes, 0, skip_keys=skip_keys)
        if num_nodes != 1:
            raise ValueError("multi-host packages require cluster mode")
        return self._command(recipe, overrides, skip_keys)

    def _command(self, recipe, overrides, skip_keys, *, peer=False, rank=0):
        package, values = self._validated_config(recipe, overrides)
        # exec preserves the serving PID tracked by Sparkrun's shared lifecycle.
        from .download import is_published, MOUNT, primary_path
        from .managed import is_managed

        published = is_published(recipe)
        managed = is_managed(recipe)
        world = _integer(recipe.build_config_chain(overrides).get("tensor_parallel") or 1, "tensor_parallel")
        if published:
            package = primary_path(recipe, rank, world)
        argv = ["exec", "flare", "run", str(package), "--gpus", "0"]
        if published:
            argv += ["--config", MOUNT + "/flare/config.toml", "--offline", "--tensor-parallel", str(world)]
        elif managed:
            # Every selected host already has its independently verified core.
            # Native peer startup still opens a model store; its scratch store
            # must be writable for the host UID used by the Docker executor.
            argv += ["--core-cache", "/tmp/sparkrun-flare-cores", "--offline", "--tensor-parallel", str(world)]
        if (published or managed) and world > 1:
            argv.append("--prestaged")
        skip = set(skip_keys)
        if peer:
            skip.update(_HEAD_ONLY)
        if "gpu_memory_utilization" in skip:
            skip.add("memory_limit")
        for key, flag in _FLAGS.items():
            value = values[key]
            if key in skip or value is None:
                continue
            if key in _BOOLS:
                if value:
                    argv.append(flag)
            elif key == "publisher_keys":
                for path in value:
                    argv.extend([flag, path])
            elif key in _EQUAL_FLAGS:
                argv.append(f"{flag}={value}")
            else:
                argv.extend([flag, str(value)])
        return shlex.join(argv)
