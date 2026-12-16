"""Recipe-local preparation and activation through Sparkrun's plugin contracts."""

import copy
import json
import logging
import re

from sparkrun.plugins import (
    FunctionalRecipeItemHandler,
    PreparationStep,
    PreparedExecution,
    LaunchAssetPolicy,
    ActivationResult,
    get_feedback,
)
from .builder import build_settings, parse_build, resolve_build_source
from .preparation import execute_preparation, format_plan, parse_ignition, plan_preparation
from .runtime import FlareRuntime, _integer, _text
from .managed import is_managed, inventory
from .managed import prepare_managed as prepare_managed

logger = logging.getLogger(__name__)

# Container/checkpoint options are consumed by the managed adapter, never sent
# to Ignition as CLI flags. They participate in the managed artifact identity.
MANAGED_PREPARE_KEYS = {"checkpoint_config", "env"}


def managed_prepare_options(prepare):
    result = {}
    if "checkpoint_config" in prepare:
        config = prepare["checkpoint_config"]
        if not isinstance(config, dict) or not config:
            raise ValueError("flare.prepare.checkpoint_config must be a nonempty mapping")

        def validate(value):
            if isinstance(value, dict):
                if any(not isinstance(key, str) or not key for key in value):
                    raise ValueError("flare.prepare.checkpoint_config keys must be nonempty strings")
                for item in value.values():
                    validate(item)
            elif isinstance(value, list):
                for item in value:
                    validate(item)
            elif value is not None and type(value) not in (str, int, float, bool):
                raise ValueError("flare.prepare.checkpoint_config must contain JSON values")

        validate(config)
        try:
            result["checkpoint_config"] = json.loads(json.dumps(config, allow_nan=False))
        except (ValueError, TypeError) as error:
            raise ValueError("flare.prepare.checkpoint_config must contain finite JSON values") from error
    if "env" in prepare:
        env = prepare["env"]
        if not isinstance(env, dict):
            raise ValueError("flare.prepare.env must be a mapping of environment names to strings")
        for key, value in env.items():
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError("flare.prepare.env contains an invalid environment name")
            if key in {"HOME", "HF_TOKEN", "HF_HOME", "XDG_CACHE_HOME"}:
                raise ValueError(f"flare.prepare.env.{key} is managed by Sparkrun")
            if not isinstance(value, str) or any(char in value for char in "\x00\n\r"):
                raise ValueError("flare.prepare.env values must be single-line strings")
        result["env"] = dict(env)
    return result


def parse_flare(value, recipe):
    if recipe.runtime != "flare":
        raise ValueError("flare is only supported by runtime: flare")
    if not isinstance(value, dict):
        raise ValueError("flare must be a mapping")
    unknown = set(value) - {"version", "build", "prepare", "download"}
    if unknown:
        raise ValueError("unknown flare settings: " + ", ".join(sorted(unknown)))
    if type(value.get("version", 1)) is not int or value.get("version", 1) != 1:
        raise ValueError("flare.version must be 1")
    managed = not str(recipe.model).startswith("/")
    if managed and ("/" not in str(recipe.model) or "@" in str(recipe.model)):
        raise ValueError("model must be an HF repository ID (use model_revision separately) or an absolute prepared package directory")
    result = {"version": 1, "build": parse_build(value.get("build", {}))}
    if "download" in value:
        from .download import parse_download

        if recipe.plugin_item("ignition") is not None:
            raise ValueError("flare.download cannot be combined with model preparation")
        result["download"] = parse_download(value["download"], recipe)
    if "prepare" in value or (managed and "download" not in value):
        prepare = value.get("prepare", {})
        if not isinstance(prepare, dict):
            raise ValueError("flare.prepare must be a mapping")
        if managed and set(prepare) & {"model", "executable", "flare_executable", "config", "rendezvous"}:
            raise ValueError(
                "HF recipes use managed tooling and rendezvous discovery; set model/model_revision and optionally flare.prepare.port"
            )
        if not managed and set(prepare) & MANAGED_PREPARE_KEYS:
            raise ValueError("checkpoint_config and preparation env require managed HF preparation")
        options = managed_prepare_options(prepare) if managed else {}
        ignition = {key: item for key, item in prepare.items() if key not in {"rendezvous", "port", "timeout"} | MANAGED_PREPARE_KEYS}
        parsed = parse_ignition({"model": recipe.model, **ignition} if managed else ignition, recipe)
        if managed:
            parsed.pop("model")
        parsed.update(options)
        parsed["timeout"] = _integer(prepare.get("timeout", 7200), "flare.prepare.timeout")
        if "rendezvous" in prepare:
            parsed["rendezvous"] = _text(prepare["rendezvous"], "flare.prepare.rendezvous")
        if "port" in prepare:
            parsed["port"] = _integer(prepare["port"], "flare.prepare.port")
            if parsed["port"] > 65535:
                raise ValueError("flare.prepare.port must be between 1 and 65535")
        result["prepare"] = parsed
    return result


def validate_flare(value, recipe):
    errors = []
    if recipe.plugin_item("ignition") is not None:
        errors.append("use flare.prepare or top-level ignition, not both")
    if recipe.builder and recipe.builder != "flare":
        errors.append("flare recipes support only builder: flare (or omit builder)")
    if set(recipe.builder_config or {}) - {"rebuild"}:
        errors.append("use flare.build instead of builder_config")
    tp = _integer(recipe.build_config_chain().get("tensor_parallel") or 1, "tensor_parallel")
    if not recipe.container and value["build"]["platform"] == "linux/amd64" and tp > 1:
        errors.append("multi-host Flare requires Linux ARM64 (platform: auto or linux/arm64)")
    if is_managed(recipe):
        config = recipe.build_config_chain()
        if config.get("trust_store") or config.get("publisher_keys"):
            errors.append("HF recipes manage local-export trust automatically; external packages use an absolute model directory")
    return errors


def build_preparation(context):
    """Image-only build hook; never invoke Flare's capture/serve strategy."""
    from ._compat import detect_platform, scope_operation
    from .builder import build_settings, resolve_build_source, image_reference

    role = context.options.builder_context.get("kind", "serve")
    if role not in {"serve", "prepare"}:
        raise ValueError("Flare build kind must be serve or prepare")
    recipe = context.recipe
    recipe.builder = "flare"
    recipe.distribution_config.models.enabled = False
    if recipe.container and role == "serve":
        recipe.builder = ""  # Shared staging owns pulls/refresh of explicit registry images.
        return {"build_settings": {"kind": role}}
    scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    settings = {**build_settings(recipe), "kind": role}
    if settings["platform"] == "auto":
        settings["platform"] = detect_platform(context.plan.host_list, scoped.config, ssh, context.options.dry_run)
    settings = resolve_build_source(
        settings,
        cache_dir=getattr(scoped.config, "cache_dir", None),
        offline=bool(context.plan.offline and context.plan.offline.offline),
        dry_run=context.options.dry_run,
    )
    # The operation-local image also makes offline preflight check the intended
    # role's image instead of serving assets or the checkpoint weights.
    item = recipe.plugin_item("flare") or {}
    capacity_check = "download" in item and "prepare" in item
    recipe.container = (
        settings.get("serving_base_image") if role == "serve" and not capacity_check and not context.options.rebuild else None
    ) or image_reference(settings)
    return {"build_settings": settings, "managed_image": True}


FLARE_ITEM = FunctionalRecipeItemHandler(parse_item=parse_flare, validate_item=validate_flare)


class FlareExecutionStrategy:
    name = "flare"

    def preparation_steps(self, context):
        from ._compat import require_preparation_trust

        recipe = context.plan.recipe
        require_preparation_trust(context)
        issues = validate_flare(recipe.plugin_item("flare"), recipe)
        if issues:
            raise ValueError("; ".join(issues))
        runtime = FlareRuntime()
        runtime._validated_config(recipe, context.options.overrides)
        runtime._validate_topology(recipe, context.options.overrides, len(context.plan.host_list), context.plan.placement)
        if context.options.executor and context.options.executor != "flare-docker":
            raise ValueError("flare requires executor: flare-docker")
        if "prepare" in recipe.plugin_item("flare") and "download" not in recipe.plugin_item("flare"):
            for rank in getattr(context.plan.placement, "by_rank", ()):
                if rank.local_gpu != 0:
                    raise ValueError("flare.prepare requires placement on physical GPU 0")
        return (
            PreparationStep("flare.hosts", lambda ctx, receipts: inventory(ctx)),
            PreparationStep("flare.source", _resolve_source, requires=("flare.hosts",)),
            PreparationStep("flare.image", _prepare_image, requires=("flare.source",)),
            PreparationStep("flare.package", _prepare_package, requires=("flare.image",)),
        )

    def finalize_preparation(self, context, receipts):
        return PreparedExecution(
            strategy=self.name,
            assets=LaunchAssetPolicy(
                images_by_node=(receipts["flare.package"].get("image", receipts["flare.image"]),) * len(context.plan.host_list),
                # Exported packages are verified by Flare; core checkpoint
                # binding also assumes a built-in executor name.
                prepare_model=False,
                distribute_images=False,
                run_builder=False,
                sync_tuning=False,
                clear_page_cache=False,
            ),
            state=receipts["flare.package"],
            receipts=receipts,
        )

    def prepare_activation(self, context):
        from ._compat import prepare_runtime_activation

        return prepare_runtime_activation(context, context.prepared.state)

    def activate(self, context, receipt):
        import re

        runtime, kwargs = receipt
        info = {}
        revision = (
            (getattr(context.prepared, "state", None) or {})
            .get("source", context.prepared.receipts.get("flare.source", {}))
            .get("git_revision")
        )
        if not context.execution.plan.recipe.container and re.fullmatch(r"[0-9a-f]{40}", str(revision)):
            info["flare_git_revision"] = revision
        return ActivationResult(rc=runtime.run(**kwargs), runtime_info=info)


FLARE_STRATEGY = FlareExecutionStrategy()


def preparation_steps(context):
    """Preparation-only adapter for callers using the public recipe hook API."""
    return FLARE_STRATEGY.preparation_steps(context)


def _resolve_source(context, receipts):
    from ._compat import scope_operation

    recipe = context.plan.recipe
    settings = build_settings(recipe)
    from .resolution import has_preparation, source_mode
    from . import artifacts

    cached = (
        artifacts.lookup(context, receipts["flare.hosts"])
        if has_preparation(recipe) and not context.options.strategy_options.get("flare_rebuild")
        else None
    )
    if has_preparation(recipe) and source_mode(context) == "local" and cached is None:
        raise RuntimeError("no compatible local core is available")
    prefer_local = (
        cached is not None
        and source_mode(context) != "published"
        and (
            "download" not in recipe.plugin_item("flare")
            or source_mode(context) in {"local", "prepare"}
            or bool(context.plan.offline and context.plan.offline.offline)
        )
    )
    pinned = (context.options.strategy_options or {}).get("flare_resolved_source")
    if pinned:
        if cached and any(cached["source"].get(key) != pinned.get(key) for key in (
            "git_url", "git_revision", "recipes_git_url", "recipes_git_revision",
        )):
            raise ValueError("cached group capture uses different source revisions; use --rebuild")
        return {**settings, **pinned, **({"_local_artifact": cached, "_prefer_local": True} if cached else {})}
    if cached is not None and source_mode(context) != "published":
        return {**settings, **cached["source"], "_local_artifact": cached, "_prefer_local": prefer_local}
    if recipe.container and not is_managed(recipe):
        return settings
    settings["platform"] = next(iter(receipts["flare.hosts"].values()))["platform"]
    scoped, _ = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    resolved = resolve_build_source(
        settings,
        cache_dir=getattr(scoped.config, "cache_dir", None),
        offline=bool(context.plan.offline and context.plan.offline.offline),
        dry_run=context.options.dry_run,
        feedback=get_feedback("flare", sctx=context.sctx, logger=logger),
    )
    if cached is not None:
        resolved["_local_artifact"] = cached
    return resolved


def _prepare_image(context, receipts):
    from ._compat import stage_auxiliary_image, resolve_legacy_image_id

    recipe = context.plan.recipe
    cached = receipts.get("flare.source", {}).get("_local_artifact")
    if cached:
        reference = cached["image"]
        stage_auxiliary_image(context, reference, serving=True)
        return reference
    if recipe.container:
        reference = resolve_legacy_image_id(context, recipe.container)
    else:
        from ._compat import build_flare_image

        settings = {key: value for key, value in receipts["flare.source"].items() if not key.startswith("_")}
        platform = next(iter(receipts["flare.hosts"].values()))["platform"]
        reference = build_flare_image(context, {**settings, "platform": platform})
    stage_auxiliary_image(context, reference, serving=True)
    return reference


def _prepare_package(context, receipts):
    from ._compat import scope_operation, preparation_address
    from sparkrun.plugins import open_cluster_host_session

    recipe = context.plan.recipe
    image = receipts["flare.image"]
    facts = receipts["flare.hosts"]
    from .download import is_published, prepare_published

    from .resolution import acquire, has_preparation
    from .resolution import source_mode

    if (
        is_published(recipe)
        and not has_preparation(recipe)
        and "repository" not in recipe.plugin_item("flare")["download"]
        and source_mode(context) == "auto"
    ):
        return prepare_published(context, facts, image)
    if has_preparation(recipe) or is_published(recipe):
        return acquire(context, facts, image, receipts["flare.source"], cached=receipts["flare.source"].get("_local_artifact"))
    state = {"managed": False, "image": image}
    settings = recipe.plugin_item("flare").get("prepare")
    if settings is None:
        return state
    scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    rendezvous = settings.get("rendezvous")
    if len(context.plan.host_list) > 1 and not rendezvous:
        address = preparation_address(context, ssh)
        # Placeholder is display-only. No network discovery in a dry run.
        rendezvous = f"{'192.0.2.1' if context.options.dry_run else address}:{settings.get('port') or 29630}"
    capture = copy.deepcopy(recipe)
    capture.container = image
    capture.plugin_items["flare"]["prepare"].pop("port", None)
    plan = plan_preparation(capture, list(context.plan.host_list), rendezvous=rendezvous, overrides=context.options.overrides)
    if context.options.dry_run:
        logger.info("Flare package: verify and reuse, otherwise prepare:\n%s", format_plan(plan))
        return state
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    execute_preparation(
        plan,
        session,
        timeout=settings["timeout"],
        reuse=True,
        offline=bool(context.plan.offline and context.plan.offline.offline),
        report=logger.info,
    )
    return state
