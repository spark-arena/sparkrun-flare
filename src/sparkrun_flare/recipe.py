"""Recipe-local preparation and activation through Sparkrun's plugin contracts."""

import copy
import logging

from sparkrun.plugins import (
    FunctionalRecipeItemHandler,
    PreparationStep,
    PreparedExecution,
    LaunchAssetPolicy,
    ActivationResult,
    get_feedback,
)
from .builder import FlareBuilder, build_settings, image_reference, parse_build, resolve_build_source
from .preparation import execute_preparation, format_plan, parse_ignition, plan_preparation
from .runtime import FlareRuntime, _integer, _text
from .managed import is_managed, inventory, prepare_managed

logger = logging.getLogger(__name__)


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

        if "prepare" in value or recipe.plugin_item("ignition") is not None:
            raise ValueError("flare.download cannot be combined with model preparation")
        result["download"] = parse_download(value["download"], recipe)
    elif "prepare" in value or managed:
        prepare = value.get("prepare", {})
        if not isinstance(prepare, dict):
            raise ValueError("flare.prepare must be a mapping")
        if managed and set(prepare) & {"model", "executable", "flare_executable", "config", "rendezvous"}:
            raise ValueError(
                "HF recipes use managed tooling and rendezvous discovery; set model/model_revision and optionally flare.prepare.port"
            )
        ignition = {key: item for key, item in prepare.items() if key not in {"rendezvous", "port", "timeout"}}
        parsed = parse_ignition({"model": recipe.model, **ignition} if managed else ignition, recipe)
        if managed:
            parsed.pop("model")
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
    if recipe.builder_config:
        errors.append("use flare.build instead of builder_config")
    tp = _integer(recipe.build_config_chain().get("tensor_parallel") or 1, "tensor_parallel")
    if not recipe.container and value["build"]["platform"] == "linux/amd64" and tp > 1:
        errors.append("multi-host Flare requires Linux ARM64 (platform: auto or linux/arm64)")
    if is_managed(recipe):
        config = recipe.build_config_chain()
        if config.get("trust_store") or config.get("publisher_keys"):
            errors.append("HF recipes manage local-export trust automatically; external packages use an absolute model directory")
    return errors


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
        if "prepare" in recipe.plugin_item("flare"):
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
                images_by_node=(receipts["flare.image"],) * len(context.plan.host_list),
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
        revision = context.prepared.receipts.get("flare.source", {}).get("git_revision")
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
    if recipe.container and not is_managed(recipe):
        return settings
    settings["platform"] = next(iter(receipts["flare.hosts"].values()))["platform"]
    scoped, _ = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    return resolve_build_source(
        settings,
        cache_dir=getattr(scoped.config, "cache_dir", None),
        offline=bool(context.plan.offline and context.plan.offline.offline),
        dry_run=context.options.dry_run,
        feedback=get_feedback("flare", sctx=context.sctx, logger=logger),
    )


def _prepare_image(context, receipts):
    from ._compat import scope_operation, stage_auxiliary_image, resolve_legacy_image_id

    recipe = context.plan.recipe
    if recipe.container:
        reference = resolve_legacy_image_id(context, recipe.container)
    else:
        scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
        settings = receipts["flare.source"]
        platform = next(iter(receipts["flare.hosts"].values()))["platform"]
        reference = FlareBuilder().prepare(
            image_reference(settings),
            recipe,
            list(context.plan.host_list),
            config=scoped.config,
            transfer_mode=context.options.transfer_mode or "auto",
            ssh_kwargs=ssh,
            dry_run=context.options.dry_run,
            builder_context={
                "offline": bool(context.plan.offline and context.plan.offline.offline),
                "feedback": get_feedback("flare", sctx=context.sctx, logger=logger),
                "build_settings": {**settings, "platform": platform},
            },
        )
    stage_auxiliary_image(context, reference, serving=True)
    return reference


def _prepare_package(context, receipts):
    from ._compat import scope_operation, preparation_address
    from sparkrun.plugins import open_cluster_host_session

    recipe = context.plan.recipe
    image = receipts["flare.image"]
    facts = receipts["flare.hosts"]
    from .download import is_published, prepare_published

    if is_published(recipe):
        return prepare_published(context, facts, image)
    if is_managed(recipe):
        return prepare_managed(context, facts, image, source_settings=receipts["flare.source"])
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
