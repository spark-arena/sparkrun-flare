"""Closed serving-engine compatibility contract, shared with host builders."""

import re

# These published definitions build the same Flare executable/runtime as the
# engine recipe below. Their obsolete helper/notices are replaced by augmentation.
# Source snapshots: format 5 at the plugin's original serving implementation;
# format 6 immediately before separating the engine and helper build stages.
LEGACY_ENGINES = {
    (
        5,
        "64bc74217ce2887912c64b4a7a3ec281b540625c126b9342aa49b0390f481787",
    ): "345b6d5d87e348f19f5d5688dfd63bf26cb0fd4d5300bdb28baa9ec9170b4423",
    (
        6,
        "eb151f8b849ce24ba15ecf443d1f741e44102491e720d73c49dcdcd5cdff6c5d",
    ): "345b6d5d87e348f19f5d5688dfd63bf26cb0fd4d5300bdb28baa9ec9170b4423",
}


# This engine recipe changes only the CLI smoke check, from help visibility to
# parser acceptance of the now-hidden --prestaged option. Its executable/runtime
# is unchanged. Preserve reuse of the previous format-7 and legacy engines.
PREVIOUS_ENGINE_RECIPE = "345b6d5d87e348f19f5d5688dfd63bf26cb0fd4d5300bdb28baa9ec9170b4423"
PARSER_CHECK_ENGINE_RECIPE = "a02a8dfcf74f4fb5a1c9d102a1181d9f4fe68894764bcaae0f528c7412e163c6"


# Older revisions receive an empty, unused directory for the new source COPY;
# their compiler/runtime options are unchanged. Revisions requiring flare-code
# could not build with the earlier recipe, so no such old engine can be reused.
OPTIONAL_CODE_ENGINE_RECIPE = "1f9f5b2c7354aff47427a987401648cae17fd83441c72a6d79fa13ac2f3f7407"


def _engine_contract(engine):
    if any(engine == {"version": 1, "recipe": recipe} for recipe in (PARSER_CHECK_ENGINE_RECIPE, OPTIONAL_CODE_ENGINE_RECIPE)):
        return {"version": 1, "recipe": PREVIOUS_ENGINE_RECIPE}
    return engine


def compatible_serving_engine(candidate, expected):
    if not isinstance(candidate, dict) or expected.get("kind") != "serve":
        return False
    if any(candidate.get(key) != expected.get(key) for key in ("kind", "git_url", "git_revision", "platform")):
        return False
    assets = candidate.get("native_assets")
    if not isinstance(assets, dict) or set(assets) != {"core.rs"} or not re.fullmatch(r"[0-9a-f]{64}", str(assets["core.rs"])):
        return False
    if type(candidate.get("format")) is not int or not isinstance(candidate.get("dockerfile"), str):
        return False
    engine = expected.get("engine")
    if not isinstance(engine, dict) or engine.get("version") != 1:
        return False
    if candidate.get("format") == 7:
        return _engine_contract(candidate.get("engine")) == _engine_contract(engine)
    return LEGACY_ENGINES.get((candidate.get("format"), candidate.get("dockerfile"))) == _engine_contract(engine).get("recipe")
