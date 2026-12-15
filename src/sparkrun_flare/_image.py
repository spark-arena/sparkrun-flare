"""Standard-library image identities shared by the runtime and image-publishing CI."""

import hashlib
import json
from pathlib import Path

DEFAULT_GIT_URL = "https://github.com/NVIDIA/hyperflare-inference.git"
IMAGE_REPOSITORY = "ghcr.io/spark-arena/sparkrun-flare"
PREPARE_IMAGE_REPOSITORY = IMAGE_REPOSITORY + "-prepare"
DEFAULT_RECIPES_GIT_URL = "https://github.com/local-inference-lab/hyperflare-recipes.git"
DEFAULT_RECIPES_GIT_REVISION = "main"


def container_assets(directory=None, *, kind="serve"):
    root = Path(directory) if directory else Path(__file__).parent
    return {
        **{name: (root / "container" / name).read_text() for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")},
        "collect.py": (root / "_container_notices.py").read_text(),
        **(
            {
                "prepare-project.py": (root / "_prepare_project.py").read_text(),
                **{
                    name: (root / "container" / name).read_text()
                    for name in (
                        "python-license-supplements.json",
                        "nvidia-ml-py-13.620.70-LICENSE",
                        "tokenizers-0.23.2-LICENSE",
                    )
                },
                "PrepareOverlay.Dockerfile": (root / "PrepareOverlay.Dockerfile").read_text(),
            }
            if kind == "prepare"
            else {
                "ServeOverlay.Dockerfile": (root / "ServeOverlay.Dockerfile").read_text(),
                "engine-policy.py": (root / "_serving_policy.py").read_text(),
            }
        ),
    }


# Closed compatibility snapshot for public recipes exported before portable
# image provenance. Do not extend it: new exports must retain repository@digest.
# Verified publication: git-3f238fdde5d7d78b36ae4e4f, upstream
# 1204b6d1e03941487feb877e937a622cb47aea5b. These are its index and ARM64
# manifest digests, respectively; neither is its image config digest.
LEGACY_PUBLISHED_IMAGE_DIGESTS = frozenset(
    {
        "sha256:398666e7bc70f0c385f5592c1a321e93563f4e278e933020a3936d71dc760e7d",
        "sha256:ede56fd97f2abb35b0ac37ed287cc3766124462f91edc680a1572eb909c47cce",
    }
)


def definition(settings, dockerfile, assets):
    return {
        "format": 6 if settings.get("kind") == "prepare" else 7,
        **(
            {
                "engine": {
                    "version": 1,
                    "recipe": hashlib.sha256(dockerfile.split("\n# SPARKRUN_FLARE_AUGMENTATION\n", 1)[0].encode()).hexdigest(),
                }
            }
            if settings.get("kind") != "prepare"
            else {}
        ),
        "kind": settings.get("kind", "serve"),
        **{key: settings[key] for key in ("git_url", "git_revision", "platform")},
        "dockerfile": hashlib.sha256(dockerfile.encode()).hexdigest(),
        "native_assets": {name: hashlib.sha256(source.encode()).hexdigest() for name, source in assets.items()},
        "container_assets": {
            name: hashlib.sha256(source.encode()).hexdigest()
            for name, source in container_assets(kind=settings.get("kind", "serve")).items()
        },
        **({key: settings[key] for key in ("recipes_git_url", "recipes_git_revision")} if settings.get("kind") == "prepare" else {}),
    }


def published_reference(identity, repository=None):
    if identity["kind"] not in {"serve", "prepare"} or identity["git_url"] != DEFAULT_GIT_URL:
        return None
    if identity["kind"] == "prepare" and not all(identity.get(key) for key in ("recipes_git_url", "recipes_git_revision")):
        return None
    repository = repository or (PREPARE_IMAGE_REPOSITORY if identity["kind"] == "prepare" else IMAGE_REPOSITORY)
    # Both platform manifests share this tag; their own labels retain platform.
    portable = {key: value for key, value in identity.items() if key != "platform"}
    digest = hashlib.sha256(json.dumps(portable, sort_keys=True).encode()).hexdigest()[:24]
    return f"{repository}:git-{digest}"


def preparation_base_identity(identity):
    """Only recipe source may differ when reusing a preparation environment."""
    return {key: value for key, value in identity.items() if key not in {"recipes_git_url", "recipes_git_revision"}}


def preparation_base_reference(identity, repository=PREPARE_IMAGE_REPOSITORY):
    if identity.get("kind") != "prepare" or identity.get("git_url") != DEFAULT_GIT_URL:
        return None
    portable = {key: value for key, value in preparation_base_identity(identity).items() if key != "platform"}
    digest = hashlib.sha256(json.dumps(portable, sort_keys=True).encode()).hexdigest()[:24]
    return f"{repository}:engine-{digest}"


def serving_base_reference(identity, repository=IMAGE_REPOSITORY):
    if identity.get("kind") != "serve" or identity.get("git_url") != DEFAULT_GIT_URL or not identity.get("engine"):
        return None
    engine = {key: identity[key] for key in ("git_url", "git_revision", "engine")}
    digest = hashlib.sha256(json.dumps(engine, sort_keys=True).encode()).hexdigest()[:24]
    return f"{repository}:engine-{digest}"


def source_assets(directory=None):
    root = Path(directory) if directory else Path(__file__).parent
    return (root / "Serve.Dockerfile").read_text(), {name: (root / name).read_text() for name in ("core.rs",)}
