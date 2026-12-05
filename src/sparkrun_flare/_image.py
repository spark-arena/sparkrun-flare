"""Standard-library image identities shared by the runtime and image-publishing CI."""

import hashlib
import json
from pathlib import Path

DEFAULT_GIT_URL = "https://github.com/NVIDIA/hyperflare-inference.git"
IMAGE_REPOSITORY = "ghcr.io/spark-arena/sparkrun-flare"


def definition(settings, dockerfile, assets):
    return {
        "format": 5,
        "kind": settings.get("kind", "serve"),
        **{key: settings[key] for key in ("git_url", "git_revision", "platform")},
        "dockerfile": hashlib.sha256(dockerfile.encode()).hexdigest(),
        "native_assets": {name: hashlib.sha256(source.encode()).hexdigest() for name, source in assets.items()},
        **({key: settings[key] for key in ("recipes_git_url", "recipes_git_revision")} if settings.get("kind") == "prepare" else {}),
    }


def published_reference(identity, repository=IMAGE_REPOSITORY):
    if identity["kind"] != "serve" or identity["git_url"] != DEFAULT_GIT_URL:
        return None
    # Both platform manifests share this tag; their own labels retain platform.
    portable = {key: value for key, value in identity.items() if key != "platform"}
    digest = hashlib.sha256(json.dumps(portable, sort_keys=True).encode()).hexdigest()[:24]
    return f"{repository}:git-{digest}"


def source_assets(directory=None):
    root = Path(directory) if directory else Path(__file__).parent
    return (root / "Serve.Dockerfile").read_text(), {name: (root / name).read_text() for name in ("core.rs", "rank-local.patch")}
