"""Resolve the latest compatible public serving image without a Docker daemon."""

import hashlib
import json
import re
from urllib.request import Request, urlopen

from ._image import IMAGE_REPOSITORY, definition, source_assets
from ._serving_policy import compatible_serving_engine

BASE = "https://ghcr.io/v2/spark-arena/sparkrun-flare"
TOKEN = "https://ghcr.io/token?service=ghcr.io&scope=repository:spark-arena/sparkrun-flare:pull"
MEDIA = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)


def document(url, token=None, digest=None):
    headers = {"Accept": MEDIA}
    if token:
        headers["Authorization"] = "Bearer " + token
    with urlopen(Request(url, headers=headers), timeout=10) as response:
        data = response.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("registry metadata exceeds 4 MiB")
    actual = "sha256:" + hashlib.sha256(data).hexdigest()
    if digest is not None and (not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or actual != digest):
        raise ValueError("registry metadata digest mismatch")
    return json.loads(data), actual


def latest(settings, *, repository=IMAGE_REPOSITORY):
    """Return an immutable index reference and its compatible upstream revision."""
    if not re.fullmatch(r"ghcr\.io/[a-z0-9._-]+/[a-z0-9._/-]+", repository):
        raise ValueError("image repository must be a lowercase GHCR repository without a tag")
    base = "https://ghcr.io/v2/" + repository.removeprefix("ghcr.io/")
    token_url = "https://ghcr.io/token?service=ghcr.io&scope=repository:" + repository.removeprefix("ghcr.io/") + ":pull"
    token = document(token_url)[0]["token"]
    index, index_digest = document(base + "/manifests/latest", token)
    os_name, architecture = settings["platform"].split("/")
    platforms = {(item.get("platform", {}).get("os"), item.get("platform", {}).get("architecture")) for item in index.get("manifests", [])}
    if not {("linux", "amd64"), ("linux", "arm64")} <= platforms:
        raise ValueError("latest serving image is not a complete ARM64/AMD64 publication")
    selected = next(
        item
        for item in index["manifests"]
        if item.get("platform", {}).get("os") == os_name and item.get("platform", {}).get("architecture") == architecture
    )
    manifest = document(base + "/manifests/" + selected["digest"], token, selected["digest"])[0]
    config_digest = manifest["config"]["digest"]
    config = document(base + "/blobs/" + config_digest, token, config_digest)[0]
    identity = json.loads(config["config"]["Labels"]["io.sparkrun.flare.build"])
    revision = identity["git_revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("published serving image does not record an immutable upstream commit")
    dockerfile, assets = source_assets()
    expected = definition({**settings, "kind": "serve", "git_revision": revision}, dockerfile, assets)
    if config.get("os") != os_name or config.get("architecture") != architecture:
        raise ValueError("latest serving image has the wrong architecture")
    if identity == expected:
        return {"git_revision": revision, "prebuilt_image": repository + "@" + index_digest}
    if compatible_serving_engine(identity, expected):
        return {"git_revision": revision, "serving_base_image": repository + "@" + index_digest, "serving_base_identity": identity}
    raise ValueError("latest serving image is incompatible with this plugin's engine contract")
