"""Controller-local consent for authenticated publisher and signing-key pairs."""

import hashlib
import json
from pathlib import Path
import sys


def trust_path(context):
    from sparkrun.core.config import get_config_root

    return get_config_root(getattr(context.sctx, "variables", None)) / "flare" / "publishers.json"


def interactive():
    return sys.stdin.isatty()


def _read(path):
    if not path.exists():
        return {"version": 1, "publishers": []}
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("publishers"), list):
        raise ValueError("invalid Flare publisher trust store: " + str(path))
    return value


def authorize(context, options, plan, *, explicit=False):
    """Ask only after native verification; recipes and general --trust cannot grant this consent."""
    from sparkrun.utils.fs import atomic_private_write, file_lock

    publisher = plan["publisher"]
    public_key = bytes(publisher["public_key"])
    if len(public_key) != 32 or publisher.get("development") is not False:
        raise ValueError("expected an authenticated production publisher key")
    fingerprint = hashlib.sha256(public_key).hexdigest()
    namespace = publisher["namespace"]
    if fingerprint != options["publisher_fingerprint"] or namespace != options["publisher_namespace"]:
        raise ValueError("authenticated publisher differs from flare.download's expected fingerprint and namespace")
    path = Path(trust_path(context))
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(path.with_suffix(".lock")):
        store = _read(path)
        for row in store["publishers"]:
            if row.get("namespace") == namespace and row.get("fingerprint") == fingerprint:
                if row.get("public_key") != publisher["public_key"]:
                    raise ValueError("stored Flare publisher key does not match its fingerprint")
                return
        if not explicit:
            if not interactive():
                raise RuntimeError(
                    "publisher trust requires an interactive confirmation; for unattended use pass "
                    "-o dangerously_approve_key=" + fingerprint + " -o dangerously_accept_publisher=" + namespace
                )
            import click

            click.echo("Flare model publisher", err=True)
            click.echo("Publisher: " + publisher["name"] + " (" + namespace + ")", err=True)
            click.echo("Fingerprint (SHA-256): " + fingerprint, err=True)
            click.echo("Model: " + context.plan.recipe.model, err=True)
            if plan.get("official_source"):
                click.echo("Signed source: " + plan["official_source"], err=True)
            license = plan.get("license") or {}
            if license.get("name"):
                click.echo("License: " + license["name"], err=True)
            if license.get("link"):
                click.echo("License terms: " + license["link"], err=True)
            click.echo("Acceptance trusts future Flare cores signed by this publisher and fingerprint.", err=True)
            if not click.confirm("Trust this publisher and fingerprint and accept the model's license terms?", default=False, err=True):
                raise RuntimeError("Flare publisher trust declined; model payloads were not downloaded")
        store["publishers"].append(
            {"namespace": namespace, "fingerprint": fingerprint, "name": publisher["name"], "public_key": publisher["public_key"]}
        )
        atomic_private_write(path, json.dumps(store, indent=2) + "\n")
