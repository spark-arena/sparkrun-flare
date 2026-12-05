"""Controller-local consent for authenticated publisher and signing-key pairs."""

import hashlib
import json
from pathlib import Path


def trust_path(context):
    from sparkrun.core.config import get_config_root

    return get_config_root(getattr(context.sctx, "variables", None)) / "flare" / "publishers.json"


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
            from sparkrun.plugins import ConfirmationRequest, request_confirmation

            license = plan.get("license") or {}
            details = [
                ("Publisher", publisher["name"] + " (" + namespace + ")"),
                ("Fingerprint (SHA-256)", fingerprint),
                ("Model", context.plan.recipe.model),
            ]
            for label, value in (
                ("Signed source", plan.get("official_source")),
                ("License", license.get("name")),
                ("License terms", license.get("link")),
            ):
                if value:
                    details.append((label, value))
            details.append(("Trust scope", "Future Flare cores signed by this publisher and fingerprint"))
            request = ConfirmationRequest(
                source="flare",
                kind="publisher_trust",
                title="Flare model publisher",
                message="Trust this publisher and fingerprint and accept the model's license terms?",
                details=tuple(details),
                default=False,
            )
            response = request_confirmation(request, sctx=context.sctx)
            if not response.accepted:
                raise RuntimeError("Flare publisher trust declined; model payloads were not downloaded")
        store["publishers"].append(
            {"namespace": namespace, "fingerprint": fingerprint, "name": publisher["name"], "public_key": publisher["public_key"]}
        )
        atomic_private_write(path, json.dumps(store, indent=2) + "\n")
