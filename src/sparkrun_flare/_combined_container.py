"""Version-checked native assembly; CPU-only, with no upstream source modifications."""

import inspect
import json
from pathlib import Path
import subprocess
import sys


def check():
    # The pinned Ignition unified-export driver uses these same internal options.
    # Check actual parser/API capability; never mutate or monkeypatch its source.
    from ignition.cli import _parser
    from ignition.preparation.core_snapshot import export_options, payload_assemble_lcm

    args = _parser().parse_args([
        "export", "fixture/model", "--_lcm-shards", "12", "--_lcm-atom-dir", "/tmp/atoms",
        "--_export-destination", "/tmp/core",
    ])
    if args.lcm_shards != 12 or not callable(payload_assemble_lcm):
        raise RuntimeError("Ignition lacks the native multi-deployment export interface")
    if not {"lcm_shards", "lcm_atom_dir"}.issubset(inspect.signature(export_options).parameters):
        raise RuntimeError("Ignition export options lack canonical LCM weight controls")
    return {"adapter": 1, "lcm_export": True}


def verify(primary, profile, tp, rank):
    result = subprocess.run([
        "sparkrun-flare-core", "verify", str(primary), str(profile), str(tp), str(rank),
    ], capture_output=True, timeout=86400)
    if result.returncode:
        raise RuntimeError("native combined-core verification failed: " + result.stderr.decode(errors="replace")[-4096:])
    value = json.loads(result.stdout)
    if value.get("tensor_parallel") != tp or value.get("rank") != rank:
        raise ValueError("native verifier selected a different deployment/rank")
    return value


def assemble(settings):
    from ignition.cli.config import Configuration
    from ignition.development import publisher, profile
    from ignition.preparation.core_snapshot import payload_assemble_lcm

    config = Configuration.load(settings["config"])
    signer = publisher(config)
    public = json.loads(profile(config, signer).read_text())
    profiles = []
    for member in settings["members"]:
        for row in json.loads(Path(member["profile"]).read_text()):
            if row not in profiles:
                profiles.append(row)
    if not profiles or any(p.get("namespace") != "local-development" or p.get("development") is not True for p in profiles):
        raise ValueError("combined local preparation requires local development signers")
    output = Path(settings["output"])
    if output.exists() or output.is_symlink():
        raise ValueError("combined destination must be a new immutable directory")
    # Native assembly verifies source signatures and preparation/weight compatibility.
    payload_assemble_lcm(
        [m["source"] for m in settings["members"]], output, publisher=signer, profiles=profiles,
        accepted="local-development", target_accepted=signer.namespace,
    )
    public_path = output / "publisher.json"
    public_path.write_text(json.dumps(public, sort_keys=True) + "\n")
    plans = []
    for member in settings["members"]:
        tp, prepare = member["tensor_parallel"], member["prepare"]
        for rank in range(tp):
            value = verify(output / "model.safetensors", public_path, tp, rank)
            contract = value.get("contract") or {}
            for setting, field in (("prefill_chunk_size", "prefill_chunk_size"), ("max_concurrency", "max_active")):
                if setting in prepare and contract.get(field) != prepare[setting]:
                    raise ValueError(f"TP{tp} captured {field} differs from its recipe")
            plans.append(value)
    if len({(p["core_id"], p["envelope_sha256"]) for p in plans}) != 1:
        raise ValueError("combined deployment identities differ")
    provenance = {"version": 1, "combined": settings["combined"], "selection": plans,
                  "source": [m["record"] for m in settings["members"]]}
    (output / "sparkrun-artifact.json").write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
    return {"profile": public, "core_id": plans[0]["core_id"], "plans": plans}


if __name__ == "__main__":
    try:
        print(json.dumps(check() if sys.argv[1] == "check" else assemble(json.load(sys.stdin))))
    except Exception as error:
        print("Combined preparation failed: " + str(error), file=sys.stderr)
        sys.exit(1)
