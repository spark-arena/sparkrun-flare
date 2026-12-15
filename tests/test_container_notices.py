"""Verify that shipped notices are copied from actual source and wheel contents."""

import importlib.metadata
import json

import pytest

from sparkrun_flare import _container_notices as notices


def distribution(root, name="fixture", *, license_file=True, vendored=True):
    info = root / (name + "-1.0.dist-info")
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\nLicense-Expression: MIT\n")
    files = [info.name + "/METADATA"]
    if license_file:
        (info / "LICENSE").write_text("Full fixture MIT terms and copyright\n")
        files.append(info.name + "/LICENSE")
    if vendored:
        path = root / name / "licenses/BSD-3-Clause.txt"
        path.parent.mkdir(parents=True)
        path.write_text("Full vendored BSD terms\n")
        files.append(name + "/licenses/BSD-3-Clause.txt")
    (info / "direct_url.json").write_text(
        json.dumps(
            {"url": "https://user:secret@example.org/source.git?token=secret#fragment", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
        )
    )
    (info / "RECORD").write_text("\n".join(name + ",," for name in files) + "\n")
    return importlib.metadata.PathDistribution(info)


def test_python_inventory_copies_full_metadata_and_nested_license_texts(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    rows = notices.python_packages(output, distributions=[distribution(tmp_path / "site-packages")])
    (row,) = rows
    assert row["name"] == "fixture" and row["version"] == "1.0" and row["license_expression"] == "MIT"
    assert len(row["license_files"]) == 2
    assert all((output / path).is_file() for path in row["license_files"])
    assert (output / "python/fixture-1.0/fixture/licenses/BSD-3-Clause.txt").read_text() == "Full vendored BSD terms\n"
    assert row["source"] == {"url": "https://example.org/source.git", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    assert "secret" not in (output / "python-packages.json").read_text()
    assert (output / "python/fixture-1.0/METADATA").is_file()


def test_missing_python_license_text_blocks_publication_and_leaves_inventory(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="fixture==1.0"):
        notices.python_packages(output, distributions=[distribution(tmp_path / "site", license_file=False, vendored=False)])
    assert json.loads((output / "python-packages.json").read_text())[0]["license_files"] == []


def native_fixture(root):
    source = root / "source"
    for relative in (
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "helios/licenses/PyTorch.txt",
        "third_party/rust/packages.json",
        "sparkrun-container/LICENSE",
        "sparkrun-container/NOTICE",
        "sparkrun-container/THIRD_PARTY_NOTICES.md",
        "sparkrun-container/build.json",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("text for " + relative)
    sysroot = root / "rust"
    path = sysroot / "share/doc/rust/COPYRIGHT-library.html"
    path.parent.mkdir(parents=True)
    path.write_text("compiler-specific library notices")
    return source, sysroot


def test_native_bundle_preserves_upstream_plugin_and_actual_toolchain_notices(tmp_path, monkeypatch):
    source, sysroot = native_fixture(tmp_path)
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *args, **kwargs: "rustc exact-version\n")
    output = tmp_path / "output"
    notices.native(source, output, sysroot=sysroot)
    assert (output / "flare/NOTICE").read_text() == "text for NOTICE"
    assert (output / "sparkrun-flare/NOTICE").read_text() == "text for sparkrun-container/NOTICE"
    assert (output / "flare/licenses/PyTorch.txt").is_file()
    assert (output / "flare/third_party/rust/packages.json").is_file()
    assert (output / "flare/third_party/rust-standard-library/COPYRIGHT-library.html").read_text() == "compiler-specific library notices"


def test_missing_toolchain_notices_fail_before_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *args, **kwargs: "rustc exact-version\n")
    source, sysroot = native_fixture(tmp_path)
    (sysroot / "share/doc/rust/COPYRIGHT-library.html").unlink()
    with pytest.raises(ValueError, match="Rust toolchain notices"):
        notices.native(source, tmp_path / "output", sysroot=sysroot)


def test_derived_notices_reuse_only_the_identical_rust_toolchain(tmp_path, monkeypatch):
    source, sysroot = native_fixture(tmp_path)
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *args, **kwargs: "rustc exact-version\n")
    output = tmp_path / "output"
    notices.native(source, output, sysroot=sysroot)
    # Derived images remove rust-docs but retain the compiler's copied notices.
    (sysroot / "share/doc/rust/COPYRIGHT-library.html").unlink()
    notices.native(source, output, reuse_toolchain=True)
    monkeypatch.setattr(notices.subprocess, "check_output", lambda *args, **kwargs: "different compiler\n")
    with pytest.raises(ValueError, match="does not match"):
        notices.native(source, output, reuse_toolchain=True)


def test_shared_project_binding_preserves_other_sources_and_pins_the_engine(tmp_path):
    import tomllib
    from sparkrun_flare._prepare_project import configure

    (tmp_path / "pyproject.toml").write_text(
        '[tool.uv.sources]\nflashinfer-python = { git = "https://example.org/flashinfer", rev = "abc" }\n'
    )
    recipes = tmp_path / "sparkrun-recipes"
    recipes.mkdir()
    project = recipes / "pyproject.toml"
    project.write_text(
        '[tool.uv.sources]\nignition = { git = "https://old/engine" }\nother = { index = "pytorch" }\n\n[tool.other]\nvalue = 1\n'
    )
    configure(tmp_path)
    parsed = tomllib.loads(project.read_text())
    assert parsed["tool"]["uv"]["sources"]["ignition"] == {"path": str(tmp_path)}
    assert parsed["tool"]["uv"]["sources"]["flare-heliopause"] == {"path": str(tmp_path / "heliopause")}
    assert parsed["tool"]["uv"]["sources"]["flashinfer-python"]["rev"] == "abc"
    assert parsed["tool"]["uv"]["sources"]["other"] == {"index": "pytorch"}
    assert parsed["tool"]["other"]["value"] == 1


def test_preparation_refreshes_complete_inventories_after_a_recipe_only_update(tmp_path, monkeypatch):
    source, sysroot = native_fixture(tmp_path)
    recipes = source / "sparkrun-recipes"
    recipes.mkdir()
    for name in ("LICENSE", "NOTICE", "uv.lock", "pyproject.toml"):
        (recipes / name).write_text("recipe " + name)
    (source / "pyproject.toml").write_text("engine dependencies")
    collector = source / "packaging/licenses.py"
    collector.parent.mkdir()
    collector.write_text(
        "import json\n"
        "def collect(destination, *, targets, manifests):\n"
        "    destination.mkdir(parents=True)\n"
        '    (destination / "packages.json").write_text(json.dumps({"targets": targets, "manifests": manifests}))\n'
    )
    cuda = tmp_path / "usr-local/cuda-13.2"
    cuda.mkdir(parents=True)
    (cuda / "EULA.txt").write_text("CUDA license from actual base")
    collect_cuda = notices.cuda_notices
    monkeypatch.setattr(notices, "cuda_notices", lambda target: collect_cuda(
        target, local=tmp_path / "usr-local", documentation=tmp_path / "doc", container_license=tmp_path / "absent"
    ))

    def command(args, **kwargs):
        if args[:2] == ["rustc", "--print"]:
            return str(sysroot)
        if args[0] == "rustc":
            return "rustc actual-version\nhost: aarch64-unknown-linux-gnu\n"
        assert args[0] == "dpkg-query"
        return "python3.12\tactual-version\n"

    monkeypatch.setattr(notices.subprocess, "check_output", command)
    dist = distribution(tmp_path / "site")
    monkeypatch.setattr(notices.importlib.metadata, "distributions", lambda: [dist])
    output = tmp_path / "output"
    notices.preparation(source, output)
    target = output / "sparkrun-flare"
    inventory = json.loads((target / "preparation/rust/packages.json").read_text())
    assert inventory == {"targets": ["aarch64-unknown-linux-gnu"], "manifests": ["flare-cli/Cargo.toml", "heliopause/Cargo.toml"]}
    assert (target / "cuda/0/EULA.txt").read_text() == "CUDA license from actual base"
    assert (target / "preparation/uv.lock").read_text() == "recipe uv.lock"
    stale = target / "python/removed-package/LICENSE"
    stale.parent.mkdir()
    stale.write_text("stale notice")
    (sysroot / "share/doc/rust/COPYRIGHT-library.html").unlink()
    (recipes / "uv.lock").write_text("updated dependency lock")
    notices.preparation(source, output, reuse_toolchain=True)
    assert not stale.exists()
    assert (target / "preparation/uv.lock").read_text() == "updated dependency lock"
    assert (target / "python-packages.json").is_file()


def reviewed_notice_fixture(root, dist, *, kind="license-file"):
    import hashlib

    root.mkdir()
    text = root / "fixture-LICENSE"
    text.write_text("Reviewed complete fixture terms\n")
    review = {
        "kind": kind,
        "metadata_sha256": hashlib.sha256(dist.read_text("METADATA").encode()).hexdigest(),
        "artifact_url": "https://example.org/reviewed-source.tar.gz",
    }
    if kind == "license-file":
        review.update(file=text.name, sha256=hashlib.sha256(text.read_bytes()).hexdigest(), license_expression="MIT")
    (root / "python-license-supplements.json").write_text(json.dumps({"format": 1, "packages": {"fixture==1.0": review}}))
    return review


def test_reviewed_license_supplement_copies_full_text_and_source_provenance(tmp_path):
    dist = distribution(tmp_path / "site", license_file=False, vendored=False)
    supplements = tmp_path / "supplements"
    review = reviewed_notice_fixture(supplements, dist)
    output = tmp_path / "output"
    output.mkdir()
    (row,) = notices.python_packages(output, distributions=[dist], supplements=supplements)
    assert row["license_review"] == review
    assert row["license_files"] == ["python/fixture-1.0/fixture-LICENSE"]
    assert (output / row["license_files"][0]).read_text() == "Reviewed complete fixture terms\n"


@pytest.mark.parametrize("fault", ["license", "metadata", "version"])
def test_reviewed_licenses_do_not_authorize_changed_artifacts_or_releases(tmp_path, fault):
    dist = distribution(tmp_path / "site", license_file=False, vendored=False)
    supplements = tmp_path / "supplements"
    reviewed_notice_fixture(supplements, dist)
    if fault == "license":
        (supplements / "fixture-LICENSE").write_text("changed terms")
    else:
        metadata = dist._path / "METADATA"
        metadata.write_text(metadata.read_text().replace("Version: 1.0", "Version: 2.0") if fault == "version" else metadata.read_text() + "X-Tampered: yes\n")
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError):
        notices.python_packages(output, distributions=[dist], supplements=supplements)


def test_reviewed_metadata_only_package_is_explicit_and_keeps_no_false_license_claim(tmp_path):
    dist = distribution(tmp_path / "site", license_file=False, vendored=False)
    supplements = tmp_path / "supplements"
    reviewed_notice_fixture(supplements, dist, kind="metadata-only")
    output = tmp_path / "output"
    output.mkdir()
    (row,) = notices.python_packages(output, distributions=[dist], supplements=supplements)
    assert row["license_files"] == []
    assert row["license_review"]["kind"] == "metadata-only"
    assert (output / "python/fixture-1.0/REVIEWED-NOTICE.json").is_file()


def test_metadata_only_review_never_accepts_executable_payload(tmp_path):
    dist = distribution(tmp_path / "site", license_file=False, vendored=False)
    supplements = tmp_path / "supplements"
    reviewed_notice_fixture(supplements, dist, kind="metadata-only")
    (dist._path.parent / "fixture.py").write_text("print('executable payload')\n")
    with (dist._path / "RECORD").open("a") as stream:
        stream.write("fixture.py,,\n")
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="unexpected payload"):
        notices.python_packages(output, distributions=[dist], supplements=supplements)



def test_cuda_deb_eula_is_collected_from_its_actual_package_location(tmp_path):
    docs = tmp_path / "usr/share/doc"
    license_file = docs / "cuda-cudart-dev-13-2/copyright"
    license_file.parent.mkdir(parents=True)
    terms = "End User License Agreement\nNVIDIA Software License Agreement and CUDA Supplement\nFull original terms\n"
    license_file.write_text(terms)
    output = tmp_path / "output"
    notices.cuda_notices(output, local=tmp_path / "usr/local", documentation=docs, container_license=tmp_path / "absent")
    assert (output / "cuda/0/copyright").read_text() == terms
    assert json.loads((output / "cuda/sources.json").read_text()) == [str(license_file)]


def test_cuda_copyright_without_actual_eula_does_not_pass_notice_check(tmp_path):
    docs = tmp_path / "doc"
    path = docs / "cuda-example/copyright"
    path.parent.mkdir(parents=True)
    path.write_text("Copyright only, no license terms")
    with pytest.raises(ValueError, match="EULA was not found"):
        notices.cuda_notices(tmp_path / "output", local=tmp_path / "local", documentation=docs)
