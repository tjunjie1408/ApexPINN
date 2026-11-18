"""Bootstrap regression tests on fabricated files. No package installation or model work."""

import hashlib
import json
import shutil
import zipfile

import pytest

from apexpinn.cloud.artifacts import digest
from apexpinn.cloud.kaggle_inputs import stage_inputs
from apexpinn.cloud.transfer import pack


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source"
    (source / "src/pkg").mkdir(parents=True)
    (source / "src/pkg/__init__.py").write_text("raise AssertionError('must not import input code')\n")
    (source / "data.json").write_text('{"fake":true}\n')
    attached = tmp_path / "input"
    attached.mkdir()
    archive = attached / "input.zip"
    pack(source, [p for p in source.rglob("*") if p.is_file()], archive, kind="crafted-input")
    with zipfile.ZipFile(archive) as zipped:
        raw = zipped.read("bundle_manifest.json")
    return (
        source,
        attached,
        archive,
        {
            "archive_name": "input.zip",
            "archive_sha256": digest(archive),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "kind": "crafted-input",
        },
    )


@pytest.mark.parametrize("extracted", [False, True])
def test_zip_and_extracted_inputs_are_verified_without_importing_code(inputs, tmp_path, extracted):
    source, attached, archive, args = inputs
    if extracted:
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(attached / "dataset")
        archive.unlink()
    workspace = tmp_path / "workspace"
    assert stage_inputs(attached, workspace, **args) == workspace
    assert (workspace / "data.json").read_bytes() == (source / "data.json").read_bytes()
    assert stage_inputs(attached, workspace, **args) == workspace


def test_missing_or_duplicate_input_has_actionable_diagnostics(inputs, tmp_path):
    _, attached, archive, args = inputs
    shutil.copyfile(archive, attached / "copy.zip")
    (attached / "duplicate").mkdir()
    shutil.copyfile(archive, attached / "duplicate/input.zip")
    with pytest.raises(ValueError, match="Multiple input ZIPs"):
        stage_inputs(attached, tmp_path / "workspace", **args)
    archive.unlink()
    (attached / "duplicate/input.zip").unlink()
    with pytest.raises(ValueError, match="Manifest candidates"):
        stage_inputs(attached, tmp_path / "workspace", **args)


@pytest.mark.parametrize("change", ["payload", "manifest", "extra_source", "missing"])
def test_extracted_tampering_is_rejected_before_workspace_publication(inputs, tmp_path, change):
    _, attached, archive, args = inputs
    folder = attached / "dataset"
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(folder)
    archive.unlink()
    if change == "payload":
        (folder / "data.json").write_text("changed")
    elif change == "manifest":
        (folder / "bundle_manifest.json").write_text(json.dumps({"schema": "forged"}))
    elif change == "extra_source":
        (folder / "src/extra.py").write_text("print('untrusted')")
    else:
        (folder / "data.json").unlink()
    workspace = tmp_path / "workspace"
    with pytest.raises(ValueError):
        stage_inputs(attached, workspace, **args)
    assert not workspace.exists()


def test_changed_existing_workspace_is_not_overwritten(inputs, tmp_path):
    _, attached, _, args = inputs
    workspace = tmp_path / "workspace"
    stage_inputs(attached, workspace, **args)
    (workspace / "data.json").write_text("keep failed state")
    with pytest.raises(ValueError, match="payload changed"):
        stage_inputs(attached, workspace, **args)
    assert (workspace / "data.json").read_text() == "keep failed state"
