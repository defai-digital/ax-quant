from __future__ import annotations

from pathlib import Path

import pytest

from axquant.artifact_paths import (
    artifact_member_path,
    artifact_tree_files,
    artifact_tree_symlinks,
    require_request_file,
    resolve_request_path,
)
from axquant.errors import ArtifactError


def test_artifact_member_path_requires_canonical_relative_path(tmp_path: Path) -> None:
    for value in ("", ".", "../file", "/absolute", "nested//file", "nested/./file", "a\\b"):
        with pytest.raises(ValueError, match="unsafe artifact path"):
            artifact_member_path(tmp_path, value)
    assert artifact_member_path(tmp_path, "nested/file") == tmp_path / "nested/file"


def test_artifact_tree_rejects_root_and_member_symlinks(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "file").write_text("data", encoding="utf-8")
    root_link = tmp_path / "artifact-link"
    root_link.symlink_to(artifact, target_is_directory=True)
    assert artifact_tree_symlinks(root_link) == ["."]
    with pytest.raises(ValueError, match="root is a symlink"):
        artifact_tree_files(root_link)

    external = tmp_path / "external"
    external.write_text("outside", encoding="utf-8")
    (artifact / "linked").symlink_to(external)
    assert artifact_tree_symlinks(artifact) == ["linked"]
    with pytest.raises(ValueError, match="contains symlinks"):
        artifact_tree_files(artifact)


def test_resolve_request_path_joins_relative_and_honors_absolute(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    assert resolve_request_path(base, "nested/file.json") == (base / "nested/file.json").resolve()
    absolute = tmp_path / "elsewhere.json"
    assert resolve_request_path(base, str(absolute)) == absolute.resolve()


def test_resolve_request_path_expands_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    assert (
        resolve_request_path(tmp_path / "base", "~/model.json") == (home / "model.json").resolve()
    )


def test_require_request_file_accepts_file_and_rejects_missing_or_directory(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    present = base / "present.json"
    present.parent.mkdir()
    present.write_text("{}", encoding="utf-8")
    assert require_request_file(base, "present.json", "calibration manifest") == present.resolve()
    with pytest.raises(ArtifactError, match="calibration manifest does not exist:"):
        require_request_file(base, "missing.json", "calibration manifest")
    (base / "directory").mkdir()
    with pytest.raises(ArtifactError, match="plan does not exist:"):
        require_request_file(base, "directory", "plan")
