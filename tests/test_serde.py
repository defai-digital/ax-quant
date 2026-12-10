from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from axquant.errors import ArtifactError
from axquant.schema import Inventory, ModelIdentity, TensorRole, TensorSpec
from axquant.serde import (
    file_range_sha256,
    json_object_without_duplicate_keys,
    load_model,
    read_data,
    stable_sha256,
    write_data,
)


def _tensor() -> TensorSpec:
    return TensorSpec(
        name="model.layers.0.mlp.down_proj.weight",
        module_path="model.layers.0.mlp.down_proj",
        shape=(10, 1),
        dtype="BF16",
        parameters=10,
        role=TensorRole.MLP,
        quantizable=True,
        file="model.safetensors",
        current_precision="bf16",
    )


def _inventory(**overrides: object) -> Inventory:
    values: dict[str, object] = {
        "model": ModelIdentity(model_id="org/model", revision="abc"),
        "tensors": [_tensor()],
        "total_parameters": 10,
        "quantizable_parameters": 10,
        "mtp_present": False,
        "quantized_source": False,
        "source_files": ["model.safetensors"],
        "config_sha256": "a" * 64,
    }
    values.update(overrides)
    return Inventory.model_validate(values)


def test_stable_sha256_ignores_created_at() -> None:
    # Two artifacts with identical semantic content but different creation
    # timestamps must hash identically, or resume/lineage checks that compare
    # a freshly rebuilt object against a persisted one raise false mismatches.
    early = _inventory(created_at=datetime(2020, 1, 1, tzinfo=UTC))
    late = _inventory(created_at=datetime(2024, 6, 15, tzinfo=UTC))
    assert stable_sha256(early) == stable_sha256(late)


def test_stable_sha256_still_reflects_real_content_changes() -> None:
    baseline = _inventory()
    changed = _inventory(total_parameters=999)
    assert stable_sha256(baseline) != stable_sha256(changed)


def test_stable_sha256_strips_created_at_at_any_nesting_depth() -> None:
    nested_early = {"outer": {"created_at": "2020-01-01T00:00:00Z", "value": 1}}
    nested_late = {"outer": {"created_at": "2099-12-31T00:00:00Z", "value": 1}}
    assert stable_sha256(nested_early) == stable_sha256(nested_late)

    nested_changed = {"outer": {"created_at": "2020-01-01T00:00:00Z", "value": 2}}
    assert stable_sha256(nested_early) != stable_sha256(nested_changed)


def test_load_model_accepts_an_artifact_with_its_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "inventory.json"
    write_data(path, _inventory())
    loaded = load_model(path, Inventory)
    assert loaded.schema_version == _inventory().schema_version


def test_load_model_rejects_an_artifact_missing_schema_version(tmp_path: Path) -> None:
    # `schema_version` defaults for construction convenience in-repo, but a
    # persisted artifact that omits it entirely must not silently validate
    # as "current schema" -- that's the one guarantee AGENTS.md's "every
    # artifact carries a schema_version" promises.
    payload = json.loads(_inventory().model_dump_json())
    del payload["schema_version"]
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ArtifactError, match="missing required 'schema_version'"):
        load_model(path, Inventory)


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_write_data_rejects_non_finite_raw_values(tmp_path: Path, suffix: str) -> None:
    with pytest.raises(ArtifactError, match="non-finite"):
        write_data(tmp_path / f"artifact{suffix}", {"metric": float("inf")})


def test_stable_sha256_rejects_non_finite_raw_values() -> None:
    with pytest.raises(ValueError, match="JSON compliant"):
        stable_sha256({"metric": float("nan")})


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("artifact.json", '{"metric": NaN}'),
        ("artifact.yaml", "metric: .inf\n"),
    ],
)
def test_read_data_rejects_non_finite_raw_values(
    tmp_path: Path,
    name: str,
    payload: str,
) -> None:
    path = tmp_path / name
    path.write_text(payload, encoding="utf-8")

    with pytest.raises(ArtifactError, match="non-finite"):
        read_data(path)


def test_file_range_sha256_matches_slice_and_empty_range(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 4
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)
    assert (
        file_range_sha256(path, 10, 50, chunk_bytes=7) == hashlib.sha256(payload[10:60]).hexdigest()
    )
    assert file_range_sha256(path, 0, 0) == hashlib.sha256(b"").hexdigest()


def test_file_range_sha256_rejects_short_and_invalid_ranges(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    with pytest.raises(ArtifactError, match="unexpected end of file"):
        file_range_sha256(path, 1, 10, label="tensor.weight")
    with pytest.raises(ArtifactError, match="invalid file hash range"):
        file_range_sha256(path, -1, 1)


def test_file_range_sha256_propagates_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        file_range_sha256(tmp_path / "missing.bin", 0, 1)


def test_file_range_sha256_boundaries_and_chunk_size(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 3
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)
    expected = hashlib.sha256(payload[20:80]).hexdigest()
    assert file_range_sha256(path, 20, 60, chunk_bytes=1) == expected
    assert file_range_sha256(path, 20, 60) == expected
    assert file_range_sha256(path, len(payload) - 4, 4) == hashlib.sha256(payload[-4:]).hexdigest()
    empty = hashlib.sha256(b"").hexdigest()
    assert file_range_sha256(path, len(payload) + 5, 0) == empty
    with pytest.raises(ArtifactError, match="unexpected end of file"):
        file_range_sha256(path, len(payload), 1)
    with pytest.raises(ArtifactError, match="invalid file hash range"):
        file_range_sha256(path, 0, -1)
    with pytest.raises(ArtifactError, match="invalid file hash range"):
        file_range_sha256(path, 0, 1, chunk_bytes=0)
    with pytest.raises(ArtifactError, match="invalid file hash range"):
        file_range_sha256(tmp_path / "missing.bin", -1, 1)
    with pytest.raises(ArtifactError, match="unexpected end of file hashing") as caught:
        file_range_sha256(path, 0, len(payload) + 1)
    assert " for " not in str(caught.value)
    with pytest.raises(ArtifactError, match=r"for tensor\.weight"):
        file_range_sha256(path, 0, len(payload) + 1, label="tensor.weight")
    with pytest.raises(ArtifactError, match="truncated tensor data for down_proj") as caller:
        file_range_sha256(
            path,
            0,
            len(payload) + 1,
            short_read_message="truncated tensor data for down_proj",
        )
    assert "unexpected end of file" not in str(caller.value)


def test_json_object_without_duplicate_keys_keeps_order_and_message() -> None:
    loaded = json.loads(
        '{"b": 1, "a": {"z": 3, "y": 4}}',
        object_pairs_hook=lambda pairs: json_object_without_duplicate_keys(
            pairs, message="duplicate JSON key"
        ),
    )
    assert list(loaded) == ["b", "a"]
    assert list(loaded["a"]) == ["z", "y"]
    with pytest.raises(ArtifactError, match="duplicate JSON object key: a"):
        json.loads(
            '{"a": 1, "a": 2}',
            object_pairs_hook=lambda pairs: json_object_without_duplicate_keys(
                pairs, message="duplicate JSON object key"
            ),
        )
