from __future__ import annotations

from dataclasses import replace

import pytest

from scripts import sync_hf_collections as collections


def test_collection_specs_are_internally_consistent() -> None:
    """Spec validation is the dry-run gate for every Hub apply."""
    assert collections._validate() is None


def test_method_collections_exist_with_items() -> None:
    titles = {spec.title: spec for spec in collections.COLLECTIONS}
    for title in ("MXFP4", "MXFP8", "NVFP4", "MTP"):
        assert titles[title].items, f"{title} collection must not be empty"
    for spec in collections.COLLECTIONS:
        for item in spec.items:
            assert item.repo.startswith("AutomatosX/") or item.repo in collections.TRANSFERRED_OUT


def test_superseded_qwen36_35b_releases_stay_out_of_public_collections() -> None:
    catalog = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    for lane in ("MXFP4", "MXFP8"):
        assert f"AutomatosX/AX-Qwen3.6-35B-A3B-MLX-AXQ-{lane}-MTP" not in catalog


def test_runtime_catalogs_cover_models_without_overlap() -> None:
    titles = {spec.title: spec for spec in collections.COLLECTIONS}
    mlx = {item.repo for item in titles["MLX"].items}
    cuda = {item.repo for item in titles["CUDA"].items}
    reference = {item.repo for item in titles["AXQ Reference Storage"].items}
    all_models = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    assert mlx.isdisjoint(cuda)
    assert all("-MLX-" in repo for repo in mlx)
    assert all(collections._is_cuda_pack(repo) for repo in cuda)
    assert reference.isdisjoint(mlx | cuda)
    assert all_models == mlx | cuda | reference
    embedding_cuda = {
        item.repo for item in titles["Embeddings"].items if collections._is_cuda_pack(item.repo)
    }
    assert len(embedding_cuda) == 6
    assert embedding_cuda <= cuda
    assert embedding_cuda <= {item.repo for item in titles["NVFP4"].items}


@pytest.mark.parametrize(
    ("leaf", "expected"),
    [
        ("AX-Qwen4-35B-A3B-AXQ-NVFP4-W4A16", True),
        ("AX-Example-AXQ-NVFP4-W4A4-MTP", True),
        ("AX-Example-MLX-AXQ-MXFP4", False),
        ("AX-Image-2.1-Turbo-AXQ-NVFP4", False),
    ],
)
def test_cuda_catalog_pack_names(leaf: str, expected: bool) -> None:
    assert collections._is_cuda_pack(f"AutomatosX/{leaf}") is expected


def test_runtime_catalog_overlap_aborts_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = next(spec for spec in collections.COLLECTIONS if spec.title == "CUDA")
    mlx = collections.COLLECTIONS[-1]
    invalid = replace(mlx, items=(*mlx.items, cuda.items[0]))
    monkeypatch.setattr(collections, "COLLECTIONS", (*collections.COLLECTIONS[:-1], invalid))
    with pytest.raises(SystemExit, match="must not overlap"):
        collections.sync(apply=False)


def test_reference_storage_stays_out_of_native_runtime_and_method_catalogs() -> None:
    titles = {spec.title: spec for spec in collections.COLLECTIONS}
    reference = {item.repo for item in titles["AXQ Reference Storage"].items}
    assert "AutomatosX/AX-Image-2.1-Turbo-AXQ-NVFP4" in reference
    assert reference == {
        "AutomatosX/AX-Image-2.1-Turbo-AXQ-NVFP4",
        "AutomatosX/AX-Unlimited-OCR-2-AXQ-MXFP4",
        "AutomatosX/AX-Unlimited-OCR-2-AXQ-MXFP8",
    }
    for title in ("MLX", "CUDA", "NVFP4", "MXFP4", "MXFP8"):
        assert reference.isdisjoint(item.repo for item in titles[title].items)


def test_transferred_doclayout_sources_stay_in_cuda_under_new_owner() -> None:
    titles = {spec.title: spec for spec in collections.COLLECTIONS}
    assert "AX DocLayout" not in titles
    assert "AX DocLayout" not in collections.KNOWN_SLUGS
    listed = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    doclayout = {repo for repo in listed if "AXDocLayout" in repo}
    assert doclayout == collections.TRANSFERRED_OUT
    assert doclayout <= {item.repo for item in titles["CUDA"].items}


def test_repos_awaiting_republish_stay_out_until_live() -> None:
    listed = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    assert not listed & collections.AWAITING_REPUBLISH
    assert not listed & collections.CURATED_ELSEWHERE


def test_unlisted_foreign_repo_fails_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = next(spec for spec in collections.COLLECTIONS if spec.title == "CUDA")
    foreign = collections.Item("example-org/AX-Example-AXQ-NVFP4-W4A16")
    monkeypatch.setattr(
        collections,
        "COLLECTIONS",
        tuple(
            replace(spec, items=(*spec.items, foreign)) if spec is cuda else spec
            for spec in collections.COLLECTIONS
        ),
    )
    with pytest.raises(SystemExit, match="TRANSFERRED_OUT"):
        collections._validate()


def test_reference_runtime_overlap_aborts_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = next(spec for spec in collections.COLLECTIONS if spec.title == "CUDA")
    specs = tuple(
        replace(spec, items=(*spec.items, cuda.items[0]))
        if spec.title == "AXQ Reference Storage"
        else spec
        for spec in collections.COLLECTIONS
    )
    monkeypatch.setattr(collections, "COLLECTIONS", specs)
    with pytest.raises(SystemExit, match="must not overlap"):
        collections.sync(apply=False)


def test_withdrawn_model_cannot_be_readded_to_collections(monkeypatch) -> None:
    from axquant.errors import ArtifactError

    mlx = collections.COLLECTIONS[-1]
    blocked = collections.Item("AutomatosX/AX-Ornith-1.5-397B-MLX-AXQ-6bit-MTP")
    monkeypatch.setattr(
        collections,
        "COLLECTIONS",
        (*collections.COLLECTIONS[:-1], replace(mlx, items=(*mlx.items, blocked))),
    )
    with pytest.raises(ArtifactError, match="withdrawn"):
        collections._validate()


def test_removed_six_bit_repos_never_return_to_a_collection() -> None:
    # AXQ-069: 31 uniform 6-bit repos were deleted from the Hub on 2026-11-24.
    listed = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    assert not listed & collections.REMOVED_FROM_HUB
    assert len(collections.REMOVED_FROM_HUB) == 31
    assert all(spec.title != "6-bit" for spec in collections.COLLECTIONS)
    assert not any(collections.is_retired_six_bit_pack(repo) for repo in listed)
    assert not any(collections.model_support_withdrawal_reason(repo) for repo in listed)
    # Ornith 9B/35B had only 6-bit packs; its family collection is no longer generated.
    assert all(spec.title != "Ornith" for spec in collections.COLLECTIONS)
    assert all("397" not in repo for repo in listed)


class _StopAfterDriftCheck(Exception):
    pass


def _fake_org(monkeypatch: pytest.MonkeyPatch, live: set[str]) -> None:
    class FakeModel:
        def __init__(self, repo: str) -> None:
            self.id = repo

    class FakeInfo:
        def __init__(self, repo: str) -> None:
            self.id = repo
            self.private = False

    class FakeApi:
        def whoami(self) -> dict[str, object]:
            return {"name": collections.NAMESPACE, "orgs": []}

        def list_models(self, **_: object) -> list[FakeModel]:
            return [FakeModel(repo) for repo in sorted(live)]

        def model_info(self, repo: str) -> FakeInfo:
            return FakeInfo(repo)

    def stop(*_: object, **__: object) -> str:
        raise _StopAfterDriftCheck

    monkeypatch.setattr(collections, "HfApi", FakeApi)
    monkeypatch.setattr(collections, "_ensure_collection", stop)


def test_uncollected_public_repos_pass_the_live_drift_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listed = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    owned = {repo for repo in listed if repo.startswith("AutomatosX/")}
    _fake_org(monkeypatch, owned | collections.UNCOLLECTED_PUBLIC | collections.CURATED_ELSEWHERE)
    with pytest.raises(_StopAfterDriftCheck):
        collections.sync(apply=True)


def test_unknown_uncollected_public_repo_still_aborts_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listed = {item.repo for spec in collections.COLLECTIONS for item in spec.items}
    owned = {repo for repo in listed if repo.startswith("AutomatosX/")}
    _fake_org(monkeypatch, owned | {"AutomatosX/AX-Unlisted-MLX-AXQ-MXFP4"})
    with pytest.raises(SystemExit, match="AX-Unlisted-MLX-AXQ-MXFP4"):
        collections.sync(apply=True)


def test_uncollected_repo_cannot_also_be_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    qwen = next(spec for spec in collections.COLLECTIONS if spec.title == "Qwen")
    runtime = "AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime"
    assert runtime in collections.UNCOLLECTED_PUBLIC
    invalid = replace(qwen, items=(*qwen.items, collections.Item(runtime)))
    monkeypatch.setattr(
        collections,
        "COLLECTIONS",
        tuple(invalid if spec is qwen else spec for spec in collections.COLLECTIONS),
    )
    with pytest.raises(SystemExit, match="uncollected repositories are listed"):
        collections._validate()


def test_sync_keeps_items_curated_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    tendem = "AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2"
    stale = "AutomatosX/AX-Stale-MLX-AXQ-MXFP4"
    removed: list[str] = []

    class Entry:
        def __init__(self, repo: str) -> None:
            self.item_id = repo
            self.item_object_id = repo
            self.note = None
            self.position = 0

    class Collection:
        def __init__(self) -> None:
            self.items = [Entry(tendem), Entry(stale)]

    class FakeApi:
        def get_collection(self, _: str) -> Collection:
            return Collection()

        def delete_collection_item(self, *, collection_slug: str, item_object_id: str) -> None:
            removed.append(item_object_id)

    spec = collections.Spec(title="AX Code", description="", items=())
    collections._sync_items(FakeApi(), "slug", spec)  # type: ignore[arg-type]
    assert removed == [stale]
