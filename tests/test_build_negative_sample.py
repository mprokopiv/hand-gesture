"""Unit tests for hand_track.analysis.build_negative_sample.

No real network access is exercised: `download_and_extract_coco_pool`'s
`download_fn` is monkeypatched/faked in every test that touches it, so a
"download" here is just a local file copy under a tmp_path.
"""

from pathlib import Path
from zipfile import ZipFile

import pytest

from hand_track.analysis import build_negative_sample as bns


def _write_annotations(path: Path, image_names: list[str]) -> None:
    lines = [f"{name},0,10,0,10,0,0,10,0,10,10,0,10" for name in image_names]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_exclusion_set(tmp_path: Path) -> None:
    annotations_path = tmp_path / "annotations.txt"
    _write_annotations(annotations_path, ["a.jpg", "a.jpg", "b.jpg"])  # duplicate rows for the same image

    exclusion_set = bns.load_exclusion_set(annotations_path)

    assert exclusion_set == {"a.jpg", "b.jpg"}


def test_filter_excluded_images() -> None:
    candidates = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    filtered = bns.filter_excluded_images(candidates, {"b.jpg"})
    assert filtered == [Path("a.jpg"), Path("c.jpg")]


def test_sample_negative_images_is_deterministic_for_same_seed() -> None:
    available = [Path(f"img_{i}.jpg") for i in range(50)]

    first = bns.sample_negative_images(available, sample_size=10, seed=42)
    second = bns.sample_negative_images(available, sample_size=10, seed=42)

    assert first == second
    assert len(first) == 10
    assert len(set(first)) == 10  # no duplicates
    assert all(p in available for p in first)


def test_sample_negative_images_differs_for_different_seed() -> None:
    available = [Path(f"img_{i}.jpg") for i in range(50)]

    first = bns.sample_negative_images(available, sample_size=10, seed=1)
    second = bns.sample_negative_images(available, sample_size=10, seed=2)

    assert first != second


def test_sample_negative_images_returns_all_when_sample_size_exceeds_available() -> None:
    available = [Path("b.jpg"), Path("a.jpg")]

    selected = bns.sample_negative_images(available, sample_size=10, seed=42)

    assert selected == sorted(available)


def test_copy_negative_images(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_paths = []
    for name in ("a.jpg", "b.jpg"):
        p = src_dir / name
        p.write_bytes(b"fake image bytes")
        src_paths.append(p)

    output_dir = tmp_path / "out"
    copied = bns.copy_negative_images(src_paths, output_dir)

    assert len(copied) == 2
    for dst in copied:
        assert dst.exists()
        assert dst.read_bytes() == b"fake image bytes"


def test_build_summary_rows() -> None:
    rows = bns.build_summary_rows(num_excluded=100, num_available=900, num_selected=400)
    metrics = {row["metric"]: row["value"] for row in rows}
    assert metrics == {"num_excluded": 100, "num_available_after_exclusion": 900, "num_selected": 400}


def test_resolve_coco_image_pool_local_path_skips_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("download should not be triggered for a local path")

    monkeypatch.setattr(bns, "download_and_extract_coco_pool", fail_if_called)

    local_dir = tmp_path / "local_pool"
    result = bns.resolve_coco_image_pool(str(local_dir), cache_dir=tmp_path / "cache")

    assert result == local_dir


def test_resolve_coco_image_pool_url_delegates_to_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_download(cache_dir, zip_url):
        calls.append((cache_dir, zip_url))
        return Path(cache_dir) / "val2017"

    monkeypatch.setattr(bns, "download_and_extract_coco_pool", fake_download)

    result = bns.resolve_coco_image_pool("https://example.com/val2017.zip", cache_dir=tmp_path / "cache")

    assert result == tmp_path / "cache" / "val2017"
    assert calls == [(tmp_path / "cache", "https://example.com/val2017.zip")]


def test_download_and_extract_coco_pool_uses_cache_when_already_extracted(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    images_dir = cache_dir / "val2017"
    images_dir.mkdir(parents=True)
    (images_dir / "000001.jpg").write_bytes(b"x")

    def fail_if_called(_url, _dest):
        raise AssertionError("download should be skipped when the pool is already extracted")

    result = bns.download_and_extract_coco_pool(cache_dir, download_fn=fail_if_called)

    assert result == images_dir


def test_download_and_extract_coco_pool_downloads_and_extracts_when_missing(tmp_path: Path) -> None:
    # Build a small fixture zip standing in for the real COCO archive.
    fixture_zip = tmp_path / "fixture_source.zip"
    with ZipFile(fixture_zip, "w") as zf:
        zf.writestr("val2017/000001.jpg", "fake jpg bytes")
        zf.writestr("val2017/000002.jpg", "fake jpg bytes")

    cache_dir = tmp_path / "cache"
    call_count = {"n": 0}

    def fake_download(_url: str, dest: Path) -> None:
        call_count["n"] += 1
        dest.write_bytes(fixture_zip.read_bytes())

    result = bns.download_and_extract_coco_pool(
        cache_dir, zip_url="https://example.com/val2017.zip", download_fn=fake_download
    )

    assert result == cache_dir / "val2017"
    assert sorted(p.name for p in result.iterdir()) == ["000001.jpg", "000002.jpg"]
    assert call_count["n"] == 1

    # A second call against the same cache_dir must not re-download.
    result_again = bns.download_and_extract_coco_pool(
        cache_dir, zip_url="https://example.com/val2017.zip", download_fn=fake_download
    )
    assert result_again == result
    assert call_count["n"] == 1
