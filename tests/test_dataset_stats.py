"""Unit tests for hand_track.analysis.dataset_stats.

The aggregation logic (histograms, distributions, bbox geometry) is
exercised against synthetic/mock data. Real image size reading
(`read_image_size`) is monkeypatched out in `collect_image_stats` tests
rather than exercised against real decoded images.
"""

from pathlib import Path

import pandas as pd
import pytest

from hand_track.analysis import dataset_stats as ds


def test_iter_image_files_filters_by_extension(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.jpeg").write_bytes(b"x")

    found = ds.iter_image_files(tmp_path)

    assert {p.name for p in found} == {"a.jpg", "b.PNG", "c.jpeg"}


def test_collect_image_stats_uses_mocked_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    for p in paths:
        p.write_bytes(b"x")
    sizes = {paths[0]: (100, 50), paths[1]: (200, 100)}
    monkeypatch.setattr(ds, "read_image_size", lambda p: sizes[Path(p)])

    stats = ds.collect_image_stats(paths)

    assert stats.total_images == 2
    assert stats.extension_counts == {".jpg": 2}
    assert stats.widths == [100, 200]
    assert stats.heights == [50, 100]
    assert stats.sizes == {"a.jpg": (100, 50), "b.jpg": (200, 100)}


def test_collect_image_stats_skips_unreadable_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [tmp_path / "a.jpg", tmp_path / "broken.jpg"]
    for p in paths:
        p.write_bytes(b"x")

    def fake_read(p: Path) -> tuple[int, int]:
        if Path(p).name == "broken.jpg":
            raise OSError("cannot identify image file")
        return (10, 20)

    monkeypatch.setattr(ds, "read_image_size", fake_read)

    stats = ds.collect_image_stats(paths)

    assert stats.total_images == 2  # counted, but excluded from the size distribution
    assert stats.widths == [10]
    assert stats.heights == [20]


def test_distribution_basic() -> None:
    assert ds._distribution([1.0, 2.0, 3.0, 4.0]) == {"min": 1.0, "max": 4.0, "mean": 2.5, "median": 2.5}


def test_distribution_empty_returns_nan() -> None:
    dist = ds._distribution([])
    assert all(value != value for value in dist.values())  # NaN != NaN


def test_hands_per_image_histogram() -> None:
    hands_per_image = {"a.jpg": 1, "b.jpg": 2, "c.jpg": 3, "d.jpg": 5, "e.jpg": 1}
    assert ds.hands_per_image_histogram(hands_per_image) == {"1": 2, "2": 1, "3+": 2}


def test_aggregate_hands_per_image() -> None:
    rows = [{"image_name": "a.jpg"}, {"image_name": "a.jpg"}, {"image_name": "b.jpg"}]
    assert ds.aggregate_hands_per_image(rows) == {"a.jpg": 2, "b.jpg": 1}


def test_compute_bbox_geometry() -> None:
    row = {"xmin": "10", "xmax": "30", "ymin": "20", "ymax": "60"}
    assert ds.compute_bbox_geometry(row) == (20.0, 40.0, 800.0)


def test_compute_bbox_area_fraction() -> None:
    assert ds.compute_bbox_area_fraction(50.0, (100, 100)) == pytest.approx(0.005)
    assert ds.compute_bbox_area_fraction(50.0, None) is None
    assert ds.compute_bbox_area_fraction(50.0, (0, 0)) is None


def test_aggregate_annotation_stats() -> None:
    rows = [
        {"image_name": "a.jpg", "xmin": "0", "xmax": "10", "ymin": "0", "ymax": "10"},
        {"image_name": "a.jpg", "xmin": "0", "xmax": "20", "ymin": "0", "ymax": "10"},
        {"image_name": "b.jpg", "xmin": "0", "xmax": "10", "ymin": "0", "ymax": "5"},
    ]
    image_sizes = {"a.jpg": (100, 100), "b.jpg": (50, 50)}

    stats = ds.aggregate_annotation_stats(rows, image_sizes)

    assert stats.hands_per_image == {"a.jpg": 2, "b.jpg": 1}
    assert stats.bbox_areas_px == [100.0, 200.0, 50.0]
    assert stats.bbox_aspect_ratios == [1.0, 2.0, 2.0]
    assert stats.bbox_area_fractions == pytest.approx([0.01, 0.02, 0.02])


def test_aggregate_annotation_stats_skips_degenerate_boxes() -> None:
    rows = [{"image_name": "a.jpg", "xmin": "0", "xmax": "0", "ymin": "0", "ymax": "10"}]
    stats = ds.aggregate_annotation_stats(rows, {"a.jpg": (100, 100)})
    assert stats.bbox_areas_px == []
    assert stats.bbox_aspect_ratios == []


def test_load_annotations_parses_headerless_csv(tmp_path: Path) -> None:
    annotations_path = tmp_path / "annotations.txt"
    annotations_path.write_text(
        "a.jpg,10,30,20,60,10,20,30,20,30,60,10,60\nb.jpg,0,10,0,5,0,0,10,0,10,5,0,5\n",
        encoding="utf-8",
    )

    rows = ds.load_annotations(annotations_path)

    assert len(rows) == 2
    assert rows[0]["image_name"] == "a.jpg"
    assert rows[0]["xmin"] == "10"
    assert rows[0]["y4"] == "60"


def test_load_annotations_skips_blank_lines(tmp_path: Path) -> None:
    annotations_path = tmp_path / "annotations.txt"
    annotations_path.write_text("a.jpg,0,10,0,10,0,0,10,0,10,10,0,10\n\n", encoding="utf-8")

    rows = ds.load_annotations(annotations_path)

    assert len(rows) == 1


def test_build_summary_rows_without_annotations() -> None:
    image_stats = ds.ImageStats(
        total_images=2,
        extension_counts={".jpg": 2},
        widths=[100, 200],
        heights=[50, 100],
        sizes={"a.jpg": (100, 50), "b.jpg": (200, 100)},
    )

    rows = ds.build_summary_rows(image_stats, None)
    metrics = {row["metric"]: row["value"] for row in rows}

    assert metrics["total_images"] == 2
    assert metrics["count_ext_.jpg"] == 2
    assert metrics["image_width_mean"] == 150.0
    assert not any(m.startswith("hands_per_image") for m in metrics)


def test_build_summary_rows_with_annotations() -> None:
    image_stats = ds.ImageStats(
        total_images=1,
        extension_counts={".jpg": 1},
        widths=[100],
        heights=[100],
        sizes={"a.jpg": (100, 100)},
    )
    annotation_stats = ds.AnnotationStats(
        hands_per_image={"a.jpg": 1},
        bbox_areas_px=[100.0],
        bbox_area_fractions=[0.01],
        bbox_aspect_ratios=[1.0],
    )

    rows = ds.build_summary_rows(image_stats, annotation_stats)
    metrics = {row["metric"]: row["value"] for row in rows}

    assert metrics["hands_per_image_1"] == 1
    assert metrics["hands_per_image_2"] == 0
    assert metrics["bbox_area_px_mean"] == 100.0
    assert metrics["bbox_area_fraction_mean"] == 0.01
    assert metrics["bbox_aspect_ratio_mean"] == 1.0


def test_write_summary_csv_roundtrip(tmp_path: Path) -> None:
    rows = [{"metric": "total_images", "value": 5}]
    output_path = tmp_path / "stats.csv"

    ds.write_summary_csv(rows, output_path)

    written = pd.read_csv(output_path)
    assert list(written.columns) == ["metric", "value"]
    assert written.loc[0, "metric"] == "total_images"
    assert written.loc[0, "value"] == 5
