"""Unit tests for hand_track.analysis.dataset_eda.

Only pure aggregation/selection logic is exercised (bbox centers, image
grouping, deterministic sample-grid selection, file-size stats, and the
summary-row builders). None of the matplotlib/OpenCV rendering functions
are tested here — they're thin wrappers around already-tested data, and
importing the module (which sets the Agg backend) is enough to confirm
they at least don't fail to define.
"""

import logging
from pathlib import Path

import pytest

from hand_track.analysis import dataset_eda as eda


def _row(image_name: str, xmin: float, xmax: float, ymin: float, ymax: float) -> dict:
    return {"image_name": image_name, "xmin": str(xmin), "xmax": str(xmax), "ymin": str(ymin), "ymax": str(ymax)}


def test_compute_bbox_center() -> None:
    row = _row("a.jpg", xmin=10, xmax=30, ymin=20, ymax=60)
    assert eda.compute_bbox_center(row) == (20.0, 40.0)


def test_compute_bbox_centers_skips_degenerate_boxes() -> None:
    rows = [
        _row("a.jpg", xmin=10, xmax=30, ymin=20, ymax=60),
        _row("b.jpg", xmin=0, xmax=0, ymin=0, ymax=10),  # zero width -> degenerate
    ]
    centers = eda.compute_bbox_centers(rows)
    assert centers == [(20.0, 40.0)]


def test_group_annotations_by_image() -> None:
    rows = [
        _row("a.jpg", 0, 10, 0, 10),
        _row("a.jpg", 5, 15, 5, 15),
        _row("b.jpg", 0, 10, 0, 10),
    ]
    grouped = eda.group_annotations_by_image(rows)
    assert set(grouped.keys()) == {"a.jpg", "b.jpg"}
    assert len(grouped["a.jpg"]) == 2
    assert len(grouped["b.jpg"]) == 1


def test_sample_grid_image_names_is_deterministic_for_same_seed() -> None:
    names = [f"img_{i}.jpg" for i in range(30)]

    first = eda.sample_grid_image_names(names, count=16, seed=42)
    second = eda.sample_grid_image_names(names, count=16, seed=42)

    assert first == second
    assert len(first) == 16
    assert len(set(first)) == 16
    assert all(name in names for name in first)


def test_sample_grid_image_names_differs_for_different_seed() -> None:
    names = [f"img_{i}.jpg" for i in range(30)]

    first = eda.sample_grid_image_names(names, count=16, seed=1)
    second = eda.sample_grid_image_names(names, count=16, seed=2)

    assert first != second


def test_sample_grid_image_names_returns_all_and_warns_when_count_exceeds_available(
    caplog: pytest.LogCaptureFixture,
) -> None:
    names = ["b.jpg", "a.jpg"]

    with caplog.at_level(logging.WARNING):
        result = eda.sample_grid_image_names(names, count=16, seed=42)

    assert result == sorted(names)
    assert any("count" in record.message.lower() for record in caplog.records)


def test_compute_file_sizes_kb(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jpg"
    p1.write_bytes(b"x" * 2048)  # exactly 2 KB
    p2 = tmp_path / "b.jpg"
    p2.write_bytes(b"x" * 1024)  # exactly 1 KB

    sizes = eda.compute_file_sizes_kb([p1, p2])

    assert sizes == pytest.approx([2.0, 1.0])


def test_compute_file_sizes_kb_skips_missing_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    missing = tmp_path / "does_not_exist.jpg"

    with caplog.at_level(logging.WARNING):
        sizes = eda.compute_file_sizes_kb([missing])

    assert sizes == []
    assert any("stat" in record.message.lower() for record in caplog.records)


def test_most_common_or_default_with_values() -> None:
    assert eda.most_common_or_default([480, 480, 640], default=0) == 480


def test_most_common_or_default_with_empty_returns_default() -> None:
    assert eda.most_common_or_default([], default=480) == 480


def test_build_positive_vs_negative_rows() -> None:
    rows = eda.build_positive_vs_negative_rows([10.0, 20.0], [5.0])
    metrics = {row["metric"]: row["value"] for row in rows}

    assert metrics["positive_file_size_kb_mean"] == 15.0
    assert metrics["negative_file_size_kb_mean"] == 5.0
    assert metrics["negative_file_size_kb_min"] == 5.0


def test_build_eda_summary_rows_combines_all_sections() -> None:
    annotation_stats = eda.AnnotationStats(
        hands_per_image={"a.jpg": 1, "b.jpg": 2},
        bbox_areas_px=[100.0, 200.0],
        bbox_area_fractions=[0.01, 0.02],
        bbox_aspect_ratios=[1.0, 2.0],
    )
    bbox_centers = [(10.0, 20.0), (30.0, 40.0)]

    rows = eda.build_eda_summary_rows(
        annotation_stats, bbox_centers, positive_sizes_kb=[100.0], negative_sizes_kb=[50.0]
    )
    metrics = {row["metric"]: row["value"] for row in rows}

    assert metrics["hands_per_image_1"] == 1
    assert metrics["hands_per_image_2"] == 1
    assert metrics["bbox_area_px_mean"] == 150.0
    assert metrics["bbox_area_fraction_mean"] == pytest.approx(0.015)
    assert metrics["bbox_aspect_ratio_mean"] == 1.5
    assert metrics["bbox_center_x_mean"] == 20.0
    assert metrics["bbox_center_y_mean"] == 30.0
    assert metrics["positive_file_size_kb_mean"] == 100.0
    assert metrics["negative_file_size_kb_mean"] == 50.0
