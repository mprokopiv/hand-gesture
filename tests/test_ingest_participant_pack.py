"""Unit tests for own-data pack ingestion (hand_track.capture.ingest_participant_pack).

Every test builds a tiny synthetic pack in tmp_path (a few 32x18 JPEGs, a
frames.csv and a manifest.json) — no real participant data, no network.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from hand_track.capture import ingest_participant_pack as ipp
from tests._timing import age_files

OWN_CFG = {
    "vocab_version": "1.0",
    "frames_per_clip": 5,
    "clips_per_env": 2,  # kept small for tests; the real config uses 16
    "brightness_size": [64, 36],
    "sharpness_side": 256,
}
WIDTH, HEIGHT = 32, 18
COLUMNS_V010 = [
    "participant_id", "session_id", "frame_id", "filename", "env_id", "env_order", "lighting_level", "background",
    "light_source", "light_direction", "clip_id", "clip_order", "gesture", "hand", "distance_class", "frame_index",
    "t_ms", "late_flag", "roi_x", "roi_y", "roi_w", "roi_h", "width", "height", "brightness_mean",
    "device_type", "device_model", "camera_label", "user_agent", "vocab_version", "tool_version", "captured_at",
]  # fmt: skip


def make_pack(
    root: Path,
    participant: str = "P02",
    session: str = "S1",
    stamp: str = "202610191200",
    *,
    partial: bool = False,
    bom: bool = False,
    camera_label: str = "",
    device_type: str = "laptop",
    extra_columns: dict[str, str] | None = None,
    frames_per_clip: int = 5,
    exported_at: str = "2026-10-19T12:00:00.000Z",
) -> Path:
    """Write one synthetic pack: env E1 done (2 clips), env E2 skipped."""
    pack_dir = root / f"{participant}_{session}_{stamp}{'_partial' if partial else ''}"
    (pack_dir / "frames").mkdir(parents=True)
    rows = []
    for clip_order, clip_id in enumerate(["E1_R-near_fist", "E1_R-near_open_palm"], start=1):
        gesture = clip_id.split("_", 2)[2]
        for frame_index in range(1, frames_per_clip + 1):
            frame_id = f"{participant}_{session}_{clip_id}_f{frame_index}"
            image = np.full((HEIGHT, WIDTH, 3), 40 * frame_index, dtype=np.uint8)
            cv2.imwrite(str(pack_dir / "frames" / f"{frame_id}.jpg"), image)
            row = {c: "" for c in COLUMNS_V010}
            row.update(
                participant_id=participant, session_id=session, frame_id=frame_id,
                filename=f"frames/{frame_id}.jpg", env_id="E1", env_order="1", lighting_level="normal",
                background="plain", clip_id=clip_id, clip_order=str(clip_order), gesture=gesture, hand="right",
                distance_class="near", frame_index=str(frame_index), roi_x="0.3438", roi_y="0.2222",
                roi_w="0.3125", roi_h="0.5556", width=str(WIDTH), height=str(HEIGHT), brightness_mean="80.0",
                device_type=device_type, device_model="Test", camera_label=camera_label, vocab_version="1.0",
                tool_version="0.1.0",
            )  # fmt: skip
            row.update(extra_columns or {})
            rows.append(row)
    columns = COLUMNS_V010 + [c for c in (extra_columns or {}) if c not in COLUMNS_V010]
    csv_text = pd.DataFrame(rows, columns=columns).to_csv(index=False, lineterminator="\n")
    (pack_dir / "frames.csv").write_bytes(("﻿" if bom else "").encode("utf-8") + csv_text.encode("utf-8"))
    manifest = {
        "tool_version": "0.1.0",
        "vocab_version": "1.0",
        "partial": partial,
        "participant_id": participant,
        "session_id": session,
        "consent": {"given": True, "at": "2026-10-19T11:00:00.000Z", "text_version": "1.0"},
        "plan": [{"env_id": "E1"}, {"env_id": "E2"}],
        "environments": {"E1": {"skipped": False}, "E2": {"skipped": True, "skip_reason": "no_lighting"}},
        "exported_at": exported_at,
    }
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return pack_dir


def ingest(root: Path):
    return ipp.ingest_packs(root, OWN_CFG)


def test_pack_name_regex() -> None:
    assert ipp.PACK_NAME_RE.match("P05_S1_202610191448")
    assert ipp.PACK_NAME_RE.match("P12_S2_202610191448_partial").group("partial")
    assert not ipp.PACK_NAME_RE.match("P05_S1_2026101914")
    assert not ipp.PACK_NAME_RE.match("X05_S1_202610191448")


def test_valid_pack_has_no_problems(tmp_path: Path) -> None:
    make_pack(tmp_path)
    packs, frames_all, errors = ingest(tmp_path)
    assert errors == []
    assert packs[0].accepted
    assert packs[0].problems == [] and packs[0].fatal == []
    assert len(frames_all) == 10
    assert list(frames_all.columns[-len(ipp.DERIVED_COLUMNS) :]) == ipp.DERIVED_COLUMNS
    assert set(frames_all["source"]) == {"own"} and set(frames_all["review_status"]) == {"pending"}
    assert not frames_all["train_only"].any()
    assert frames_all["roi_area_fraction"].iloc[0] == pytest.approx(0.3125 * 0.5556, abs=1e-6)
    assert frames_all["brightness_px"].notna().all() and frames_all["sharpness_px"].notna().all()


def test_skipped_env_is_not_required(tmp_path: Path) -> None:
    make_pack(tmp_path)
    packs, _, _ = ingest(tmp_path)
    assert ipp.summarize_pack(packs[0])["envs_skipped"] == "E2:no_lighting"


@pytest.mark.parametrize("bom", [True, False])
def test_csv_with_and_without_bom(tmp_path: Path, bom: bool) -> None:
    pack_dir = make_pack(tmp_path, bom=bom)
    assert (pack_dir / "frames.csv").read_bytes().startswith(b"\xef\xbb\xbf") is bom
    frames = ipp.read_frames_csv(pack_dir / "frames.csv")
    assert frames.columns[0] == "participant_id"  # BOM never leaks into the first column name
    packs, frames_all, _ = ingest(tmp_path)
    assert packs[0].accepted and len(frames_all) == 10


def test_missing_jpeg_is_reported(tmp_path: Path) -> None:
    pack_dir = make_pack(tmp_path)
    next((pack_dir / "frames").glob("*.jpg")).unlink()
    packs, _, _ = ingest(tmp_path)
    problems = " | ".join(packs[0].problems)
    assert "9 jpg file(s) in frames/ but 10 row(s)" in problems
    assert "missing on disk" in problems


def test_missing_frames_csv_is_fatal(tmp_path: Path) -> None:
    pack_dir = make_pack(tmp_path)
    (pack_dir / "frames.csv").unlink()
    packs, frames_all, _ = ingest(tmp_path)
    assert not packs[0].accepted
    assert "frames.csv missing" in packs[0].fatal
    assert frames_all.empty


def test_size_mismatch_is_reported(tmp_path: Path) -> None:
    pack_dir = make_pack(tmp_path)
    first = sorted((pack_dir / "frames").glob("*.jpg"))[0]
    cv2.imwrite(str(first), np.zeros((10, 10, 3), dtype=np.uint8))
    packs, _, _ = ingest(tmp_path)
    assert any("size different from width/height" in p for p in packs[0].problems)


def test_wrong_frames_per_clip_is_reported(tmp_path: Path) -> None:
    make_pack(tmp_path, frames_per_clip=4)
    packs, _, _ = ingest(tmp_path)
    problems = " | ".join(packs[0].problems)
    assert "2 clip(s) without exactly 5 frames" in problems
    assert "env E1: 2 clip(s) / 8 frame(s), expected 2 / 10" in problems


def test_identity_mismatch_and_missing_consent(tmp_path: Path) -> None:
    pack_dir = make_pack(tmp_path)
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["session_id"] = "S2"
    manifest["consent"] = {"given": False}
    (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    packs, frames_all, _ = ingest(tmp_path)
    assert any(p.startswith("session_id mismatch") for p in packs[0].problems)
    assert "manifest.consent.given is not true" in packs[0].fatal
    assert frames_all.empty


def test_duplicate_keeps_complete_newest_pack(tmp_path: Path) -> None:
    make_pack(tmp_path, stamp="202610191200", partial=True, exported_at="2026-10-19T12:00:00Z")
    make_pack(tmp_path, stamp="202610191300", exported_at="2026-10-19T13:00:00Z")
    packs, frames_all, errors = ingest(tmp_path)
    by_id = {p.pack_id: p for p in packs}
    assert errors == []
    assert by_id["P02_S1_202610191300"].accepted
    assert "superseded by P02_S1_202610191300" in by_id["P02_S1_202610191200_partial"].rejected_reason
    assert set(frames_all["pack_id"]) == {"P02_S1_202610191300"}


def test_two_complete_duplicates_are_an_error(tmp_path: Path) -> None:
    make_pack(tmp_path, stamp="202610191200")
    make_pack(tmp_path, stamp="202610191300", exported_at="2026-10-19T13:00:00Z")
    packs, frames_all, errors = ingest(tmp_path)
    assert len(errors) == 1 and "2 complete packs" in errors[0]
    assert not any(p.accepted for p in packs)
    assert frames_all.empty


@pytest.mark.parametrize(
    ("label", "device", "expected"),
    [
        ("FaceTime HD Camera", "laptop", "front"),
        ("Передня камера", "phone", "front"),
        ("camera2 0, facing front", "phone", "front"),
        ("Back Camera", "phone", "back"),
        ("Задня камера", "phone", "back"),
        ("camera 1, facing REAR", "tablet", "back"),
        ("Integrated Webcam", "laptop", "front"),
        ("", "phone", "unknown"),
    ],
)
def test_camera_facing_from_label(label: str, device: str, expected: str) -> None:
    assert ipp.camera_facing_from_label(label, device) == expected


def test_camera_facing_derived_vs_reported(tmp_path: Path) -> None:
    make_pack(tmp_path / "a", camera_label="Back Camera", device_type="phone")
    _, derived, _ = ingest(tmp_path / "a")
    assert set(derived["camera_facing"]) == {"back"} and set(derived["camera_facing_source"]) == {"derived"}

    make_pack(tmp_path / "b", device_type="phone", extra_columns={"camera_facing": "front"})
    _, reported, _ = ingest(tmp_path / "b")
    assert set(reported["camera_facing"]) == {"front"} and set(reported["camera_facing_source"]) == {"reported"}


def test_image_metrics_constant_image() -> None:
    image = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    metrics = ipp.image_metrics(image, (64, 36), 256)
    assert metrics["brightness_px"] == pytest.approx(100, abs=0.5)
    assert metrics["contrast_px"] == pytest.approx(0, abs=1e-6)
    assert metrics["sharpness_px"] == pytest.approx(0, abs=1e-6)


def test_main_writes_outputs_and_is_idempotent(tmp_path: Path) -> None:
    packs_dir, interim_dir = tmp_path / "packs", tmp_path / "out"
    make_pack(packs_dir)
    config = tmp_path / "config.yaml"
    config.write_text(
        "own_data:\n"
        f"  packs_dir: '{packs_dir.as_posix()}'\n  interim_dir: '{interim_dir.as_posix()}'\n"
        "  vocab_version: '1.0'\n  frames_per_clip: 5\n  clips_per_env: 2\n"
        "  brightness_size: [64, 36]\n  sharpness_side: 256\n",
        encoding="utf-8",
    )
    age_files(*packs_dir.rglob("*"))  # every file under packs_dir is an input compared by mtime
    ipp.main(argv=["--config", str(config)])
    outputs = [interim_dir / name for name in ipp.OUTPUT_FILES]
    assert all(p.is_file() for p in outputs)
    assert pd.read_csv(interim_dir / "frames_all.csv").shape[0] == 10
    assert "P02" in (interim_dir / "ingest_report.md").read_text(encoding="utf-8")

    mtimes = [p.stat().st_mtime_ns for p in outputs]
    ipp.main(argv=["--config", str(config)])  # up to date -> skipped
    assert [p.stat().st_mtime_ns for p in outputs] == mtimes
    age_files(*outputs)  # so a rewrite under --force is guaranteed to change the mtimes
    mtimes = [p.stat().st_mtime_ns for p in outputs]
    ipp.main(argv=["--config", str(config), "--force"])
    assert [p.stat().st_mtime_ns for p in outputs] != mtimes
