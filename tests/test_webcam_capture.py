"""Unit tests for Stage 1a (hand_track.capture.webcam_capture).

No real webcam or display is used: cv2's GUI calls (`imshow`, `waitKey`) are
monkeypatched and the capture device is a small fake object.
"""

from datetime import datetime

import cv2
import numpy as np
import pytest

from hand_track.capture import webcam_capture as wc


def test_format_session_timestamp() -> None:
    assert wc.format_session_timestamp(datetime(2026, 8, 9, 14, 5, 3)) == "20260809_140503"


def test_make_session_dir() -> None:
    session_dir = wc.make_session_dir("data/raw", "20260809_140503")
    assert session_dir.as_posix() == "data/raw/webcam/session_20260809_140503"


def test_frame_filename() -> None:
    assert wc.frame_filename(0) == "frame_000000.png"
    assert wc.frame_filename(42) == "frame_000042.png"


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00"),
        (5, "00:05"),
        (65, "01:05"),
        (-3, "00:00"),
    ],
)
def test_format_elapsed(seconds: int, expected: str) -> None:
    assert wc.format_elapsed(seconds) == expected


class _FakeCap:
    """Stands in for cv2.VideoCapture: yields preset frames, then no more."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = iter(frames)
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = next(self._frames, None)
        return frame is not None, frame

    def release(self) -> None:
        self.released = True


def test_run_capture_loop_saves_frames_at_target_fps(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    keys = iter([ord("s"), 255, 255, ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda *_a, **_k: next(keys))

    times = iter([0.0, 0.6, 1.3, 1.4])

    frames = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(4)]
    cap = _FakeCap(frames)

    wc.run_capture_loop(cap, tmp_path, record_fps=2, now_fn=lambda: next(times))

    assert cap.released is True
    session_dirs = list((tmp_path / "webcam").glob("session_*"))
    assert len(session_dirs) == 1
    saved_frames = sorted(p.name for p in session_dirs[0].glob("*.png"))
    assert saved_frames == ["frame_000000.png", "frame_000001.png"]


def test_run_capture_loop_quit_without_recording_saves_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *_a, **_k: ord("q"))

    frames = [np.zeros((4, 4, 3), dtype=np.uint8)]
    cap = _FakeCap(frames)

    wc.run_capture_loop(cap, tmp_path, record_fps=10, now_fn=lambda: 0.0)

    assert cap.released is True
    assert not (tmp_path / "webcam").exists()
