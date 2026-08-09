"""Stage 1a — raw webcam frame collector.

Pure raw-frame collection. MediaPipe is never imported or used here — hand
detection only ever happens later, uniformly across every source image, in
`hand_track.detection.detect_and_crop` (Stage 2).

Opens the webcam and shows a live preview with a simple on-screen recording
indicator (``REC`` + elapsed timer). No hand overlay, no detection, no
gesture label is produced at this stage.

Keys:
    S -- start a new recording session: raw PNG frames are written to
         ``data/raw/webcam/session_<timestamp>/`` as they are captured.
    E -- end the current session (frames already written to disk stay put).
    Q -- quit; if a session is in progress it is ended first (every frame is
         flushed to disk as soon as it is captured, so quitting never loses
         already-recorded frames).
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

WINDOW_NAME = "HandTrack — webcam capture (S start / E end / Q quit)"
SESSION_DIR_PREFIX = "session_"
SESSION_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
FRAME_FILENAME_DIGITS = 6

KEY_START = {ord("s"), ord("S")}
KEY_END = {ord("e"), ord("E")}
KEY_QUIT = {ord("q"), ord("Q")}


def format_session_timestamp(moment: datetime) -> str:
    """Format a datetime as the timestamp used in session directory names."""
    return moment.strftime(SESSION_TIMESTAMP_FORMAT)


def make_session_dir(raw_data_dir: str | Path, timestamp: str) -> Path:
    """Build the session directory path for a webcam recording session.

    Matches the architecture table: ``data/raw/webcam/session_<timestamp>/``.
    """
    return Path(raw_data_dir) / "webcam" / f"{SESSION_DIR_PREFIX}{timestamp}"


def frame_filename(frame_index: int) -> str:
    """Build the filename for the frame_index-th saved frame of a session."""
    return f"frame_{frame_index:0{FRAME_FILENAME_DIGITS}d}.png"


def format_elapsed(seconds: float) -> str:
    """Format elapsed recording time as MM:SS for the on-screen timer."""
    total_seconds = max(0, int(seconds))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def draw_rec_indicator(frame: Any, elapsed_seconds: float) -> Any:
    """Draw a simple REC + timer overlay in-place and return the frame."""
    text = f"REC {format_elapsed(elapsed_seconds)}"
    cv2.circle(frame, (24, 24), 10, (0, 0, 255), thickness=-1)
    cv2.putText(
        frame,
        text,
        (44, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def run_capture_loop(
    cap: Any,
    raw_data_dir: str | Path,
    record_fps: float,
    *,
    window_name: str = WINDOW_NAME,
    now_fn: Any = time.monotonic,
) -> None:
    """Drive the preview/record/quit loop against an already-open capture device.

    Split out from `main()` so the control flow (start/end/quit, frame
    throttling) is exercised by tests against a fake `cap`/cv2 stand-in,
    without needing a real webcam or display.
    """
    save_interval = 1.0 / record_fps
    recording = False
    session_dir: Path | None = None
    frame_index = 0
    session_start = 0.0
    last_save_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            display = frame.copy()
            now = now_fn()

            if recording:
                draw_rec_indicator(display, now - session_start)
                if now - last_save_time >= save_interval:
                    cv2.imwrite(str(session_dir / frame_filename(frame_index)), frame)
                    frame_index += 1
                    last_save_time = now

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key in KEY_START and not recording:
                timestamp = format_session_timestamp(datetime.now())
                session_dir = make_session_dir(raw_data_dir, timestamp)
                session_dir.mkdir(parents=True, exist_ok=True)
                frame_index = 0
                session_start = now
                last_save_time = 0.0
                recording = True
            elif key in KEY_END and recording:
                recording = False
            elif key in KEY_QUIT:
                recording = False
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
    parser = argparse.ArgumentParser(description="Stage 1a — raw webcam frame collector.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    camera = config["camera"]
    raw_data_dir = config["paths"]["raw_data_dir"]

    cap = cv2.VideoCapture(camera["device_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera["frame_height"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at device_index={camera['device_index']!r}")

    run_capture_loop(cap, raw_data_dir, camera["record_fps"])


if __name__ == "__main__":
    main()
