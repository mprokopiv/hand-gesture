"""Live webcam demo of approaches A and B for the defence presentation (not an evaluation).

``python -m hand_track.demo.live [--camera 0] [--width 1280 --height 720] [--device cuda]``

The camera frame is processed exactly like a recorded frame:

- **Guide box**: the recording page's centred square with side
  ``demo.live.roi_fraction[distance]`` x the shorter frame side (0.6 near,
  0.3 far, as ``manifest.json -> config.roi_fraction``).
- **Model input**: that box + ``crop.padding`` on each side made square,
  clamped and shifted into the frame. This is ``crop_roi.compute_crop_box``
  itself (``region_box``).
- **No mirroring on the model side**: the recorded frames were not
  mirrored, so the models get the raw camera pixels. Only the shown frame
  is mirrored, and the keypoints are mirrored with it. The box is centred,
  so its position is the same in both.
- **A**: MediaPipe Hands (``create_hands_detector``, one hand,
  ``min_detection_confidence`` from ``mediapipe``) on the region. By default
  it uses per-frame detection with ``static_image_mode=True``, as in the
  experiment (``demo.live.static_image_mode``). ``--tracking`` switches to
  the video mode (``static_image_mode=False`` plus
  ``min_tracking_confidence``).
  then the pipeline's own N2 + 38 GEOM features (``predict_photos.
  photo_features``), then the saved final pipeline scaler -> PCA -> SVM
  (``train_final``).
- **B**: the region is cached as for training (``cnn_train.cache_image``,
  256 px) and passed through ``cnn_train.to_input`` (224 px, ImageNet
  normalization) into the final MobileNetV2.
- **Smoothing**: the mean probability over the last ``smoothing_window`` (5)
  frames, as the clip rule. Frames of A without a hand are left out of the
  mean; when the current frame has no hand, "Кисть не знайдено" is shown.

Interface: the mirrored frame with the guide box, coloured green / yellow
by ``demo.confidence_threshold`` (red when A finds no hand). The result
"<gesture> — <p>" sits above the box on a translucent plate. A shows the
keypoints and skeleton. The approach name and processing time (without
camera capture) are in the upper left corner. Mode 3 shows two copies of
the frame side by side. Keys: 1/2/3 approach, D simulated low light, R
record, S screenshot, H help, Q/Esc quit. Every text comes from
``demo.live.texts`` and is drawn with PIL (cv2.putText has no Cyrillic),
with fonts and rendered texts cached.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from hand_track.demo import predict_photos as dp
from hand_track.demo import train_final as tf
from hand_track.evaluation.compare_ab import format_number
from hand_track.models import cnn_train as ct
from hand_track.preprocessing.crop_roi import compute_crop_box
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

WINDOW = "HandTrack"
MODE_A, MODE_B, MODE_BOTH = 1, 2, 3
ESC = 27
# Latin keys plus the same physical keys on the Ukrainian layout.
KEY_ACTIONS = {
    **{ord(c): "dim" for c in "dDвВ"},
    **{ord(c): "record" for c in "rRкК"},
    **{ord(c): "screenshot" for c in "sSіІыЫ"},
    **{ord(c): "help" for c in "hHрР"},
    **{ord(c): "quit" for c in "qQйЙ"},
    ESC: "quit",
    ord("1"): MODE_A,
    ord("2"): MODE_B,
    ord("3"): MODE_BOTH,
}


# --- geometry -------------------------------------------------------------------------------------


def guide_roi(width: int, height: int, fraction: float) -> tuple[float, float, float, float]:
    """Normalized (x, y, w, h) of the recording page's guide box: centred square, side = fraction * shorter side."""
    side = fraction * min(width, height)
    w, h = side / width, side / height
    return (1 - w) / 2, (1 - h) / 2, w, h


def guide_box_px(width: int, height: int, fraction: float) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the guide box in pixels (identical in the raw and the mirrored frame)."""
    x, y, w, h = guide_roi(width, height, fraction)
    return round(x * width), round(y * height), round((x + w) * width), round((y + h) * height)


def region_box(width: int, height: int, fraction: float, padding: float) -> tuple[int, int, int]:
    """(x, y, side) of the model input: crop_roi.compute_crop_box of the guide box."""
    return compute_crop_box(width, height, guide_roi(width, height, fraction), padding)


def extract_region(frame_bgr: np.ndarray, box: tuple[int, int, int]) -> np.ndarray:
    """RGB copy of the square region of the raw (non-mirrored) frame."""
    x, y, side = box
    return cv2.cvtColor(frame_bgr[y : y + side, x : x + side], cv2.COLOR_BGR2RGB)


def dim_frame(frame: np.ndarray, factor: float) -> np.ndarray:
    """Simulated low light: every pixel value x factor (uint8, rounded)."""
    return cv2.convertScaleAbs(frame, alpha=float(factor), beta=0)


# --- smoothing and state --------------------------------------------------------------------------


class ProbabilitySmoother:
    """Mean probabilities over the last `window` frames; frames without a prediction (None) are left out."""

    def __init__(self, window: int) -> None:
        self.frames: deque[np.ndarray | None] = deque(maxlen=int(window))

    def reset(self) -> None:
        self.frames.clear()

    def update(self, proba: np.ndarray | None) -> np.ndarray | None:
        """Add the current frame; returns the smoothed probabilities, or None when the current frame has none."""
        self.frames.append(None if proba is None else np.asarray(proba, dtype=float))
        if proba is None:
            return None
        return np.mean([p for p in self.frames if p is not None], axis=0)


def confidence_state(proba: np.ndarray | None, threshold: float) -> str:
    """'none' (no hand), 'high' (max probability >= threshold) or 'low'."""
    if proba is None:
        return "none"
    return "high" if float(np.max(proba)) >= threshold else "low"


def result_text(proba: np.ndarray, classes: list[str], class_names: dict[str, str], template: str,
                decimals: int) -> str:  # fmt: skip
    """'Кулак — 0,97': the arg-max class (lowest index on ties) with a capital letter and a decimal comma."""
    best = int(np.argmax(proba))
    name = class_names[classes[best]]
    return template.format(gesture=name[:1].upper() + name[1:], p=format_number(float(proba[best]), decimals))


# --- approaches -------------------------------------------------------------------------------------


@dataclass
class Prediction:
    proba: np.ndarray | None  # current frame, before smoothing; None = no hand (A)
    ms: float  # region extraction to probabilities, without camera capture and drawing
    landmarks: np.ndarray | None = None  # (21, 3) normalized to the region (A)
    preview: np.ndarray | None = None  # RGB network input (B)


class ApproachA:
    def __init__(self, model: Any, feature_columns: list[str], hands: Any, normalization_cfg: dict[str, Any],
                 n_classes: int) -> None:  # fmt: skip
        self.model, self.feature_columns, self.hands = model, feature_columns, hands
        self.normalization_cfg, self.n_classes = normalization_cfg, n_classes

    def features(self, region_rgb: np.ndarray) -> tuple[bool, np.ndarray, Any]:
        """(found, (21, 3) landmarks, 1-row GEOM table in the model's column order): the pipeline's own functions."""
        found, xyz, features = dp.photo_features(self.hands, region_rgb, self.normalization_cfg)
        return found, xyz, features[self.feature_columns]

    def predict(self, frame_bgr: np.ndarray, box: tuple[int, int, int]) -> Prediction:
        start = time.perf_counter()
        found, xyz, features = self.features(extract_region(frame_bgr, box))
        proba = dp.predict_a(self.model, features, found, self.n_classes) if found else None
        return Prediction(proba, (time.perf_counter() - start) * 1000, landmarks=xyz if found else None)


class ApproachB:
    def __init__(self, model: Any, settings: ct.TrainSettings, cache_size: int) -> None:
        self.model, self.settings, self.cache_size = model, settings, cache_size

    def cached(self, region_rgb: np.ndarray) -> np.ndarray:
        """The region as cached for training: RGB uint8 cache_size x cache_size."""
        return ct.cache_image(region_rgb, self.cache_size)

    def network_input(self, region_rgb: np.ndarray) -> Any:
        """The (1, 3, 224, 224) ImageNet-normalized tensor the network sees (cnn_train.to_input)."""
        return ct.to_input(self.cached(region_rgb)[None], self.settings.device, self.settings.input_size)

    def predict(self, frame_bgr: np.ndarray, box: tuple[int, int, int]) -> Prediction:
        start = time.perf_counter()
        cache = self.cached(extract_region(frame_bgr, box))[None]
        proba = ct.predict_proba(self.model, cache, np.arange(1), self.settings, 1)[0]
        ms = (time.perf_counter() - start) * 1000
        size = self.settings.input_size
        return Prediction(proba, ms, preview=cv2.resize(cache[0], (size, size), interpolation=cv2.INTER_AREA))


# --- drawing --------------------------------------------------------------------------------------------


class TextRenderer:
    """Cyrillic text via PIL, cached as (BGR, alpha) sprites per (text, size, colour)."""

    def __init__(self, font_paths: list[str], max_cached: int = 2000) -> None:
        self.font_paths, self.max_cached = font_paths, max_cached
        self.fonts: dict[int, Any] = {}
        self.sprites: dict[tuple[str, int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}

    def font(self, size: int) -> Any:
        if size not in self.fonts:
            self.fonts[size] = dp.load_font(self.font_paths, size)
        return self.fonts[size]

    def sprite(self, text: str, size: int, color_bgr: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        key = (text, size, tuple(color_bgr))
        if key not in self.sprites:
            from PIL import Image, ImageDraw

            font = self.font(size)
            left, top, right, bottom = font.getbbox(text)
            width, height = max(1, right - left), max(1, bottom - top)
            mask = Image.new("L", (width, height), 0)
            ImageDraw.Draw(mask).text((-left, -top), text, fill=255, font=font)
            alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
            bgr = np.empty((height, width, 3), dtype=np.float32)
            bgr[:] = color_bgr
            if len(self.sprites) >= self.max_cached:  # timings change every frame; keep the cache bounded
                self.sprites.clear()
            self.sprites[key] = (bgr, alpha)
        return self.sprites[key]

    def size(self, text: str, size: int) -> tuple[int, int]:
        bgr, _ = self.sprite(text, size, (255, 255, 255))
        return bgr.shape[1], bgr.shape[0]

    def draw(self, image: np.ndarray, text: str, x: int, y: int, size: int, color_bgr: tuple[int, ...]) -> None:
        """Blend the text with its top-left corner at (x, y); clipped at the image border."""
        bgr, alpha = self.sprite(text, size, color_bgr)
        blend(image, x, y, bgr, alpha)


def blend(image: np.ndarray, x: int, y: int, bgr: np.ndarray, alpha: np.ndarray | float) -> None:
    """image[y:, x:] = image * (1 - alpha) + bgr * alpha over the overlapping area (in place)."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, image.shape[1]), min(y + h, image.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    src = bgr[y0 - y : y1 - y, x0 - x : x1 - x]
    a = alpha[y0 - y : y1 - y, x0 - x : x1 - x] if isinstance(alpha, np.ndarray) else alpha
    roi = image[y0:y1, x0:x1].astype(np.float32)
    image[y0:y1, x0:x1] = (roi * (1 - a) + src * a).astype(np.uint8)


def plate(image: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, ...], alpha: float) -> None:
    """Translucent filled rectangle."""
    block = np.empty((max(0, y1 - y0), max(0, x1 - x0), 3), dtype=np.float32)
    block[:] = color
    blend(image, x0, y0, block, alpha)


@dataclass
class PanelView:
    title: str
    proba: np.ndarray | None  # smoothed; None = no hand in the current frame
    ms: float
    landmarks: np.ndarray | None = None
    preview: np.ndarray | None = None


@dataclass
class Style:
    texts: dict[str, Any]
    colors: dict[str, tuple[int, ...]]
    plate_alpha: float
    font_result: int
    font_info: int
    font_menu: int
    threshold: float
    decimals: int
    preview_size: int
    classes: list[str] = field(default_factory=list)
    class_names: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Style:
        live = config["demo"]["live"]
        return cls(
            texts=live["texts"],
            colors={k: tuple(int(c) for c in v) for k, v in live["colors"].items()},
            plate_alpha=float(live["plate_alpha"]),
            font_result=int(live["font_size_result"]),
            font_info=int(live["font_size_info"]),
            font_menu=int(live["font_size_menu"]),
            threshold=float(config["demo"]["confidence_threshold"]),
            decimals=int(live["probability_decimals"]),
            preview_size=int(live["preview_size"]),
            classes=list(config["gesture_classes"]),
            class_names=dict(config["demo"]["class_names"]),
        )


def text_block(image: np.ndarray, renderer: TextRenderer, lines: list[str], x: int, y: int, size: int,
               style: Style, pad: int = 8) -> tuple[int, int]:  # fmt: skip
    """Lines on one translucent plate with the top-left corner at (x, y); returns the plate's (width, height)."""
    sizes = [renderer.size(line, size) for line in lines]
    step = int(size * 1.35)
    width = max(w for w, _ in sizes) + 2 * pad
    height = step * len(lines) + 2 * pad - (step - size)
    plate(image, x, y, x + width, y + height, style.colors["plate"], style.plate_alpha)
    for i, line in enumerate(lines):
        renderer.draw(image, line, x + pad, y + pad + i * step, size, style.colors["text"])
    return width, height


def draw_panel(frame_mirrored: np.ndarray, view: PanelView | None, guide: tuple[int, int, int, int],
               region: tuple[int, int, int], fps: float, width: int, renderer: TextRenderer,
               style: Style) -> np.ndarray:  # fmt: skip
    """One shown frame: scaled mirrored frame, guide box, keypoints (A), result above the box, info corner."""
    src_h, src_w = frame_mirrored.shape[:2]
    scale = width / src_w
    image = cv2.resize(frame_mirrored, (width, round(src_h * scale)), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = (round(v * scale) for v in guide)
    if view is None:  # start screen: the box only
        cv2.rectangle(image, (x0, y0), (x1, y1), style.colors["text"], 2, cv2.LINE_AA)
        return image
    state = confidence_state(view.proba, style.threshold)
    color = style.colors[state]
    cv2.rectangle(image, (x0, y0), (x1, y1), color, 3, cv2.LINE_AA)

    if view.landmarks is not None:  # region coordinates -> raw pixels -> mirrored shown pixels
        rx, ry, side = region
        pts = [(round((src_w - (rx + lx * side)) * scale), round((ry + ly * side) * scale))
               for lx, ly in view.landmarks[:, :2]]  # fmt: skip
        for a, b in dp.hand_connections():
            cv2.line(image, pts[a], pts[b], style.colors["text"], 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, 3, color, -1, cv2.LINE_AA)

    texts = style.texts
    if view.proba is None:
        label = texts["no_hand"]
    else:
        label = result_text(view.proba, style.classes, style.class_names, texts["result"], style.decimals)
    label_w, label_h = renderer.size(label, style.font_result)
    pad = style.font_result // 4
    top = y0 - label_h - 3 * pad if y0 - label_h - 3 * pad >= 0 else y0 + pad  # inside the box if no room
    left = (x0 + x1) // 2 - label_w // 2 - pad
    plate(image, left, top, left + label_w + 2 * pad, top + label_h + 2 * pad, style.colors["plate"],
          style.plate_alpha)  # fmt: skip
    renderer.draw(image, label, left + pad, top + pad, style.font_result, color)

    timing = texts["timing"].format(ms=format_number(view.ms, 1), fps=format_number(fps, 0))
    text_block(image, renderer, [view.title, timing], 10, 10, style.font_info, style)

    if view.preview is not None and style.preview_size > 0:
        size = style.preview_size
        preview = cv2.cvtColor(cv2.resize(view.preview, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        px, py = image.shape[1] - size - 10, image.shape[0] - size - 10
        if px > 0 and py > style.font_info + 10:
            image[py : py + size, px : px + size] = preview
            cv2.rectangle(image, (px - 1, py - 1), (px + size, py + size), style.colors["text"], 1)
            cap_w, cap_h = renderer.size(texts["preview"], style.font_info)
            renderer.draw(image, texts["preview"], px + (size - cap_w) // 2, py - cap_h - 6, style.font_info,
                          style.colors["text"])  # fmt: skip
    return image


def centered_lines(image: np.ndarray, renderer: TextRenderer, lines: list[str], size: int, style: Style) -> None:
    widths = [renderer.size(line, size)[0] for line in lines]
    step, pad = int(size * 1.45), size
    width, height = max(widths) + 2 * pad, step * len(lines) + 2 * pad - (step - size)
    x, y = (image.shape[1] - width) // 2, (image.shape[0] - height) // 2
    plate(image, x, y, x + width, y + height, style.colors["plate"], max(style.plate_alpha, 0.8))
    for i, line in enumerate(lines):
        renderer.draw(image, line, x + pad, y + pad + i * step, size, style.colors["text"])


def draw_overlays(image: np.ndarray, renderer: TextRenderer, style: Style, *, menu: bool, help_on: bool,
                  dimmed: bool, recording: bool, toast: str | None) -> np.ndarray:  # fmt: skip
    """Window-wide layers: start menu or help, dim banner, recording dot, hint and a short message."""
    texts, info = style.texts, style.font_info
    if menu:
        centered_lines(image, renderer, list(texts["menu"]), style.font_menu, style)
    elif help_on:
        centered_lines(image, renderer, list(texts["help"]), style.font_menu, style)
    h, w = image.shape[:2]
    if dimmed:
        tw, th = renderer.size(texts["dim"], info + 4)
        x, y = (w - tw) // 2 - 10, h - th - 34
        plate(image, x, y, x + tw + 20, y + th + 16, style.colors["plate"], style.plate_alpha)
        renderer.draw(image, texts["dim"], x + 10, y + 8, info + 4, style.colors["low"])
    if recording:
        tw, th = renderer.size(texts["recording"], info)
        x = w - tw - 46
        plate(image, x, 10, w - 10, 20 + th + 6, style.colors["plate"], style.plate_alpha)
        cv2.circle(image, (x + 16, 13 + (th + 10) // 2), 7, (0, 0, 230), -1, cv2.LINE_AA)
        renderer.draw(image, texts["recording"], x + 30, 16, info, style.colors["text"])
    if not menu:
        hint_w, hint_h = renderer.size(texts["hint"], info)
        plate(image, 10, h - hint_h - 26, 30 + hint_w, h - 10, style.colors["plate"], style.plate_alpha)
        renderer.draw(image, texts["hint"], 20, h - hint_h - 18, info, style.colors["text"])
    if toast:
        tw, th = renderer.size(toast, info)
        x, y = (w - tw) // 2 - 10, 10
        plate(image, x, y, x + tw + 20, y + th + 16, style.colors["plate"], style.plate_alpha)
        renderer.draw(image, toast, x + 10, y + 8, info, style.colors["text"])
    return image


def compose(panels: list[np.ndarray]) -> np.ndarray:
    """Panels side by side (same height) with a thin dark gap."""
    if len(panels) == 1:
        return panels[0]
    height = max(p.shape[0] for p in panels)
    gap = np.full((height, 6, 3), 30, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for i, panel in enumerate(panels):
        if i:
            parts.append(gap)
        parts.append(cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0))
    return np.hstack(parts)


# --- recording --------------------------------------------------------------------------------------------


def output_name(prefix: str, suffix: str, now: datetime | None = None) -> str:
    return f"{prefix}_{(now or datetime.now()).strftime('%Y%m%d_%H%M%S')}{suffix}"


class Recorder:
    """mp4 of the window; frames of another size (mode switch) are resized to the first frame's size."""

    def __init__(self, path: Path, fps: float, first_frame: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.size = (first_frame.shape[1], first_frame.shape[0])
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        if not self.writer.isOpened():
            raise OSError(f"could not open a video writer for {path}")

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


# --- main loop ------------------------------------------------------------------------------------------


def key_action(code: int) -> int | str | None:
    return None if code < 0 else KEY_ACTIONS.get(code)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY  # DirectShow opens fast and honours the size
    camera = cv2.VideoCapture(index, backend)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not camera.isOpened():
        raise OSError(f"camera {index} could not be opened")
    return camera


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live webcam demo of approaches A and B (presentation).")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: demo.live.camera)")
    parser.add_argument("--width", type=int, default=None, help="Requested capture width (default: demo.live.width)")
    parser.add_argument("--height", type=int, default=None, help="Requested capture height")
    parser.add_argument("--distance", type=str, default=None, help="Guide box size: near or far (demo.live.distance)")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu for B (default: cuda if available)")
    parser.add_argument("--tracking", action="store_true",
                        help="MediaPipe tracking mode (static_image_mode=False) instead of per-frame detection")  # fmt: skip
    return parser


def detector_static_mode(live_cfg: dict[str, Any], tracking: bool) -> bool:
    """static_image_mode for MediaPipe: demo.live.static_image_mode unless --tracking is given."""
    return False if tracking else bool(live_cfg["static_image_mode"])


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    demo, live = config["demo"], config["demo"]["live"]
    classes = list(config["gesture_classes"])
    distance = args.distance or live["distance"]
    if distance not in live["roi_fraction"]:
        raise SystemExit(f"--distance must be one of {list(live['roi_fraction'])}")
    fraction, padding = float(live["roi_fraction"][distance]), float(config["crop"]["padding"])
    device = args.device or ct.default_device()

    a_model, a_meta = tf.load_final_a(tf.a_model_path(config), classes)
    b_model, settings = tf.load_final_cnn(config, device)
    logger.info("model A: %s on %d frames of %s; model B: %s/%s on %s", a_meta["classifier"], a_meta["n_frames"],
                ", ".join(a_meta["participants"]), settings.backbone, settings.regime, device)  # fmt: skip
    from hand_track.detection.detect_and_crop import create_hands_detector

    static = detector_static_mode(live, args.tracking)
    logger.info("MediaPipe: %s", "per-frame detection (static_image_mode=True)" if static else "tracking mode")
    hands = create_hands_detector(config["mediapipe"], max_num_hands=int(config["landmarks_on_crops"]["max_num_hands"]),
                                  static_image_mode=static)  # fmt: skip
    approaches = {
        MODE_A: ApproachA(a_model, list(a_meta["feature_columns"]), hands, config["normalization"], len(classes)),
        MODE_B: ApproachB(b_model, settings, int(config["models"]["cnn"]["cache_size"])),
    }
    style = Style.from_config(config)
    titles = {MODE_A: style.texts["title_a"], MODE_B: style.texts["title_b"]}
    smoothers = {m: ProbabilitySmoother(int(live["smoothing_window"])) for m in approaches}
    renderer = TextRenderer(list(demo["font_paths"]))
    output_dir = Path(demo["output_dir"])

    camera = open_camera(args.camera if args.camera is not None else int(live["camera"]),
                         args.width or int(live["width"]), args.height or int(live["height"]))  # fmt: skip
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    mode: int | None = None
    dimmed = help_on = False
    recorder: Recorder | None = None
    toast, toast_until = None, 0.0
    fps, last = 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                logger.error("camera frame could not be read")
                break
            if dimmed:
                frame = dim_frame(frame, float(live["dim_factor"]))
            height, width = frame.shape[:2]
            guide, region = guide_box_px(width, height, fraction), region_box(width, height, fraction, padding)
            mirrored = cv2.flip(frame, 1)
            modes = [] if mode is None else ([MODE_A, MODE_B] if mode == MODE_BOTH else [mode])
            panel_width = int(live["panel_width_dual"] if len(modes) == 2 else live["panel_width_single"])
            panels = []
            for m in modes:
                prediction = approaches[m].predict(frame, region)
                smoothed = smoothers[m].update(prediction.proba)
                view = PanelView(titles[m], smoothed, prediction.ms, prediction.landmarks, prediction.preview)
                panels.append(draw_panel(mirrored, view, guide, region, fps, panel_width, renderer, style))
            if not panels:
                panels.append(draw_panel(mirrored, None, guide, region, fps, panel_width, renderer, style))
            image = compose(panels)
            now = time.perf_counter()
            fps = 1 / max(now - last, 1e-6) if fps == 0 else 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            if toast and now > toast_until:
                toast = None
            draw_overlays(image, renderer, style, menu=mode is None, help_on=help_on, dimmed=dimmed,
                          recording=recorder is not None, toast=toast)  # fmt: skip
            if recorder is not None:
                recorder.write(image)
            cv2.imshow(WINDOW, image)

            action = key_action(cv2.waitKeyEx(1))
            if action == "quit" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if action in (MODE_A, MODE_B, MODE_BOTH) and action != mode:
                mode = int(action)
                for smoother in smoothers.values():
                    smoother.reset()
            elif action == "dim":
                dimmed = not dimmed
            elif action == "help":
                help_on = not help_on
            elif action == "screenshot":
                path = output_dir / output_name("demo", ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imencode(".png", image)[1].tofile(str(path))
                toast, toast_until = style.texts["saved"].format(name=path.name), now + 2.0
                logger.info("screenshot %s", path)
            elif action == "record":
                if recorder is None:
                    recorder = Recorder(output_dir / output_name("demo", ".mp4"), float(live["record_fps"]), image)
                    logger.info("recording to %s", recorder.path)
                else:
                    recorder.close()
                    toast, toast_until = style.texts["saved"].format(name=recorder.path.name), now + 2.0
                    logger.info("recording saved: %s", recorder.path)
                    recorder = None
    finally:
        if recorder is not None:
            recorder.close()
        camera.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
