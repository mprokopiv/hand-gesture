"""Presentation examples: clips where approaches A and B disagree, shown from the stored predictions.

Illustration only — nothing is trained, no metric is computed and nothing is
written to ``results/``; the only outputs go to ``demo.output_dir``.

Sources: ``crops_all.csv`` (crop path, brightness, ``excluded_dark``,
``mirrored_fix``), ``frames_all.csv``, ``landmarks_mediapipe.csv``, the A
predictions of ``demo.examples.a_model`` in ``classical_predictions.csv``
and the B run files of ``demo.examples.b_model`` (one seed) in
``models.cnn.predictions_dir``.

Clip predictions use ``compare_ab.clip_predictions`` (clip key =
participant_id + clip_id; argmax of the mean probabilities over predicted
frames, lowest class index on ties, "none" without any predicted frame).
Persons are shown by ``evaluation.article.participant_display`` (checked
against the data by ``compare_ab.check_participant_display``); codes, file
names and clip ids never appear on an image.

A clip is eligible when it has ``own_data.frames_per_clip`` frames, none
dark and none mirrored. Candidate groups:

- **low** (``low_lighting``): A finds no hand on any frame and the B clip
  prediction is right; sorted by B clip confidence (mean probability of
  the predicted class).
- **bright** (``bright_lighting``): A is right on every frame and the B clip
  prediction is wrong; sorted by A clip confidence.

``--candidates`` writes ``candidates_low.png`` / ``candidates_bright.png``
(``n_candidates`` tiles each: frame ``frame_position`` with the MediaPipe
keypoints) and prints index, participant number, clip_id and mean
brightness. ``--pick <low> <bright>`` writes ``example_clips.png``
(``figure_width_cm`` wide at ``figure_dpi``): one column per chosen clip with
the frame, the A and B answers and the participant number and lighting.
``--pick-low i.. --pick-bright j..`` (1-4 candidate indices per group) writes
``example_low.png`` and ``example_bright.png``: one row of square tiles,
``row_width_cm`` wide at ``figure_dpi`` with equal gaps; each tile shows the
frame, the A and B answers and "participant number · gesture · lighting".
The caption font is the largest size up to ``row_font_size_max`` at which
every caption line fits its tile."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pandas as pd

from hand_track.capture.ingest_participant_pack import read_image
from hand_track.demo.predict_photos import demo_sheet, load_font, render_panel
from hand_track.evaluation.compare_ab import check_participant_display, clip_predictions, format_number, to_bool
from hand_track.models.cnn_train import RUN_FILE_RE
from hand_track.detection.detect_and_crop import NUM_LANDMARKS
from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

if TYPE_CHECKING:
    from PIL import Image as PILImage

logger = logging.getLogger(__name__)

CLIP_KEY = ["participant_id", "clip_id"]
OUTPUT_NAMES = {
    "low": "candidates_low.png",
    "bright": "candidates_bright.png",
    "figure": "example_clips.png",
    "row_low": "example_low.png",
    "row_bright": "example_bright.png",
}
MAX_ROW_TILES = 4


# --- inputs -------------------------------------------------------------------------------------------


def proba_columns(classes: list[str]) -> list[str]:
    return [f"p_{c}" for c in classes]


def load_frames(frames_csv: Path, crops_csv: Path, landmarks_csv: Path) -> pd.DataFrame:
    """Every own frame with its clip, crop, flags and MediaPipe landmarks (x, y of 21 points)."""
    frames = pd.read_csv(frames_csv, dtype=str, keep_default_na=False)
    crops = pd.read_csv(crops_csv, dtype=str, keep_default_na=False)
    if "mirrored_fix" not in crops.columns:
        crops["mirrored_fix"] = "False"
    xy = [f"{a}{i}" for i in range(NUM_LANDMARKS) for a in ("x", "y")]
    marks = pd.read_csv(landmarks_csv, usecols=["frame_id", "found", *xy], dtype={"frame_id": str})
    table = (
        frames[["frame_id", "participant_id", "clip_id", "gesture", "lighting_level", "frame_index"]]
        .merge(
            crops[["frame_id", "crop_path", "brightness_px", "excluded_dark", "mirrored_fix"]],
            on="frame_id",
            how="left",
            validate="1:1",
        )  # fmt: skip
        .merge(marks.rename(columns={"found": "mediapipe_found"}), on="frame_id", how="left", validate="1:1")
    )
    for col in ("excluded_dark", "mirrored_fix", "mediapipe_found"):
        table[col] = to_bool(table[col].fillna("False"))
    table["frame_index"] = pd.to_numeric(table["frame_index"], errors="coerce")
    table["brightness_px"] = pd.to_numeric(table["brightness_px"], errors="coerce")
    return table


def load_a_predictions(classical_csv: Path, a_model: dict[str, Any], classes: list[str]) -> pd.DataFrame:
    a = pd.read_csv(classical_csv, dtype=str, keep_default_na=False)
    sel = (
        (a["classifier"] == str(a_model["classifier"]))
        & (a["feature_set"] == str(a_model["feature_set"]))
        & (a["pca"] == str(a_model["pca"]))
        & (a["train_fraction"].astype(float) == float(a_model["train_fraction"]))
    )
    if not sel.any():
        raise ValueError(f"no approach A predictions for {a_model} in {classical_csv}")
    return _prediction_columns(a[sel], classes)


def load_b_predictions(cnn_dir: Path, b_model: dict[str, Any], classes: list[str]) -> pd.DataFrame:
    prefix = f"{b_model['backbone']}_{b_model['regime']}_s{int(b_model['seed'])}_"
    files = sorted(p for p in cnn_dir.glob(f"{prefix}*.csv") if RUN_FILE_RE.match(p.name))
    if not files:
        raise ValueError(f"no approach B run files {prefix}*.csv in {cnn_dir}")
    return _prediction_columns(pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in files]), classes)


def _prediction_columns(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    out = df[["frame_id", "has_prediction", "pred", *proba_columns(classes)]].copy()
    out["has_prediction"] = to_bool(out["has_prediction"])
    out["pred"] = out["pred"].where(out["has_prediction"], "")
    for col in proba_columns(classes):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out["frame_id"].duplicated().any():
        raise ValueError("duplicate frame_id in predictions")
    return out.reset_index(drop=True)


# --- clips -----------------------------------------------------------------------------------------------


def clip_confidence(frames: pd.DataFrame, classes: list[str]) -> pd.Series:
    """Mean probability of the clip's predicted class over its predicted frames (the clip rule's own mean)."""
    with_pred = frames[frames["has_prediction"]]
    return with_pred.groupby(CLIP_KEY, sort=True)[proba_columns(classes)].mean().max(axis=1)


def clip_table(frames: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, classes: list[str], frames_per_clip: int,
               frame_position: int) -> pd.DataFrame:  # fmt: skip
    """One row per (participant_id, clip_id): eligibility, A and B clip answers and the frame that is shown."""
    grouped = frames.groupby(CLIP_KEY, sort=True)
    clips = pd.DataFrame({
        "gesture": grouped["gesture"].first(), "lighting_level": grouped["lighting_level"].first(),
        "n_frames": grouped.size(), "n_dark": grouped["excluded_dark"].sum(),
        "n_mirrored": grouped["mirrored_fix"].sum(), "brightness_mean": grouped["brightness_px"].mean(),
    })  # fmt: skip
    clips["eligible"] = (clips["n_frames"] == frames_per_clip) & (clips["n_dark"] == 0) & (clips["n_mirrored"] == 0)
    ordered = frames.sort_values([*CLIP_KEY, "frame_index"])
    shown = ordered.groupby(CLIP_KEY, sort=True).nth(frame_position - 1)
    clips["shown_frame_id"] = shown.set_index(CLIP_KEY)["frame_id"]

    meta = frames[["frame_id", *CLIP_KEY, "gesture"]]
    for name, preds in (("a", a), ("b", b)):
        f = meta.merge(preds, on="frame_id", how="inner", validate="1:1")
        clip_pred = clip_predictions(f, classes)
        clips[f"{name}_pred"] = clip_pred["pred"]
        clips[f"{name}_conf"] = clip_confidence(f, classes)
        g = f.groupby(CLIP_KEY, sort=True)
        clips[f"{name}_n_frames"] = g.size()
        clips[f"{name}_n_detected"] = g["has_prediction"].sum()
        clips[f"{name}_n_correct"] = (
            (f["has_prediction"] & (f["pred"] == f["gesture"])).groupby([f[k] for k in CLIP_KEY]).sum()
        )
    for col in ("a_n_frames", "b_n_frames", "a_n_detected", "b_n_detected", "a_n_correct", "b_n_correct"):
        clips[col] = clips[col].fillna(0).astype(int)
    clips["eligible"] &= (clips["a_n_frames"] == frames_per_clip) & (clips["b_n_frames"] == frames_per_clip)
    return clips


def select_candidates(clips: pd.DataFrame, ex_cfg: dict[str, Any], frames_per_clip: int) -> dict[str, pd.DataFrame]:
    """The two candidate groups, best first, at most n_candidates each (ties: participant_id, clip_id)."""
    n = int(ex_cfg["n_candidates"])
    ok = clips[clips["eligible"]].reset_index()
    low = ok[
        ok["lighting_level"].isin(ex_cfg["low_lighting"]) & (ok["a_n_detected"] == 0) & (ok["b_pred"] == ok["gesture"])
    ].sort_values(["b_conf", *CLIP_KEY], ascending=[False, True, True])
    bright = ok[
        ok["lighting_level"].isin(ex_cfg["bright_lighting"])
        & (ok["a_n_correct"] == frames_per_clip)
        & (ok["b_pred"] != ok["gesture"])
    ].sort_values(["a_conf", *CLIP_KEY], ascending=[False, True, True])
    return {"low": low.head(n).reset_index(drop=True), "bright": bright.head(n).reset_index(drop=True)}


# --- captions ---------------------------------------------------------------------------------------------


def tile_lines(clip: pd.Series, index: int, no: int, ex_cfg: dict[str, Any], class_names: dict[str, str]) -> list[str]:
    cap = ex_cfg["captions"]
    brightness = format_number(float(clip["brightness_mean"]), int(ex_cfg["brightness_decimals"]))
    return [cap["tile"].format(no=no, gesture=class_names[clip["gesture"]], brightness=brightness),
            cap["candidate"].format(index=index)]  # fmt: skip


def answer_lines(clip: pd.Series, ex_cfg: dict[str, Any], class_names: dict[str, str]) -> list[str]:
    """'Підхід A (kNN): ...' (or no hand) and 'Підхід B (MobileNetV2): <class> <mean probability>'."""
    cap = ex_cfg["captions"]
    a_line = (cap["a_missing"] if clip["a_pred"] == "none"
              else cap["a_found"].format(cls=class_names[clip["a_pred"]]))  # fmt: skip
    b_line = cap["b"].format(cls=class_names[clip["b_pred"]],
                             p=format_number(float(clip["b_conf"]), int(ex_cfg["probability_decimals"])))  # fmt: skip
    return [a_line, b_line]


def lighting_name(clip: pd.Series, lighting_names: dict[str, str]) -> str:
    return lighting_names.get(clip["lighting_level"], clip["lighting_level"])


def example_lines(clip: pd.Series, no: int, ex_cfg: dict[str, Any], class_names: dict[str, str],
                  lighting_names: dict[str, str]) -> list[str]:  # fmt: skip
    """--pick: the two answers and 'Номер учасника: <n>, освітлення: <...>'."""
    context = ex_cfg["captions"]["context"].format(no=no, lighting=lighting_name(clip, lighting_names))
    return [*answer_lines(clip, ex_cfg, class_names), context]


def row_lines(clip: pd.Series, no: int, ex_cfg: dict[str, Any], class_names: dict[str, str],
              lighting_names: dict[str, str]) -> list[str]:  # fmt: skip
    """--pick-low/--pick-bright: the two answers and 'Учасник <n> · <gesture> · <lighting> освітлення'."""
    context = ex_cfg["captions"]["row_context"].format(
        no=no, gesture=class_names[clip["gesture"]], lighting=lighting_name(clip, lighting_names)
    )
    return [*answer_lines(clip, ex_cfg, class_names), context]


# --- images ----------------------------------------------------------------------------------------------


def frame_panel(frame: pd.Series, lines: list[str], font: Any, size: int) -> PILImage.Image:
    """The crop with its MediaPipe keypoints (when found) and the caption lines, via predict_photos.render_panel."""
    image = read_image(Path(str(frame["crop_path"])))
    if image is None:
        raise OSError(f"could not read crop {frame['crop_path']}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    found = bool(frame["mediapipe_found"])
    xyz = np.zeros((NUM_LANDMARKS, 3))
    if found:
        xyz[:, 0] = [float(frame[f"x{i}"]) for i in range(NUM_LANDMARKS)]
        xyz[:, 1] = [float(frame[f"y{i}"]) for i in range(NUM_LANDMARKS)]
    return render_panel(rgb, xyz, found, lines, font, size)


def grid(panels: list[PILImage.Image], columns: int, gap: int = 12) -> PILImage.Image:
    from PIL import Image

    rows = [demo_sheet(panels[i : i + columns], gap) for i in range(0, len(panels), columns)]
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + gap * (len(rows) - 1)),
                      "white")  # fmt: skip
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + gap
    return sheet


# --- orchestration ---------------------------------------------------------------------------------------


def prepare(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """(frames, clip table, participant display numbers) from the stored predictions."""
    ex_cfg = config["demo"]["examples"]
    classes = list(config["gesture_classes"])
    frames = load_frames(
        Path(config["own_data"]["interim_dir"]) / "frames_all.csv",
        Path(config["crop"]["output_dir"]) / "crops_all.csv",
        Path(config["landmarks_on_crops"]["output_csv"]),
    )
    a = load_a_predictions(Path(config["models"]["classical"]["predictions_csv"]), ex_cfg["a_model"], classes)
    b = load_b_predictions(Path(config["models"]["cnn"]["predictions_dir"]), ex_cfg["b_model"], classes)
    analysed = frames.loc[frames["frame_id"].isin(set(b["frame_id"])), "participant_id"].unique()
    display = check_participant_display(config["evaluation"]["article"].get("participant_display"), analysed)
    clips = clip_table(frames, a, b, classes, int(config["own_data"]["frames_per_clip"]),
                       int(ex_cfg["frame_position"]))  # fmt: skip
    return frames, clips, display


def write_candidates(config: dict[str, Any], output_dir: Path) -> dict[str, pd.DataFrame]:
    ex_cfg, demo_cfg = config["demo"]["examples"], config["demo"]
    frames, clips, display = prepare(config)
    groups = select_candidates(clips, ex_cfg, int(config["own_data"]["frames_per_clip"]))
    font = load_font(list(demo_cfg["font_paths"]), int(ex_cfg["tile_font_size"]))
    by_id = frames.set_index("frame_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, cand in groups.items():
        print(f"\n{name}: {len(cand)} candidate(s)")
        print(pd.DataFrame({"index": cand.index, "participant_no": cand["participant_id"].map(display),
                            "clip_id": cand["clip_id"], "brightness_mean": cand["brightness_mean"].round(1)}
                           ).to_string(index=False))  # fmt: skip
        if cand.empty:
            logger.warning("no %s candidates; %s not written", name, OUTPUT_NAMES[name])
            continue
        panels = [frame_panel(by_id.loc[c["shown_frame_id"]],
                              tile_lines(c, i, display[c["participant_id"]], ex_cfg, demo_cfg["class_names"]),
                              font, int(ex_cfg["tile_size"]))
                  for i, c in cand.iterrows()]  # fmt: skip
        grid(panels, int(ex_cfg["grid_columns"])).save(output_dir / OUTPUT_NAMES[name])
        logger.info("wrote %s (%d tiles)", output_dir / OUTPUT_NAMES[name], len(panels))
    return groups


def write_example(config: dict[str, Any], output_dir: Path, low_index: int, bright_index: int) -> Path:
    ex_cfg, demo_cfg = config["demo"]["examples"], config["demo"]
    frames, clips, display = prepare(config)
    groups = select_candidates(clips, ex_cfg, int(config["own_data"]["frames_per_clip"]))
    chosen = []
    for name, index in (("low", low_index), ("bright", bright_index)):
        if not 0 <= index < len(groups[name]):
            raise ValueError(f"{name} candidate index {index} out of range 0..{len(groups[name]) - 1}")
        chosen.append(groups[name].iloc[index])
    dpi = int(ex_cfg["figure_dpi"])
    width_px = round(float(ex_cfg["figure_width_cm"]) / 2.54 * dpi)
    gap = int(ex_cfg["figure_gap_px"])
    panel_size = (width_px - gap) // 2
    font = load_font(list(demo_cfg["font_paths"]), int(ex_cfg["figure_font_size"]))
    lighting_names = config["evaluation"]["article"]["labels"]["lighting_level"]
    by_id = frames.set_index("frame_id")
    panels = [frame_panel(by_id.loc[c["shown_frame_id"]],
                          example_lines(c, display[c["participant_id"]], ex_cfg, demo_cfg["class_names"],
                                        lighting_names), font, panel_size)
              for c in chosen]  # fmt: skip
    sheet = demo_sheet(panels, gap=width_px - 2 * panel_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / OUTPUT_NAMES["figure"]
    sheet.save(path, dpi=(dpi, dpi))
    logger.info("wrote %s (%d x %d px, %s cm wide at %d dpi)", path, sheet.width, sheet.height,
                ex_cfg["figure_width_cm"], dpi)  # fmt: skip
    return path


def caption_padding(font_size: int) -> int:
    """Left text inset used by predict_photos.render_panel (a third of the line height)."""
    return int(font_size * 1.4) // 3


def fit_font(paths: list[str], lines: list[str], width: int, max_size: int, min_size: int) -> Any:
    """Largest font (max_size down to min_size) at which every line fits `width` with render_panel's insets."""
    font = None
    for size in range(max_size, min_size - 1, -1):
        font = load_font(paths, size)
        if not hasattr(font, "getlength"):
            return font
        if all(caption_padding(size) * 2 + font.getlength(line) <= width for line in lines):
            return font
    logger.warning("captions do not fit %d px even at %d pt", width, min_size)
    return font


def row_layout(n_tiles: int, width_px: int, gap: int) -> tuple[int, list[int]]:
    """(square tile side, x of every tile): equal gaps, total width exactly width_px (remainder split on the edges)."""
    side = (width_px - gap * (n_tiles - 1)) // n_tiles
    margin = (width_px - side * n_tiles - gap * (n_tiles - 1)) // 2
    return side, [margin + i * (side + gap) for i in range(n_tiles)]


def row_sheet(panels: list[PILImage.Image], xs: list[int], width_px: int) -> PILImage.Image:
    from PIL import Image

    sheet = Image.new("RGB", (width_px, max(p.height for p in panels)), "white")
    for panel, x in zip(panels, xs):
        sheet.paste(panel, (x, 0))
    return sheet


def write_rows(config: dict[str, Any], output_dir: Path, low: list[int], bright: list[int]) -> dict[str, Path]:
    """example_low.png and example_bright.png: one row of 1-4 chosen candidates per group."""
    ex_cfg, demo_cfg = config["demo"]["examples"], config["demo"]
    frames, clips, display = prepare(config)
    groups = select_candidates(clips, ex_cfg, int(config["own_data"]["frames_per_clip"]))
    lighting_names = config["evaluation"]["article"]["labels"]["lighting_level"]
    dpi = int(ex_cfg["figure_dpi"])
    width_px = round(float(ex_cfg["row_width_cm"]) / 2.54 * dpi)
    by_id = frames.set_index("frame_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, indices in (("low", low), ("bright", bright)):
        if not 1 <= len(indices) <= MAX_ROW_TILES:
            raise ValueError(f"{name}: give 1 to {MAX_ROW_TILES} candidate indices, got {len(indices)}")
        bad = [i for i in indices if not 0 <= i < len(groups[name])]
        if bad:
            raise ValueError(f"{name} candidate index {bad} out of range 0..{len(groups[name]) - 1}")
        chosen = [groups[name].iloc[i] for i in indices]
        side, xs = row_layout(len(chosen), width_px, int(ex_cfg["row_gap_px"]))
        lines = [row_lines(c, display[c["participant_id"]], ex_cfg, demo_cfg["class_names"], lighting_names)
                 for c in chosen]  # fmt: skip
        font = fit_font(list(demo_cfg["font_paths"]), [line for ls in lines for line in ls], side,
                        int(ex_cfg["row_font_size_max"]), int(ex_cfg["row_font_size_min"]))  # fmt: skip
        panels = [frame_panel(by_id.loc[c["shown_frame_id"]], ls, font, side) for c, ls in zip(chosen, lines)]
        path = output_dir / OUTPUT_NAMES[f"row_{name}"]
        row_sheet(panels, xs, width_px).save(path, dpi=(dpi, dpi))
        logger.info("wrote %s: %d tile(s) of %d px, font %s px, %s cm wide at %d dpi", path, len(panels), side,
                    getattr(font, "size", "?"), ex_cfg["row_width_cm"], dpi)  # fmt: skip
        paths[name] = path
    return paths


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Example clips where approaches A and B disagree (presentation).")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument("--output-dir", type=str, default=None, help="Default: demo.output_dir")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidates", action="store_true", help="Write candidate sheets and print the indices.")
    mode.add_argument("--pick", type=int, nargs=2, metavar=("LOW", "BRIGHT"), help="Candidate indices to show.")
    mode.add_argument("--pick-low", type=int, nargs="+", metavar="I",
                      help=f"1-{MAX_ROW_TILES} low-light candidate indices for example_low.png (with --pick-bright)")  # fmt: skip
    parser.add_argument("--pick-bright", type=int, nargs="+", metavar="J",
                        help=f"1-{MAX_ROW_TILES} bright candidate indices for example_bright.png (with --pick-low)")  # fmt: skip
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_arg_parser(config_path)
    args = parser.parse_args(argv)
    if (args.pick_low is None) != (args.pick_bright is None):
        parser.error("--pick-low and --pick-bright must be given together")
    for option, values in (("--pick-low", args.pick_low), ("--pick-bright", args.pick_bright)):
        if values is not None and not 1 <= len(values) <= MAX_ROW_TILES:
            parser.error(f"{option} takes 1 to {MAX_ROW_TILES} indices")
    config = load_config(args.config)
    output_dir = Path(args.output_dir or config["demo"]["output_dir"])
    if args.candidates:
        write_candidates(config, output_dir)
    elif args.pick is not None:
        write_example(config, output_dir, *args.pick)
    else:
        write_rows(config, output_dir, args.pick_low, args.pick_bright)


if __name__ == "__main__":
    main()
