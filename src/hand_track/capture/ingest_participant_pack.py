"""Ingest participant packs exported by the recording page (own data collection).

Each sub-folder of ``config.yaml -> own_data.packs_dir`` is one unzipped
pack produced by the recording page: ``frames.csv`` (one row per saved
frame), ``manifest.json`` (consent, device, plan, skipped environments,
partial flag) and ``frames/*.jpg``. This stage only validates and describes
the data — images are never cropped, re-encoded or modified, no detector is
run, and the original ``frames.csv`` is never rewritten.

For every pack it:

- reads ``frames.csv`` with ``encoding="utf-8-sig"`` (works with and
  without a BOM) and ``manifest.json``;
- collects validation problems without stopping (required columns, vocab
  version, file count vs. rows, readable JPEGs with matching size, unique
  ``frame_id``, frames per clip, clips/frames per non-skipped environment,
  participant/session consistency between CSV, manifest and folder name,
  consent, partial flag);
- adds derived columns: ``camera_facing`` + ``camera_facing_source``,
  ``brightness_px`` / ``contrast_px`` / ``sharpness_px``,
  ``roi_area_fraction``, ``source``, ``train_only``, ``review_status``,
  ``pack_id``.

Duplicate (participant_id, session_id) packs are resolved explicitly: the
complete (non-partial) pack with the newest ``exported_at`` is kept and the
others are rejected and reported; two complete packs for the same session
are an error, and the whole group is rejected rather than picked silently.

Outputs go to ``config.yaml -> own_data.interim_dir``: ``frames_all.csv``,
``packs_summary.csv`` and ``ingest_report.md``. The stage is idempotent: it
skips its work when all outputs are newer than every input file, unless
``--force`` is passed.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from hand_track.utils.config import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "frame_id",
    "filename",
    "participant_id",
    "session_id",
    "env_id",
    "lighting_level",
    "background",
    "clip_id",
    "gesture",
    "hand",
    "distance_class",
    "frame_index",
    "roi_x",
    "roi_y",
    "roi_w",
    "roi_h",
    "width",
    "height",
    "brightness_mean",
    "device_type",
    "vocab_version",
    "tool_version",
]
DERIVED_COLUMNS = [
    "camera_facing",
    "camera_facing_source",
    "brightness_px",
    "contrast_px",
    "sharpness_px",
    "roi_area_fraction",
    "source",
    "train_only",
    "review_status",
    "pack_id",
]
OUTPUT_FILES = ("frames_all.csv", "packs_summary.csv", "ingest_report.md")

# Pack folder name = exported ZIP name without ".zip", e.g. P05_S1_202610191448[_partial].
PACK_NAME_RE = re.compile(r"^(?P<participant>P\d+)_(?P<session>S\d+)_(?P<stamp>\d{12})(?P<partial>_partial)?$")
FRONT_LABEL_RE = re.compile(r"front|передн|facetime", re.IGNORECASE)
BACK_LABEL_RE = re.compile(r"back|rear|задн", re.IGNORECASE)


@dataclass
class Pack:
    """One participant pack: its parsed data plus everything found while validating it."""

    pack_id: str
    path: Path
    frames: pd.DataFrame | None = None
    manifest: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    fatal: list[str] = field(default_factory=list)  # problems that prevent accepting the pack
    rejected_reason: str | None = None

    @property
    def participant_id(self) -> str:
        return str(self.manifest.get("participant_id") or self._from_name("participant") or "")

    @property
    def session_id(self) -> str:
        return str(self.manifest.get("session_id") or self._from_name("session") or "")

    @property
    def partial(self) -> bool:
        return bool(self.manifest.get("partial", False))

    @property
    def exported_at(self) -> str:
        return str(self.manifest.get("exported_at") or "")

    @property
    def accepted(self) -> bool:
        return self.rejected_reason is None and not self.fatal

    def _from_name(self, group: str) -> str | None:
        match = PACK_NAME_RE.match(self.pack_id)
        return match.group(group) if match else None


# --- reading ---------------------------------------------------------------


def read_frames_csv(csv_path: str | Path) -> pd.DataFrame:
    """Read frames.csv as strings, tolerating an optional UTF-8 BOM.

    Everything is kept as text so the original values are written back
    unchanged to frames_all.csv; numeric columns are converted on demand.
    """
    return pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def read_manifest(manifest_path: str | Path) -> dict[str, Any]:
    with Path(manifest_path).open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_pack(pack_dir: Path) -> Pack:
    """Read one pack folder; missing/unreadable frames.csv or manifest.json become fatal problems."""
    pack = Pack(pack_id=pack_dir.name, path=pack_dir)
    manifest_path = pack_dir / "manifest.json"
    csv_path = pack_dir / "frames.csv"

    if manifest_path.is_file():
        try:
            pack.manifest = read_manifest(manifest_path)
        except (OSError, ValueError) as exc:
            pack.fatal.append(f"manifest.json unreadable: {exc}")
    else:
        pack.fatal.append("manifest.json missing")

    if csv_path.is_file():
        try:
            pack.frames = read_frames_csv(csv_path)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            pack.fatal.append(f"frames.csv unreadable: {exc}")
    else:
        pack.fatal.append("frames.csv missing")
    return pack


# --- derived values --------------------------------------------------------


def camera_facing_from_label(camera_label: str, device_type: str) -> str:
    """Derive camera facing from the browser camera label, falling back to the device type."""
    label = camera_label or ""
    if FRONT_LABEL_RE.search(label):
        return "front"
    if BACK_LABEL_RE.search(label):
        return "back"
    return "front" if (device_type or "").strip().lower() == "laptop" else "unknown"


def derive_camera_facing(frames: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(camera_facing, camera_facing_source): reported values are kept, empty/missing ones are derived."""
    labels = frames["camera_label"] if "camera_label" in frames.columns else pd.Series("", index=frames.index)
    devices = frames["device_type"] if "device_type" in frames.columns else pd.Series("", index=frames.index)
    derived = pd.Series(
        [camera_facing_from_label(label, device) for label, device in zip(labels, devices)], index=frames.index
    )
    if "camera_facing" not in frames.columns:
        return derived, pd.Series("derived", index=frames.index)

    reported = frames["camera_facing"].fillna("").astype(str).str.strip()
    has_reported = reported != ""
    facing = reported.where(has_reported, derived)
    source = pd.Series(np.where(has_reported, "reported", "derived"), index=frames.index)
    return facing, source


def read_image(path: Path) -> np.ndarray | None:
    """Decode an image via np.fromfile so non-ASCII Windows paths work too; None if unreadable."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def luma(image_bgr: np.ndarray) -> np.ndarray:
    """Rec. 601 luma (0.299 R + 0.587 G + 0.114 B) as float64, matching the recording page."""
    b, g, r = (image_bgr[..., i].astype(np.float64) for i in range(3))
    return 0.299 * r + 0.587 * g + 0.114 * b


def image_metrics(image_bgr: np.ndarray, brightness_size: tuple[int, int], sharpness_side: int) -> dict[str, float]:
    """brightness_px (mean luma of a brightness_size downscale), contrast_px and sharpness_px.

    contrast_px is the std of luma and sharpness_px the variance of the
    Laplacian, both on a grayscale copy whose long side is `sharpness_side`
    pixels, so the values are comparable across camera resolutions.
    """
    small = cv2.resize(image_bgr, tuple(brightness_size), interpolation=cv2.INTER_AREA)
    height, width = image_bgr.shape[:2]
    scale = sharpness_side / max(height, width)
    resized = cv2.resize(
        image_bgr,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = luma(resized)
    return {
        "brightness_px": round(float(luma(small).mean()), 2),
        "contrast_px": round(float(gray.std()), 2),
        "sharpness_px": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
    }


# --- validation ------------------------------------------------------------


def _skipped_envs(manifest: dict[str, Any]) -> dict[str, str]:
    """{env_id: skip_reason} for environments the participant explicitly skipped."""
    environments = manifest.get("environments") or {}
    return {
        env_id: str(meta.get("skip_reason") or "")
        for env_id, meta in environments.items()
        if isinstance(meta, dict) and meta.get("skipped")
    }


def _planned_envs(manifest: dict[str, Any], frames: pd.DataFrame) -> list[str]:
    plan = manifest.get("plan") or []
    env_ids = [str(env.get("env_id")) for env in plan if isinstance(env, dict) and env.get("env_id")]
    return env_ids or sorted(frames["env_id"].unique())


def validate_pack(pack: Pack, own_cfg: dict[str, Any]) -> None:
    """Append every problem found in `pack` to `pack.problems` (non-fatal) or `pack.fatal`."""
    frames, manifest = pack.frames, pack.manifest
    if frames is None:
        return

    missing = [c for c in REQUIRED_COLUMNS if c not in frames.columns]
    if missing:
        pack.fatal.append(f"missing required columns: {', '.join(missing)}")
        return

    # Vocabulary version (CSV and manifest).
    expected_vocab = str(own_cfg["vocab_version"])
    bad_vocab = sorted(set(frames["vocab_version"]) - {expected_vocab})
    if bad_vocab:
        pack.problems.append(f"vocab_version {bad_vocab} != {expected_vocab} in frames.csv")
    if str(manifest.get("vocab_version", expected_vocab)) != expected_vocab:
        pack.problems.append(f"manifest vocab_version {manifest.get('vocab_version')!r} != {expected_vocab}")

    # Files on disk vs. rows.
    frames_dir = pack.path / "frames"
    files_on_disk = {p.name for p in frames_dir.glob("*.jpg")} if frames_dir.is_dir() else set()
    if len(files_on_disk) != len(frames):
        pack.problems.append(f"{len(files_on_disk)} jpg file(s) in frames/ but {len(frames)} row(s) in frames.csv")
    listed = {Path(name).name for name in frames["filename"]}
    _report_set(pack, "listed in frames.csv but missing on disk", listed - files_on_disk)
    _report_set(pack, "on disk but not listed in frames.csv", files_on_disk - listed)

    duplicated = frames.loc[frames["frame_id"].duplicated(), "frame_id"]
    _report_set(pack, "duplicate frame_id", set(duplicated))

    # Frames per clip.
    per_clip = frames.groupby("clip_id").size()
    wrong_clips = per_clip[per_clip != own_cfg["frames_per_clip"]]
    if not wrong_clips.empty:
        detail = ", ".join(f"{clip}={n}" for clip, n in wrong_clips.head(10).items())
        pack.problems.append(
            f"{len(wrong_clips)} clip(s) without exactly {own_cfg['frames_per_clip']} frames: {detail}"
        )

    # Clips/frames per non-skipped environment.
    skipped = _skipped_envs(manifest)
    expected_clips = own_cfg["clips_per_env"]
    expected_frames = expected_clips * own_cfg["frames_per_clip"]
    for env_id in _planned_envs(manifest, frames):
        if env_id in skipped:
            continue
        env_rows = frames[frames["env_id"] == env_id]
        n_clips, n_frames = env_rows["clip_id"].nunique(), len(env_rows)
        if n_clips != expected_clips or n_frames != expected_frames:
            pack.problems.append(
                f"env {env_id}: {n_clips} clip(s) / {n_frames} frame(s), expected {expected_clips} / {expected_frames}"
            )

    _check_identity(pack)

    consent = manifest.get("consent") or {}
    if consent.get("given") is not True:
        pack.fatal.append("manifest.consent.given is not true")
    if pack.partial:
        pack.problems.append("pack is partial (manifest.partial = true)")


def _report_set(pack: Pack, what: str, items: set[str], limit: int = 5) -> None:
    if items:
        shown = ", ".join(sorted(items)[:limit])
        more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
        pack.problems.append(f"{len(items)} file(s)/id(s) {what}: {shown}{more}")


def _check_identity(pack: Pack) -> None:
    """participant_id / session_id must agree between frames.csv, manifest.json and the folder name."""
    frames, manifest = pack.frames, pack.manifest
    name_match = PACK_NAME_RE.match(pack.pack_id)
    if not name_match:
        pack.problems.append(f"folder name {pack.pack_id!r} does not match P<nn>_S<n>_<yyyymmddhhmm>[_partial]")
    for column, group in (("participant_id", "participant"), ("session_id", "session")):
        values = {str(v) for v in frames[column].unique()}
        if len(values) != 1:
            pack.problems.append(f"{column} not unique in frames.csv: {sorted(values)}")
        sources = {"csv": values, "manifest": {str(manifest.get(column))}}
        if name_match:
            sources["folder"] = {name_match.group(group)}
        if len(set().union(*sources.values())) > 1:
            detail = "; ".join(f"{k}={sorted(v)}" for k, v in sources.items())
            pack.problems.append(f"{column} mismatch: {detail}")
    if name_match and bool(name_match.group("partial")) != pack.partial:
        pack.problems.append(f"folder _partial suffix disagrees with manifest.partial={pack.partial}")


def check_images_and_add_metrics(pack: Pack, own_cfg: dict[str, Any]) -> None:
    """Decode every listed JPEG once: report unreadable/mismatched ones and fill the pixel metrics."""
    frames = pack.frames
    brightness_size = tuple(own_cfg["brightness_size"])
    metrics: dict[str, list[float | None]] = {"brightness_px": [], "contrast_px": [], "sharpness_px": []}
    unreadable, mismatched = [], []
    for filename, width, height in zip(frames["filename"], frames["width"], frames["height"]):
        image = read_image(pack.path / filename)
        if image is None:
            for key in metrics:
                metrics[key].append(None)
            if (pack.path / filename).is_file():
                unreadable.append(Path(filename).name)
            continue
        actual_h, actual_w = image.shape[:2]
        if str(actual_w) != str(width).strip() or str(actual_h) != str(height).strip():
            mismatched.append(f"{Path(filename).name} ({actual_w}x{actual_h} vs {width}x{height})")
        for key, value in image_metrics(image, brightness_size, own_cfg["sharpness_side"]).items():
            metrics[key].append(value)
    _report_set(pack, "could not be decoded as JPEG", set(unreadable))
    _report_set(pack, "with size different from width/height", set(mismatched))
    for key, values in metrics.items():
        frames[key] = values


def add_derived_columns(pack: Pack) -> None:
    frames = pack.frames
    frames["camera_facing"], frames["camera_facing_source"] = derive_camera_facing(frames)
    roi_w = pd.to_numeric(frames["roi_w"], errors="coerce")
    roi_h = pd.to_numeric(frames["roi_h"], errors="coerce")
    frames["roi_area_fraction"] = (roi_w * roi_h).round(6)
    frames["source"] = "own"
    frames["train_only"] = False
    frames["review_status"] = "pending"
    frames["pack_id"] = pack.pack_id


# --- duplicates ------------------------------------------------------------


def resolve_duplicates(packs: list[Pack]) -> list[str]:
    """Reject all but one pack per (participant_id, session_id); return error messages.

    Keeps the complete (non-partial) pack with the newest exported_at. If a
    session has no complete pack, the newest partial one is kept. Two or
    more complete packs for the same session are an error: the whole group
    is rejected so the choice is made by a human, never silently.
    """
    errors: list[str] = []
    groups: dict[tuple[str, str], list[Pack]] = {}
    for pack in packs:
        if pack.fatal:
            continue
        groups.setdefault((pack.participant_id, pack.session_id), []).append(pack)

    for (participant, session), group in groups.items():
        if len(group) < 2:
            continue
        complete = [p for p in group if not p.partial]
        names = ", ".join(p.pack_id for p in group)
        if len(complete) > 1:
            message = f"{participant}/{session}: {len(complete)} complete packs ({names}); all rejected"
            errors.append(message)
            logger.error(message)
            for pack in group:
                pack.rejected_reason = "duplicate session: several complete packs"
            continue
        candidates = complete or group
        keep = max(candidates, key=lambda p: p.exported_at)
        for pack in group:
            if pack is not keep:
                pack.rejected_reason = f"duplicate session: superseded by {keep.pack_id}"
                logger.warning("%s/%s: rejected %s, kept %s", participant, session, pack.pack_id, keep.pack_id)
    return errors


# --- summary and report ----------------------------------------------------


def summarize_pack(pack: Pack) -> dict[str, Any]:
    frames = pack.frames if pack.frames is not None else pd.DataFrame()
    skipped = _skipped_envs(pack.manifest)
    row: dict[str, Any] = {
        "participant_id": pack.participant_id,
        "session_id": pack.session_id,
        "pack_id": pack.pack_id,
        "partial": pack.partial,
        "status": "accepted" if pack.accepted else "rejected",
        "rejected_reason": pack.rejected_reason or "; ".join(pack.fatal),
        "n_problems": len(pack.problems) + len(pack.fatal),
        "n_frames": len(frames),
        "n_clips": frames["clip_id"].nunique() if "clip_id" in frames else 0,
        "envs_done": ";".join(sorted(frames["env_id"].unique())) if "env_id" in frames else "",
        "envs_skipped": ";".join(f"{env}:{reason}" for env, reason in sorted(skipped.items())),
        "tool_version": _joined(frames, "tool_version") or str(pack.manifest.get("tool_version", "")),
        "device_type": _joined(frames, "device_type"),
        "device_model": _joined(frames, "device_model"),
        "camera_facing": _joined(frames, "camera_facing"),
        "camera_facing_source": _joined(frames, "camera_facing_source"),
        "resolution": ";".join(sorted({f"{w}x{h}" for w, h in zip(frames.get("width", []), frames.get("height", []))})),
    }
    if "brightness_px" in frames and "lighting_level" in frames:
        for level, values in frames.groupby("lighting_level")["brightness_px"]:
            values = pd.to_numeric(values, errors="coerce").dropna()
            if not values.empty:
                row[f"brightness_px_{level}"] = f"{values.min():.1f}-{values.max():.1f}"
    return row


def _joined(frames: pd.DataFrame, column: str) -> str:
    if column not in frames:
        return ""
    return ";".join(sorted({str(v) for v in frames[column].unique() if str(v) != ""}))


def _markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "|" + "---|" * len(df.columns)
    lines = [header, separator]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |")
    return "\n".join(lines)


def build_report(packs: list[Pack], frames_all: pd.DataFrame, errors: list[str]) -> str:
    """Human-readable markdown: participant x environment table, distributions, problems, rejections."""
    accepted = [p for p in packs if p.accepted]
    lines = [
        "# Own data ingest report",
        "",
        f"Packs found: {len(packs)}; accepted: {len(accepted)}; rejected: {len(packs) - len(accepted)}; "
        f"frames accepted: {len(frames_all)}; participants: "
        f"{frames_all['participant_id'].nunique() if not frames_all.empty else 0}.",
        "",
    ]
    if not frames_all.empty:
        env_table = pd.crosstab(
            [frames_all["participant_id"], frames_all["session_id"]], frames_all["env_id"], margins=True
        )
        lines += ["## Frames per participant x environment", "", _markdown_table(env_table.reset_index()), ""]
        gesture_table = pd.crosstab(frames_all["gesture"], frames_all["hand"], margins=True)
        lines += ["## Frames per gesture x hand", "", _markdown_table(gesture_table.reset_index()), ""]
        facing = frames_all.groupby(["camera_facing", "camera_facing_source"]).size().rename("frames")
        lines += ["## camera_facing and its source", "", _markdown_table(facing.reset_index()), ""]

    lines += ["## Problems per pack", ""]
    for pack in packs:
        status = "accepted" if pack.accepted else f"REJECTED ({pack.rejected_reason or '; '.join(pack.fatal)})"
        lines.append(f"### {pack.pack_id} — {status}")
        issues = pack.fatal + pack.problems
        lines += [f"- {issue}" for issue in issues] if issues else ["- no problems"]
        lines.append("")

    rejected = [p for p in packs if p.rejected_reason]
    lines += ["## Rejected duplicates", ""]
    lines += [f"- {p.pack_id}: {p.rejected_reason}" for p in rejected] or ["- none"]
    if errors:
        lines += ["", "## Errors", ""] + [f"- {e}" for e in errors]
    return "\n".join(lines) + "\n"


# --- orchestration ---------------------------------------------------------


def find_pack_dirs(packs_dir: str | Path) -> list[Path]:
    packs_dir = Path(packs_dir)
    if not packs_dir.is_dir():
        return []
    return sorted(p for p in packs_dir.iterdir() if p.is_dir())


def outputs_are_fresh(packs_dir: Path, interim_dir: Path) -> bool:
    """True if every output exists and is newer than every file under packs_dir."""
    outputs = [interim_dir / name for name in OUTPUT_FILES]
    if not all(p.is_file() for p in outputs):
        return False
    input_mtimes = [p.stat().st_mtime for p in packs_dir.rglob("*") if p.is_file()]
    if not input_mtimes:
        return False
    return min(p.stat().st_mtime for p in outputs) > max(input_mtimes)


def ingest_packs(packs_dir: str | Path, own_cfg: dict[str, Any]) -> tuple[list[Pack], pd.DataFrame, list[str]]:
    """Load, validate and enrich every pack; returns (packs, frames of accepted packs, errors)."""
    packs = []
    for pack_dir in find_pack_dirs(packs_dir):
        pack = load_pack(pack_dir)
        validate_pack(pack, own_cfg)
        if not pack.fatal:
            check_images_and_add_metrics(pack, own_cfg)
            add_derived_columns(pack)
        logger.info("%s: %d problem(s), %d fatal", pack.pack_id, len(pack.problems), len(pack.fatal))
        packs.append(pack)

    errors = resolve_duplicates(packs)
    accepted_frames = [p.frames for p in packs if p.accepted]
    frames_all = pd.concat(accepted_frames, ignore_index=True) if accepted_frames else pd.DataFrame()
    if not frames_all.empty:
        original = [c for c in frames_all.columns if c not in DERIVED_COLUMNS]
        frames_all = frames_all[original + DERIVED_COLUMNS]
    return packs, frames_all, errors


def write_outputs(packs: list[Pack], frames_all: pd.DataFrame, errors: list[str], interim_dir: Path) -> None:
    interim_dir.mkdir(parents=True, exist_ok=True)
    frames_all.to_csv(interim_dir / "frames_all.csv", index=False, encoding="utf-8")
    pd.DataFrame([summarize_pack(p) for p in packs]).to_csv(
        interim_dir / "packs_summary.csv", index=False, encoding="utf-8"
    )
    (interim_dir / "ingest_report.md").write_text(build_report(packs, frames_all, errors), encoding="utf-8")


def build_arg_parser(config_path: str | Path = DEFAULT_CONFIG_PATH) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest participant packs exported by the recording page.")
    parser.add_argument("--config", type=str, default=str(config_path), help="Path to config.yaml")
    parser.add_argument(
        "--packs-dir",
        type=str,
        default=None,
        help="Folder with unzipped packs (default: config.yaml -> own_data.packs_dir).",
    )
    parser.add_argument(
        "--interim-dir",
        type=str,
        default=None,
        help="Output folder (default: config.yaml -> own_data.interim_dir).",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild outputs even if they are up to date.")
    return parser


def main(config_path: str | Path = DEFAULT_CONFIG_PATH, argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser(config_path).parse_args(argv)
    config = load_config(args.config)
    own_cfg = config["own_data"]
    packs_dir = Path(args.packs_dir or own_cfg["packs_dir"])
    interim_dir = Path(args.interim_dir or own_cfg["interim_dir"])

    if not packs_dir.is_dir():
        logger.error("packs dir does not exist: %s", packs_dir)
        return
    if not args.force and outputs_are_fresh(packs_dir, interim_dir):
        logger.info("outputs in %s are newer than the packs; skipping (use --force to rebuild)", interim_dir)
        return

    packs, frames_all, errors = ingest_packs(packs_dir, own_cfg)
    write_outputs(packs, frames_all, errors, interim_dir)
    logger.info(
        "%d pack(s), %d accepted, %d frame(s) written to %s",
        len(packs),
        sum(p.accepted for p in packs),
        len(frames_all),
        interim_dir,
    )


if __name__ == "__main__":
    main()
