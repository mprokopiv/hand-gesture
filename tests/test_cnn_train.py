"""Unit tests for approach B CNN training (hand_track.models.cnn_train).

Synthetic data only, CPU only, no network: the torchvision backbones are
replaced by a tiny conv net (with BatchNorm) through ``cnn_train.BACKBONES``,
so no ImageNet weights are ever downloaded. 6 persons x 4 gestures x 2 clips
x 5 frames, tiny colored images whose color encodes the gesture.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from hand_track.models import classical as cl  # noqa: E402
from hand_track.models import cnn_train as ct  # noqa: E402
from hand_track.preprocessing.make_folds import inner_splits  # noqa: E402

CLASSES = ["fist", "open_palm", "one_finger", "two_fingers"]
OUTER = {"F1": ["P01", "P02"], "F2": ["P03", "P04"], "F3": ["P05", "P06"]}
FOLD_OF = {p: f for f, ps in OUTER.items() for p in ps}
CACHE, INPUT = 16, 12
COLORS = np.array([[200, 30, 30], [30, 200, 30], [30, 30, 200], [200, 200, 30]], dtype=np.int16)


def tiny_backbone(num_classes: int, weights: str | None) -> tuple[nn.Module, nn.Module]:
    assert weights is None or isinstance(weights, str)
    body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(1))  # fmt: skip
    return body, nn.Linear(4, num_classes)


@pytest.fixture(autouse=True)
def tiny_backbones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct, "BACKBONES", {"mobilenet_v2": tiny_backbone, "resnet50": tiny_backbone})


def make_table(dark_every: int = 7) -> pd.DataFrame:
    """load_table-like rows (dark frames included, flagged) for the synthetic persons."""
    rows = []
    for person, fold in FOLD_OF.items():
        for gesture in CLASSES:
            for clip in range(2):
                for f in range(5):
                    rows.append({
                        "frame_id": f"{person}_E1_{gesture}_c{clip}_f{f}", "participant_id": person,
                        "outer_fold": fold, "train_only": False, "crop_path": "", "mirrored_fix": False,
                        "gesture": gesture, "hand": "right", "clip_id": f"E1_{gesture}_c{clip}",
                        "lighting_level": "normal", "background": "plain", "distance_class": "near",
                    })  # fmt: skip
    table = pd.DataFrame(rows)
    table["excluded_dark"] = np.arange(len(table)) % dark_every == 0
    return table


def make_cache(table: pd.DataFrame, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = COLORS[[CLASSES.index(g) for g in table["gesture"]]][:, None, None, :]
    noise = rng.integers(-25, 25, size=(len(table), CACHE, CACHE, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def non_dark(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["excluded_dark"]].reset_index(drop=True)


def settings(**kwargs) -> ct.TrainSettings:
    base = ct.TrainSettings(backbone="mobilenet_v2", regime="finetune", seed=42, device="cpu", max_epochs=2,
                            patience=5, micro_batch=4, accumulation_steps=2, input_size=INPUT, weights=None,
                            augmentation={"hflip_p": 0.5, "rotation_deg": 15, "brightness": 0.3, "contrast": 0.3})  # fmt: skip
    return replace(base, **kwargs)


@pytest.fixture
def data() -> tuple[pd.DataFrame, np.ndarray]:
    table = non_dark(make_table())
    return table, make_cache(table)


# --- splits --------------------------------------------------------------------------


def test_load_table_drops_dark_frames(tmp_path: Path) -> None:
    table = make_table()
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    table["crop_path"] = [(crops_dir / f"{fid}.png").as_posix() for fid in table["frame_id"]]
    crops_dark = table["excluded_dark"].copy()
    crops_dark.iloc[1] = True  # dark only in crops_all
    folds_dark = table["excluded_dark"].copy()
    table[["frame_id", "participant_id", "outer_fold"]].assign(excluded_dark=folds_dark, train_only=False).to_csv(
        tmp_path / "folds.csv", index=False
    )
    table[["frame_id", "participant_id", "crop_path", "mirrored_fix"]].assign(excluded_dark=crops_dark).to_csv(
        tmp_path / "crops.csv", index=False
    )
    table.drop(columns=["outer_fold", "crop_path", "excluded_dark"]).to_csv(tmp_path / "frames.csv", index=False)
    loaded = ct.load_table(tmp_path / "crops.csv", tmp_path / "folds.csv", tmp_path / "frames.csv")
    dark_ids = set(table.loc[crops_dark | folds_dark, "frame_id"])
    assert dark_ids and not dark_ids & set(loaded["frame_id"])
    assert len(loaded) == len(table) - len(dark_ids)
    assert list(loaded.index) == list(range(len(loaded)))  # row position = cache row


@pytest.mark.parametrize("fold", list(OUTER))
def test_partition_has_no_person_leakage_and_no_dark_frames(fold: str) -> None:
    table = non_dark(make_table())
    part = ct.partition_fold(table, fold, 3, 42)
    train_p, val_p, test_p = (set(part.train["participant_id"]), set(part.val["participant_id"]),
                              set(part.test["participant_id"]))  # fmt: skip
    assert test_p == set(OUTER[fold])
    assert not train_p & val_p and not train_p & test_p and not val_p & test_p
    assert train_p | val_p == set(FOLD_OF) - set(OUTER[fold])
    for frames in (part.train, part.val, part.test):
        assert set(frames.index) <= set(table.index)  # cache rows of non-dark frames only
    dark_ids = set(make_table().query("excluded_dark")["frame_id"])
    assert not dark_ids & set(pd.concat([part.train, part.val, part.test])["frame_id"])
    # every non-dark test-person frame is in the test set
    assert len(part.test) == int(table["participant_id"].isin(OUTER[fold]).sum())


def test_validation_is_fixed_first_inner_split() -> None:
    table = non_dark(make_table())
    for fold, persons in OUTER.items():
        train_persons = sorted(set(FOLD_OF) - set(persons))
        expected = inner_splits(train_persons, 3, 42)[0][1]
        part = ct.partition_fold(table, fold, 3, 42)
        assert part.val_persons == expected
        assert set(part.val["participant_id"]) == set(expected)
        assert ct.partition_fold(table, fold, 3, 42).val_persons == expected  # independent of the training seed


# --- training mechanics ------------------------------------------------------------------


def test_early_stopping_stops_after_patience() -> None:
    stopper = ct.EarlyStopping(patience=3)
    history = []
    # 0.6 at epoch 3 ties the best (no improvement); the later 0.9 is never reached.
    for epoch, score in enumerate([0.5, 0.6, 0.6, 0.7, 0.1, 0.2, 0.3, 0.9], start=1):
        stopper.update(epoch, score)
        history.append(stopper.should_stop)
        if stopper.should_stop:
            break
    assert stopper.best_epoch == 4 and stopper.best_score == 0.7
    assert len(history) == 7 and history[-1] and not any(history[:-1])


def test_training_loop_stops_early_and_uses_best_epoch(data, monkeypatch: pytest.MonkeyPatch) -> None:
    table, cache = data
    part = ct.partition_fold(table, "F1", 3, 42)
    scores = iter([0.2, 0.9, 0.3, 0.3, 0.3, 0.3, 0.3])
    monkeypatch.setattr(ct, "macro_f1", lambda *a: next(scores))
    result = ct.train_and_predict(settings(max_epochs=20, patience=3), cache, part, CLASSES)
    assert result.epochs_run == 5 and result.best_epoch == 2 and result.best_val_macro_f1 == 0.9


def test_same_seed_is_deterministic(data) -> None:
    table, cache = data
    part = ct.partition_fold(table, "F2", 3, 42)
    a = ct.train_and_predict(settings(), cache, part, CLASSES)
    b = ct.train_and_predict(settings(), cache, part, CLASSES)
    c = ct.train_and_predict(settings(seed=43), cache, part, CLASSES)
    np.testing.assert_array_equal(a.test_proba, b.test_proba)
    assert not np.array_equal(a.test_proba, c.test_proba)


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_model(regime: str, cache: np.ndarray, part: ct.CNNFold, **kwargs) -> tuple[dict, dict]:
    s = settings(regime=regime, **kwargs)
    ct.seed_everything(s.seed)
    model = ct.build_model(s.backbone, len(CLASSES), None)
    before = snapshot(model)
    optimizer = ct.make_optimizer(model, s)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    gen = torch.Generator().manual_seed(s.seed)
    y = cl.encode(part.train["gesture"], CLASSES)
    for _ in range(2):
        ct.train_epoch(model, optimizer, scaler, cache, part.train.index.to_numpy(), y, s, gen)
    return before, snapshot(model)


def test_frozen_regime_keeps_backbone_unchanged(data) -> None:
    table, cache = data
    before, after = train_model("frozen", cache, ct.partition_fold(table, "F1", 3, 42))
    backbone = [k for k in before if k.startswith("backbone.")]
    head = [k for k in before if k.startswith("head.")]
    assert backbone and all(torch.equal(before[k], after[k]) for k in backbone)
    assert any(not torch.equal(before[k], after[k]) for k in head)


def test_finetune_keeps_batchnorm_running_stats(data) -> None:
    table, cache = data
    before, after = train_model("finetune", cache, ct.partition_fold(table, "F1", 3, 42))
    stats = [k for k in before if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    assert stats and all(torch.equal(before[k], after[k]) for k in stats)
    conv = [k for k in before if k.startswith("backbone.0.")]
    assert any(not torch.equal(before[k], after[k]) for k in conv)  # backbone weights are trained


def test_gradient_accumulation_equals_full_batch(data) -> None:
    table, cache = data
    part = ct.partition_fold(table, "F3", 3, 42)
    _, accumulated = train_model("finetune", cache, part, micro_batch=16, accumulation_steps=2, augmentation={})
    _, full = train_model("finetune", cache, part, micro_batch=32, accumulation_steps=1, augmentation={})
    for key in accumulated:
        torch.testing.assert_close(accumulated[key], full[key], rtol=1e-4, atol=1e-6)


def test_augmentation_shape_range_and_identity() -> None:
    x = torch.rand(5, 3, CACHE, CACHE)
    out = ct.augment_batch(x, torch.Generator().manual_seed(0), {"hflip_p": 0.5, "rotation_deg": 15,
                                                                 "brightness": 0.3, "contrast": 0.3})  # fmt: skip
    assert out.shape == x.shape and float(out.min()) >= 0 and float(out.max()) <= 1
    same = ct.augment_batch(x, torch.Generator().manual_seed(0), {})
    torch.testing.assert_close(same, x, rtol=0, atol=1e-5)
    flipped = ct.augment_batch(x, torch.Generator().manual_seed(0), {"hflip_p": 1.0})
    torch.testing.assert_close(flipped, x.flip(-1), rtol=0, atol=1e-5)
    model_input = ct.to_input(np.zeros((2, CACHE, CACHE, 3), dtype=np.uint8), "cpu", INPUT)
    assert model_input.shape == (2, 3, INPUT, INPUT)  # resized, not cropped


# --- predictions -------------------------------------------------------------------------------


def test_predictions_cover_all_test_frames(data) -> None:
    table, cache = data
    part = ct.partition_fold(table, "F1", 3, 42)
    s = settings()
    result = ct.train_and_predict(s, cache, part, CLASSES)
    preds = ct.build_predictions(part, result.test_proba, s, CLASSES)
    assert list(preds.columns) == [*cl.PREDICTION_COLUMNS, *cl.proba_columns(CLASSES), "seed"]
    assert list(preds["frame_id"]) == list(part.test["frame_id"])
    assert preds["has_prediction"].all()
    proba = preds[cl.proba_columns(CLASSES)].to_numpy()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert list(preds["pred"]) == [CLASSES[i] for i in proba.argmax(axis=1)]
    assert set(preds["feature_set"]) == {"mobilenet_v2"} and set(preds["classifier"]) == {"finetune"}
    assert set(preds["pca"]) == {"none"} and set(preds["train_fraction"]) == {1.0} and set(preds["seed"]) == {42}


def test_simulated_oom_uses_fallback() -> None:
    calls = []

    def run(s: ct.TrainSettings) -> ct.RunResult:
        calls.append((s.micro_batch, s.accumulation_steps))
        if s.micro_batch == 16:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        return ct.RunResult(np.zeros((0, 4)), 1, 1, 0.5, 1.0, micro_batch=s.micro_batch)

    result = ct.run_with_oom_fallback(run, settings(micro_batch=16, accumulation_steps=2), 8, 4)
    assert calls == [(16, 2), (8, 4)] and result.oom_fallback and result.micro_batch == 8

    def broken(s: ct.TrainSettings) -> ct.RunResult:
        raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        ct.run_with_oom_fallback(broken, settings(), 8, 4)


def test_queue_order() -> None:
    queue = ct.build_queue(["mobilenet_v2", "resnet50"], ["frozen", "finetune"], [42, 43], ["F1", "F2"])
    assert [(r.backbone, r.regime) for r in queue[:4]] == [("mobilenet_v2", "frozen")] * 4
    assert [(r.seed, r.fold) for r in queue[:4]] == [(42, "F1"), (42, "F2"), (43, "F1"), (43, "F2")]
    assert (queue[4].backbone, queue[4].regime) == ("mobilenet_v2", "finetune")
    assert (queue[8].backbone, queue[8].regime) == ("resnet50", "frozen")


# --- end to end ----------------------------------------------------------------------------------


def write_inputs(tmp_path: Path) -> Path:
    """Crops on disk + crops_all / folds_outer / frames_all + a config; returns the config path."""
    table = make_table()
    cache = make_cache(table)
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    paths = []
    for fid, image in zip(table["frame_id"], cache):
        path = crops_dir / f"{fid}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        paths.append(path.as_posix())
    table["crop_path"] = paths
    table[["frame_id", "participant_id", "crop_path", "excluded_dark", "mirrored_fix"]].to_csv(
        crops_dir / "crops_all.csv", index=False
    )
    table[["frame_id", "participant_id", "outer_fold", "excluded_dark", "train_only"]].to_csv(
        tmp_path / "folds_outer.csv", index=False
    )
    own = tmp_path / "own"
    own.mkdir()
    table.drop(columns=["outer_fold", "crop_path", "excluded_dark", "train_only"]).to_csv(
        own / "frames_all.csv", index=False
    )
    outer = "\n".join(f"    {f}: [{', '.join(ps)}]" for f, ps in OUTER.items())
    t = tmp_path.as_posix()
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""gesture_classes: [fist, open_palm, one_finger, two_fingers]
own_data: {{interim_dir: '{t}/own'}}
crop: {{output_dir: '{t}/crops'}}
folds:
  outer:
{outer}
  inner_n_splits: 3
  seed: 42
  outer_csv: '{t}/folds_outer.csv'
models:
  cnn:
    backbones: [mobilenet_v2, resnet50]
    regimes: [frozen, finetune]
    weights: null
    seeds: [42, 43]
    cache_size: {CACHE}
    input_size: {INPUT}
    max_epochs: 2
    patience: 5
    micro_batch: 8
    accumulation_steps: 2
    oom_micro_batch: 4
    oom_accumulation_steps: 4
    lr_head: 1.0e-3
    lr_backbone: {{frozen: 0.0, finetune: 1.0e-4}}
    weight_decay: 1.0e-4
    amp: true
    augmentation: {{hflip_p: 0.5, rotation_deg: 15, brightness: 0.3, contrast: 0.3}}
    predictions_dir: '{t}/pred/cnn'
    pilot_dir: '{t}/pred/cnn_pilot'
    pilot: {{backbone: mobilenet_v2, regime: finetune, fold: F1, seed: 42, max_epochs: 2}}
    metrics_table: '{t}/tables/cnn_metrics.csv'
    runs_table: '{t}/tables/cnn_runs.csv'
    timing_table: '{t}/tables/cnn_timing.csv'
    timing_devices: [cpu]
    timing_frames: 5
    timing_warmup: 1
    timing_seed: 42
    log_file: '{t}/logs/cnn_train.log'
""",
        encoding="utf-8",
    )
    return config


def test_main_runs_skips_existing_and_aggregates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = write_inputs(tmp_path)
    argv = ["--config", str(config), "--backbones", "mobilenet_v2", "--regimes", "frozen", "--device", "cpu"]
    ct.main(argv=argv)
    pred_dir = tmp_path / "pred" / "cnn"
    run_files = sorted(p.name for p in pred_dir.glob("mobilenet_v2_*.csv"))
    assert run_files == [f"mobilenet_v2_frozen_s{s}_{f}.csv" for s in (42, 43) for f in OUTER]

    runs_log = pd.read_csv(pred_dir / "runs_log.csv")
    assert list(runs_log.columns) == ct.RUN_LOG_COLUMNS and len(runs_log) == 6
    assert not runs_log["oom_fallback"].any() and set(runs_log["micro_batch"]) == {8}

    preds = pd.concat([pd.read_csv(pred_dir / f) for f in run_files])
    dark_ids = set(make_table().query("excluded_dark")["frame_id"])
    assert not dark_ids & set(preds["frame_id"])
    assert len(preds) == 2 * (len(make_table()) - len(dark_ids))  # every non-dark frame once per seed

    metrics = pd.read_csv(tmp_path / "tables" / "cnn_metrics.csv")
    assert list(metrics.columns) == ct.CNN_METRIC_COLUMNS
    pooled = metrics[metrics["level"] == "pooled"].iloc[0]
    assert pooled["n_seeds"] == 2 and pooled["coverage"] == 1.0
    assert pooled["macro_f1_all"] == pooled["macro_f1_detected"]
    assert set(metrics["level"]) == {"pooled", "fold", "person"}
    assert len(pd.read_csv(tmp_path / "tables" / "cnn_runs.csv")) == 6
    timing = pd.read_csv(tmp_path / "tables" / "cnn_timing.csv")
    assert list(timing.columns) == ct.TIMING_COLUMNS and set(timing["device"]) == {"cpu"}
    assert (tmp_path / "logs" / "cnn_train.log").read_text(encoding="utf-8").count("val macro-F1") >= 6

    # existing runs are skipped (training must not be called), --force re-runs them
    def fail(*args, **kwargs):
        raise AssertionError("an existing run was retrained")

    monkeypatch.setattr(ct, "train_and_predict", fail)
    mtimes = {f: (pred_dir / f).stat().st_mtime_ns for f in run_files}
    ct.main(argv=argv)
    assert {f: (pred_dir / f).stat().st_mtime_ns for f in run_files} == mtimes
    with pytest.raises(AssertionError, match="retrained"):
        ct.main(argv=[*argv, "--force"])


def test_pilot_writes_only_to_pilot_dir(tmp_path: Path) -> None:
    config = write_inputs(tmp_path)
    ct.main(argv=["--config", str(config), "--pilot", "--device", "cpu"])
    assert [p.name for p in (tmp_path / "pred" / "cnn_pilot").glob("*_F*.csv")] == ["mobilenet_v2_finetune_s42_F1.csv"]
    assert not (tmp_path / "pred" / "cnn").exists()
    assert not (tmp_path / "tables").exists()
    runs = pd.read_csv(tmp_path / "pred" / "cnn_pilot" / "runs_log.csv")
    assert runs["epochs_run"].tolist() == [2]
