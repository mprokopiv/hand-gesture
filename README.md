# HandTrack

> Repository: `hand-gesture`

[![CI](https://github.com/mprokopiv/hand-gesture/actions/workflows/ci-checks.yaml/badge.svg?branch=develop)](https://github.com/mprokopiv/hand-gesture/actions/workflows/ci-checks.yaml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: ruff](https://img.shields.io/badge/linting-ruff-red)](https://github.com/astral-sh/ruff)

**HandTrack** is a research pipeline for comparing two approaches to static hand gesture classification:
landmark-based (MediaPipe Hands → normalization → 38 geometric features → optional PCA → kNN / SVM / Random
Forest) and image-based (CNN transfer learning: MobileNetV2, ResNet50, frozen backbone vs fine-tuning).

## Method overview

The evaluation protocol is fixed in [docs/analysis_protocol.md](docs/analysis_protocol.md) (tag `analysis-v0`);
later changes are recorded in its Changelog section.

**Shared protocol.** Both approaches use the same data and the same hand crop: the recording guide box enlarged by
20 % on each side and made square (`preprocessing/crop_roi.py`). Evaluation is 4-fold cross-validation grouped by
participant (fixed layout in `config.yaml → folds.outer`); hyperparameters of approach A and the validation set of
approach B come from person-level inner splits of the training participants only. A frame on which MediaPipe finds
no hand counts as an error of approach A.

**Approach A.** Normalization schemes N0 (raw crop coordinates), N1 (wrist-relative), N2 (N1 scaled by the
wrist–middle-MCP distance), N3 (N2 + standardization fitted on training participants), and 38 geometric features
(flexion angles, fingertip distances, extension ratios, spread angles) computed from N2. Optional PCA (95 %
explained variance), then kNN, SVM (RBF) or Random Forest.

**Approach B.** ImageNet-pretrained MobileNetV2 and ResNet50 with a new 4-class head, trained either with a frozen
backbone or with fine-tuning; three training seeds (42, 43, 44), early stopping on validation macro-F1.

**Criteria and statistics.**

- **K1**: pooled out-of-fold macro-F1 over all non-dark test frames.
- **K2**: robustness to lighting — worst lighting-level macro-F1 relative to K1 (absolute worst-level macro-F1 as
  a sensitivity variant).
- **K3**: median CPU latency per frame (A: MediaPipe + classifier; B: CNN, batch 1).
- **K4**: data requirement — the smallest training fraction (10 / 25 / 50 / 100 %, clip-level subsampling) that
  reaches 95 % of the full-data macro-F1.
- **ECE**: expected calibration error.
- **Primary contrast A vs B**: person-cluster bootstrap 95 % CI and an exact sign-flip test on per-person
  differences; clip-level accuracy with McNemar's test reported descriptively.
- **TOPSIS**: ranking of all alternatives on K1–K3 (and K4 as a separate variant), with named weight scenarios and
  a weight-grid sensitivity analysis.

## Repository structure

```
hand-gesture/
├── pyproject.toml                  # package metadata, dependencies, ruff/black/pytest config
├── config.yaml                     # all runtime parameters (paths, folds, models, criteria, demo)
├── .pre-commit-config.yaml         # pre-commit hooks (ruff, black, codespell, commit-msg check)
├── .github/workflows/ci-checks.yaml # CI: branch name, large files, pre-commit, pytest
├── CHANGELOG.md
├── docs/
│   ├── analysis_protocol.md        # fixed evaluation protocol with its Changelog
│   └── PROGRESS.md                 # progress notes
├── src/hand_track/
│   ├── capture/                    # participant pack ingestion; webcam and external image collection
│   ├── preprocessing/              # ROI crop, person-level folds, normalization N0–N2
│   ├── detection/                  # MediaPipe Hands on crops; MediaPipe detection on raw images
│   ├── features/                   # 38 geometric features
│   ├── models/                     # approach A (classical.py), approach B (cnn_train.py), K4 (k4.py)
│   ├── evaluation/                 # A vs B comparison: article tables and figures (compare_ab.py)
│   ├── analysis/                   # feature correlation, TOPSIS; COCO-Hand dataset utilities
│   ├── demo/                       # final models, live webcam demo, photo and clip illustrations
│   └── utils/                      # config loading
├── tests/                          # pytest unit tests
├── data/                           # local data only (ignored by git, see "Data")
└── results/
    ├── tables/                     # stage summary tables (CSV)
    ├── figures/                    # stage figures (PNG)
    ├── article/                    # article tables T1–T10 and figures Fig2–Fig5
    ├── archive/                    # preliminary tables kept for reference
    └── models/                     # trained models (ignored by git)
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -e ".[dev]"
pre-commit install
pre-commit install --hook-type commit-msg
```

This installs the `hand_track` package in editable mode with the development tools (`pytest`, `ruff`, `black`,
`pre-commit`, `codespell`, `jupyter`) and activates the pre-commit hooks, including commit message validation.
Approach B uses PyTorch (`torch`, `torchvision`); a CUDA GPU is optional but recommended for training.

Checks:

```bash
ruff check src tests
black --check src tests
pytest
```

## Reproducing results

Every stage is a module with a CLI, reads its parameters from `config.yaml` (`--config` to use another file) and
skips its work when its outputs are newer than its inputs; `--force` rebuilds. Run the stages in this order:

```bash
# Data: participant packs -> frame table -> hand crops
python -m hand_track.capture.ingest_participant_pack     # data/raw/own_packs/ -> data/interim/own/frames_all.csv
python -m hand_track.preprocessing.crop_roi              # -> data/interim/crops/own/, crops_all.csv

# Approach A: landmarks -> folds -> normalization -> features -> classifiers
python -m hand_track.detection.landmarks_on_crops        # -> landmarks_mediapipe.csv
python -m hand_track.preprocessing.make_folds            # -> data/processed/folds_outer.csv
python -m hand_track.preprocessing.normalize             # -> data/processed/own/coords_N0..N2.csv
python -m hand_track.features.build_feature_matrix       # -> data/processed/own/features_geom.csv
python -m hand_track.models.classical                    # options: --feature-sets --classifiers --pca --folds

# Approach B: CNN runs (backbone x regime x fold x seed), then metrics and K3 timing
python -m hand_track.models.cnn_train                    # options: --backbones --regimes --folds --seeds --device
python -m hand_track.models.cnn_train --aggregate        # rebuild cnn_metrics.csv / cnn_runs.csv only
python -m hand_track.models.cnn_train --timing-only      # re-measure K3 latency only

# Evaluation: article tables T1-T10 and figures Fig2-Fig5 in results/article/
python -m hand_track.evaluation.compare_ab

# Descriptive correlation of the 38 features
python -m hand_track.analysis.feature_correlation

# K4 (data requirement)
python -m hand_track.models.k4 --approach A
python -m hand_track.models.k4 --approach B              # options: --seeds --fractions --folds --device
python -m hand_track.models.k4 --aggregate               # rebuild k4_curve.csv, k4_summary.csv and the figure

# TOPSIS ranking with weight sensitivity
python -m hand_track.analysis.run_topsis
```

`python -m hand_track.models.cnn_train --pilot` runs a short pilot (one fold, two epochs) into a separate folder.
`run_topsis` reads the article tables written by `compare_ab`; the K4 variant is included only when K4 is complete
for every model.

## Live demo

`demo/live.py` runs both approaches on a webcam stream. The frame is processed as a recorded frame: the centred
guide box plus 20 % is the model input, MediaPipe runs per frame (`--tracking` switches to tracking mode), and
predictions are smoothed over the last 5 frames.

It needs two final models trained on all participants, written to `data/interim/demo/models/`:

- approach A: `svm_geom_pca095_all.joblib` (GEOM → StandardScaler → PCA 0.95 → SVM) with a JSON sidecar;
- approach B: `mobilenet_v2_finetune_all_s42.pt` (MobileNetV2, fine-tuning, seed 42).

Train them, then start the demo:

```bash
python -m hand_track.demo.train_final                    # --approach A|B|both, --device, --force
python -m hand_track.demo.live                           # --camera --width --height --distance near|far --device --tracking
```

`train_final` requires the outputs of the data and approach A stages (`features_geom.csv`, `crops_all.csv`) and,
for B, `results/tables/cnn_runs.csv` (the number of epochs is the median best epoch of the main runs). Existing B
weights with a matching recipe are reused unless `--force`.

Keys: `1` / `2` / `3` approach A / B / both, `D` simulated low light, `R` record, `S` screenshot, `H` help,
`Q` / `Esc` quit.

## Data

The dataset is collected from study participants and is not part of the repository because of participant
privacy. `data/` is ignored by git (only `.gitkeep` files are tracked), as is `results/models/`; `results/tables/`,
`results/figures/` and `results/article/` contain only aggregate results.

Expected local layout (paths from `config.yaml`):

```
data/
├── raw/own_packs/<P##_S#_yyyymmddhhmm>/      # participant packs: frames.csv, manifest.json, frames/*.jpg
├── interim/
│   ├── own/                                  # frames_all.csv, packs_summary.csv, ingest_report.md
│   ├── crops/own/<participant>/              # hand crops + crops_all.csv
│   ├── landmarks/own/landmarks_mediapipe.csv
│   ├── logs/                                 # training logs
│   └── demo/models/                          # final models for the live demo
└── processed/
    ├── folds_outer.csv
    ├── own/                                  # coords_N0.csv, coords_N1.csv, coords_N2.csv, features_geom.csv
    └── predictions/
        ├── classical_predictions.csv         # approach A
        ├── cnn/                              # approach B run files (+ K4 run files)
        └── k4/                               # approach A K4 predictions
```

## Branching and commits

- `develop` is the working branch; `main` holds stable milestones only. Nothing is committed directly to either.
- Branch names: `feature/<desc>`, `fix/<desc>`, `data/<desc>`, `docs/<desc>`, `experiment/<desc>`, `ops/<desc>`,
  `release/<x.y>` (CI also accepts `bug/<desc>`).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `<type>(<scope>): <description>`, types `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `chore`,
  `ci`, `build`; checked by a `commit-msg` pre-commit hook.
- Pull requests target `develop` and are merged with a merge commit. CI runs on every pull request: branch-name
  validation, a check for files larger than 50 MB, all pre-commit hooks, and the test suite.

## Status

The practical part is completed. The repository accompanies the master's thesis "Comparative Analysis of
Landmark-Based and Convolutional Neural Network Methods for Hand Gesture Classification" (Ivan Franko National
University of Lviv, 2026).

## Author

Prokopiv M., Ivan Franko National University of Lviv, Faculty of Applied Mathematics and Informatics.
Supervisor: Assoc. Prof. Dobuliak L. P.
