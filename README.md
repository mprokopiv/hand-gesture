# HandTrack

> Repository: `hand-gesture`

[![CI](https://github.com/USERNAME/hand-gesture/actions/workflows/ci-checks.yaml/badge.svg?branch=develop)](https://github.com/USERNAME/hand-gesture/actions/workflows/ci-checks.yaml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: ruff](https://img.shields.io/badge/linting-ruff-red)](https://github.com/astral-sh/ruff)

**HandTrack** is an end-to-end research pipeline for hand gesture recognition:
from real-time landmark detection via webcam to training and comparing
gesture classifiers.

The project covers the full data lifecycle for the gesture recognition task:

1. **Detection and data collection** - real-time webcam capture, detection of
   21 hand landmarks (MediaPipe Hands), recording of an annotated landmark
   coordinate dataset.
2. **Normalization and standardization** - comparative study of several
   landmark coordinate preprocessing schemes (raw coordinates, wrist-relative,
   palm-size scaling, Z-score standardization).
3. **Exploratory data analysis (EDA)** - descriptive statistics, correlation
   analysis, and Principal Component Analysis (PCA) to assess feature-space
   structure.
4. **Feature engineering** - geometric features derived from raw coordinates:
   finger bend angles, fingertip-to-fingertip distances, palm spread.
5. **Classification** - training and benchmarking multiple models (kNN, SVM,
   Random Forest, a fully connected neural network) across different feature
   sets.

## Project Structure

```
hand-gesture/
├── pyproject.toml                    # package metadata, dependencies, ruff/black config
├── .pre-commit-config.yaml            # local pre-commit hooks (lint, format, hygiene checks)
├── .github/workflows/ci-checks.yaml    # CI: branch naming, large files, pre-commit, tests
├── config.yaml                          # all project parameters in one place
├── data/
│   ├── raw/                               # raw CSVs + screenshots per collection session
│   ├── processed/                          # normalized / merged datasets
│   └── external/                            # external datasets for comparison
│   ├── capture/                               # webcam capture and landmark recording
│   ├── preprocessing/                          # normalization, session merging
│   ├── features/                                # geometric features (angles, distances)
│   ├── analysis/                                 # correlation, PCA, clustering metrics
│   ├── models/                                    # classical classifiers + neural network
│   └── utils/                                      # shared utilities
├── notebooks/                          # exploratory Jupyter notebooks
├── results/
│   ├── figures/                          # generated figures for the article
│   ├── tables/                            # result tables
│   └── models/                             # trained model artifacts
├── tests/                              # unit tests for feature computation
├── paper/                              # article draft
└── docs/                               # data collection protocol and documentation
```

## Branching Strategy

Development happens on `develop`; `main` is reserved for stable, tagged
milestones only (e.g. `v1.0-article`).

- Base branch for daily work: `develop`
- Feature branches: `feature/<short-description>`, `fix/<short-description>`,
  `data/<short-description>`, `docs/<short-description>`, `experiment/<short-description>`
- Open a pull request into `develop`; CI runs branch-name validation,
  a large-file check, pre-commit hooks, and the test suite on every PR.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `<type>(<scope>): <description>`, e.g. `feat(capture): add gesture label keys`.
  Allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`,
  `chore`, `ci`, `build`.

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -e ".[dev]"
pre-commit install
pre-commit install --hook-type commit-msg
```

This installs the `hand_track` package in editable mode together with
development tooling (`pytest`, `ruff`, `black`, `pre-commit`, `jupyter`), and
activates the local pre-commit hooks (including commit message validation).

## Quick Start

...

## Project Status

Active development. Day-by-day progress is tracked in the git commit
history on `develop`.

## Author

Prokopiv M., Ivan Franko National University of Lviv, Faculty of Applied
Mathematics and Informatics.
