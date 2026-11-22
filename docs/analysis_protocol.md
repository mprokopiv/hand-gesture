# Analysis protocol — own-data gesture classification

**Version:** v0 (2026-10-20)
**Purpose:** fix the evaluation protocol *before* any classification result is inspected, so that
the comparison of approach A (MediaPipe landmarks + classical classifiers) and approach B (CNN on
ROI crops) cannot be tuned to the outcome.

Changes to this protocol after inspecting results must be listed in a changelog section below.

## 1. Data

- **Own data:** frames of 8 participants (P01, P02, P03, P05, P06, P07, P08, P09) recorded with the
  recording page and ingested by `capture/ingest_participant_pack.py`. There are 4 gestures (`fist`,
  `open_palm`, `one_finger`, `two_fingers`) and 2 hands, recorded in up to 7 environments
  (lighting × background, optionally backlit), with 5 frames per clip.
- **Input to both approaches:** the same native square ROI crops from `preprocessing/crop_roi.py`
  (guide box + 20 % padding; no detector).
- **Public data** (if used) is **training-only**: rows with `train_only=True` are never in a test or
  validation set and never contribute to any reported metric.

## 2. Exclusions

- `excluded_dark`: a frame is excluded when its mean brightness is below 8. The brightness is
  `brightness_px`, the Rec. 601 luma of a 64×36 downscale of the full frame. This is the only
  exclusion. Excluded frames are counted and reported, never deleted.
- **Detector failures are NOT excluded.** A crop where MediaPipe finds no hand is a
  misclassification of approach A and counts in every metric of approach A.

## 3. Splits

- **Outer folds (person-level, fixed in `config.yaml → folds.outer`):**
  F1 = {P03, P05}, F2 = {P06, P01}, F3 = {P09, P08}, F4 = {P02, P07}.
  - Every person is in exactly one test fold, and all frames of a person share that fold.
  - No person is ever in both the train and the test set of one fold.
  - Every test fold contains all 4 gestures and both hands.
  (Superseded for the nine-participant dataset by Changelog C2.)
- **Inner validation:** `GroupKFold` by participant inside each outer training set (6 persons), with
  3 splits and seed 42 (`preprocessing/make_folds.py → inner_splits`). Hyperparameters are selected
  on inner folds only. The first inner pair is the fixed validation split for the CNN
  (early stopping, model selection).
- **Leakage control:** normalization, PCA and standardization parameters are fitted on the
  training persons of the current fold only, then applied unchanged to its validation and test
  persons.

## 4. Criteria

Metrics are computed from the pooled out-of-fold predictions (test persons of F1–F4), excluding
`excluded_dark` frames.

| Id | Criterion | Definition |
|---|---|---|
| K1 | Accuracy | Macro-F1 over the 4 gestures. Computed on the pooled out-of-fold predictions and separately per person. |
| K2 | Robustness | F1 in the worst group divided by the overall F1. Computed over `lighting_level` (4 levels), and separately over `background` and `distance_class`. |
| K3 | Speed | Mean time per frame from crop to class. For A, this includes the MediaPipe detector. |
| K4 | Data efficiency | Smallest training fraction among 10, 25, 50, 100 % (subsampled stratified by person × gesture) at which macro-F1 ≥ 95 % of the 100 % value. |

- **Calibration:** ECE with M = 10 equal-width confidence bins.
- **Significance:**
  - McNemar's test on the pooled out-of-fold predictions, at clip level (one prediction per clip,
    so the 5 correlated frames of a clip are not treated as independent).
  - Sign test on the per-person differences in macro-F1 between the approaches.

**Clip-level prediction rule.** Each clip is recorded with 5 frames. Frames flagged `excluded_dark` are removed for both approaches before this rule is applied; a clip left with no frames is dropped from the clip-level analysis for both approaches. For a model that outputs class probabilities, the clip prediction is the argmax of the mean of the frame probability vectors over the frames where the model produced a prediction. For approach A, a frame whose hand was not detected produces no vector and does not vote; if no frame of a clip produced a vector, the clip counts as an error (predicted class = none). Ties are broken by the lowest class index in the fixed order [fist, open_palm, one_finger, two_fingers]. Frame-level K1 and K2 count undetected frames as errors; the clip-level rule is used only for McNemar's test on clips. Both approaches use the same rule on the same clips. Classifiers must expose class probabilities (kNN/RF predict_proba, SVM with probability calibration, MLP softmax). ECE is computed over frames with a prediction; the share of frames with a prediction (coverage) is reported next to it.

- **Ranking:** TOPSIS over K1–K4 with equal weights, followed by a sensitivity analysis of the
  ranking to the weights.

## Changelog

<!-- Every change made after inspecting any result: date, what changed, why. -->

### C1 (2026-11-05): Dataset version and participants

Change: The analysis dataset contains nine participants (P01, P03, P04, P05, P06, P07, P08, P09, P11; 4800 frames). Participant P02 is not part of this version. Results obtained earlier on an eight-participant version (P01, P02, P03, P05, P06, P07, P08, P09) are archived under results/archive/n8_preliminary and are not used in the final analysis.

Reason: The recordings of P02 were not available for the final dataset; P04 and P11 were recorded afterwards.

Timing: Decided before any model was rerun on the nine-participant data.

### C2 (2026-11-05): Outer folds for nine participants

Change: Person-wise outer folds, the same for approaches A and B: F1 {P03, P05, P11}, F2 {P04, P01}, F3 {P06, P08}, F4 {P09, P07}. Inner validation uses GroupKFold over the remaining training persons with 3 splits and seed 42; the validation group of the first inner split is the fixed validation set for neural network training. The layout was chosen from device type, resolution, number of recorded environments and the two mirrored participants (kept in different folds), not from model results.

Reason: The person is the independent unit; devices are spread across folds.

Timing: Decided before any model was run on the new folds; detection results of P04 and P11 had not been inspected.

### C3 (2026-11-05): Mirrored left-hand clips

Change: For participants P01 and P03 the clips labelled hand=left show the right hand (the participants did not switch hands). The full frame of these clips is mirrored horizontally before cropping and the ROI x-coordinate is recomputed as 1 - x - w; raw packs are unchanged. Affected frames are flagged mirrored_fix in crops_all.csv. A sensitivity analysis excluding the mirrored frames is reported next to the main results.

Reason: The recordings could not be repeated; a mirrored right hand is anatomically a left hand, but background asymmetry and hand-specific details (watch, ring) are not preserved.

Timing: Decided before any model was rerun on the nine-participant data.

### C4 (2026-11-05): Representative selection rule

Change: For each classifier family of approach A (kNN, SVM, Random Forest, MLP) the representative configuration (feature set and PCA setting) is the one with the highest mean inner-validation macro-F1 over the four outer folds, computed on validation persons only. Test results are never used for this selection. For approach B the representative is the single recipe in C6 per backbone and training regime.

Reason: Avoid selecting models on the test persons.

Timing: Added after test results of kNN, SVM and Random Forest on the eight-participant version were inspected; the selection itself uses validation data only.

### C5 (2026-11-05): MMPose as a second detector in approach A

Change: MMPose (top-down) may be added to approach A on the same crops. The ROI crop is passed as the hand box. MMPose always returns 21 keypoints, so no rejection threshold is applied in the main analysis (has_prediction is true for all non-dark frames) and the mean keypoint score is stored per frame. A variant with a score threshold may be reported only as a clearly labelled sensitivity analysis. MediaPipe settings are not tuned on test data. MediaPipe contains a hand-presence stage that MMPose lacks, so the two configurations differ in detector construction, not only in keypoint accuracy; this must be stated when results are compared.

Reason: Approach A coverage is bounded by MediaPipe failures; a second detector tests how much of the gap is due to the detector.

Timing: Decided before MMPose was run on the own data.

### C6 (2026-11-05): Approach B training recipe

Change: ImageNet-pretrained torchvision backbones; MobileNetV2 is the main one, ResNet50 is used in the frozen regime unless time permits fine-tuning. Crop resized to 256x256, cached in memory and augmented on the GPU; model input 224x224 with ImageNet normalization. AdamW with weight decay 1e-4; head learning rate 1e-3; backbone learning rate 0 (frozen regime) or 1e-4 (fine-tuning regime); micro-batch 16 with gradient accumulation over 2 steps (effective batch 32); BatchNorm layers of the backbone stay in evaluation mode during fine-tuning; at most 25 epochs; early stopping on macro-F1 of the fixed validation set with patience 5; augmentation: rotation up to 15 degrees, brightness and contrast up to 30 percent, horizontal flip (label-preserving for the four gestures); seeds 42, 43, 44; reported metrics are averaged over seeds, McNemar and TOPSIS use seed 42; no per-fold hyperparameter search. Brightness augmentation makes approach B more robust to lighting by construction; this must be stated when K2 is interpreted. Time (K3) is measured for both approaches on the same machine (Intel Core i5-6400, NVIDIA GeForce GTX 1050 with 2 GB, 16 GB RAM); for approach B it is reported on CPU and on GPU.

Reason: Fix the recipe before any approach B result is seen; the training GPU has about 2 GB of memory, so micro-batches with accumulation keep the effective batch of 32.

Timing: Decided before any approach B result was seen.

### C7 (2026-11-05): Public data as training-only

Change: Public data (HANDS) may be added to the training set only (train_only is true); it never enters validation or test. The number of public training frames per outer fold does not exceed the number of own training frames. Hand crops come from the annotation boxes, one crop per annotated hand. It is used for the K4 analysis and as an optional training augmentation.

Reason: Public data has no person-level condition labels and cannot support K2.

Timing: Decided before any public data was processed.

### C8 (2026-11-05): Uncertainty estimates

Change: Confidence intervals for person-level and pooled metrics use a cluster bootstrap that resamples persons (10000 resamples, seed 42). McNemar's test runs on clips as defined by the clip-level prediction rule. The sign-flip test on per-person differences enumerates all 2^9 = 512 sign assignments (exact test). Per-person results are always reported. With nine persons the intervals are wide and differences below about 4 percentage points are not interpreted as significant.

Reason: Frames within a person are correlated; the person is the independent unit.

Timing: Decided before any comparison between approaches.

### C9 (2026-11-05): PCA thresholds and calibration

Change: PCA is evaluated with explained-variance thresholds 0.90 and 0.95, fitted on training persons only. ECE uses M = 10 equal-width confidence bins over frames with a prediction, with coverage reported alongside; reliability diagrams are produced.

Reason: Section 2.4 of the thesis states both thresholds; ECE needs a fixed binning.

Timing: Decided before ECE was computed.

### C10 (2026-11-05): Exploratory analyses disclosed

Change: The following were computed on the eight-participant version, including its test persons, and are descriptive only: MediaPipe detection rate by gesture, lighting level, distance, background, device and person; a post-hoc sign-flip test on per-person differences in detection rate between fist and open palm (two-sided exact p = 4/256 for eight persons, from rounded rates). They are recomputed on the nine-participant version. No detector or model parameter was changed as a result.

Reason: Transparency.

Timing: Reported after inspection; not pre-specified.

### C11 (2026-11-05): Correction of the mirroring rule for P01

Change: A check of the MediaPipe handedness label on the crops (for correctly labelled participants the MediaPipe label is the opposite of the recorded hand label in 93-100 percent of detected frames because the stored frames are not mirrored) showed that after the rule in C3 the label of P01 matched in about 100 percent of frames for both hands, i.e. both labels were wrong. Both clip types of P01 originally showed the left hand. The rule for P01 is therefore changed from hand=left to hand=right (the right-labelled clips are mirrored); the rule for P03 (hand=left) is confirmed by the same check (92 and 94 percent). The number of mirrored frames is unchanged (520). The mirrored frames remain flagged mirrored_fix, and the sensitivity analysis in C3 is kept.

Reason: Mislabelled hand appearance would invert the left/right labels of P01 in all analyses.

Timing: Found after the first MediaPipe run on the nine-participant crops and before any classifier was run on them.

### C12 (2026-11-05): Primary comparison of approaches A and B and inference

Change: The primary contrast between approaches A and B is the A kNN representative (GEOM, no PCA; the family with the highest mean inner-validation macro-F1, C4) against approach B MobileNetV2 in the fine-tuning regime with seed 42 (C6), measured as pooled macro-F1 over all non-dark test frames with undetected frames counted as errors. Uncertainty is reported with the person-cluster bootstrap (C8) and the exact sign-flip test on per-person differences (2^9 sign assignments). The clip-level comparison uses the clip-level prediction rule; because McNemar's test assumes independent pairs and the clips of one person are dependent, the clip-level comparison is reported with the person-cluster bootstrap and the exact sign-flip test on per-person clip accuracy, and the McNemar p-value is reported only as descriptive. The following are secondary, exploratory and not corrected for multiple comparisons: contrasts by lighting level, background, distance class and participant; the other approach A families and approach B variants (including the frozen regime, reported as a baseline); ECE; and the sensitivity analysis without mirrored frames (C3, C11). Brightness augmentation in approach B (C6) must be stated when lighting robustness is interpreted. Approach A is retrained on all training persons of a fold (six in F1 and seven in F2-F4) whereas approach B is trained on the four persons that remain after the fixed validation persons are removed; this asymmetry follows C6 and is stated as a limitation.

Reason: Fix which contrast is primary so that the headline comparison is not selected from test results.

Timing: The primary contrast was specified in the analysis plan before the comparison of A and B was run and is recorded here afterwards. An implementation error in the first clip-level run (clips of different persons were merged because clip identifiers are not unique across persons) was found and corrected before any result was reported.

### C13 (2026-11-22): Descriptive feature correlation and the TOPSIS ranking

Change: (a) A Pearson correlation analysis of the 38 geometric features is added for own non-dark frames with a detected hand: one matrix per outer fold on the training persons of that fold and, for illustration only, one matrix on all frames; pairs with |r| >= 0.9 are listed with their range over the folds. The analysis is descriptive, was added after the results were seen and does not change any feature set, model or result. (b) TOPSIS is applied as specified in section 4: vector normalization, equal weights as the main variant and a sensitivity analysis over every weight vector on the simplex with step 0.1 and every weight at least 0.1, plus three named scenarios (quality, robustness and speed with weight 0.6 on the emphasised criterion). The alternatives are the three approach A representatives of C4 and the four approach B configurations (MobileNetV2 and ResNet50, frozen and fine-tuning; metrics averaged over the three seeds). The criteria are K1, the pooled macro-F1 over all non-dark test frames with undetected frames counted as errors (benefit); K2, the macro-F1 of the worst lighting level divided by K1 (benefit); and K3, the median time per frame on the CPU (cost; for approach A the MediaPipe time on the crop plus the classifier time). Because K4 is computed only for the approach A representatives and for MobileNetV2 in the fine-tuning regime (C14), the main variant uses K1-K3 for all seven alternatives, and a second variant adds K4 (cost) for those four alternatives once all of them have a K4 value. (c) A variant K2_abs, in which K2 is the absolute macro-F1 of the worst lighting level (undetected frames counted as errors; benefit), is added as a sensitivity analysis of the criterion definition; all other criteria, the weights, the scenarios and the weight grid are those of the main variant, and the K4 variant is computed with both definitions of K2. The main definition remains that of section 4 (formula (2.56)): the worst lighting-level macro-F1 divided by K1.

Reason: (a) Strongly correlated features explain why PCA and the different classifiers of approach A behave alike; the analysis supports the discussion only. (b) K3 is measured on the CPU because approach A has no GPU path in this pipeline, so both approaches are timed on the same device. (c) The ratio rewards an alternative whose macro-F1 is uniformly low across lighting levels; the absolute variant shows how much the ranking depends on this choice.

Timing: (a) Added after the results were seen. (b) TOPSIS and its sensitivity analysis were pre-specified in section 4; the alternatives, the K3 device and the weight grid are recorded here before the TOPSIS results were inspected. (c) Added after the TOPSIS results were seen.

### C14 (2026-11-22): K4 runs and clip-level subsampling

Change: K4 (section 4) is computed for the three approach A representatives of C4 (kNN, SVM and Random Forest) and, for approach B, only for MobileNetV2 in the fine-tuning regime with seed 42. The training fractions are 10, 25 and 50 percent; the 100 percent values are those of the main runs. For every outer fold the subsample is drawn from the training persons of that fold only, stratified by person x gesture at the clip level: a clip (participant and clip identifier) is kept or dropped as a whole, at least one clip is kept per stratum, the number of clips is the fraction of the stratum's clips rounded half up, and the seed is 42 (the smaller fractions are nested in the larger ones). The subsample therefore reduces the number of frames (clips) per person, never the number of persons. Test persons and the fixed validation persons of approach B are not subsampled. Approach A keeps, for each fold, the hyperparameters selected at 100 percent (no new search); standardization and PCA are fitted on the subsample only. Approach B uses the C6 recipe unchanged. K4 is the smallest fraction at which the pooled out-of-fold macro-F1 over all non-dark test frames, with undetected frames counted as errors, is at least 95 percent of the 100 percent value. Approach B is trained for K4 with the three training seeds of the main experiment (42, 43 and 44); the clip subsample is the same for all of them (subsampling seed 42), so only the training seed changes, and the 100 percent values are the main runs of the same seeds. For approach B, K4 uses for each fraction the pooled macro-F1 averaged over the three seeds; the per-seed values and their range are reported alongside, and K4 is not computed from a subset of the seeds.

Reason: GPU time does not allow repeating ResNet50 and the frozen regime for every fraction. Subsampling whole clips avoids near-identical frames of one clip being split between the kept and the dropped part, and keeps the person-level structure of the folds. Averaging over the training seeds, as in the main experiment, keeps a single training run from deciding K4 for approach B, whose learning curve over the fractions was not monotone with seed 42 alone.

Timing: Decided before any K4 run. The extension to three training seeds was decided after the seed-42 K4 runs of approach B had been seen.
