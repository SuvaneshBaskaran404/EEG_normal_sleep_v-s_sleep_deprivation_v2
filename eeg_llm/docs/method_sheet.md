# Method sheet: EEG sleep deprivation analysis

Source of truth for facts the assistant may state. Every number comes from `manifest.json` or the code and result files cited.

## 1. Dataset

- **Study:** A Resting-state EEG Dataset for Sleep Deprivation (OpenNeuro ds004902, version v1.0.4; Xiang et al., *Scientific Data* 2024, doi:10.1038/s41597-024-03268-2).
- **Design:** within-subject. Session 1 is normal sleep (NS), session 2 is sleep deprivation (SD). Order was counterbalanced: 41 participants NS→SD, 30 SD→NS. The SD session followed 24–30 h of wakefulness with no recovery sleep.
- **Participants in the file:** 71 (37 male, 34 female).
- **Recording:** eyes-open resting EEG, 5 minutes, 61 channels (extended 10–20), 500 Hz, FCz reference during recording.

## 2. Subjects analysed

- **EEG analyses use 66 subjects.** Excluded: 1, 28, 39, 43, 44.
- **Do not state 69** as the analysed count.
- **Train/test split (all classification):** training subjects 2–56 (51 subjects, 7,661 epochs); test subjects 57–71 (15 subjects, 2,191 epochs). The split is by subject ID, not random.

## 3. Preprocessing

Source: `code/processing_epoch_level.ipynb`, `code/processing_subject_level.ipynb`, `code/combination_band_powers.ipynb`, `code/Bandpower_T_stat.ipynb`.

1. Bandpass filter 1–40 Hz.
2. Average reference.
3. Bad channels detected with RANSAC, then interpolated.
4. ICA: infomax, 20 components, `extended=True`, `random_state=42`, `max_iter=1000`.
5. Non-brain components removed using ICLabel labels.
6. **Muscle components were kept on purpose**, so gamma power is not removed. Gamma and beta results may partly reflect muscle activity.
7. Fixed-length 4 s epochs, non-overlapping, 2,000 samples each.

## 4. Features

- **Band power:** Welch PSD (`scipy.signal.welch`, default segment length of 256 samples, about 1.95 Hz resolution), integrated over each band with the trapezoidal rule.
- **Bands:** Delta 1–4 Hz, Theta 4–8 Hz, Alpha 8–13 Hz, Beta 13–30 Hz, Gamma 30–40 Hz.
- **Units:** band power is in **V²**, not V²/Hz. To convert to µV², multiply by 1e12.
- **Feature sets:**
  - t-tests use subject-mean band power per channel and band: 66 × 61 × 5.
  - Band-combination ablation uses 305 features (61 channels × 5 bands).
  - The processing notebooks use 854 features (14 per channel, as defined in `processing_epoch_level.ipynb` cell 2). EEGNet uses the raw epochs (61 × 2000).

## 5. Paired t-tests (channel × band)

- **Test:** `ttest_rel(sd, ns)` per channel and band, on subject-mean band power.
- **Sign convention:** positive t means **SD > NS**. Negative t means SD < NS.
- **Family:** 305 tests (61 channels × 5 bands).
- **Corrections:** Benjamini–Hochberg FDR is the primary correction. Bonferroni is a secondary check. Both use the same family of 305.
- **Results:**
  - 26 tests have raw p < 0.05.
  - 1 test passes FDR and Bonferroni: Oz Theta, t = +4.17, raw p = 0.000092, adjusted p = 0.0281. Posterior theta is higher under SD.
- **File:** `data/eeg/EEG_BandPower_Paired_TTest_Corrected.csv`. The column `Significant (p<0.05)` is uncorrected and should not be reported as a result.
- **Not included:** the uncorrected file `EEG_BandPower_Paired_TTest_Results.csv` written by an earlier cell. Do not cite it.

## 6. Classification levels

Both levels use the same 66 subjects and the same train/test split. They differ in what one prediction is.

- **Epoch level:** each 4 s epoch is one prediction. The test set has 2,191 epochs from 15 subjects. Pooled epoch accuracy is not independent, because epochs from one subject are correlated. Use the epoch-level results for the detail of the signal, not for claims about individual participants.
- **Session (subject-level) level:** all epoch probabilities for one subject-session are averaged (soft voting). Each prediction is one session. The test set has 30 sessions from 15 subjects. One session is 3.3 percentage points, so differences of a few points are within noise.

Cross-validation for every model: `StratifiedGroupKFold` (or subject-aware equivalent) with subject as the group, on training subjects only. The test set is used once per reported model.

## 7. Models and results

Full results: `data/models/processing_notebook_results.csv` (10 rows: 5 models × 2 levels). Ablation results: `data/ablation/` (6 files).

**Processing notebooks (854 features, selected by grid search):**

| Level | Model | CV macro F1 | Test accuracy | Test macro F1 | Test AUC |
|---|---|---|---|---|---|
| Epoch | RandomForest | 62.5 ± 5.3 | 60.1 | 59.4 | 64.3 |
| Epoch | XGBoost | 59.2 ± 5.9 | 59.5 | 58.8 | 64.0 |
| Epoch | SVC | 62.4 ± 4.6 | 64.5 | 64.4 | 70.2 |
| Epoch | KNN | 59.0 ± 4.1 | 54.2 | 54.1 | 55.0 |
| Epoch | EEGNet | 59.1 (single value) | 69.8 | 69.7 | 76.2 |
| Session | RandomForest | 64.4 ± 6.8 | 66.7 | 66.1 | 69.8 |
| Session | XGBoost | 56.1 ± 8.4 | 70.0 | 68.3 | 70.2 |
| Session | SVC | 66.4 ± 11.5 | 66.7 | 66.5 | 75.1 |
| Session | KNN | 55.4 ± 9.2 | 60.0 | 59.8 | 58.2 |
| Session | EEGNet | 63.4 ± 7.1 | 63.3 | 62.3 | 75.6 |

Percentages are shown as percent. CV values are means ± SD across folds, on training subjects only. Test values are on the 15-subject holdout.

**Interpretation rules for the assistant:**
- Report the test results as holdout performance. Test results are not used to choose the model here, but comparing models on the same holdout and naming the "best" one is optimistic.
- Do not rank models on test results alone. Use CV and test together, and say how far apart they are.
- EEGNet's epoch-level holdout accuracy (69.8%) is the highest in the table, but its configuration was chosen from a search over 20 configs, using training data. State that it is a searched model.
- The session-level XGBoost test accuracy (70.0%) is the highest at that level, but its CV macro F1 is among the lowest. The test lead is about one session.
- KNN's grid search produced some non-finite scores (sklearn warning). Treat its selection with caution.

## 8. Hyperparameters and Methods wording

- RandomForest: `n_estimators=100`, `max_depth=10`, `min_samples_leaf=25`, `class_weight='balanced'`, `random_state=101`.
- SVC: `C=0.1`, `gamma=0.001`, `kernel='rbf'`, `class_weight='balanced'`, `random_state=101`.
- XGBoost: `n_estimators=100`, `max_depth=1`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight` from training labels, `random_state=101`.
- KNN: `n_neighbors=25`, `p=1`, `weights='uniform'`.
- EEGNet (epoch): noise 0.1, kernel 250, filters (16, 32), dropout 0.5, lr 0.01. (Session: noise 0.05, kernel 250, filters (16, 32), dropout 0.25, lr 0.01.)
- Selection: GridSearchCV or randomized search on the training subjects, refit on macro F1.
- The band-combination ablation (`data/ablation/`) reuses the 854-feature selections on the 305-feature set without rerunning the search.

**Methods sentence:** "Hyperparameters were selected by grid search with subject-grouped cross-validation on the training subjects, using the full 854-feature set. The selected values were reused for the band-combination analysis, which uses 305 band-power features; the grid search was not repeated on that set."

## 9. Behavioural data

- **File:** `data/behaviour/participants.tsv`, from OpenNeuro ds004902 (v1.0.4). The paper describes this file in its Data Records. The paper does not contain it.
- **Verification:** the SHA-256 hash matches the public OpenNeuro file byte for byte.
- **Reproduction:** the paired t-tests for PANAS negative and positive affect, SSS, KSS, SAI and ATQ reproduce the paper's values exactly.
- **Trait descriptives:** the sample sizes match the paper (56, 55, 66). The means and SDs differ slightly. Use the values computed from the file, and cite the file.
- **Sign convention in the paper:** the paper's t values are NS − SD. Negative t means higher under SD. This matches the reproduction.
- **Measure definitions:**
  - ATQ is the Automatic Thoughts Questionnaire, a measure of depressive thinking.
  - SAI is the State Anxiety Inventory, a measure of anxiety.
  - The paper's text cites ATQ for anxiety. The reproduced anxiety value comes from SAI, so the SAI attribution is correct.
- **Scale ranges (paper Table 1):** PANAS 10–50, ATQ 30–150, SAI 20–80, SSS 1–7, KSS 1–9, sleep diary factors 1–10, EQ 0–80, Buss-Perry 22–110, PSQI global 0–21.
- **Use rule:** aggregated results only. Per-person rows and demographics are never returned or quoted.

## 10. Relations between EEG and behaviour

Not yet computed. The model does not compute correlations on request. The researcher computes them, saves a versioned file in `data/`, and the tools read that file. Until then, the model must say that EEG–behaviour relations have not been analysed.

## 11. Limitations

- Scalp EEG cannot localise sources. Regional claims about "which brain region is affected" go beyond this data.
- Eyes-open rest, so visual input and eye movements may affect occipital and posterior results. ICA reduced ocular components, but this has not been tested separately.
- Gamma and beta results may partly reflect muscle activity, because muscle components were kept.
- The test set is 15 subjects (30 sessions). Accuracy differences of a few percentage points are within noise.
- The 26 raw significant tests are correlated across neighbouring channels and bands, so they are not 26 independent findings.

## 12. Known issues in the code

- `Bandpower_T_stat.ipynb` cell 2 writes an uncorrected results CSV. Use only the corrected file.
- The `Significant (p<0.05)` column is uncorrected. Do not report it as a result.
- KNN grid search produced non-finite scores during search (sklearn warning).
