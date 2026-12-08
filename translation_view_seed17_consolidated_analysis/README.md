# Translation-view objectives: seed-17 training and MASSIVE evaluation

Run `xlmr_base_seed17_training`, evaluation `massive_seed17`. The comparison covers five training conditions (MLM-only, MLM + MSE, MLM + SIGReg, MLM + InfoNCE, and MLM + MSE + SIGReg) and the starting XLM-R base checkpoint. These runs are separate from the SIGReg layer-placement reruns in PR #12.

## Results

Zero-shot MASSIVE macro-F1 (%), equally averaged over Arabic, Chinese and French. MSE, SIGReg and InfoNCE denote auxiliary objectives added to MLM.

| Representation | XLM-R base | MLM | MSE | SIGReg | InfoNCE | MSE + SIGReg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L9 CLS, raw | 0.22 | 1.23 | 0.22 | 0.22 | 0.22 | 0.22 |
| L9 CLS, centered | 29.83 | 29.76 | 28.11 | 33.14 | 27.59 | 31.43 |
| L9 mean, raw | 38.54 | 43.66 | 42.25 | 42.10 | 41.50 | 42.16 |
| L9 mean, centered | 37.13 | 41.39 | 40.13 | 39.34 | 39.65 | 39.87 |
| L12 CLS, raw | 40.80 | 38.43 | 34.66 | 38.34 | 34.06 | 40.30 |
| L12 CLS, centered | 43.60 | 36.61 | 35.78 | 31.07 | 35.11 | 34.16 |
| L12 mean, raw | 40.14 | 39.37 | 38.47 | 38.91 | 38.18 | 39.72 |
| L12 mean, centered | 37.64 | 31.64 | 31.60 | 28.94 | 31.16 | 30.91 |

### Final training geometry

| Condition | L9 CLS R@1 (%) | L12 CLS R@1 (%) | L12 English effective rank | Validation MLM loss |
| --- | ---: | ---: | ---: | ---: |
| XLM-R base | 27.19 | 36.80 | 67.77 | 2.2412 |
| MLM | 22.11 | 32.27 | 58.20 | 2.1129 |
| MSE | 34.22 | 51.88 | 95.67 | 2.0957 |
| SIGReg | 36.02 | 21.56 | 26.96 | 2.0968 |
| InfoNCE | 32.27 | 49.38 | 93.82 | 2.0887 |
| MSE + SIGReg | 29.14 | 36.33 | 24.24 | 2.0886 |

MSE and InfoNCE improve L12 retrieval over MLM by 19.61 and 17.11 percentage points (pp), respectively, while reducing raw L12 CLS macro-F1 by 3.77 and 4.37 pp. MSE + SIGReg improves raw L12 CLS macro-F1 by 1.87 pp over MLM but reduces centered macro-F1 by 2.45 pp. Neither higher retrieval nor higher effective rank consistently corresponds to higher macro-F1 in these runs.

All five trained conditions improve over the starting checkpoint in both L9 mean-pooling protocols, but none improve on it in any of the four L12 protocols. MLM alone achieves the highest L9 mean-pooled macro-F1. SIGReg achieves the highest centered L9 CLS macro-F1 (33.14%, +3.31 pp relative to the starting checkpoint). Raw L9 CLS probes for the starting checkpoint and all four auxiliary-objective conditions predict `calendar_set` for every test item in every language. MLM-only predicts 7 to 9 distinct intents across the four test languages. These prediction counts characterize the fitted probes; they do not measure representation rank.

The median weighted MSE-to-MLM gradient ratio across the 11 logged steps is 0.01146 with MSE alone and 0.35055 with MSE + SIGReg. The ratios measure relative gradient magnitudes before clipping; gradient alignment was not measured in these logs.

### Paired comparisons

Exploratory 95% percentile bootstrap intervals use 2,000 resamples of the 2,974 aligned test utterance IDs, with translations kept together (seed 42). Accuracy and macro-F1 are averaged equally across Arabic, Chinese and French. Macro-F1 uses the fixed set of 59 test intents, assigning zero to undefined class scores. The same draws are used for every condition and protocol. The 80 reference contrasts cover the eight probe configurations, including MLM versus the starting checkpoint in both directions. Intervals are unadjusted for multiple comparisons. The intervals reflect test-item sampling uncertainty, not training-seed variability.

| Comparison against MLM | Raw L12 CLS macro-F1 delta (pp) | 95% CI | Centered delta (pp) | 95% CI |
| --- | ---: | --- | ---: | --- |
| MSE | -3.77 | [-4.65, -2.85] | -0.83 | [-1.86, 0.17] |
| SIGReg | -0.09 | [-1.25, 1.07] | -5.54 | [-6.76, -4.35] |
| InfoNCE | -4.37 | [-5.20, -3.43] | -1.50 | [-2.45, -0.53] |
| MSE + SIGReg | +1.87 | [0.88, 2.76] | -2.45 | [-3.50, -1.43] |

For centered L9 CLS, SIGReg improves on the starting checkpoint by 3.31 pp [2.10, 4.52]. For all five trained conditions, the L9 mean-pooled macro-F1 differences relative to the starting checkpoint have intervals above zero under both protocols. All four auxiliary-objective conditions have lower L9 mean-pooling scores than MLM alone under both protocols, with intervals below zero.

## Protocol and provenance

Five conditions each completed 100 training updates with seed 17 and the same recorded calibration, training identity and batch/seed schedule. Three overflow retries occurred in MLM-only; the other conditions recorded none. Training geometry is computed from archived validation records at updates 0, 25, 50 and 100. Retrieval averages both directions over five separate 128-pair OPUS-100 pools. Effective rank and paired cosine are CLS measurements, including when joined to mean-pooled MASSIVE probe rows. Validation MLM loss is computed as total masked-token negative log likelihood divided by total masked tokens, not an unweighted mean of language-pair losses. Ali's training summary uses the unweighted mean; the consolidated table uses masked-token weighting for all five conditions.

Frozen L9/L12 CLS and attention-mask mean representations are evaluated using English training (11,514 examples) and development (2,033 examples). Each test language contains 2,974 aligned examples. Raw features are L2-normalized; centered features subtract the English training mean before L2 normalization. Logistic regression uses L-BFGS, max_iter=3000, tol=1e-4, random_state=42, C in {0.1, 1, 10, 100, 1000}, selected by English development macro-F1 among converged candidates, with ties favoring smaller C. All 240 candidate records report convergence; 19 of 48 probes selected the upper C boundary.

Both evaluation archives record the same dataset hash, starting XLM-R revision and classifier settings. Their `split_audit.csv` files agree on counts and ID hashes, and all saved test IDs and labels match exactly. The `feature_identity.split_hashes` values differ. The recovered primary notebooks hash the full aligned split CSV, including IDs, intent and scenario labels, and utterances in the four languages. Ali's recorded hashes match the ordered ID-only hashes in the split audit for all three splits. Ali confirmed that he populated the complementary `split_hashes` from the `id_sha256` column of `split_audit.csv`, which hashes newline-joined IDs rather than the full table. The discrepancy in the recorded hashes therefore reflects different hash conventions. Feature checksums are recorded only in the primary archive. The Python patch versions are 3.13.18 (primary) and 3.13.16 (Ali). The exported test IDs and labels support paired test-set comparisons, but the complementary full-CSV hashes and train/dev feature identity have not been independently verified. The archives contain neither model weights nor feature arrays. This study covers one training seed and one downstream dataset.

## Files and verification

The [reproducibility directory](reproducibility/README.md) contains the calibration records and shared training notebook. The [MASSIVE evaluation notebooks](reproducibility/massive_evaluation/README.md) document the primary feature extraction and classifier workflow. The original complementary notebooks have not been recovered.

The four input ZIPs retain the original exported bytes. `training_geometry.csv`, `training_validation_pairs.csv`, `training_updates.csv`, `gradient_ratios.csv` and `gradient_summary.csv` contain recomputed training summaries. `paired_geometry_massive.csv`, `language_scores.csv`, `prediction_diagnostics.csv` and `paired_bootstrap_contrasts.csv` contain downstream results and paired comparisons. `verification_log.txt` records the execution and input SHA-256 values.

Run `python verify_results.py` with NumPy, pandas, SciPy and scikit-learn installed. The verifier compares recomputed values with existing derived tables; missing tables are generated. The verifier checks archive integrity, recorded encoder identity, training histories and calibration, all 571,008 saved test predictions, 192 language-level scores, 48 zero-shot summaries and 80 paired comparisons. Verification does not rerun training, regenerate embeddings, refit classifiers or independently recompute development scores.
