# Translation-view objectives: all-layer MASSIVE evaluation

Run `xlmr_base_seed17_training`; evaluation `massive_seed17_all_layers`. This analysis extends the L9/L12 evaluation in PR #13 to layers 1-12 using the same six saved encoders. No new encoder training was performed. The primary archive covers the starting XLM-R base checkpoint, MLM and MLM + MSE + SIGReg; the complementary archive covers MLM + MSE, MLM + SIGReg and MLM + InfoNCE.

## Evaluation

English-trained logistic regression probes use CLS or attention-mask mean pooling, followed by L2 normalization with or without prior subtraction of the English training mean. The regularization parameter is selected by English development macro-F1 from C = 0.1, 1, 10, 100, 1000 (converged candidates, ties favor smaller C). Test macro-F1 uses the fixed 59 test intents, with undefined scores set to zero. Zero-shot scores equally average Arabic, Chinese and French. Each language has 2,974 aligned test examples. Geometry uses test intent labels descriptively; those labels are not used to fit the probes.

## Layer-wise results

Centered mean pooling, zero-shot macro-F1 (%). Peaks are observed test-set maxima, not independently selected optimal layers.

| Condition | Peak layer | Peak F1 | L9 | L10 | L12 |
| --- | --- | ---: | ---: | ---: | ---: |
| XLM-R base | L10 | 42.95 | 37.13 | 42.95 | 37.64 |
| MLM | L7 | 41.75 | 41.39 | 35.92 | 31.64 |
| MLM + MSE | L7 | 41.47 | 40.13 | 36.78 | 31.86 |
| MLM + SIGReg | L6 | 41.42 | 39.36 | 38.56 | 28.70 |
| MLM + InfoNCE | L6 | 40.88 | 40.07 | 36.90 | 31.16 |
| MLM + MSE + SIGReg | L6 | 41.53 | 39.87 | 36.90 | 30.91 |

![Zero-shot macro-F1 by layer](figures/zero_shot_by_layer.png)

All five trained conditions peak at L6 or L7 under centered mean pooling, while the starting checkpoint peaks at L10. All five outperform the starting checkpoint at L9, but underperform it at L10 despite higher English macro-F1 at L10. The MLM-only condition also exhibits this pattern, so it is not specific to the auxiliary objectives.

![English and zero-shot performance](figures/english_and_transfer.png)

### Paired contrasts

Differences in percentage points with exploratory 95% percentile intervals. The L10-L9 contrast subtracts the starting checkpoint's layer difference from that of the trained condition.

| Condition | L9 vs base | L10 vs base | L10-L9 change relative to base |
| --- | ---: | ---: | ---: |
| MLM | +4.26 [+3.13, +5.29] | -7.03 [-8.34, -5.77] | -11.29 [-12.74, -9.83] |
| MLM + MSE | +3.01 [+1.93, +4.05] | -6.17 [-7.39, -5.00] | -9.18 [-10.64, -7.78] |
| MLM + SIGReg | +2.24 [+1.03, +3.30] | -4.39 [-5.70, -3.23] | -6.63 [-7.97, -5.26] |
| MLM + InfoNCE | +2.94 [+1.75, +3.99] | -6.05 [-7.26, -4.89] | -8.99 [-10.33, -7.58] |
| MLM + MSE + SIGReg | +2.74 [+1.58, +3.78] | -6.05 [-7.15, -4.90] | -8.79 [-10.12, -7.42] |

The analysis uses 2,000 paired bootstrap resamples (seed 42) of the 2,974 test IDs. The same resample is used across languages, models and layers. The 62 contrasts focus on centered mean pooling at L6, L7, L9, L10 and L12; they were chosen after inspecting results and are not adjusted for multiple comparisons. All four auxiliary conditions have L6-vs-MLM intervals that include zero; at L9 all four fall below MLM. The intervals quantify test-item sampling uncertainty conditional on the saved encoders and fitted classifiers, not training-seed or fitting uncertainty.

## Intent geometry

![Intent margin and transfer](figures/geometry_and_transfer.png)

At L8 under centered CLS, MLM + MSE + SIGReg has an intent margin of 0.08608 versus 0.02509 for MLM, but its zero-shot macro-F1 is 29.34 versus 29.84. At L10 under centered mean pooling, each trained condition has a greater cross-lingual intent margin than the starting checkpoint, but lower centroid margin and larger centroid displacement, alongside lower zero-shot macro-F1. The archived geometry measures are related but not interchangeable. These descriptive observations do not establish a causal mechanism. `geometry_correlations.csv` reports within-condition Spearman correlations across dependent layers; no significance tests are attached.

## Provenance and reproduction

- Both all-layer archives record matching dataset and split hashes, tokenizer and extraction settings, probe settings, and software versions. Encoder hashes for the evaluated conditions match the earlier archives.
- Primary: all 285,504 overlapping L9/L12 predictions match the earlier archive. Complementary: 276,234 of 285,504 match (96.75%). The largest zero-shot macro-F1 changes are -2.77 pp for MSE and +1.61 pp for InfoNCE under raw L12 CLS. Selected C values match for all overlapping probes.
- The earlier complementary archive uses ID-only split hashes; the new archives record full aligned CSV hashes. Split-audit tables and aligned test IDs and labels match. The earlier complementary runtime records Python 3.13.16; the new archives record 3.13.18. The precise cause of prediction differences has not been isolated. Matching recorded settings do not establish bitwise identical execution.
- All-layer results are the source of truth for this analysis; the previous results are retained unchanged for the overlap audit.
- Verified 3,426,048 test predictions, 1,152 language scores, 288 zero-shot summaries, 1,440 candidate records, 2,016 language/comparison geometry records and 288 geometry summaries. All 1,440 candidates converged; 158 of 288 selected probes use C=1000, the upper boundary of the tested grid.

The analysis script checks archive SHA-256 hashes against the supplied manifest, archived numerical results, candidate selection, recorded provenance, and geometry arithmetic and aggregation. Encoder inference, classifier fitting, independent development-score calculation and geometry reconstruction from features are outside its scope. Feature arrays and model weights are not distributed. Results are from one training seed. The earlier-layer training experiment is not part of this analysis.

## Files and verification

- `archives/`: two original all-layer results ZIPs and two prior evaluation ZIPs used in the reproduction audit.
- `reproducibility/`: shared extraction and CPU notebooks, with execution instructions.
- `layer_summary.csv`: English and zero-shot performance, geometry, and differences relative to base and MLM across all 288 configurations.
- `scores.csv`, `dev_tuning.csv`, `geometry_by_language.csv`: consolidated source tables.
- `observed_test_peaks.csv`, `l9_l12_reproduction.csv`, `paired_bootstrap_contrasts.csv`, `geometry_correlations.csv`: derived comparisons.
- `figures/`: PNG and editable SVG versions of the three figures.
- `archive_sha256.json`, `verification_log.txt`: original archive hashes and verification output.

To verify the archives and regenerate the tables and figures locally, use Python 3.13 with the package versions in `requirements.txt` and run:

```bash
python -m pip install -r requirements.txt
python analyze_results.py
```

No GPU or access to the original feature arrays is needed for this archive-level analysis.
