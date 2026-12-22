# Primary XNLI all-layer evaluation

This analysis adds an XNLI natural language inference evaluation for three translation-view checkpoints from the same experiment family as PRs #13-#16. It measures downstream classification and representation geometry across encoder layers 1-12. No new encoder training was performed. The saved GPU feature extraction and CPU probe runs completed before this archive-level analysis.

## Evaluation

Three encoders were evaluated: L12 MLM-only (`l12_mlm_only`), L12 MLM + MSE + SIGReg (`l12_mlm_mse_sigreg`), and L9 MLM + MSE + SIGReg (`l9_mlm_mse_sigreg`). Here, L9 and L12 in the checkpoint names refer to the training condition, not to a restriction on evaluated encoder layers.

The frozen-encoder evaluation trained a three-class logistic regression probe on 12,000 balanced English MNLI examples. English XNLI development data (2,490 examples) selected `C` from {0.1, 1, 10, 100, 1000}, preferring smaller `C` on ties among converged candidates. Test sets contain 5,010 aligned examples each for English, Arabic, Chinese and French. The cross-lingual score equally averages macro-F1 across Arabic, Chinese and French. CLS and masked mean pooling were evaluated with raw and English-centered preprocessing. Layer numbers 1-12 were evaluated for every model. Geometry uses test labels descriptively, not to fit probes.

The archive includes 144 probes (3 checkpoints × 12 layers × 2 pooling choices × 2 protocols), 720 converged hyperparameter candidates, 576 language scores, and 2,885,760 saved test predictions. All three model runs completed. The archived tokenizer, dataset revisions, encoder SHA-256 identities, and feature checksums are recorded in `metadata.json`.

## Observed test maxima

Zero-shot macro-F1 in percent. These maxima select layers *after seeing test performance* and are not independently validated model-selection results.

| Protocol | MLM-only (layer, F1) | L12 MLM + MSE + SIGReg (layer, F1) | L9 MLM + MSE + SIGReg (layer, F1) |
| --- | ---: | ---: | ---: |
| Centered CLS | L9, 45.29 | L9, 46.39 | L8, 46.20 |
| Centered mean | L10, 43.75 | L10, 43.17 | L8, 43.45 |
| Raw CLS | L12, 37.55 | L12, 36.98 | L12, 35.27 |
| Raw mean | L9, 45.37 | L4, 43.35 | L10, 44.71 |

## Layer-specific results

Centered mean pooling, cross-lingual macro-F1 (%):

| Layer | MLM-only | L12 MLM + MSE + SIGReg | L9 MLM + MSE + SIGReg |
| --- | ---: | ---: | ---: |
| 6 | 41.01 | 41.84 | 41.81 |
| 7 | 43.66 | 32.81 | 33.57 |
| 9 | 42.36 | 42.50 | 42.90 |
| 10 | 43.75 | 43.17 | 42.63 |
| 12 | 40.49 | 36.52 | 35.39 |

At layer 7, both regularized checkpoints trail the MLM-only control by approximately ten percentage points; at layer 12 they also perform worse. At some intermediate layers they are comparable. These observations show why a single layer or pooling protocol is insufficient to characterize cross-lingual transfer. They do not establish that representation collapse or any particular geometry measure causes the performance differences.

### Exploratory paired bootstrap

Test-item-level 95% percentile intervals, 1,000 paired resamples with seed 42. Each resample draws 5,010 aligned XNLI IDs and uses the *same sampled IDs* in Arabic, Chinese and French for both checkpoints. The statistic is the equal-language mean of three-class macro-F1 differences, in percentage points.

| Comparison vs MLM-only | Difference | 95% percentile interval |
| --- | ---: | ---: |
| L7, L12 MLM + MSE + SIGReg | -10.85 | [-11.60, -10.09] |
| L7, L9 MLM + MSE + SIGReg | -10.09 | [-10.85, -9.31] |
| L12, L12 MLM + MSE + SIGReg | -3.97 | [-4.72, -3.25] |
| L12, L9 MLM + MSE + SIGReg | -5.10 | [-5.78, -4.31] |

These four contrasts were chosen after inspecting the results. Intervals are unadjusted for multiple comparisons and condition on the saved checkpoints and fitted probes. They do not account for variability across training seeds. Additional contrasts should be prespecified before using them for confirmatory claims.

## Reproducibility

`archives/xnli_all_layers_primary_results.zip` is the original export, retained unchanged except for its local filename. Its SHA-256 is recorded in `archive_sha256.json`. The archive contains conditions, split and model provenance, predictions, selected hyperparameters, per-language scores, zero-shot summaries, and geometry tables. The 7.11 GiB extracted feature arrays and model weights are **not** included in Git.

The two notebooks in `reproducibility/` are the original distributed notebooks from `xnli_evaluation_v2_bundle.zip` (not the locally executed, one-cell conversion). The original extraction notebook requires the appropriate extraction configuration and access to the checkpoint locations; the CPU notebook requires the saved feature files. Refer to their configuration cells. The archived predictions and metadata are sufficient for the offline checks here, without access to the checkpoints, features, or a GPU.

With Python and the packages in `requirements.txt`, run:

```bash
python -m pip install -r requirements.txt
python analyze_results.py archives/xnli_all_layers_primary_results.zip
```

The script checks the archive checksum and saved row/key counts, compares split hashes with the metadata, recomputes all 576 accuracy/macro-F1 records from the individual predictions, checks equal-language zero-shot aggregation, checks selected C against the development-score grid, and regenerates the peak table, four exploratory bootstrap contrasts, and four SVG figures.

## Interpretation and limitations

These results extend the MASSIVE intent-classification evidence from PRs #14 and #16 to XNLI natural language inference. The same classification and geometry claims should not be transferred across tasks without qualification. One checkpoint per condition was evaluated. The strong protocol and layer dependence is descriptive; no mechanistic claim about effective rank or centroid displacement is established by this evaluation alone. Twenty-nine selected probes chose `C=1000`, the top end of the search grid. The bootstrap intervals quantify example-sampling uncertainty only.
