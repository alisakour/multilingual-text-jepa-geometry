# Combined XNLI analysis

The analysis combines the primary, complementary and public baseline archives. It verifies archive integrity, dataset identity, aligned test IDs and labels, and recomputes English and zero-shot macro-F1 and zero-shot accuracy from saved predictions. All 626 configurations passed (12,545,040 prediction records). Geometry columns are retained from the source summaries, not independently recomputed.

The paired contrasts use 1,000 shared test-ID bootstrap resamples (seed 42), with percentile 95% intervals. Contrasts are exploratory and unadjusted for multiple comparisons. Intervals quantify test-item uncertainty conditional on the fitted probes, not training-seed variability. IDs are sorted lexicographically; finite-resample intervals may differ slightly from earlier analyses using another ID order. Observed peaks are descriptive test-set maxima. Two additional LaBSE dense configurations are retained.

Run with Python 3 and numpy, pandas, matplotlib:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_xnli.py PRIMARY.zip COMPLEMENTARY.zip PUBLIC_BASELINES.zip
```

Outputs include all layer summaries, observed peaks, centered mean-pooling comparisons, paired contrasts, SVG plots and archive audit metadata. The source archives are not included in this package.

## Figures

Run `python plot_results.py` to regenerate the grouped SVG and 600 dpi PNG figures from the saved CSVs. Panels separate primary, complementary and public baseline checkpoints, with a shared vertical scale within each figure. The two LaBSE dense configurations remain in the tables and are excluded from encoder-layer profiles because they are not layer sweeps. The centroid-offset figure uses the archived geometry values.

Figures use a 7.2-inch canvas, Times-compatible serif typography (Liberation Serif), restrained colors, and distinct line styles and markers. SVG text is converted to vector paths to preserve appearance across systems. Protocol and pooling are identified by filenames; manuscript captions should supply this context.
