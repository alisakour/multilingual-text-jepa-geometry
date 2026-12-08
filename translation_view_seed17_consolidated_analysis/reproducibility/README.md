# Seed-17 training reproducibility

Calibration records and training notebook for the five-condition translation-view study in PR #13.

## Calibration

The calibration uses the pinned XLM-R base checkpoint and OPUS-100 revision recorded in `calibration_experiment.json`. Auxiliary-to-MLM gradient norm ratios were measured over encoder blocks 1-9 before clipping. Each coefficient was fitted on 20 batches to a mean weighted ratio of 0.1 and evaluated on 10 separate checking batches. The fitted coefficients were retained for all five training conditions.

`calibration_batch_ratios.csv` and `calibration_summary.csv` are unchanged exports from the original calibration archive. The original `experiment.json` is included as `calibration_experiment.json`. The original offline verifier reproduced both CSVs exactly.

## Training notebook

`translation_view_objective_training.ipynb` is a distribution copy of the shared training notebook. It retains the training modules and calibration bytes but reads the sample manifest from Drive rather than embedding OPUS-100 text.

1. Extract `samples.json` from the privately retained `translation_view_calibration_analysis.zip`.
2. Place the original file at `/content/drive/MyDrive/translation_view_objective/xlmr_base_seed17_training/samples.json`. If using a different `RUN_ID`, place it in the corresponding run directory.
3. Open the notebook in Colab and run the preflight phase. Follow the notebook instructions for smoke testing and selecting training conditions. The sample and calibration hashes must match; no recalibration is required.

The original calibration archive and shared notebook are retained privately. The exact sample manifest is not distributed in this directory. To rerun the original calibration-record checks, extract the private calibration archive and execute `python verify_calibration.py` there.

The distribution copy passed notebook-format and Python syntax checks. Its manifest-loading cell was tested with the original, missing and modified sample files. The training implementation is unchanged, but the full Colab preflight, GPU smoke test and training were not rerun for this copy.

## Original SHA-256 values

| File | SHA-256 |
| --- | --- |
| Shared training notebook | `7263b33cdf073ced2bdefaa43938f441047fb09a43fa310f5d2ffec489c82ab2` |
| Calibration archive | `797530841220dc53ebe57e7c0de65b7bd21c6628fc7589d30e0339bf4f3a8868` |
| Calibration manifest | `aa245fe8f7d6f0b307a5c48ae14ce3fbaafe75b103eff6f3c667153456b43dc3` |
| Sample manifest | `17e57f59239309925c711f5b0536d327dc5faa81db86ceed6e138629f49150a5` |

The [MASSIVE evaluation notebooks](massive_evaluation/README.md) cover feature extraction and CPU probes. The parent analysis directory contains the archived downstream results and numerical verifier.
