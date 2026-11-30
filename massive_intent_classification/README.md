# MASSIVE intent classification

Frozen linear probes compare the InfoNCE and SIGReg epoch-4 checkpoints (nominal alignment coefficient 0.1), XLM-R base and multilingual E5 base. The experiment examines whether layer-wise changes in effective rank and neighborhood alignment accompany changes in intent classification.

## Protocol

MASSIVE v1.1 provides 11,514 training, 2,033 development and 2,974 test utterance IDs. There are 60 intent labels in training and 59 in development and test. For each encoder, layer and pooling method, an L2-regularized logistic regression classifier is fitted on English training embeddings. The regularization parameter C is selected from {0.1, 1, 10, 100, 1000} by English development macro-F1 among converged candidates, with ties resolved in favor of smaller C. Evaluation uses held-out English, Arabic, Chinese and French utterances. Macro-F1 is averaged over the ground-truth labels present in each evaluation split. Zero-shot summaries weight Arabic, Chinese and French equally.

Both CLS and attention-masked mean pooling are evaluated at layers 9 and 12. The `raw` protocol uses L2 normalization without centering. The `centered` protocol subtracts the English training feature mean before L2 normalization, using the same mean for development and all test languages. The separate `e5_query` condition uses query-prefixed E5 inputs, final-layer mean pooling and L2 normalization. Neither classifier fitting nor selection uses target-language labels.

## Results

Mean zero-shot accuracy (%) across Arabic, Chinese and French:

**L2 normalization without centering**

| Encoder | CLS L9 | CLS L12 | Mean L9 | Mean L12 |
| --- | ---: | ---: | ---: | ---: |
| InfoNCE E4 | 17.07 | 62.40 | 56.60 | 58.82 |
| SIGReg E4 | 21.21 | 65.06 | 54.88 | 60.01 |
| XLM-R base | 7.03 | 54.03 | 45.37 | 50.38 |
| mE5 base | 23.38 | 69.78 | 67.72 | 68.17 |

**English-training centering followed by L2 normalization**

| Encoder | CLS L9 | CLS L12 | Mean L9 | Mean L12 |
| --- | ---: | ---: | ---: | ---: |
| InfoNCE E4 | 47.00 | 54.75 | 54.76 | 44.83 |
| SIGReg E4 | 48.90 | 65.76 | 54.60 | 53.67 |
| XLM-R base | 39.78 | 51.89 | 44.12 | 48.04 |
| mE5 base | 44.34 | 69.89 | 58.78 | 69.42 |

SIGReg CLS accuracy increases from L9 to L12 by 43.86 percentage points (pp) without centering and 16.86 pp with centering, despite an effective-rank decrease of 170.21 to 200.23 units in the corresponding unprefixed test representations across Arabic, Chinese and French. At L12, SIGReg CLS exceeds InfoNCE CLS by 2.67 pp (95% paired bootstrap interval: 1.84 to 3.50) without centering and 11.01 pp (9.99 to 12.04) with centering. Mean-pooling layer shifts change direction under centering for both JEPA checkpoints. The query-prefixed E5 final-layer mean probe obtains 67.13% accuracy and 62.62% macro-F1.

Paired percentile intervals use 10,000 bootstrap resamples of the 2,974 test IDs (seed 42), keeping the three translations of each ID together. These exploratory, unadjusted intervals quantify test-item sampling variation conditional on the fitted probes and checkpoints, not training-run variability.

## Interpretation and limitations

Reduced effective rank coexists with improved CLS intent classification in the evaluated SIGReg checkpoint. Multilingual E5 provides a sentence-embedding reference; its query-prefixed mean-pooled result is reported separately from the matched unprefixed layer probes. The result is specific to MASSIVE and the evaluated checkpoints; it does not identify a causal effect of rank or the training objective. The JEPA checkpoints match epochs but differ in optimizer steps and effective training batch sizes. Independent training replicates were not evaluated.

Classifier sensitivity remains relevant: 12 of 16 uncentered probes and 4 of 16 centered probes select the upper C boundary. The uncentered XLM-R L9 CLS probe predicts one class. Both preprocessing protocols are reported without selecting one on target-language test performance. LaBSE is not included.

## Files and reproduction

- `results/`: original result files, organized by JEPA and baseline runs, with predictions, per-language scores, tuning trials, model metadata, split and length audits, and geometry reproduction checks.
- `zero_shot_summary.csv`: mean accuracy and macro-F1 across the three non-English languages.
- `paired_accuracy_contrasts.csv`: layer shifts and L12 SIGReg versus InfoNCE contrasts with paired intervals.
- `evaluation/`: original evaluation scripts, requirements and geometry references.
- `analyze_results.py`: verifies predictions against saved scores and regenerates both summary tables without a GPU.

From this directory, run:

```sh
python -m pip install numpy pandas scikit-learn
python analyze_results.py
```

On systems with GNU coreutils, `sha256sum -c result_sha256.txt` verifies the archived result files from this directory. The archived result files are unchanged from the original run outputs. The saved runs contain 392,568 predictions, 132 score records, 165 converged tuning trials and 48 passing geometry reproduction checks. See `evaluation/README.md` for GPU evaluation instructions and source provenance.

## Figures

![CLS accuracy with L2 normalization](figures/cls_accuracy_raw.png)

![CLS accuracy with English-training centering](figures/cls_accuracy_centered.png)

Regenerate both figures with `python plot_results.py` from this directory (requires matplotlib).
