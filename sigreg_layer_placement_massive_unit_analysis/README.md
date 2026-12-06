# SIGReg layer-placement rerun: unit conditions and MASSIVE

Run `seed17_rerun_01`, role `unit`. Downstream follow-up to [PR #11](https://github.com/alisakour/multilingual-text-jepa-geometry/pull/11), covering the MLM-only control and three unit-normalized SIGReg conditions. The three scaled conditions are not included.

## Protocol

Four conditions each completed 100 continued-training updates from the released epoch-4 SIGReg checkpoint. The recorded starting weight, samples, batch plan, calibration and training settings match the original PR #11 archive. Each of the 400 successful updates matches the corresponding original language pair, mask seed, projection seed, dropout seed and masked-token count. The four final encoder hashes differ from the original run; results below pair geometry and downstream scores from the new encoders, not the old encoders.

MASSIVE v1.1 probes use frozen L9/L12 CLS and mean embeddings, English training and development examples (11,514 and 2,033), and 2,974 aligned test examples in each of English, Arabic, Chinese and French. Logistic regression uses L-BFGS, max_iter=3000, tol=1e-4, random_state=42, and C in {0.1, 1, 10, 100, 1000}. C is selected by English dev macro-F1 among converged candidates, with ties favoring smaller C. Test macro-F1 averages over the labels present in the ground truth. Zero-shot scores average Arabic, Chinese and French equally. Raw means L2 normalization without centering; centered means subtracting the English training mean before L2 normalization. These probe transformations are distinct from SIGReg training normalization.

## L12 CLS results

| Condition | R@1 (%) | English effective rank | Raw macro-F1 (%) | Centered macro-F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Starting checkpoint | 37.27 | 35.06 | 54.77 | 57.45 |
| MLM only | 32.03 | 32.33 | 52.13 | 45.91 |
| Unit L9 fixed | 31.95 | 32.47 | 51.77 | 42.24 |
| Unit L12 fixed | 32.73 | 20.99 | 52.86 | 50.11 |
| Unit L9 matched | 30.39 | 31.74 | 52.70 | 53.74 |

R@1 is bidirectional retrieval averaged over five separate 128-pair OPUS-100 validation pools. Effective rank uses centered CLS singular values. MASSIVE scores use a different dataset and language set. The geometry columns in the joined CSV refer to CLS even for rows with mean-pooled downstream probes.

The unit L9 matched condition exceeds MLM-only centered L12 CLS macro-F1 by 7.83 percentage points despite lower L12 retrieval (30.39% vs. 32.03%). The corresponding raw macro-F1 difference is 0.57 points. Unit L12 fixed has substantially lower English L12 effective rank than MLM only but higher centered L12 macro-F1. These observations do not establish a causal relationship between rank and transfer. All four retrained models score below the starting checkpoint on L12 CLS macro-F1 under both protocols.

### Paired L12 CLS contrasts against MLM only

| Condition | Raw macro-F1 difference (pp) | Centered macro-F1 difference (pp) | Centered accuracy difference (pp) | Accuracy 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| Unit L9 fixed | -0.35 | -3.68 | -3.44 | [-4.03, -2.86] |
| Unit L12 fixed | +0.73 | +4.20 | +4.72 | [3.93, 5.49] |
| Unit L9 matched | +0.57 | +7.83 | +8.51 | [7.63, 9.40] |

Accuracy intervals use 10,000 paired bootstrap resamples of the 2,974 test utterance IDs (seed 42), with all three non-English translations of each ID kept together. These exploratory percentile intervals are unadjusted for multiple comparisons and quantify test-item sampling uncertainty, not training-seed variability. Macro-F1 differences are point estimates.

Across the four conditions, final L9/L12 retrieval differs from PR #11 by at most 2.03 percentage points. Validation MLM loss is 2.0138 to 2.0144. All 400 updates succeeded without overflow retries and activated gradient clipping.

## Verification

Run `python verify_results.py` with NumPy, pandas and scikit-learn installed. The script checks archive integrity, recorded model identities, original PR #11 metadata, complete update and validation coverage, geometry summaries, saved dev-score selection, and scores recomputed from 475,840 predictions. It writes `paired_geometry_massive.csv`, `l12_cls_contrasts.csv` and `verification.json`. The archive also contains `verification_log.txt` from a local execution. Geometry, accuracy and macro-F1 are expressed as specified in the table headers; the downstream score columns in both CSVs use percentage units.

The three input archives are unchanged (the PR #11 reference archive is renamed). Neither model weights nor feature arrays are included. Hash agreement establishes recorded identity, not independent verification of the remote model files. The saved development scores are checked for selection consistency, not independently recalculated from development predictions. The recorded length audit reports no examples exceeding the 128-token limit; tokenization is not rerun by the verifier. All 200 candidate fits report convergence; 24 of 40 configurations select the upper C boundary. The reruns share one seed, one starting checkpoint and previously examined validation data. Scaled conditions and across-seed comparisons remain outstanding. No new predictive-objective results are included.
