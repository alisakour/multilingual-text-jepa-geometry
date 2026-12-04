# SIGReg layer-placement analysis

This study extends the multi-seed continued-training experiments in [`sigreg_replication_analysis`](../sigreg_replication_analysis/) by comparing SIGReg at transformer layers 9 and 12. The calibration and training results are complete for the reported pilot (seed 17). MASSIVE intent classification results and trained encoder weights are not included.

## Setup

All conditions start from the released epoch-4 SIGReg checkpoint (`maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg`, revision `b2848e5015557beb65746e3ddc5106b62730f411`). The objective is masked language modeling (MLM) plus weighted SIGReg on clean CLS embeddings. There is no explicit translation-view prediction loss. The reference implementation is pinned to [BERT-JEPA](https://github.com/MarcelMatsal/bert-jepa/tree/53b8d3fa185d26364a8e79da14436164714d96f1).

Unit normalization means L2-normalized CLS embeddings. Scaled normalization multiplies these embeddings by sqrt(768) before projection. Each SIGReg estimate uses 256 random unit directions and 17 integration points.

Training uses 100 batches of 16 OPUS-100 translation pairs, balanced across de-en, en-fr, en-es, en-ja and ar-en, with matched sample and batch plans across conditions. The fixed validation sample has 128 pairs per language pair. Train and validation texts are disjoint within each sampled language pair; cross-pair overlap and historical checkpoint exposure are not excluded. The learning rate is 2e-5, weight decay 0.01, maximum sequence length 256 and global clipping threshold 1.0. Each condition uses fresh AdamW state, constant learning rate, FP16 autocast, FP32 weights and dynamic loss scaling.

## Gradient calibration

The initial fixed-weight diagnostic uses 320 fitting pairs and 320 separate check pairs. The robustness study expands the fitting sample to 640 pairs and tests the coefficients on 320 fresh pairs. It also replays four selected diagnostic batches under different dropout seeds and precisions. Calibration samples exclude exact within-pair sentence overlap with the reconstructed replication samples and fixed validation sample. No optimizer updates occur during calibration.

The matching statistic is the mean per-batch ratio of the weighted SIGReg gradient norm to the MLM gradient norm over blocks 1-9, before clipping. For each normalization, L12 at lambda 0.1 is the reference. The selected L9 coefficients are fitted using FP16 measurements from the expanded fitting sample. The median estimator and FP32 fits are sensitivity checks; the fresh check sample is not used to fit the coefficients.

| Normalization | L9 matched lambda | L12 lambda | Fresh FP16 L9/L12 ratio of mean gradient ratios |
| --- | ---: | ---: | ---: |
| Unit | 2.3163630693 | 0.1 | 0.670 |
| Scaled | 1.1602132746 | 0.1 | 0.811 |

The match is approximate, even at the starting checkpoint. Coefficients are fixed throughout training. The calibration does not match gradient directions, clipping factors or AdamW updates.

## Training results

All seven conditions completed 100 successful updates each (700 updates, 703 attempts). Three AMP overflow attempts were retried successfully. All successful updates activated global gradient clipping. Validation is recorded at steps 0, 25, 50 and 100 for L4, L9 and L12.

### Step-100 validation metrics

| Condition | Lambda | L9 R@1 (%) | L12 R@1 (%) | English L9 effective rank | English L12 effective rank | MLM loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLM only | 0 | 47.42 | 30.70 | 78.39 | 31.65 | 2.0137 |
| Unit L9 fixed | 0.1 | 47.42 | 30.78 | 81.24 | 32.54 | 2.0145 |
| Unit L12 fixed | 0.1 | 48.28 | 33.20 | 82.76 | 20.88 | 2.0141 |
| Scaled L9 fixed | 0.1 | 23.05 | 27.27 | 4.94 | 31.19 | 2.0402 |
| Scaled L12 fixed | 0.1 | 49.77 | 24.69 | 83.06 | 39.98 | 2.0230 |
| Unit L9 matched | 2.316363 | 51.88 | 30.23 | 81.92 | 32.09 | 2.0157 |
| Scaled L9 matched | 1.160213 | 14.38 | 27.58 | 8.45 | 41.17 | 2.1049 |

Retrieval uses cosine similarity within each 128-pair language-specific candidate pool, averaged across directions and language pairs. Effective rank is the exponential of the entropy of normalized singular values of centered CLS embeddings, computed separately on each side of each pair and averaged across language pairs. MLM loss is token-weighted, counting each repeated layer-wise loss only once. The starting checkpoint has L9 and L12 R@1 of 42.73% and 37.27%, respectively.

Both scaled L9 conditions exhibit substantially lower L9 effective rank and retrieval than MLM alone. The matched scaled L9 condition has a mean weighted shared-block gradient ratio of 9.762 during training, compared with 1.689 for scaled L12 fixed. Its mean pre-clipping gradient norm is 218.24 versus 57.86, and its validation MLM loss is higher. Initial gradient-ratio matching therefore does not hold throughout training. Layer placement, gradient magnitude and optimizer effects cannot be separated causally from this pilot alone.

## Comparison with the earlier seed-17 replication

The scaled L12 condition with lambda 0.1 reached 52.97% L12 R@1 in the earlier replication and 24.69% in the instrumented ablation, a difference of -28.28 percentage points. Recorded starting weight and train/validation sample hashes match. The new run uses separate gradient instrumentation, including gradient restoration before unscaling and clipping. The cause of the discrepancy has not been isolated. The two runs are reported separately rather than pooled as independent seeds or treated as identical replications.

## Scope

The study is exploratory, uses one training seed and one starting checkpoint, and reuses a previously examined validation sample. The results concern MLM plus SIGReg, not the full LeJEPA objective. A controlled comparison with a translation-view predictive loss would test the effect of adding SIGReg to an explicit cross-lingual alignment objective. No completed downstream intent classification results are available for these conditions. Any retraining for that evaluation should have a separate run identity and pair its geometry metrics with its own saved weights and probe results.

## Files and verification

- `calibration/` and `robustness/`: source notebooks and original result archives.
- `ablation/`: source notebook and original seed-17 training archive.
- `sigreg_replication_seed_17_results.zip`: earlier replication archive for the same-seed comparison.
- `verify_results.py`: CPU-only checks and recomputation of the endpoint summary from archived numerical data.
- `final_metrics.csv` and `verification.json`: generated outputs of the verification script.

Run `python verify_results.py` with NumPy and pandas installed. The script checks the archive integrity, calibration linkage, condition and validation coverage, saved summaries and earlier replication comparison. It does not train a model or reproduce the original forward passes.

The four numerical archives are unchanged. The notebooks preserve the original source with outputs cleared and document the original experimental procedure. They are not a revised recovery workflow. In particular, the optional MASSIVE cell in the ablation notebook should not be used to repeat the interrupted evaluation without first addressing persistent storage and tokenizer compatibility.
