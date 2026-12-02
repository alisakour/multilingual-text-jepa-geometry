# Multi-seed SIGReg training replication

This study extends the continued-training pilot in [`sigreg_training_analysis`](../sigreg_training_analysis/) to three training seeds under a common FP16 overflow-recovery policy. The main comparison uses seeds 17, 29 and 20261130. The earlier pilot is retained as a reference, not counted as an additional seed.

## Setup

All runs start from the released epoch-4 checkpoint (`maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg`, revision `b2848e5015557beb65746e3ddc5106b62730f411`) with fresh AdamW optimizer states. The reference objective implementation is pinned to [BERT-JEPA](https://github.com/MarcelMatsal/bert-jepa/tree/53b8d3fa185d26364a8e79da14436164714d96f1). The four conditions are:

| Condition | L12 CLS input to SIGReg | Lambda |
| --- | --- | ---: |
| MLM only | No SIGReg | 0 |
| Unit | Unit-normalized | 0.1 |
| Scaled, magnitude control | Unit-normalized times sqrt(768) | 0.0004 |
| Scaled, same coefficient | Unit-normalized times sqrt(768) | 0.1 |

The 0.0004 coefficient approximates initial gradient-magnitude matching based on earlier fixed-weight diagnostics. It is not an optimized coefficient or a match to optimizer updates throughout training.

Each seed uses 100 batches of 16 OPUS-100 translation pairs, balanced over de-en, en-fr, en-es, en-ja and ar-en. The training sample, batch order, MLM masks, projection directions and dropout seeds vary across seeds and are matched across conditions within each seed. All runs use the same 640 validation pairs (128 per language pair) and fixed validation masks. Training and validation texts are disjoint within each language pair in the sampled data; cross-pair overlap and historical training exposure are unknown.

The learning rate is 2e-5 (constant, no warmup), weight decay 0.01, global gradient clipping threshold 1, maximum sequence length 256, and SIGReg uses 256 projection directions and 17 integration points. Training uses FP16 autocast with FP32 weights and dynamic loss scaling. Non-finite gradients trigger a retry of the same batch at reduced loss scale. MLM and SIGReg backward calls are separate, with SIGReg arithmetic in FP32. Validation is at steps 0, 25, 50 and 100; geometry is measured at L4, L9 and L12.

## Results

All 12 runs completed 100 successful optimizer updates each (1,200 updates, 1,201 attempts). The only overflow occurred at step 24 in the scaled 0.1 condition for seed 20261130. The retry succeeded after the loss scale was reduced from 1024 to 512.

### Final validation metrics

Mean and sample standard deviation across the three seeds at step 100. Retrieval and geometry are for L12; MLM loss is token-weighted across language pairs.

| Condition | Bidirectional R@1 (%) | R@5 (%) | English effective rank | Other-language effective rank | MLM loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLM only | 33.18 ± 0.95 | 39.82 ± 1.32 | 32.39 ± 0.50 | 33.71 ± 2.85 | 2.0336 ± 0.0168 |
| Unit, 0.1 | 34.74 ± 1.88 | 40.47 ± 1.65 | 21.25 ± 0.63 | 19.86 ± 0.69 | 2.0330 ± 0.0166 |
| Scaled, 0.0004 | 33.02 ± 1.58 | 38.57 ± 1.53 | 23.24 ± 0.87 | 21.47 ± 0.80 | 2.0328 ± 0.0166 |
| Scaled, 0.1 | 43.15 ± 8.72 | 52.06 ± 9.89 | 36.78 ± 9.96 | 34.92 ± 12.76 | 2.0545 ± 0.0216 |

| Seed | Unit R@1 (%) | Scaled 0.1 R@1 (%) | Difference (pp) |
| --- | ---: | ---: | ---: |
| 17 | 33.36 | 52.97 | +19.61 |
| 29 | 33.98 | 36.33 | +2.34 |
| 20261130 | 36.88 | 40.16 | +3.28 |

The paired difference is +8.41 ± 9.71 percentage points (mean ± sample SD). Scaling at lambda 0.1 gives higher final R@1 than unit normalization in all three seeds, but the gain varies substantially. Seed 29 ends below the starting checkpoint's R@1 of 37.27%, despite outperforming the other conditions at step 100. Validation MLM loss is higher than in the unit condition for each seed. The approximate magnitude control does not reproduce the same-coefficient retrieval gains.

![Final retrieval across seeds](figures/retrieval_by_seed.png)

![Validation trajectories across seeds](figures/validation_trajectories.png)

Seed 17 has the highest final retrieval and lowest final English L12 effective rank among the three scaled 0.1 runs. The earlier pilot's reduction in English L9 effective rank relative to the unit condition is not reproduced: all three common-policy runs show higher English L9 effective rank for scaled 0.1 than for unit 0.1 at step 100. The observations motivate studying retrieval and geometry separately and testing layer placement directly. They do not establish a causal relationship between effective rank and retrieval.

Retrieval uses cosine scores within each 128-pair language-specific candidate pool, averaged over directions and language pairs. Effective rank is exp(entropy) of normalized singular values of centered CLS embeddings, computed separately for each side within each language pair and averaged across pairs. It is not a pooled cross-language rank. MLM loss counts the repeated layer-wise loss only once. No downstream classifier was evaluated.

## Same-seed reproducibility

For the scaled 0.1 condition, the rerun with seed 20261130 matches the earlier recovery run on recorded model and data hashes, batch plans and validation mask seeds. The logged MLM loss, SIGReg loss, pre-clipping norm and L12 update norm agree through step 30 (including the retry), using relative tolerance 1e-6 and absolute tolerance 1e-7. MLM loss and pre-clipping norm first differ at step 31 under those tolerances. Final R@1 is 40.16% in the rerun versus 42.81% in the earlier recovery run. The cause of the divergence has not been isolated. Matching recorded seeds and input hashes does not establish deterministic execution. The main analysis retains only the common-policy rerun for this seed.

## Files and reproduction

- `notebooks/`: one shared Colab notebook. Its source matches the three executed notebooks apart from the seed setting and trailing empty cells or whitespace. Outputs are cleared.
- `results/seed_*/`: seven original CSV/JSON files per seed, including failed attempts and run metadata.
- `reference/`: three unmodified exports from the earlier recovery run in PR #8, retained for the same-seed comparison.
- `derived/`: seed-level and cross-seed validation tables, language-level metrics, paired retrieval differences and the same-seed trace comparison. R@k values are fractions except for explicitly named percentage-point differences. Standard deviations use ddof=1.
- `figures/`: generated plots.
- `sha256.txt`: checksums for the notebook and archived source exports.

Run from this directory with Python 3:

```sh
python -m pip install numpy pandas matplotlib
python verify_results.py
python plot_results.py
```

The verifier checks hashes, recorded provenance and batch seeds, update counts, overflow recovery, loss and clipping calculations, exported training and validation summaries, and the reference-trace comparison. It does not run the models or independently validate the predictions.

For GPU reproduction, open the notebook in a fresh Colab GPU runtime and set `RUN_SEED` to 17, 29 or 20261130, then run all cells. Repeat in a fresh runtime for each seed. Recorded runs used a Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 and Transformers 4.57.1. Model and dataset revisions are pinned in the notebook. Other dependency versions and GPU execution may vary. Model weights are not included or published.

## Scope and next experiments

These are short continued-training runs from one shared checkpoint on a fixed validation sample, not independent pretraining runs or an untouched test-set evaluation. Three seeds provide descriptive variability estimates, not strong statistical evidence. Seed 20261130 was also used in the earlier exploratory pilot. An L9 versus L12 regularization ablation and downstream evaluation would test whether the observed effects extend beyond final-layer retrieval. A normalization-by-layer factorial would estimate their interaction. The current study does not establish long-term stability or historical causation.
