# Controlled SIGReg training ablations

This directory follows the fixed-weight SIGReg objective and gradient diagnostics with a small continued-training study. We test whether changing the projection scale affects optimization and validation metrics over 100 updates.

## Setup

All conditions start from the released epoch-4 checkpoint (`maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg`, revision `b2848e5015557beb65746e3ddc5106b62730f411`) with fresh AdamW states. The reference implementation is [BERT-JEPA](https://github.com/MarcelMatsal/bert-jepa/tree/53b8d3fa185d26364a8e79da14436164714d96f1). Historical training code and settings for the released checkpoint have not been independently established.

The four conditions use MLM alone, unit-normalized L12 CLS embeddings with lambda 0.1, normalized embeddings multiplied by sqrt(768) with lambda 0.0004, and the same rescaling with lambda 0.1. The 0.0004 coefficient is an approximate fixed-weight gradient-magnitude control, not an optimized coefficient. The pilot uses 100 batches of 16 OPUS-100 pairs (1,600 total), balanced over de-en, en-fr, en-es, en-ja and ar-en. Validation uses 128 pairs per language pair from the validation split (640 total), with matched examples and masks across conditions. Sampling is bounded and recorded in the metadata. Training and validation text are disjoint within each language pair in this pilot; overlap across pairs and exposure during the released checkpoint's historical training are unknown. The validation results are not an independent test-set evaluation.

All training uses a constant learning rate of 2e-5 without warmup, weight decay 0.01, global clipping threshold 1, maximum sequence length 256, 256 random projection directions and 17 Epps-Pulley integration points (t_max = 3). The implementation computes MLM logits only at masked positions and uses separate backward calls for MLM and SIGReg, with SIGReg arithmetic in FP32. FP16 autocast with FP32 weights is used except for the explicit FP32 diagnostic. The recovered condition retries the same batch with a reduced loss scale when non-finite gradients occur. No model weights are included.

## Results

### Feasibility and optimization

All four five-step smoke tests completed on a Tesla T4, using about 5.68 GiB peak allocated memory. The rescaled 0.1 condition had a mean combined pre-clipping gradient norm of 143.81 versus 25.70 for unit normalization, but the mean L12 update norms were 0.035036 and 0.034327. This is consistent with clipping and AdamW moderating gradient magnitude differences; the contributions of those mechanisms have not been separated. First-step update directions also differ in the longer pilot, particularly for rescaled 0.1. The directional metric has a small numerical error (the MLM self-comparison is below 1), so precise cosine differences should be recalculated with higher-precision accumulation before publication.

### Numerical recovery

The initial rescaled 0.1 pilot stopped at attempted step 24 after 23 successful updates. The 30-step diagnostic reproduced the FP16 overflow at step 24, with finite forward losses and two non-finite gradient elements. Reducing the loss scale from 1024 to 512 and replaying the batch recovered finite gradients. FP32 also completed 30 updates. The subsequent FP16 recovery run reproduced the first 30 batches (31 attempts) and completed 100 updates with one overflow. This supports a loss-scaling overflow explanation for the observed interruption, not a claim of inherent objective instability or guaranteed long-term stability.

### Validation comparison after 100 updates

| Condition | L12 bidirectional R@1 (%) | R@5 (%) | English effective rank | Other-language effective rank | Matched cosine | MLM loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting checkpoint (step 0) | 37.27 | 44.14 | 35.06 | 39.75 | 0.8346 | 2.0822 |
| MLM only | 34.53 | 42.34 | 32.98 | 37.37 | 0.8128 | 2.0419 |
| Unit, 0.1 | 36.25 | 42.03 | 21.09 | 19.73 | 0.3809 | 2.0430 |
| Rescaled, 0.0004 | 37.27 | 42.34 | 24.58 | 22.42 | 0.4360 | 2.0433 |
| Rescaled, 0.1 (recovery) | 42.81 | 48.91 | 48.65 | 46.86 | 0.6469 | 2.0582 |

![Validation trajectories at L12](figures/training_comparison.png)

At the same nominal coefficient, rescaling gives 6.56 percentage points higher R@1 and higher L12 effective rank than the unit condition, with a higher validation MLM loss. It does not improve all metrics or layers: English L9 effective rank is 63.37 in the recovered condition versus 76.86 in the unit condition. Japanese R@1 is slightly lower than the MLM-only control. The magnitude-matched condition does not reproduce the same-coefficient result. These differences motivate independent-seed replication and a layer-placement ablation.

Retrieval uses cosine scores within each 128-pair language-specific candidate pool; R@k is averaged over both directions and then across language pairs. Effective rank is exp(entropy) of normalized singular values of centered CLS embeddings, computed separately for the two sides within each language pair and averaged across pairs. With 128 examples per side, the centered effective rank is bounded above by 127. This is not a pooled cross-language rank. MLM loss is token-weighted across language pairs, counting the repeated layer-wise loss record only once. No downstream classifier was evaluated.

## Files and reproduction

- `notebooks/`: four runnable Colab notebooks, in order: feasibility, controlled training pilot, numerical stability diagnostic, recovery pilot. Outputs are cleared; notebook source matches the executed uploads apart from trailing empty cells/whitespace. The diagnostic and recovery notebooks embed their earlier reference traces.
- `results/`: original CSV and JSON exports from all four experiments, including failed attempts. No raw result file was modified.
- `derived/`: combined validation and language-level comparisons; the failed initial condition is retained in `results/pilot/` but replaced by the completed recovery condition only in the derived comparison.
- `sha256.txt`: checksums for archived results and notebooks.

Run the offline checks and regenerate the tables and figure from this directory (Python 3 with NumPy, pandas and Matplotlib):

```sh
python -m pip install numpy pandas matplotlib
python verify_results.py
python plot_results.py
```

The verifier checks archive hashes, recorded provenance, successful update counts, selected losses and summary calculations, clipping, the first 30-batch replay, and validation aggregation. It does not validate the underlying model outputs independently or execute GPU training. For GPU reproduction, open each notebook in a fresh Colab GPU runtime and run all cells in order. The notebooks use NumPy, pandas, PyArrow, PyTorch, Transformers and huggingface_hub; use an environment with these packages available. The recorded runs used a Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 and Transformers 4.57.1. The model and dataset revisions are pinned in the notebooks; other library versions and GPU kernels may differ. Downloaded inputs and model checkpoints are not bundled. The results are local exports; no model weights are published by the notebooks.

## Limitations and next experiments

One seed, one starting checkpoint, a short update budget, and a bounded validation sample limit generalization. The recovered run uses a retry policy from initialization, first exercised at step 24; the other conditions did not report overflow. Replication under a common recovery policy is the next priority, followed by an L9 versus L12 comparison with objective settings controlled and downstream evaluation (e.g. MASSIVE). A normalization-by-layer factorial would estimate their interaction. The pilot does not establish historical causation, statistical significance, or stability over full-scale training.
