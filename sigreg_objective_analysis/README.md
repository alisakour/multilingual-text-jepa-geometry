# SIGReg objective diagnostics

This analysis examines the scale of the pooled SIGReg objective in the public BERT-JEPA implementation. It complements the checkpoint dynamics and downstream evaluations; it does not change the model or training code.

## Implementation and protocol

At public source revision [`53b8d3f`](https://github.com/MarcelMatsal/bert-jepa/tree/53b8d3fa185d26364a8e79da14436164714d96f1), [SIGReg](https://github.com/MarcelMatsal/bert-jepa/blob/53b8d3fa185d26364a8e79da14436164714d96f1/src/losses/functional/sigreg.py) pools the two sets of CLS embeddings, optionally normalizes them, and passes them to a [random slicing test](https://github.com/MarcelMatsal/bert-jepa/blob/53b8d3fa185d26364a8e79da14436164714d96f1/src/losses/multivariate/slicing.py) using unit directions. The [Epps-Pulley test](https://github.com/MarcelMatsal/bert-jepa/blob/53b8d3fa185d26364a8e79da14436164714d96f1/src/losses/univariate/epps_pulley.py) targets N(0,1). The [public YAML](https://github.com/MarcelMatsal/bert-jepa/blob/53b8d3fa185d26364a8e79da14436164714d96f1/experiments/config_opus100_5lang_sigreg.yaml) enables normalization. For a nonzero unit vector, its projection on an independent uniform random unit direction has second moment 1/d. At d=768, the expected scale is approximately 0.0361. Multiplying normalized embeddings by sqrt(d) restores the expected second moment across directions, but does not guarantee Gaussianity.

The synthetic experiment uses 10 seeds, 32 pooled embeddings and 256 directions. The frozen-checkpoint experiment uses 128 OPUS-100 test pairs for each of de-en, en-fr, en-es, en-ja and ar-en (640 total), with eight disjoint batches per pair. XLM-R and the SIGReg epoch-4 and epoch-10 checkpoints are evaluated at L4, L8, L9 and L12. Inputs and random directions are matched across models and normalization conditions. Each batch contains 32 CLS embeddings. The loss uses 17 integration points, t_max=3 and the single-process Epps-Pulley calculation. The three conditions are raw, unit-normalized, and unit-normalized times sqrt(d). Gradients are taken with respect to detached, pre-normalization CLS embeddings.

## Results

The synthetic experiment reproduces the projection scale mismatch and the invariance of the pooled loss to translation-pair permutations. On Gaussian synthetic inputs, the mean loss changes from 12.8046 under unit normalization to 1.0716 after rescaling. Mean paired gradient ratios are 84.21 for Gaussian and 154.67 for the tested anisotropic inputs.

Frozen representations at L12 (means over 40 batches per model):

| Model | Unit projection SD | Rescaled projection SD | Unit loss | Rescaled loss | Mean paired gradient ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| XLM-R | 0.03622 | 1.00377 | 12.9019 | 33.2779 | 478.58 |
| SIGReg epoch 4 | 0.03624 | 1.00428 | 12.8806 | 26.4684 | 422.21 |
| SIGReg epoch 10 | 0.03624 | 1.00422 | 12.8751 | 25.3102 | 401.18 |

The gradient ratio is the mean of the within-batch rescaled-to-unit L2 gradient norm ratios, not the ratio of the mean gradient norms. All 480 matched batch/layer/model comparisons show larger embedding gradients and larger loss after rescaling. The loss increase on real embeddings contrasts with the synthetic Gaussian case. The effect is not exclusive to SIGReg-trained checkpoints.

The exported geometry table also reports two centered effective-rank definitions. The singular-value definition agrees with the formula in `checkpoint_dynamics/scripts/evaluate_checkpoints.py`; the covariance definition uses squared singular values. Here each matrix pools both languages and comes from OPUS-100, unlike the language-specific mLAMA matrices in checkpoint dynamics. The values are not directly comparable across those protocols. Both SIGReg checkpoints show higher mean pooled singular-value effective rank at L8 and L9 and lower rank at L12 than XLM-R in this sample.

## Reproduction

- `synthetic_diagnostic.ipynb`: run on CPU with PyTorch. Retains the executed synthetic outputs.
- `checkpoint_diagnostic.ipynb`: run all cells in a Colab GPU runtime. It installs the notebook dependencies, pins the dataset and model revisions, checks the sampled row IDs and content hash, and verifies both SIGReg model weight digests against the expected hashes. It writes the five result files to `sigreg_epoch_comparison_results/` in the working directory. Copy those files into `results/` to check a new run. The exported results from the original run are included; the GPU notebook's bulky execution outputs are omitted.
- `results/metadata.json`: records revisions, dataset row IDs, hashes and the execution environment. The epoch labels follow `checkpoint_dynamics/provenance/checkpoint_manifest.csv`.
- `python -m pip install numpy pandas`, then `python verify_results.py`: check row coverage, finite values, reported ratios, projection scaling and recorded hashes without inference. This checks the exported files, not the model weights or dataset contents directly.

The recorded GPU run used a Tesla T4, PyTorch 2.14.1+cu130 and Transformers 4.57.1. Exact floating-point equality across environments is not assumed.

## Limitations

The saved epoch-10 objective metadata identifies SIGReg and an alignment weight of 0.1, but does not establish the historical training normalization setting or code revision. The gradient comparison evaluates an objective on frozen embeddings, not gradients with respect to encoder parameters, relative gradients from MLM, or actual optimizer updates. Projection SD is pooled over directions and samples. Larger gradients or higher loss do not imply better training. Pair permutation invariance concerns the pooled SIGReg term, not the complete training objective. A controlled training ablation is needed to test effects on representation geometry and downstream capabilities.
