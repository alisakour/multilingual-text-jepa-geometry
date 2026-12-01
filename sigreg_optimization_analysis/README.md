# SIGReg optimization diagnostics

This analysis extends `sigreg_objective_analysis/` from gradients with respect to detached CLS embeddings to gradients with respect to transformer parameters. It compares two versions of the pooled SIGReg objective: unit-normalized CLS embeddings and the same embeddings rescaled by sqrt(768). The experiments measure gradients at fixed model weights.

## Protocol

The experiments follow the single-process Epps-Pulley calculation and dual-objective structure in the [public BERT-JEPA source at revision 53b8d3f](https://github.com/MarcelMatsal/bert-jepa/tree/53b8d3fa185d26364a8e79da14436164714d96f1). The reference alignment coefficient is 0.1. SIGReg uses clean L12 CLS embeddings, 256 unit projection directions, 17 integration points and t_max=3. The MLM objective uses monolingual masked inputs with a 15% masking probability and the 80/10/10 replacement scheme. The two SIGReg conditions use the same clean forward graph within each batch.

| Diagnostic | Models | Data | Parameters | Dropout |
| --- | --- | --- | --- | --- |
| Pilot | SIGReg epoch 4 | 40 test pairs; 4 pairs/batch | Blocks 4, 9, 12 | Off |
| Balance | SIGReg epoch 4 | 160 train pairs; 16 pairs/batch | All 12 blocks | Off/on |
| Direction | XLM-R, SIGReg epochs 4 and 10 | Same 160 train pairs and batches as balance | All 12 blocks | Off/on |

All stages use five OPUS-100 language pairs (de-en, en-fr, en-es, en-ja, ar-en), with two batches per pair. The pilot uses held-out test pairs only for the fixed-weight diagnostic; the subsequent experiments use training pairs. The training sample is drawn from the first 4,096 unique eligible pairs encountered in sorted training shards for each language pair. The sampling frame is bounded rather than representative of the full corpus. Mask, projection and dropout seeds are recorded in the expanded experiments. The direction run verifies tokenizer agreement on the sampled inputs and checks the two SIGReg weight digests. Gradients are computed in float32 with float64 reductions. Block 0 in the expanded exports denotes the aggregate of the 12 blocks, excluding embedding-layer and MLM-head parameters.

## Results

### Gradient magnitude and balance

The initial pilot finds mean rescaled-to-unit gradient norm ratios of 455.82, 463.23 and 522.43 at blocks 4, 9 and 12. The expanded epoch-4 run retains the magnitude difference at the public configuration's batch size, including when dropout is enabled. The direction run reproduces the four epoch-4 aggregate balance means from the preceding run to numerical precision; these repeated measurements are not independent evidence.

For epoch 4 with dropout enabled, the mean within-batch rescaled-to-unit gradient norm ratio across all blocks is 277.98 (326.81 with dropout disabled). At coefficient 0.1 the mean weighted SIGReg/MLM norm ratio changes from 0.01994 to 5.08766. At coefficients 0.001 and 0.01, the rescaled ratios are 0.05088 and 0.50877, respectively. These are exact scalar extrapolations of the measured gradients at fixed weights, not separate training runs.

### Direction and coefficient sensitivity

Aggregate transformer-block statistics, averaged over ten training-split batches per model with dropout enabled:

| Model | Rescaled/unit norm ratio | Unit vs. rescaled cosine | Relative scalar-fit residual | Unit/MLM at 0.1 | Rescaled/MLM at 0.1 | Magnitude-matching coefficient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-R | 432.18 | 0.9695 | 0.1949 | 0.00298 | 0.95610 | 0.000311 |
| SIGReg epoch 4 | 277.98 | 0.9520 | 0.2880 | 0.01994 | 5.08766 | 0.000392 |
| SIGReg epoch 10 | 214.63 | 0.8998 | 0.3935 | 0.01853 | 3.91373 | 0.000473 |

The gradient ratio is a mean of within-batch ratios, not a ratio of mean norms. The relative scalar-fit residual is the norm of the difference between the rescaled gradient and the best nonnegative scalar multiple of the unit-normalized gradient, divided by the rescaled gradient norm. For nonzero gradients with cosine c, it equals sqrt(1 - max(0,c)^2). The reported residuals are means of batch-level residuals, not residuals calculated from the mean cosines.

The original and rescaled gradients are largely aligned, but a scalar adjustment cannot fully reproduce the rescaled local gradient in these batches. With dropout disabled, the mean aggregate cosines are 0.9884, 0.9913 and 0.9898 for XLM-R, epoch 4 and epoch 10. All 780 matched block-level and aggregate comparisons in the direction run have larger gradient norms after rescaling. The aggregate rows are summaries of the same block gradients, not additional independent batches.

The magnitude-matching coefficient is defined as 0.1 times the mean original SIGReg/MLM norm ratio divided by the mean rescaled ratio at coefficient 0.1. A fixed coefficient of 0.0004 gives mean rescaled ratios of 0.00382, 0.02035 and 0.01565, respectively. The coefficient varies with checkpoint and dropout setting. Fitting it on batch 0 of each language pair and applying it to batch 1 also yields imperfect matching. It is an approximate control for a future experiment, not an optimal coefficient.

![Gradient balance and direction across checkpoints](figures/gradient_summary.png)

## Reproduction

Run the three notebooks individually in a Colab GPU runtime. Each installs its dependencies, loads pinned model and dataset revisions and exports a ZIP of measurements. Use a fresh runtime for each notebook and retain its environment metadata. The exported results from the original runs are preserved under `results/pilot/`, `results/balance/` and `results/direction/`. Notebook code and Markdown are unchanged from the executed versions; bulky cell outputs and execution metadata are omitted. Keep the original executed notebooks separately if the full logs are needed. The recorded runs used a Tesla T4, PyTorch 2.14.1+cu130 and Transformers 4.57.1.

To verify the archived statistics without inference, run from this directory:

```sh
python -m pip install numpy pandas
python verify_results.py
```

The verifier checks record counts, duplicate keys, finite measurements, norm ratios, aggregate reconstruction, cosine and scalar-fit calculations, coefficient summaries, calibration checks, repeated epoch-4 balance means, recorded sample and weight metadata, and the result file hashes. It checks the recorded weight digests, not the model weight files themselves, and does not rerun GPU backpropagation. To regenerate the summary figure, install matplotlib and run `python plot_results.py`.

## Scope and limitations

This analysis measures local gradients at fixed model weights before clipping or optimizer preconditioning. It does not establish the historical normalization setting, reproduce the optimizer state or determine whether rescaling improves training, alignment or downstream utility. The sample is small, with one dropout seed per batch; the batches and layers are not independent training replicates. Epoch labels follow the team's checkpoint provenance. The three checkpoints are distinct model states and should not be treated as a controlled training trajectory. See [proposed training pilot](training_pilot.md) for a possible next experiment, subject to team agreement.
