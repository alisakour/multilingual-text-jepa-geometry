# Effective rank under mLAMA template assignments

## Design

This analysis extends the [mLAMA template controls](../README.md) to effective rank. It uses the same 858 facts from P530 (447), P190 (270) and P47 (141), with English, Arabic, Chinese and French templates. The InfoNCE and SIGReg checkpoints both have a nominal alignment coefficient of 0.1 at epoch 4. Representations are evaluated at layers 9 and 12 using CLS and attention-masked mean pooling.

Effective rank is exp(-sum(p log p)), where p denotes the normalized singular values of the centered representation matrix for each language. Singular values are computed in float64. Neighborhood overlap measures the percentage of shared indices in the top-10 neighbor lists of each non-English language and English after centering and L2 normalization, excluding self-neighbors.

Fixed-template results average alternatives A and B. Mixed-template results average each assignment and its complement across five assignment seeds (42, 17, 101, 202, 303). Shared assignments use the same grouping of facts across languages; swapped assignments reverse the template IDs in the non-English languages; independent assignments randomize the grouping separately in each non-English language. English assignments remain identical across the three mixed conditions.

## Results

SIGReg effective rank decreases from L9 to L12 for both pooling methods in every tested assignment. InfoNCE CLS rank increases, while mean-pooling rank decreases. Each objective and pooling combination contains 128 layer comparisons, including repeated spectra.

| Checkpoint | Pooling | L12 minus L9 under independent assignments |
| --- | --- | ---: |
| InfoNCE | CLS | +14.43 to +51.21 |
| InfoNCE | Mean | -27.34 to -5.84 |
| SIGReg | CLS | -89.48 to -69.25 |
| SIGReg | Mean | -81.79 to -51.94 |

Ranges are across the four languages after averaging complementary assignments and all five seeds.

Shared and swapped assignments have identical complement-averaged rank because swapping the template IDs exchanges the two complementary runs. Shared and independent assignments differ by at most 1.03 rank units for an individual seed and 0.199 after averaging over all five seeds. In contrast, shared assignments exceed independent assignments in neighborhood overlap by 8.21 to 23.27 percentage points at L9 and 5.10 to 20.05 at L12 across the 60 checkpoint/seed/pooling/language-pair comparisons per layer.

Changing the templates themselves can have a larger effect on rank. For example, SIGReg Chinese CLS rank at L12 decreases from 125.48 with fixed templates to 108.45 with independent mixed assignments.

These results show that cross-language neighborhood overlap can be sensitive to the correspondence of template assignments even when effective rank changes little. This is consistent with effective rank being a monolingual statistic rather than a measure of cross-language correspondence.

## Verification and scope

All 768 partition overlap records reproduce the archived values exactly. All 128 distinct pilot rank checks pass, with a maximum absolute relative error of 9.48e-7. The maximum tokenized sentence length is 28, below the 64-token limit. Neither checkpoint reports missing or mismatched encoder weights; unused language-model head weights are listed in the loading records.

The comparison covers three symmetric relations and one checkpoint per objective. The assignment seeds are not independent training runs, and equal epochs correspond to different recorded optimizer steps (3,124 and 12,500). Arabic templates were reviewed by Ali Sakour; independent review of the other languages has not been documented. The analysis does not isolate the cause of differences between mLAMA, NTREX and MASSIVE. The original `results/protocol.json` records the overlap-only partition run and its template review status at the time of extraction; `results/rank_protocol.json` describes the effective-rank extension. The current review status is recorded in [template_review.md](../provenance/template_review.md).

## Data files

| File | Contents |
| --- | --- |
| rank_metrics.csv | 1,024 language-specific rank measurements |
| rank_summary.csv | 64 condition summaries, including L9, L12 and layer shifts |
| rank_assignment_contrasts.csv | 160 complement-averaged comparisons by seed and language |
| metrics.csv | 768 neighborhood overlap measurements, in percent |
| partition_contrasts.csv | 60 cross-language overlap comparisons, in percentage points |
| rank_reproduction.csv | 128 checks against the original pilot |
| partition_reproduction.csv | 768 checks against the previous partition control |
| assignment_audit.csv | Assignment balance and cross-language agreement |
| token_length_audit.csv | Token lengths and counts above the limit |
| checkpoint_manifest.csv | Model revisions and weight hashes |
| template_bank.csv | Alternative templates by relation and language |
| rank_protocol.json | Metric definition, seeds and record counts |
| *_loading.json | Model loading records |

## Reproduction

The archived outputs are in `results/`. The evaluator imports the existing template partition and geometry utilities from the parent `template_controls/scripts/` directory. The archived rank calculations use the original metric and assignment logic.

From the repository root, verify and regenerate the archived rank summaries in a temporary directory without a GPU:

```sh
python -m pip install numpy pandas
python template_controls/effective_rank/scripts/verify_rank_results.py
```

The original result files can also be checked with `sha256sum -c result_sha256.txt` from `template_controls/effective_rank/` on systems with GNU coreutils.

For fresh extraction, install `template_controls/requirements.txt` in a CUDA-enabled environment and place the original benchmark at `template_controls/inputs/mlama_quad_parallel_benchmark.csv`. The parent template-control README describes the input. Run:

```sh
python template_controls/effective_rank/scripts/evaluate_template_rank.py
```

Fresh outputs are written to `template_controls/reproduced/partition/`, with a ZIP in `template_controls/reproduced/`. Use a clean local reproduction directory; the evaluator refuses to overwrite an existing partition output directory. The original run completed on GPU. The repository-relative wrapper has been checked on CPU but has not been rerun end-to-end on GPU.

Raw benchmark text and model weights are not included. The benchmark SHA-256 is `4a8fe28fb1a9ddb73e3431a60a200d80cbf31e0f4dc69967a83469495345404f`.

## Figures

![Effective-rank changes under independent assignments](figures/independent_rank_shifts.png)

Regenerate the figure with `python template_controls/effective_rank/scripts/plot_rank.py` from the repository root (requires matplotlib).
