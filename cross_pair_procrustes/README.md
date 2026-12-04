# Cross-pair Procrustes alignment, retrieval, and LaBSE reference

Unified cross-lingual geometric and retrieval evaluation across all 15 checkpoints/models (`XLM-R`, four 15-language `BERT-JEPA` models, eight 5-language `InfoNCE`/`SIGReg` checkpoints, `mE5-Base`, and `LaBSE`), six language pairs (`AR-EN`, `ZH-EN`, `FR-EN`, `AR-FR`, `AR-ZH`, `FR-ZH`), and three quad-parallel benchmarks (`mLAMA`, `NTREX-128`, `MASSIVE v1.1`), plus a frozen linear intent-classification probe for `LaBSE` on `MASSIVE`.

## Protocol

Representations are extracted in `float32` at layers 9 and 12 with batch size 32 using `CLS` and attention-masked `mean` pooling (`max_length`: 64 on `mLAMA`, 256 on `NTREX-128`, 128 on `MASSIVE`). For `sentence-transformers/LaBSE` (resolved revision `836121a0533e5664b21c7aacc5d22951f2b8b25b`), the official `2_Dense` projection (`CLS -> Linear(768, 768) + Tanh -> L2`) is evaluated additionally as `cls_dense` at layer 12. Model weights, `2_Dense` digests, loading records, and token lengths are archived under `results/`.

For every `(checkpoint, pooling, layer, language_pair)` combination, we compute full-pool Mutual 10-NN overlap, effective spectral rank (`exp(H(sigma / sum(sigma)))` in `float64`), and 5-fold cross-validated orthogonal Procrustes alignment (`seed=42`) reporting unrotated cosine (`I`), rotated cosine (`R*`), rotation gain (`R* - I`), and directional/bidirectional `Top-1` and `Top-5` retrieval within each test fold (mean fold pool size: `345.0` on `mLAMA`, `399.4` on `NTREX-128`, `594.8` on `MASSIVE`). Paired `L12 - L9` shifts and `L12` contrasts against `xlmr_base` are tested with two-sided Wilcoxon signed-rank tests and Benjamini-Hochberg FDR. An additional train-only relation-centroid-debiased evaluation is archived under `results/mlama_debiased/`.

The `LaBSE` `MASSIVE` probe follows `../massive_intent_classification/` (`11,514` train, `2,033` dev, `2,974` test; `C in {0.1, 1, 10, 100, 1000}`, `max_iter=3000`, English-only training and dev macro-F1 selection, `raw` and English-train-`centered` protocols at L9/L12 plus `labse_official` and `labse_official_centered` on `cls_dense`). Paired 95% bootstrap intervals use 10,000 utterance-ID resamples (`seed=42`) against the archived baseline and JEPA predictions.

## Key results

### 1. Procrustes and bidirectional retrieval across datasets (L12, mean over EN-centric / non-EN pairs)

| Checkpoint | Pooling | mLAMA Top-1 (EN / non-EN) | NTREX Top-1 (EN / non-EN) | MASSIVE Top-1 (EN / non-EN) | NTREX RotCos (EN / non-EN) | MASSIVE RotCos (EN / non-EN) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `xlmr_base` | `cls` | 29.64 / 27.39 | 55.73 / 43.24 | 35.54 / 19.65 | 0.58 / 0.48 | 0.39 / 0.28 |
| `opus_mono15` | `cls` | 30.95 / 19.25 | 92.88 / 86.25 | 54.07 / 36.74 | 0.95 / 0.92 | 0.83 / 0.75 |
| `opus_biling15` | `cls` | 29.00 / 18.29 | 92.97 / 86.33 | 53.32 / 35.30 | 0.95 / 0.93 | 0.83 / 0.74 |
| `infonce_01_e4` | `cls` | 66.52 / 49.77 | 86.46 / 76.39 | 59.64 / 39.39 | 0.64 / 0.56 | 0.56 / 0.45 |
| `sigreg_01_e4` | `cls` | 12.43 / 17.59 | 47.03 / 42.96 | 26.89 / 18.85 | 0.60 / 0.52 | 0.46 / 0.60 |
| `sigreg_01_e10` | `cls` | 10.93 / 18.57 | 47.75 / 43.75 | 29.02 / 17.90 | 0.60 / 0.51 | 0.54 / 0.59 |
| `me5_base` | `mean` | 97.49 / 95.62 | 99.30 / 98.18 | 87.64 / 75.41 | 0.66 / 0.57 | 0.59 / 0.49 |
| `labse` | `cls_dense` | 98.91 / 97.80 | 99.74 / 99.20 | 90.11 / 79.56 | 0.83 / 0.75 | 0.76 / 0.64 |

- **Length-dependent trade-off of spectral funneling:** The 15-language `InfoNCE` models compress rank sharply (`Erank = 55-122d` in `CLS`) and achieve the highest JEPA cosines across all three datasets (`0.79-0.95`). On longer news sentences (`NTREX-128`), `opus_mono15` and `opus_biling15` outperform 5-language `InfoNCE` in `Top-1` (`92.88%-94.26%` vs. `86.46%` EN-centric; `86.25%-87.84%` vs. `76.39%` non-EN). On short inputs (`mLAMA` and `MASSIVE`), `infonce_01_e4/e5` (`Erank = 255-350d`) retain higher `CLS` `Top-1` than all four 15-language encoders despite lower cosine alignment.
- **`SIGReg` retrieval deficit persists on non-templated text:** Although `SIGReg` `CLS` 10-NN shifts are positive on `NTREX-128` and `MASSIVE`, `Top-1` retrieval drops from `L9` to `L12` on `NTREX-128` EN-centric pairs (`-6.85 pp` at E4, `-10.18 pp` at E10), leaving final L12 `CLS` `Top-1` below unaligned `xlmr_base` on both `NTREX-128` (`47.03%-47.75%` vs. `55.73%`) and `MASSIVE` (`26.89%-29.02%` vs. `35.54%`). Mean-pooled `Top-1` on `MASSIVE` drops `-28.29 pp` (E4) and `-26.23 pp` (E10) on EN-centric pairs, roughly twice the drop of `xlmr_base` (`-13.18 pp`) and `infonce_01_e4` (`-12.62 pp`).
- **Non-English pairs (`AR-FR`, `AR-ZH`, `FR-ZH`):** All non-SIGReg models exhibit lower alignment on non-English pairs than on EN-centric pairs across all three benchmarks, while monolingual 15-language packing preserves its MeanPool retrieval and rank advantage over bilingual packing on non-English pairs (`opus_mono15` vs. `opus_biling15` non-EN `Top-1`: `39.29%` vs. `20.07%` on `mLAMA`, `40.69%` vs. `36.45%` on `MASSIVE`). In `SIGReg` `CLS`, `mLAMA` EN-centric unrotated cosine collapses to `0.01-0.03` (`Top-1 = 10.93%-12.43%`) whereas non-English pairs retain `0.37-0.38` (`Top-1 = 17.59%-18.57%`), consistent with asymmetric English drift under 5-pair English-pivoted training.
- **`LaBSE` geometric reference:** `LaBSE` achieves near-canonical unrotated alignment (`unrot_cos >= rot_cos` on `NTREX-128`: `0.84` vs. `0.83` EN-centric, `0.77` vs. `0.75` non-EN) while maintaining high effective rank (`Erank = 279-397d`), outperforming `mE5-Base` across all three datasets and both pair groups.

### 2. `LaBSE` MASSIVE zero-shot intent classification (`results/massive_probe/labse/`)

Mean zero-shot accuracy / macro-F1 (%) across `AR`, `ZH`, and `FR` (`50/50` tuning trials converged; `1/10` selected `C=1000`):

| Protocol | Pooling | L9 | L12 | L12 - L9 (95% paired CI) | L12 vs. `mE5-Base` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| `raw` | `cls` | 70.61 / 63.26 | 74.32 / 68.92 | +3.71 pp [2.86, 4.55] | +4.54 pp [3.53, 5.55] |
| `raw` | `mean` | 72.48 / 66.76 | 76.52 / 70.39 | +4.03 pp [3.26, 4.84] | +8.35 pp [7.30, 9.39] |
| `centered` | `cls` | 70.29 / 63.02 | 76.31 / 70.37 | +6.02 pp [5.17, 6.87] | +6.41 pp [5.44, 7.40] |
| `centered` | `mean` | 70.06 / 63.86 | 76.12 / 70.22 | +6.05 pp [5.23, 6.87] | +6.69 pp [5.65, 7.73] |
| `labse_official` | `cls_dense` | - | 77.02 / 71.03 | - | +9.90 pp [8.82, 10.98] (`e5_query`) |
| `labse_official_centered` | `cls_dense` | - | 76.59 / 70.88 | - | - |

## Scope, audits, and limitations

- **Uniqueness audit (`uniqueness_audit.csv`):** `mLAMA` has 0 duplicate texts; `NTREX-128` has 2 Arabic (`0.10%`) and 1 French (`0.05%`) duplicate; `MASSIVE` test has 4 English (`0.13%`), 67 Arabic (`2.25%`), 53 Chinese (`1.78%`), and 31 French (`1.04%`) literal duplicate utterances. Because retrieval is computed within 5-fold splits of different sizes (`345`, `399`, `595`), raw `Top-1` values should be compared across models within each dataset rather than directly across datasets.
- **Token lengths:** No sequence exceeds the limit on `NTREX-128` (`256`) or `MASSIVE` (`128`), including under `LaBSE`'s WordPiece tokenizer.
- **Checkpoint caveats:** The epoch-matched 5-language `InfoNCE` and `SIGReg` checkpoints differ in recorded optimizer steps and effective batch sizes (`../checkpoint_dynamics/README.md`). All comparisons across released checkpoints are descriptive.

## Reproduction

Verify all archived CSVs, hashes, and agreement with prior repository tables without a GPU (from `cross_pair_procrustes/`):

```sh
python -m pip install numpy pandas scikit-learn
sha256sum -c result_sha256.txt
python verify_extensions.py --dataset all --results-dir results
```

Full GPU extraction and evaluation from the repository root (`mlama_quad_parallel_benchmark.csv` SHA-256 `4a8fe28fb1a9ddb73e3431a60a200d80cbf31e0f4dc69967a83469495345404f`):

```sh
python -m pip install -r cross_pair_procrustes/requirements.txt
python cross_pair_procrustes/extract_cache.py --dataset all --mlama-benchmark /path/to/mlama_quad_parallel_benchmark.csv
python cross_pair_procrustes/evaluate_geometry.py --dataset all --mlama-benchmark /path/to/mlama_quad_parallel_benchmark.csv --mlama-debiased
python cross_pair_procrustes/evaluate_labse_massive_probe.py
python cross_pair_procrustes/verify_extensions.py --dataset all
```
