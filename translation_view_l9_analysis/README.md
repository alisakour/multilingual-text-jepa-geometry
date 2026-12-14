# Translation-view objectives at Layer 9: training and all-layer MASSIVE comparison against Layer 12

Run `xlmr_base_seed17_l9_training`; evaluation `massive_seed17_all_layers`. Tests applying the translation-view alignment losses (`mlm_mse` and `mlm_mse_sigreg`) to clean L9 CLS representations (`layer=9`) instead of L12, and compares all 12 layers against our L12 runs (`translation_view_all_layers_analysis` in PR #14).

## L9 calibration and training summary

Weights were calibrated in FP32 over shared encoder blocks 1-9 on the same 20 fit and 10 check OPUS-100 batches used at L12 (target ratio 0.1). L9 check ratios are much smoother than L12 (weighted medians 0.08-0.09, means 0.10-0.14; largest batch share 34%-44% vs. ~78% at L12). Fitted L9 coefficients: `prediction = 2.753267`, `sigreg = 0.139636`, `infonce = 0.335499` (`calibration_sha256 = ee7b716d50a1c97daa927ba1228dfa6d8bdf47dc58f22424cb7ed5486c37b20f`).

Unlike L12, where the `mlm_mse` gradient ratio dropped to a `0.0115` median and `mlm_mse_sigreg` MSE gradients rose 31x, L9 training gradient ratios stay close to the 0.1 calibration target across the 100 updates:
- **`mlm_mse` (L9):** `prediction` mean ratio `0.0942`, median `0.0889` (`3/11` logged steps > 0.1).
- **`mlm_mse_sigreg` (L9):** `prediction` mean `0.0878`, median `0.0604` (`3/11` > 0.1); `sigreg` mean `0.1199`, median `0.0884` (`5/11` > 0.1).

At step 100 on OPUS-100 validation pairs, L9 retrieval rises (`mlm_mse`: `34.38%` R@1, English Erank `69.99`; `mlm_mse_sigreg`: `31.95%` R@1, Erank `70.66`), while L12 stays uncollapsed near `mlm_only` (`32.58%` / `30.16%` R@1, Erank `57.10` / `56.09`, paired cosine `0.9884` / `0.9870` vs. `0.9996` when MSE was at L12).

## All-layer MASSIVE comparison (L9 vs. L12)

### Zero-shot macro-F1 (%) across key layers

| Setup | Mean-Centered Peak (Layer / F1) | Mean-Centered L9 | Mean-Centered L10 | Mean-Centered L12 | CLS-Centered L8 | CLS-Centered L9 | CLS-Centered L12 | CLS-Raw L12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-R base | L10 / 42.95 | 37.13 | 42.95 | 37.64 | 31.80 | 29.83 | 43.60 | 40.80 |
| MLM only | L7 / 41.75 | 41.39 | 35.92 | 31.64 | 29.84 | 29.76 | 36.61 | 38.43 |
| L12 MLM + MSE | L7 / 41.47 | 40.13 | 36.78 | 31.86 | 32.61 | 28.01 | 36.27 | 31.88 |
| **L9 MLM + MSE** | **L6 / 42.43** | 39.98 | 37.46 | 32.26 | **36.38** | 31.42 | 34.18 | **37.17** |
| L12 MLM + MSE + SIGReg | L6 / 41.53 | 39.87 | 36.90 | 30.91 | 29.34 | 31.43 | 34.16 | **40.30** |
| **L9 MLM + MSE + SIGReg** | **L6 / 42.04** | 40.65 | 36.49 | 32.69 | **36.23** | 32.27 | 33.80 | 37.67 |

*(Note: Among all six models in PR #14, L12 `mlm_sigreg` also reaches `35.59%` at L8 and `33.05%` at L9 under centered CLS, outperforming both L9-trained runs at L9 itself.)*

### Key paired bootstrap contrasts (L9 minus L12, 2,000 resamples, seed 42)

| Protocol & Pooling | Layer | Contrast | `mlm_mse` (pp) [95% CI] | `mlm_mse_sigreg` (pp) [95% CI] |
| --- | --- | --- | ---: | ---: |
| Centered Mean | L6 | L9 - L12 | **+1.25** [+0.52, +1.93] | +0.51 [-0.27, +1.24] |
| Centered Mean | L10 | L9 - L12 | **+0.68** [+0.01, +1.36] | -0.41 [-1.29, +0.48] |
| Centered Mean | L12 | L9 - L12 | +0.40 [-0.37, +1.16] | **+1.78** [+0.87, +2.65] |
| Centered CLS | L8 | L9 - L12 | **+3.77** [+2.68, +4.76] | **+6.88** [+5.76, +7.94] |
| Centered CLS | L10 | L9 - L12 | **+1.86** [+0.91, +2.67] | **+2.97** [+2.05, +4.06] |
| Centered CLS | L12 | L9 - L12 | **-2.09** [-2.97, -1.16] | -0.36 [-1.48, +0.78] |
| Raw CLS | L12 | L9 - L12 | **+5.28** [+4.42, +6.14] | **-2.62** [-3.43, -1.74] |

## Key takeaways

1. **Both L9 runs improve centered CLS at L8 and L10 and reduce L10 centroid offset:** Under centered CLS, both `L9_mse` (`36.38%`, `+3.77 pp` vs. L12 MSE) and `L9_mse_sigreg` (`36.23%`, `+6.88 pp` vs. L12 MSE+SIGReg) peak at L8 and outperform all PR #14 L12 models at L8 and L10 (though L12 `mlm_sigreg` at `33.05%` remains higher at L9 itself). Under centered mean pooling at L10, `centroid_offset_l2` decreases for both (`0.7235 -> 0.7071` for MSE; `0.7314 -> 0.7063` for MSE+SIGReg) and `centroid_margin` rises (`0.3263 -> 0.3377` and `0.3207 -> 0.3324`).
2. **Upper-block transfer drop persists across both placements:** Despite improved centroid geometry at L10, the L10-L12 centered mean drop relative to `XLM-R base` persists (`L10-L9 change vs base`: `-8.35 pp` for `L9_mse`, `-9.98 pp` for `L9_mse_sigreg`). Together with the `mlm_only` drop, this pattern is consistent with continued MLM or upper-block adaptation driving the L10-L12 transfer shift even when alignment losses are moved out of L12, though these experiments do not directly isolate the causal effect of MLM on blocks 10-12.
3. **Opposite effects at raw L12 CLS:** Freeing L12 from MSE lifts raw L12 CLS macro-F1 by `+5.28 pp` (`31.88% -> 37.17%`) and English raw L12 CLS by `+10.68 pp` (`54.70% -> 65.38%`), whereas moving MSE+SIGReg out of L12 drops raw L12 CLS by `-2.62 pp` (`40.30% -> 37.67%`) back near `mlm_only` (`38.43%`), consistent with direct L12 SIGReg helping break raw L12 CLS anisotropy.

## Verification

```bash
python -m pip install -r requirements.txt
python analyze_results.py
```

When `../translation_view_all_layers_analysis/archives/` (from PR #14) is present or `L12_ARCHIVE_DIR` is set, `analyze_results.py` also verifies the L12 reference archive SHA-256 checksums and recomputes all 64 paired bootstrap contrasts end-to-end.
