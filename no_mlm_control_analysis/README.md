# No-MLM causal control: L12 (MSE + SIGReg) without MLM

Tests whether turning off the MLM objective eliminates the upper-layer (L9->L10) cross-lingual covariate shift observed in PR #14 and PR #15. Uses the exact PR #13 XLM-R base starting checkpoint, OPUS-100 sample manifest, 100-batch order, projection directions, dropout seeds (`dropout_seed + 100000` for clean CLS views), and calibrated L12 loss weights (`prediction = 0.390052`, `sigreg = 0.047214`, `mlm = 0.0`). Both `lm_head.dense` and `lm_head.layer_norm` were verified untouched after update 100.

## Key results

### Centered MeanPool on MASSIVE v1.1 (zero-shot macro-F1 %, AR/ZH/FR mean)

| Condition | Peak (L: F1) | L9 ZS | L10 EN | L10 ZS | L10-L9 [95% CI] | L10 Off. | L12 Off. | L12 ZS | L10-L9 vs base [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XLM-R base | L10: 42.95 | 37.13 | 78.71 | 42.95 | +5.83 [+4.82, +6.82] | 0.6748 | 0.7373 | 37.64 | Ref. |
| MLM only | L7: 41.75 | 41.39 | 79.59 | 35.92 | -5.46 [-6.69, -4.24] | 0.7242 | 0.7577 | 31.64 | -11.29 [-12.74, -9.83] |
| L12 MLM + MSE + SIGReg | L6: 41.53 | 39.87 | 81.92 | 36.90 | -2.97 [-3.94, -1.84] | 0.7314 | 0.7649 | 30.91 | -8.79 [-10.12, -7.42] |
| L9 MLM + MSE + SIGReg | L6: 42.04 | 40.65 | 80.46 | 36.49 | -4.15 [-5.12, -3.17] | 0.7063 | 0.7476 | 32.69 | -9.98 [-11.25, -8.69] |
| L12 MSE + SIGReg (No MLM) | L5: 36.78 | 35.42 | 78.06 | 35.55 | +0.13 [-0.85, +1.10] | 0.6141 | 0.4126 | 27.89 | -5.70 [-7.06, -4.30] |

- **Eliminating the L9->L10 cliff:** Turning off MLM eliminates the absolute L9->L10 drop and reduces L10 `centroid_offset_l2` below XLM-R base. In paired difference-in-differences (`B=2,000`, `seed=42`), `(L10-L9)` improves by `+3.09 [+1.66, +4.41]` pp relative to L12 MLM+MSE+SIGReg and `+5.59 [+4.00, +7.08]` pp relative to MLM-only.
- **Spectral collapse trade-off without MLM:** On OPUS-100 step-100 L12 validation, No-MLM reaches `39.77%` R@1 (vs. `36.33%` for L12 MLM+MSE+SIGReg and `32.27%` for MLM-only), yet English L12 effective rank drops to `7.17` (vs. `24.24` with MLM) and frozen-head validation MLM loss increases to `2.8863` (from `2.2412` at step 0). This coincides with lower absolute MeanPool macro-F1 across layers and a drop at L11->L12.
- **L12 CLS contrasts vs. L12 MLM+MSE+SIGReg:** raw `-6.50 [-7.78, -5.24]` pp; centered `-0.57 [-1.93, +0.89]` pp.

![Covariate shift comparison](figures/nomlm_covariate_shift_comparison.png)

![Training trade-off](figures/nomlm_training_tradeoff.png)

## Provenance and scope

- Runtime matches PR #14 primary (`sklearn = 1.6.1`, `python = 3.13.18`, `torch = 2.14.1+cu130`, `transformers = 4.57.1`).
- All `240/240` candidate classifier fits converged (`32/48` selected `C = 1000`).
- MASSIVE dataset SHA-256 and full-CSV split hashes match PR #14 exactly; zero test utterances exceed 128 tokens.
- Paired bootstrap intervals (`B = 2,000`, `seed = 42`) reproduce PR #14's exact `L10-L9 change relative to base` estimates and CIs to `<1e-7` pp. Intervals are exploratory, unadjusted, and reflect test-item sampling uncertainty conditional on single-seed checkpoints (`seed = 17`).
- Note: Removing MLM keeps the relative `MSE:SIGReg` weights identical to PR #13 rather than recalibrating total gradient norm; `lm_head.decoder.weight` remains tied to input embeddings in XLM-R, while `lm_head.dense` and `lm_head.layer_norm` receive zero updates.

## Verification

```bash
python verify_results.py
```
