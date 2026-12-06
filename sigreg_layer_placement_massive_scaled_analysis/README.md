# SIGReg layer-placement rerun: scaled conditions and full 7-condition MASSIVE comparison

Run `seed17_rerun_01`, role `scaled`. Completes the second half of the [PR #11](https://github.com/alisakour/multilingual-text-jepa-geometry/pull/11) layer-placement rerun alongside [`sigreg_layer_placement_massive_unit_analysis`](../sigreg_layer_placement_massive_unit_analysis/), covering the three rescaled (`sqrt(768)`) SIGReg conditions (`scaled_l9_matched`, `scaled_l9_fixed`, `scaled_l12_fixed`) and joining all seven conditions with MASSIVE v1.1 zero-shot intent classification probes.

## L12 CLS summary across all 7 conditions + starting checkpoint

| Condition | R@1 (%) | English effective rank | Paired cosine | Raw accuracy (%) | Raw macro-F1 (%) | Centered accuracy (%) | Centered macro-F1 (%) | Validation MLM loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting checkpoint | 37.27 | 35.06 | 0.835 | 65.03 | 54.77 | 65.55 | 57.45 | 2.0822 |
| MLM only | 32.03 | 32.33 | 0.792 | 63.45 | 52.13 | 53.79 | 45.91 | 2.0138 |
| Unit L9 fixed | 31.95 | 32.47 | 0.796 | 63.30 | 51.77 | 50.35 | 42.24 | 2.0141 |
| Unit L12 fixed | 32.73 | 20.99 | 0.374 | 64.01 | 52.86 | 58.51 | 50.11 | 2.0140 |
| **Unit L9 matched** | **30.39** | **31.74** | **0.753** | **63.53** | **52.70** | **62.30** | **53.74** | **2.0144** |
| Scaled L9 fixed | 28.05 | 28.92 | 0.779 | 59.81 | 49.34 | 57.94 | 50.14 | 2.0335 |
| Scaled L12 fixed | 37.42 | 32.15 | 0.599 | 55.28 | 48.82 | 54.97 | 48.64 | 2.0329 |
| Scaled L9 matched | 28.36 | 39.84 | 0.907 | 57.03 | 47.28 | 50.76 | 44.04 | 2.0986 |

### Paired L12 CLS contrasts against MLM only (all 6 SIGReg conditions)

| Condition | Raw macro-F1 difference (pp) | Raw accuracy difference (pp) | Raw accuracy 95% CI (pp) | Centered macro-F1 difference (pp) | Centered accuracy difference (pp) | Centered accuracy 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unit L9 fixed | -0.35 | -0.15 | [-0.56, +0.27] | -3.68 | -3.44 | [-4.03, -2.86] |
| Unit L12 fixed | +0.73 | +0.56 | [+0.09, +1.03] | +4.20 | +4.72 | [+3.93, +5.49] |
| **Unit L9 matched** | **+0.57** | **+0.08** | **[-0.43, +0.58]** | **+7.83** | **+8.51** | **[+7.63, +9.40]** |
| Scaled L9 fixed | -2.79 | -3.64 | [-4.45, -2.84] | +4.23 | +4.15 | [+3.18, +5.11] |
| Scaled L12 fixed | -3.31 | -8.17 | [-9.16, -7.17] | +2.73 | +1.18 | [+0.26, +2.11] |
| Scaled L9 matched | -4.84 | -6.42 | [-7.36, -5.46] | -1.87 | -3.03 | [-4.12, -1.94] |

## Verification

Run `python verify_results.py` with NumPy, pandas and scikit-learn installed.
