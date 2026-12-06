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
| Scaled L9 fixed | 28.13 | 31.21 | 0.830 | 60.05 | 49.78 | 53.27 | 45.73 | 2.0380 |
| Scaled L12 fixed | 38.52 | 30.64 | 0.642 | 61.82 | 54.25 | 49.96 | 40.11 | 2.0241 |
| Scaled L9 matched | 25.39 | 35.37 | 0.854 | 54.82 | 44.74 | 54.52 | 46.59 | 2.0890 |

### Paired L12 CLS contrasts against MLM only (all 6 SIGReg conditions)

| Condition | Raw macro-F1 difference (pp) | Raw accuracy difference (pp) | Raw accuracy 95% CI (pp) | Centered macro-F1 difference (pp) | Centered accuracy difference (pp) | Centered accuracy 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unit L9 fixed | -0.35 | -0.15 | [-0.56, +0.27] | -3.68 | -3.44 | [-4.03, -2.86] |
| Unit L12 fixed | +0.73 | +0.56 | [+0.09, +1.03] | +4.20 | +4.72 | [+3.93, +5.49] |
| **Unit L9 matched** | **+0.57** | **+0.08** | **[-0.43, +0.58]** | **+7.83** | **+8.51** | **[+7.63, +9.40]** |
| Scaled L9 fixed | -2.35 | -3.40 | [-4.21, -2.58] | -0.19 | -0.52 | [-1.47, +0.44] |
| Scaled L12 fixed | +2.12 | -1.63 | [-2.48, -0.77] | -5.80 | -3.83 | [-4.81, -2.87] |
| Scaled L9 matched | -7.39 | -8.63 | [-9.63, -7.63] | +0.68 | +0.73 | [-0.34, +1.77] |

## Verification

Run `python verify_results.py` with NumPy, pandas and scikit-learn installed.
