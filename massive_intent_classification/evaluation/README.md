# MASSIVE frozen-encoder intent classification

## Design

Evaluate English-trained, zero-shot cross-lingual intent classification using the official MASSIVE v1.1 train, dev and test partitions. Train only on English (11,514 utterances), select regularization on English dev (2,033), and evaluate on aligned test utterances (2,974 per language: EN, AR, ZH, FR). No target-language labels are used for training or tuning. The test set contains 59 observed intents; the training label set is determined from the official split. Macro-F1 uses the observed test label set for each evaluation.

The default pilot uses InfoNCE and SIGReg at nominal lambda 0.1, epoch 4. These checkpoints match the template controls by epoch but not optimizer steps (3,124 vs 12,500). For each encoder, evaluate layers 9 and 12 with CLS and attention-masked mean pooling. L2-normalize each representation and fit an L2-regularized multinomial logistic regression classifier. Select C from 0.1, 1, 10, 100 and 1000 by English development macro-F1 among converged candidates (ties favor smaller C). Two probe protocols use either raw L2-normalized features or features centered by the English training mean before L2 normalization. The center is fixed for development and all test languages; each protocol is tuned separately. Both are reported, not selected by test performance. Convergence and selection at the upper grid boundary are recorded. If a candidate fails to converge or the largest C is selected, interpret the corresponding comparison with caution. Report accuracy and macro-F1 in percentage units, plus paired layer differences in percentage points. No refitting on dev or test.

Raw unprefixed inputs match the existing geometry protocol (float32, max length 128, batch size 32). Optional XLM-R and multilingual E5 baselines use the same raw protocol; E5 additionally uses its recommended `query: ` prefix and L12 mean pooling with L2 normalization, reported separately. This is a frozen-feature study, not an end-to-end fine-tuning benchmark.

## Reproduction

Source repository: https://github.com/alisakour/multilingual-text-jepa-geometry/tree/5cf1805f7e7f0ef5e75b68d324ab56b18eb66687

`common_eval.py` and `evaluate_massive.py` are unmodified upstream utilities. `geometry_reference.csv` contains the four selected models' archived MASSIVE overlap and rank measurements. The runner verifies the official dataset archive hash, split sizes, disjoint IDs, labels, weights hashes, and model loading. Test geometry is recomputed and compared with the archive (absolute tolerance 0.1 pp for overlap and 0.1 units for rank). Length audits document truncation. Per-example predictions, tuning records and metadata permit subsequent paired uncertainty analysis.

In a CUDA-enabled Python environment:

```sh
python -m pip install -r requirements.txt
python evaluate_intents.py
```

The default result archive is `massive_sensitivity_results.zip`. To run the optional baselines separately:

```sh
python evaluate_intents.py --models xlmr_base me5_base --out massive_sensitivity_baselines
```

The baseline archive is `massive_sensitivity_baselines_results.zip`. Use a fresh output directory if rerunning a completed or interrupted experiment. The data directory is reused.

Dataset: https://huggingface.co/datasets/AmazonScience/massive

E5 input convention: https://huggingface.co/intfloat/multilingual-e5-base

The comparison is descriptive for these checkpoints. It does not isolate the training objective or establish whether rank changes cause downstream performance differences.
