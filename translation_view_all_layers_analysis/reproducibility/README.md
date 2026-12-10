# MASSIVE all-layer evaluation

Evaluate the starting XLM-R base checkpoint and five seed-17 trained encoders at layers 1-12, with CLS and attention-mask mean pooling. No new training is required. The evaluation retains the original preprocessing, classifier selection and dataset splits and adds the intent-level geometry diagnostics. Outputs use `massive_seed17_all_layers`, separate from the original evaluation.

## Roles and resources

| Role | Encoders |
| --- | --- |
| `primary` | XLM-R base, MLM-only, MLM + MSE + SIGReg |
| `complementary` | MLM + MSE, MLM + SIGReg, MLM + InfoNCE |

Each role includes 144 probe configurations and 720 candidate classifier fits, six times the original fitting workload. The uncompressed feature arrays require approximately 5.24 GiB per role, excluding temporary files, classifier caches and result exports. Check available Drive storage manually before enabling GPU extraction. Feature extraction and classifier candidates use checksum-verified, restartable caches. Keep the original evaluation files unchanged.

## Execution

1. Open `translation_view_massive_all_layers_extraction.ipynb` on a CPU runtime. Set `ROLE` to the assigned role, leave `PHASE = 'preflight'` and leave both GPU flags set to `False`. Preflight verifies the trained encoder files and available archived training identities, MASSIVE dataset and split hashes, and tokenizer class. The base model weight checksum is verified when the primary role loads the model for extraction.
2. After preflight passes and Drive storage is checked, switch to a GPU runtime. Set `PHASE = 'extract'`, `ENABLE_GPU_WORK = True` and `DRIVE_QUOTA_CONFIRMED = True`. Run the extraction notebook. Wait for `GPU PHASE COMPLETE` before starting the CPU notebook.
3. Open `translation_view_massive_all_layers_cpu_probes.ipynb` on a CPU runtime. Match `ROLE`, `TRAIN_RUN_ID` and `EVAL_ID` to extraction, set `ENABLE_CPU_FITTING = True`, and run the notebook. It exports `translation_view_massive_all_layers_<ROLE>_results.zip` in the role's evaluation directory.
4. Compare the L9/L12 scores, selected regularization parameters and predictions with the original archives before interpreting the full-layer results. Check that both roles use matching dataset hashes, splits, evaluation settings and compatible software versions. Report differences before combining outputs. Select classifier regularization on English development data only; treat test-label-conditioned geometry and layer comparisons as descriptive, not a basis for selecting models on the same test set.

## Resuming an interrupted run

The CPU phase can take substantially longer than feature extraction. If the runtime disconnects, reopen the CPU notebook and run all cells with the original role, run IDs, thread count and software environment. Completed probes and classifier candidates are reused after integrity checks. Keep the Drive caches intact. If the environment or protocol check fails, resolve the mismatch before resuming.

## Validation status

Both roles completed GPU extraction and CPU evaluation, each with 144 probe configurations and 720 classifier candidate records. All 285,504 overlapping L9/L12 test predictions match the earlier primary evaluation. The complementary evaluation matches 276,234 of 285,504 overlapping predictions (96.75%); its largest zero-shot macro-F1 changes are -2.77 percentage points for MLM + MSE and +1.61 points for MLM + InfoNCE, both under raw L12 CLS. Selected regularization parameters match the earlier evaluations for both roles.

The two all-layer archives have matching recorded dataset hashes and evaluation settings. The cause of the complementary prediction differences has not been isolated. See the parent README and `../l9_l12_reproduction.csv` for the comparison. The all-layer analysis uses the new archives and retains the earlier results unchanged.
