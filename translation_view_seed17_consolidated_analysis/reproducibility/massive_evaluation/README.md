# MASSIVE evaluation reproducibility

Training run `xlmr_base_seed17_training`, evaluation `massive_seed17`. The two notebooks implement feature extraction and frozen-encoder intent classification. They are distribution copies of the primary notebooks saved after the December 6, 2026 UTC run.

## Execution

1. Use the verified encoder exports and training records, or follow the [training workflow](../README.md). The notebooks expect the training files under `/content/drive/MyDrive/translation_view_objective/<TRAIN_RUN_ID>`.
2. For a new evaluation, set an unused `EVAL_ID` in both notebooks to preserve the original output files. Keep `ROLE` and `TRAIN_RUN_ID` consistent between notebooks. The primary role evaluates XLM-R base, MLM-only and MLM + MSE + SIGReg. The complementary role is configured for MLM + MSE, MLM + SIGReg and MLM + InfoNCE.
3. Run `translation_view_massive_extraction.ipynb` on CPU with `PHASE = 'preflight'`. After the preflight and storage checks, switch to a GPU runtime and set `PHASE = 'extract'`, `ENABLE_GPU_WORK = True` and `DRIVE_QUOTA_CONFIRMED = True`. The MASSIVE v1.1 archive is verified by SHA-256 and downloaded if absent. Extraction uses L9 and L12 CLS and attention-mask mean representations, FP32, maximum length 128 and batch size 32.
4. After extraction completes, run `translation_view_massive_cpu_probes.ipynb` on CPU to fit the classifiers and export the results. The CPU notebook checks the feature identities and hashes before fitting. Keep new exports separate from the original archives.

The recovered primary notebooks record completion of 18 verified feature files and the CPU results export. The saved Drive feature identity matches the primary archived metadata. The original primary results ZIP checksum matches the checksum verified for PR #13. The distribution notebooks omit saved outputs, execution counts and widget metadata. The extraction notebook defaults to CPU preflight with GPU work disabled; all other cell source is unchanged. The copies passed notebook schema and syntax checks (including IPython magic syntax), but have not been rerun in Colab.

## Split identity

The primary notebooks calculate `feature_identity.split_hashes` as SHA-256 of `df.to_csv(index=False).encode('utf-8')` for each aligned split. This covers ordered IDs, intents, scenarios and the four utterance columns. The separate split audit hashes newline-joined IDs in order. The expected full-CSV hashes in the two notebooks match the primary archived values. All three complementary feature hashes match the corresponding ID-only audit hashes. Ali confirmed that the complementary `split_hashes` were copied from the `id_sha256` column of `split_audit.csv`, which hashes newline-joined IDs rather than the full table. The recorded hash discrepancy is therefore explained by the different conventions. The complementary executed notebook and full-CSV hashes have not been recovered. The train/dev feature arrays have not been independently compared across the two runs.

## Archived results

Run `python verify_results.py` from the [analysis directory](../../README.md) to verify the original four archives and derived tables. This check does not require Colab, the original model weights or the feature arrays. The notebooks support rerunning the primary evaluation with the required inputs; the dataset archive, encoder weights, feature arrays and fitted classifiers are not distributed here.

## Original notebook SHA-256

| File | SHA-256 |
| --- | --- |
| `translation_view_massive_extraction.ipynb` | `f187b118e045ac64ce4f9c45be60bcabaa25f201c0117a75c5bc3677af43a603` |
| `translation_view_massive_cpu_probes.ipynb` | `f0ef2e2c80d00044c26a56f93b80352390f07b70a4ac86209d7de770c7685d2b` |
