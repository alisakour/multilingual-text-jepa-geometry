"""Verify the primary XNLI export and reproduce its descriptive results.

Usage: python analyze_results.py /path/to/xnli_all_layers_primary_results.zip
Requires: numpy, pandas, scikit-learn, matplotlib.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_SHA256 = "d90934b8f2c0ad48aa567a61baf2d082295d5437c6ec038a5100a10c9e110f77"
CHECKPOINTS = ("l12_mlm_only", "l12_mlm_mse_sigreg", "l9_mlm_mse_sigreg")
TARGETS = ("ar", "zh", "fr")
CONFIG = ("checkpoint", "protocol", "pooling", "layer")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_csv(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(archive.read(name)))


def macro_f1_fast(truth: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(3 * truth + pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0))) * 100


def bootstrap_contrasts(predictions: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Paired resampling of aligned XNLI IDs, shared across target languages."""
    subset = predictions.loc[
        (predictions.protocol == "centered")
        & (predictions.pooling == "mean")
        & (predictions.layer.isin((7, 12)))
        & (predictions.language.isin(TARGETS))
    ]
    ids = sorted(subset.id.unique(), key=lambda x: int(x.rsplit("_", 1)[-1]))
    check(len(ids) == 5010, "Expected 5010 aligned test IDs")
    reference = {}
    preds = {}
    for model in CHECKPOINTS:
        for layer in (7, 12):
            for language in TARGETS:
                frame = subset.loc[
                    (subset.checkpoint == model)
                    & (subset.layer == layer)
                    & (subset.language == language)
                ].set_index("id").loc[ids]
                check(len(frame) == 5010 and not frame.index.has_duplicates, "Invalid paired keys")
                labels = frame.label.to_numpy(dtype=np.int64)
                if language in reference:
                    check(np.array_equal(labels, reference[language]), "Labels not aligned")
                else:
                    reference[language] = labels
                preds[(model, layer, language)] = frame.prediction.to_numpy(dtype=np.int64)

    rng = np.random.default_rng(42)
    indices = [rng.integers(0, len(ids), len(ids)) for _ in range(n_boot)]
    rows = []
    for layer in (7, 12):
        for model in CHECKPOINTS[1:]:
            def contrast(idx: np.ndarray) -> float:
                diffs = []
                for lang in TARGETS:
                    y = reference[lang][idx]
                    f1_model = macro_f1_fast(y, preds[(model, layer, lang)][idx])
                    f1_baseline = macro_f1_fast(y, preds[(CHECKPOINTS[0], layer, lang)][idx])
                    diffs.append(f1_model - f1_baseline)
                return float(np.mean(diffs))

            full = contrast(np.arange(len(ids)))
            samples = np.asarray([contrast(idx) for idx in indices])
            low, high = np.percentile(samples, (2.5, 97.5))
            rows.append(dict(layer=layer, checkpoint=model, baseline=CHECKPOINTS[0],
                             delta_f1_pp=full, ci_lower=low, ci_upper=high,
                             resamples=n_boot, seed=42))
    return pd.DataFrame(rows)


def main(path: Path) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    check(actual == EXPECTED_SHA256, f"Results ZIP hash mismatch: {actual}")
    out = Path(__file__).resolve().parent
    with zipfile.ZipFile(path) as z:
        metadata = json.loads(z.read("metadata.json"))
        conditions = read_csv(z, "conditions.csv")
        tuning = read_csv(z, "dev_tuning.csv")
        scores = read_csv(z, "scores.csv")
        zero_shot = read_csv(z, "zero_shot_summary.csv")
        layer_summary = read_csv(z, "layer_summary.csv")
        geometry = read_csv(z, "cross_lingual_geometry.csv")
        predictions = read_csv(z, "predictions.csv")
        split_audit = read_csv(z, "split_audit.csv")

    identity = metadata["feature_identity"]
    check(identity["eval_id"] == "xnli_all_layers_v1", "Unexpected evaluation ID")
    check(set(identity["encoder_hashes"]) == set(CHECKPOINTS), "Unexpected encoder set")
    check(len(conditions) == 3 and conditions.status.eq("completed").all(), "Incomplete conditions")
    check(len(tuning) == 720 and tuning.converged.all(), "Candidate count/convergence mismatch")
    check(len(scores) == 576 and len(zero_shot) == 144 and len(layer_summary) == 144,
          "Probe or score count mismatch")
    check(len(predictions) == 144 * 4 * 5010, "Prediction count mismatch")
    check(len(geometry) == 144, "Geometry summary count mismatch")
    check(tuning.selected.sum() == 144, "Probe selection count mismatch")
    for df, keys in ((scores, CONFIG + ("language",)),
                     (zero_shot, CONFIG), (layer_summary, CONFIG),
                     (predictions, CONFIG + ("language", "id"))):
        check(not df.duplicated(list(keys)).any(), "Duplicate rows for " + str(keys))
    for _, row in split_audit.iterrows():
        split = str(row["split"])
        split_key = {"train_en": "mnli_train_12k", "dev_en": "xnli_dev_en"}.get(split, "xnli_" + split)
        check(identity["dataset_hashes"][split_key] == row.sha256, "Split hash mismatch: " + split)

    # Recalculate accuracy and three-class macro-F1 directly from predictions.
    computed = predictions.groupby(list(CONFIG) + ["language"], sort=False).apply(
        lambda g: pd.Series({"accuracy_check": 100 * np.mean(g.label.to_numpy() == g.prediction.to_numpy()),
                             "macro_f1_check": macro_f1_fast(g.label.to_numpy(dtype=np.int64),
                                                              g.prediction.to_numpy(dtype=np.int64))}),
        include_groups=False).reset_index()
    aligned = scores.merge(computed, on=list(CONFIG) + ["language"], validate="one_to_one")
    check(np.allclose(aligned.accuracy, aligned.accuracy_check, rtol=0, atol=1e-7), "Accuracy mismatch")
    check(np.allclose(aligned.macro_f1, aligned.macro_f1_check, rtol=0, atol=1e-7), "F1 mismatch")
    mean_targets = scores[scores.language.isin(TARGETS)].groupby(list(CONFIG), as_index=False)[
        ["accuracy", "macro_f1"]].mean()
    merged = zero_shot.merge(mean_targets, on=list(CONFIG), suffixes=("", "_check"), validate="one_to_one")
    check(np.allclose(merged.macro_f1, merged.macro_f1_check, rtol=0, atol=1e-7), "Zero-shot mean mismatch")
    check(np.allclose(merged.accuracy, merged.accuracy_check, rtol=0, atol=1e-7), "Zero-shot accuracy mismatch")
    summary = layer_summary.merge(zero_shot, on=list(CONFIG), validate="one_to_one")
    check(len(summary) == 144, "Layer summary keys mismatch")
    for metric in ("accuracy", "macro_f1"):
        check(np.allclose(summary["zero_shot_" + metric], summary[metric], rtol=0, atol=1e-7),
              "Layer summary mismatch: " + metric)
    selected = tuning[tuning.selected].set_index(list(CONFIG))
    for key, group in tuning.groupby(list(CONFIG)):
        check(set(group.C) == {0.1, 1, 10, 100, 1000}, "Candidate grid mismatch")
        best = group.sort_values(["macro_f1", "C"], ascending=[False, True]).iloc[0]
        check(selected.loc[key, "C"] == best.C, "Candidate selection mismatch")

    peaks = (zero_shot.sort_values("macro_f1", ascending=False)
             .drop_duplicates(["checkpoint", "protocol", "pooling"])
             .sort_values(["protocol", "pooling", "checkpoint"])[
                 ["checkpoint", "protocol", "pooling", "layer", "macro_f1"]])
    peaks.to_csv(out / "observed_test_peaks.csv", index=False)
    contrasts = bootstrap_contrasts(predictions)
    contrasts.to_csv(out / "paired_bootstrap_contrasts.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for protocol, pool in (("centered", "mean"), ("centered", "cls"),
                           ("raw", "mean"), ("raw", "cls")):
        fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
        for model in CHECKPOINTS:
            d = zero_shot.query("checkpoint == @model and protocol == @protocol and pooling == @pool")
            ax.plot(d.sort_values("layer").layer, d.sort_values("layer").macro_f1, marker="o", markersize=3, label=model)
        ax.set(xlabel="Encoder layer", ylabel="Zero-shot macro-F1 (%)",
               title=f"XNLI: {protocol}, {pool} pooling", xticks=list(range(1, 13)))
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.savefig(out / "figures" / f"zero_shot_{protocol}_{pool}.svg")
        plt.close(fig)

    print(f"PASS archive SHA-256: {actual}")
    print("PASS 3 conditions; 144 probes; 720 converged fits; 576 language scores")
    print("PASS 2,885,760 predictions; scores recomputed from saved labels/predictions")
    print("PASS zero-shot aggregation and split metadata")
    print("Saved observed_test_peaks.csv, paired_bootstrap_contrasts.csv and 4 SVG figures")
    print(contrasts.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python analyze_results.py /path/to/xnli_all_layers_primary_results.zip")
    main(Path(sys.argv[1]))
