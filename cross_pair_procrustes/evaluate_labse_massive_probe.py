from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
import torch
from huggingface_hub import snapshot_download
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
from transformers import logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_cache import _load_dense_head, _load_encoder, extract_language
from registry import (
    BATCH_SIZE,
    DATASET_MAX_LENGTH,
    LANGS,
    LAYERS,
    MASSIVE_TAR_SHA256,
    SEED,
    SPEC_BY_ID,
    atomic_csv,
    atomic_json,
    load_massive,
    sha256_file,
)

CS: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
MAX_ITER: int = 3000


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(x_f, axis=1, keepdims=True), 1e-12)
    return x_f / norms


def preprocess(
    train: np.ndarray,
    dev: np.ndarray,
    tests: Dict[str, np.ndarray],
    centered: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    if centered:
        mean = np.asarray(train, dtype=np.float64).mean(axis=0, keepdims=True)
        x_tr = _l2_normalize(train - mean)
        x_dev = _l2_normalize(dev - mean)
        x_te = {lang: _l2_normalize(arr - mean) for lang, arr in tests.items()}
        return x_tr, x_dev, x_te
    return _l2_normalize(train), _l2_normalize(dev), {lang: _l2_normalize(arr) for lang, arr in tests.items()}


def compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    acc = 100.0 * float(np.mean(y_true == y_pred))
    labels = sorted(set(y_true.tolist()))
    mf1 = 100.0 * float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    return acc, mf1


def fit_and_score_probe(
    x_train: np.ndarray,
    x_dev: np.ndarray,
    x_tests: Dict[str, np.ndarray],
    splits: Dict[str, pd.DataFrame],
    checkpoint: str,
    pooling: str,
    layer: int,
    protocol: str,
    centered: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    x_tr, x_dv, x_te = preprocess(x_train, x_dev, x_tests, centered=centered)
    y_tr = splits["train"]["intent"].to_numpy()
    y_dv = splits["dev"]["intent"].to_numpy()

    candidates: List[Tuple[float, float, int, bool, LogisticRegression, float]] = []
    for c in CS:
        clf = LogisticRegression(C=c, solver="lbfgs", max_iter=MAX_ITER, tol=1e-4, random_state=SEED)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(x_tr, y_tr)
        n_iter = int(np.max(clf.n_iter_))
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        dev_pred = clf.predict(x_dv)
        dev_acc, dev_f1 = compute_cls_metrics(y_dv, dev_pred)
        candidates.append((c, dev_f1, n_iter, converged, clf, dev_acc))

    converged_candidates = [cand for cand in candidates if cand[3]]
    pool_candidates = converged_candidates if converged_candidates else candidates
    best = sorted(pool_candidates, key=lambda item: (-item[1], item[0]))[0]
    best_c = best[0]
    best_clf = best[4]
    all_converged = all(cand[3] for cand in candidates)
    selected_upper = bool(best_c == max(CS))

    tuning_rows: List[Dict[str, Any]] = []
    for c, dev_f1, n_iter, converged, _, dev_acc in candidates:
        tuning_rows.append(
            {
                "checkpoint": checkpoint,
                "protocol": protocol,
                "pooling": pooling,
                "layer": layer,
                "C": c,
                "accuracy": dev_acc,
                "macro_f1": dev_f1,
                "n_iter": n_iter,
                "converged": converged,
                "selected": bool(c == best_c),
                "selected_upper_boundary": selected_upper,
                "all_candidates_converged": all_converged,
            }
        )

    score_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []
    test_ids = splits["test"]["id"].astype(str).to_numpy()
    y_te = splits["test"]["intent"].to_numpy()

    for lang in LANGS:
        preds = best_clf.predict(x_te[lang])
        acc, mf1 = compute_cls_metrics(y_te, preds)
        score_rows.append(
            {
                "checkpoint": checkpoint,
                "protocol": protocol,
                "pooling": pooling,
                "layer": layer,
                "language": lang,
                "n": len(y_te),
                "C": best_c,
                "accuracy": acc,
                "macro_f1": mf1,
            }
        )
        for uid, intent, pred in zip(test_ids, y_te, preds):
            pred_rows.append(
                {
                    "checkpoint": checkpoint,
                    "protocol": protocol,
                    "pooling": pooling,
                    "layer": layer,
                    "language": lang,
                    "id": uid,
                    "intent": intent,
                    "prediction": pred,
                }
            )

    return score_rows, tuning_rows, pred_rows


def compute_layer_shifts(scores: pd.DataFrame) -> pd.DataFrame:
    subset = scores[scores["protocol"].isin(["raw", "centered"])]
    keys = ["checkpoint", "protocol", "pooling", "language"]
    l9 = subset[subset["layer"] == 9].set_index(keys)[["accuracy", "macro_f1"]]
    l12 = subset[subset["layer"] == 12].set_index(keys)[["accuracy", "macro_f1"]]
    merged = l9.join(l12, lsuffix="_l9", rsuffix="_l12", how="inner")
    merged["accuracy_shift_pp"] = merged["accuracy_l12"] - merged["accuracy_l9"]
    merged["macro_f1_shift_pp"] = merged["macro_f1_l12"] - merged["macro_f1_l9"]
    return merged.reset_index()


def _load_reference_predictions(reference_root: Path) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    specs = (
        ("baseline_results.zip", ("baseline", "baseline_results"), ("me5_base", "xlmr_base")),
        ("jepa_results.zip", ("jepa", "jepa_results"), ("infonce_01_e4", "sigreg_01_e4")),
    )
    for archive_name, folder_names, models in specs:
        loaded_models: set[str] = set()
        for folder_name in folder_names:
            folder = reference_root / folder_name
            for m in models:
                if m in loaded_models:
                    continue
                p = folder / m / "predictions.csv"
                if p.is_file():
                    frames.append(pd.read_csv(p, dtype={"id": str}))
                    loaded_models.add(m)

        remaining = [m for m in models if m not in loaded_models]
        zp = reference_root / archive_name
        if remaining and zp.is_file():
            with zipfile.ZipFile(zp) as zf:
                names = zf.namelist()
                for m in remaining:
                    suffix = f"{m}/predictions.csv"
                    matches = [name for name in names if name == suffix or name.endswith("/" + suffix)]
                    if matches:
                        with zf.open(matches[0]) as fh:
                            frames.append(pd.read_csv(fh, dtype={"id": str}))
                        loaded_models.add(m)
    return frames


def compute_paired_bootstrap(
    predictions: pd.DataFrame,
    reference_root: Path | None = None,
) -> pd.DataFrame:
    frames = [predictions.copy()]
    if reference_root is not None and reference_root.is_dir():
        frames.extend(_load_reference_predictions(reference_root))

    combined = pd.concat(frames, ignore_index=True)
    combined["id"] = combined["id"].astype(str)
    non_en = combined[combined["language"] != "en"].copy()
    non_en["correct"] = (non_en["intent"] == non_en["prediction"]).astype(np.float64)
    key_cols = ["checkpoint", "protocol", "pooling", "layer"]
    grouped_sizes = non_en.groupby(key_cols + ["id"]).size()
    if not grouped_sizes.eq(3).all():
        raise ValueError("Incomplete non-English translation triplets in predictions")
    grouped = non_en.groupby(key_cols + ["id"])["correct"].mean().unstack("id").sort_index(axis=1)
    n_ids = grouped.shape[1]

    contrasts: List[Dict[str, Any]] = []
    vectors: List[np.ndarray] = []

    for protocol in ("raw", "centered"):
        for pool in ("cls", "mean"):
            k12 = ("labse", protocol, pool, 12)
            k9 = ("labse", protocol, pool, 9)
            if k12 in grouped.index and k9 in grouped.index:
                diff = (grouped.loc[k12] - grouped.loc[k9]).to_numpy() * 100.0
                contrasts.append(
                    {
                        "protocol": protocol,
                        "contrast": "L12 minus L9",
                        "checkpoint": "labse",
                        "pooling": pool,
                    }
                )
                vectors.append(diff)

    for ref in ("me5_base", "sigreg_01_e4", "infonce_01_e4", "xlmr_base"):
        for protocol in ("raw", "centered"):
            for pool in ("cls", "mean"):
                ka = ("labse", protocol, pool, 12)
                kb = (ref, protocol, pool, 12)
                if ka in grouped.index and kb in grouped.index:
                    diff = (grouped.loc[ka] - grouped.loc[kb]).to_numpy() * 100.0
                    contrasts.append(
                        {
                            "protocol": protocol,
                            "contrast": f"labse minus {ref} at L12",
                            "checkpoint": f"labse vs {ref}",
                            "pooling": pool,
                        }
                    )
                    vectors.append(diff)

    k_off = ("labse", "labse_official", "cls_dense", 12)
    k_e5q = ("me5_base", "e5_query", "mean", 12)
    if k_off in grouped.index and k_e5q in grouped.index:
        diff = (grouped.loc[k_off] - grouped.loc[k_e5q]).to_numpy() * 100.0
        contrasts.append(
            {
                "protocol": "official_head",
                "contrast": "labse_official minus me5_e5_query at L12",
                "checkpoint": "labse vs me5_base",
                "pooling": "cls_dense vs mean",
            }
        )
        vectors.append(diff)

    if not vectors:
        return pd.DataFrame()

    mat = np.asarray(vectors, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(100):
        idx = rng.integers(0, n_ids, size=(100, n_ids))
        samples.append(mat[:, idx].mean(axis=-1))
    boot = np.concatenate(samples, axis=1)
    ci = np.quantile(boot, [0.025, 0.975], axis=1)

    for i, row in enumerate(contrasts):
        row["accuracy_difference_pp"] = float(mat[i].mean())
        row["ci95_low"] = float(ci[0, i])
        row["ci95_high"] = float(ci[1, i])
    return pd.DataFrame(contrasts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=SCRIPT_DIR / "data_raw")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "results" / "massive_probe" / "labse")
    parser.add_argument(
        "--reference-results",
        type=Path,
        default=REPO_ROOT / "massive_intent_classification" / "results",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    hf_logging.set_verbosity_error()
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    max_length = DATASET_MAX_LENGTH["massive"]
    spec = SPEC_BY_ID["labse"]

    splits = {name: load_massive(args.raw_dir, partition=name) for name in ("train", "dev", "test")}
    id_sets = {name: set(df["id"].astype(str).tolist()) for name, df in splits.items()}
    if (id_sets["train"] & id_sets["dev"]) or (id_sets["train"] & id_sets["test"]) or (id_sets["dev"] & id_sets["test"]):
        raise ValueError("Overlapping utterance IDs across MASSIVE splits")

    split_audit = pd.DataFrame(
        [
            {
                "split": name,
                "n": len(df),
                "n_intents": int(df["intent"].nunique()),
                "id_sha256": hashlib.sha256("\n".join(df["id"].astype(str).tolist()).encode("utf-8")).hexdigest(),
            }
            for name, df in splits.items()
        ]
    )
    atomic_csv(split_audit, args.out_dir / "split_audit.csv")

    snapshot = Path(
        snapshot_download(
            repo_id=spec["repo"],
            revision=spec["revision"],
            allow_patterns=["*.json", "*.model", "*.txt", "model.safetensors", "2_Dense/*"],
        )
    )
    weights_sha = sha256_file(snapshot / "model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)

    length_rows: List[Dict[str, Any]] = []
    for split_name, langs in (("train", ("en",)), ("dev", ("en",)), ("test", LANGS)):
        df = splits[split_name]
        for lang in langs:
            token_ids = tokenizer(df[f"stmt_{lang}"].tolist(), add_special_tokens=True, truncation=False)["input_ids"]
            lens = np.array([len(ids) for ids in token_ids], dtype=np.int64)
            length_rows.append(
                {
                    "checkpoint": "labse",
                    "split": split_name,
                    "language": lang,
                    "protocol": "raw",
                    "n": len(lens),
                    "max_tokens": int(lens.max()),
                    "n_over_128": int((lens > max_length).sum()),
                }
            )
    atomic_csv(pd.DataFrame(length_rows), args.out_dir / "length_audit.csv")

    model, loading = _load_encoder(snapshot, device)
    atomic_json(loading, args.out_dir / "loading.json")
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"Invalid loading state for labse: {loading}")
    dense_w, dense_b, dense_sha = _load_dense_head(snapshot, device)
    dense_head = (dense_w, dense_b)

    try:
        train_reps = extract_language(
            model, tokenizer, splits["train"]["stmt_en"].tolist(), max_length, args.batch_size, device, dense_head
        )
        dev_reps = extract_language(
            model, tokenizer, splits["dev"]["stmt_en"].tolist(), max_length, args.batch_size, device, dense_head
        )
        test_reps = {
            lang: extract_language(
                model, tokenizer, splits["test"][f"stmt_{lang}"].tolist(), max_length, args.batch_size, device, dense_head
            )
            for lang in LANGS
        }
    finally:
        del model, tokenizer, dense_head, dense_w, dense_b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_scores: List[Dict[str, Any]] = []
    all_tuning: List[Dict[str, Any]] = []
    all_preds: List[Dict[str, Any]] = []

    for pool in ("cls", "mean"):
        for layer_idx, layer in enumerate(LAYERS):
            for protocol, centered in (("raw", False), ("centered", True)):
                s_rows, t_rows, p_rows = fit_and_score_probe(
                    x_train=train_reps[pool][layer_idx],
                    x_dev=dev_reps[pool][layer_idx],
                    x_tests={lang: test_reps[lang][pool][layer_idx] for lang in LANGS},
                    splits=splits,
                    checkpoint="labse",
                    pooling=pool,
                    layer=layer,
                    protocol=protocol,
                    centered=centered,
                )
                all_scores.extend(s_rows)
                all_tuning.extend(t_rows)
                all_preds.extend(p_rows)

    for protocol, centered in (("labse_official", False), ("labse_official_centered", True)):
        s_rows, t_rows, p_rows = fit_and_score_probe(
            x_train=train_reps["cls_dense"][0],
            x_dev=dev_reps["cls_dense"][0],
            x_tests={lang: test_reps[lang]["cls_dense"][0] for lang in LANGS},
            splits=splits,
            checkpoint="labse",
            pooling="cls_dense",
            layer=12,
            protocol=protocol,
            centered=centered,
        )
        all_scores.extend(s_rows)
        all_tuning.extend(t_rows)
        all_preds.extend(p_rows)

    scores_df = pd.DataFrame(all_scores)
    tuning_df = pd.DataFrame(all_tuning)
    preds_df = pd.DataFrame(all_preds)
    shifts_df = compute_layer_shifts(scores_df)
    summary_df = (
        scores_df[scores_df["language"] != "en"]
        .groupby(["checkpoint", "protocol", "pooling", "layer"], as_index=False)[["accuracy", "macro_f1"]]
        .mean()
    )
    contrasts_df = compute_paired_bootstrap(preds_df, args.reference_results)

    atomic_csv(scores_df, args.out_dir / "scores.csv")
    atomic_csv(tuning_df, args.out_dir / "dev_tuning.csv")
    atomic_csv(preds_df, args.out_dir / "predictions.csv")
    atomic_csv(shifts_df, args.out_dir / "layer_shifts.csv")
    atomic_csv(summary_df, args.out_dir / "zero_shot_summary.csv")
    if not contrasts_df.empty:
        atomic_csv(contrasts_df, args.out_dir / "paired_accuracy_contrasts.csv")

    atomic_json(
        {
            "checkpoint": "labse",
            "repo": spec["repo"],
            "revision_requested": spec["revision"],
            "revision_resolved": snapshot.name,
            "weights_sha256": weights_sha,
            "dense_sha256": dense_sha,
            "dataset_sha256": MASSIVE_TAR_SHA256,
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "batch_size": args.batch_size,
            "max_length": max_length,
            "max_iter": MAX_ITER,
            "regularization_grid": list(CS),
            "probe_protocols": ["raw", "centered", "labse_official", "labse_official_centered"],
            "selection": "English dev macro-F1 among converged candidates; ties favor smaller C",
            "centering": "English training feature mean only",
        },
        args.out_dir / "metadata.json",
    )


if __name__ == "__main__":
    main()
