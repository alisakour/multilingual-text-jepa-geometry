from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from registry import ALL_PAIRS, CHECKPOINT_SPECS, DATASET_MAX_LENGTH

EXPECTED_PAIRS = {f"{a.upper()}-{b.upper()}" for a, b in ALL_PAIRS}
METRIC_KEYS = ["checkpoint", "pooling", "layer", "language_pair"]
SHIFT_KEYS = ["checkpoint", "pooling", "language_pair"]
OPTIONAL_NULL_NUM_COLS = {"lambda_metadata"}


def _assert_finite_numeric(df: pd.DataFrame) -> None:
    num_cols = [c for c in df.select_dtypes(include="number").columns if c not in OPTIONAL_NULL_NUM_COLS]
    if num_cols:
        assert np.isfinite(df[num_cols]).all().all()


def _load_archived_reference(dataset: str) -> pd.DataFrame:
    if dataset == "mlama":
        p = REPO_ROOT / "checkpoint_dynamics" / "provenance" / "reference_metrics.csv"
        if not p.is_file():
            return pd.DataFrame()
        df = pd.read_csv(p)
        return df.rename(
            columns={
                "reference_knn_pct": "knn_pct_ref",
                "reference_rank_src": "erank_src_ref",
                "reference_rank_en": "erank_tgt_ref",
            }
        )[METRIC_KEYS + ["knn_pct_ref", "erank_src_ref", "erank_tgt_ref"]]

    if dataset == "ntrex":
        frames: List[pd.DataFrame] = []
        for folder in (
            REPO_ROOT / "ntrex_validation" / "results" / "max_length_256",
            REPO_ROOT / "cross_dataset_extension" / "results" / "ntrex_full",
        ):
            if folder.is_dir():
                for path in sorted(folder.glob("*_metrics.csv")):
                    frames.append(pd.read_csv(path))
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=METRIC_KEYS)
        return df.rename(
            columns={
                "knn_pct": "knn_pct_ref",
                "rank_src": "erank_src_ref",
                "rank_en": "erank_tgt_ref",
            }
        )[METRIC_KEYS + ["knn_pct_ref", "erank_src_ref", "erank_tgt_ref"]]

    if dataset == "massive":
        folder = REPO_ROOT / "cross_dataset_extension" / "results" / "massive"
        if not folder.is_dir():
            return pd.DataFrame()
        frames = [pd.read_csv(path) for path in sorted(folder.glob("*_metrics.csv"))]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=METRIC_KEYS)
        return df.rename(
            columns={
                "knn_pct": "knn_pct_ref",
                "rank_src": "erank_src_ref",
                "rank_en": "erank_tgt_ref",
            }
        )[METRIC_KEYS + ["knn_pct_ref", "erank_src_ref", "erank_tgt_ref"]]

    return pd.DataFrame()


def verify_dataset_results(dataset: str, results_dir: Path, subdir_name: str | None = None) -> None:
    ds_dir = results_dir / (subdir_name or dataset)
    metrics = pd.read_csv(ds_dir / "metrics.csv")
    shifts = pd.read_csv(ds_dir / "layer_shifts.csv")
    summary = pd.read_csv(ds_dir / "pair_group_summary.csv")
    contrasts_path = ds_dir / "baseline_contrasts.csv"
    contrasts = pd.read_csv(contrasts_path) if contrasts_path.is_file() else pd.DataFrame()

    assert not metrics.duplicated(METRIC_KEYS).any()
    assert not shifts.duplicated(SHIFT_KEYS).any()
    _assert_finite_numeric(metrics)
    _assert_finite_numeric(shifts)
    _assert_finite_numeric(summary)
    if not contrasts.empty:
        assert not contrasts.duplicated(["checkpoint", "pooling", "language_pair"]).any()
        _assert_finite_numeric(contrasts)

    assert metrics["knn_pct"].between(0.0, 100.0).all()
    assert metrics["unrot_cos"].between(-1.0001, 1.0001).all()
    assert metrics["rot_cos"].between(-1.0001, 1.0001).all()
    assert (metrics[["erank_src", "erank_tgt"]] >= 1.0).all().all()
    for col in (
        "unrot_top1_fwd_pct",
        "unrot_top1_bwd_pct",
        "unrot_top1_bidir_pct",
        "rot_top1_fwd_pct",
        "rot_top1_bwd_pct",
        "rot_top1_bidir_pct",
        "rot_top5_fwd_pct",
        "rot_top5_bwd_pct",
        "rot_top5_bidir_pct",
    ):
        assert metrics[col].between(0.0, 100.0).all()

    np.testing.assert_allclose(metrics["rot_gain"], metrics["rot_cos"] - metrics["unrot_cos"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        metrics["rot_top1_bidir_pct"],
        0.5 * (metrics["rot_top1_fwd_pct"] + metrics["rot_top1_bwd_pct"]),
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        metrics["rot_top5_bidir_pct"],
        0.5 * (metrics["rot_top5_fwd_pct"] + metrics["rot_top5_bwd_pct"]),
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        metrics["unrot_top1_bidir_pct"],
        0.5 * (metrics["unrot_top1_fwd_pct"] + metrics["unrot_top1_bwd_pct"]),
        atol=1e-10,
        rtol=0,
    )

    assert set(metrics["language_pair"].unique()) == EXPECTED_PAIRS
    for ckpt, g in metrics.groupby("checkpoint"):
        has_dense = any(s["checkpoint"] == ckpt and s["has_dense_head"] for s in CHECKPOINT_SPECS)
        expected_rows = 30 if has_dense else 24
        assert len(g) == expected_rows

    m_std = metrics[metrics["pooling"].isin(["cls", "mean"])]
    l9 = m_std[m_std["layer"] == 9].set_index(SHIFT_KEYS)
    l12 = m_std[m_std["layer"] == 12].set_index(SHIFT_KEYS)
    s_idx = shifts.set_index(SHIFT_KEYS).loc[l9.index]
    np.testing.assert_allclose(s_idx["knn_pct_shift"], l12["knn_pct"] - l9["knn_pct"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(s_idx["rot_cos_shift"], l12["rot_cos"] - l9["rot_cos"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        s_idx["rot_top1_bidir_shift"], l12["rot_top1_bidir_pct"] - l9["rot_top1_bidir_pct"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(s_idx["erank_src_shift"], l12["erank_src"] - l9["erank_src"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(s_idx["erank_tgt_shift"], l12["erank_tgt"] - l9["erank_tgt"], atol=1e-10, rtol=0)

    rebuilt_summary = (
        metrics.groupby(["dataset", "debiased", "checkpoint", "group", "pooling", "layer", "pair_type"], as_index=False)[
            [
                "knn_pct",
                "unrot_cos",
                "rot_cos",
                "rot_gain",
                "unrot_top1_bidir_pct",
                "rot_top1_fwd_pct",
                "rot_top1_bwd_pct",
                "rot_top1_bidir_pct",
                "rot_top5_bidir_pct",
                "erank_src",
                "erank_tgt",
            ]
        ]
        .mean()
        .sort_values(["checkpoint", "pooling", "layer", "pair_type"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        summary.sort_values(["checkpoint", "pooling", "layer", "pair_type"]).reset_index(drop=True),
        rebuilt_summary,
        check_dtype=False,
        atol=1e-10,
        rtol=0,
    )

    if subdir_name is None:
        lengths = pd.read_csv(ds_dir / "token_length_audit.csv")
        assert not lengths.duplicated(["checkpoint", "language"]).any()
        assert (lengths["max_length"] == DATASET_MAX_LENGTH[dataset]).all()
        assert ((lengths["max_tokens"] > lengths["max_length"]) == (lengths["n_over_limit"] > 0)).all()
        if dataset in ("ntrex", "massive"):
            non_labse = lengths[lengths["checkpoint"] != "labse"]
            assert (non_labse["n_over_limit"] == 0).all()
            labse_over = lengths[(lengths["checkpoint"] == "labse") & (lengths["n_over_limit"] > 0)]
            if not labse_over.empty:
                for row in labse_over.itertuples(index=False):
                    sys.stderr.write(
                        f"labse truncation ({dataset}/{row.language}): {row.n_over_limit}/{row.n_examples} > {row.max_length} (max={row.max_tokens})\n"
                    )

        for lp in sorted(ds_dir.glob("*_loading.json")):
            loading = json.loads(lp.read_text(encoding="utf-8"))
            assert not loading["missing_keys"]
            assert not loading["mismatched_keys"]
            assert not loading["error_msgs"]

        ref = _load_archived_reference(dataset)
        if not ref.empty and set(metrics["checkpoint"]).intersection(set(ref["checkpoint"])):
            merged = metrics.merge(ref, on=METRIC_KEYS, how="inner", validate="one_to_one")
            assert len(merged) > 0
            assert (merged["knn_pct"] - merged["knn_pct_ref"]).abs().max() <= 0.1
            assert ((merged["erank_src"] - merged["erank_src_ref"]).abs() / merged["erank_src_ref"]).max() <= 0.005
            assert ((merged["erank_tgt"] - merged["erank_tgt_ref"]).abs() / merged["erank_tgt_ref"]).max() <= 0.005


def verify_labse_probe(probe_dir: Path) -> None:
    if not (probe_dir / "scores.csv").is_file():
        return
    scores = pd.read_csv(probe_dir / "scores.csv")
    preds = pd.read_csv(probe_dir / "predictions.csv", dtype={"id": str})
    tuning = pd.read_csv(probe_dir / "dev_tuning.csv")
    lengths = pd.read_csv(probe_dir / "length_audit.csv")
    loading = json.loads((probe_dir / "loading.json").read_text(encoding="utf-8"))

    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    assert not loading["error_msgs"]
    assert ((lengths["max_tokens"] > 128) == (lengths["n_over_128"] > 0)).all()
    labse_over = lengths[lengths["n_over_128"] > 0]
    if not labse_over.empty:
        for row in labse_over.itertuples(index=False):
            sys.stderr.write(
                f"labse probe truncation ({row.split}/{row.language}): {row.n_over_128}/{row.n} > 128 (max={row.max_tokens})\n"
            )

    assert len(scores) == 40
    assert len(tuning) == 50
    assert len(preds) == 40 * 2974
    _assert_finite_numeric(scores)
    _assert_finite_numeric(tuning)

    keys = ["checkpoint", "protocol", "pooling", "layer", "language"]
    assert not scores.duplicated(keys).any()
    assert not preds.duplicated(keys + ["id"]).any()

    for _, group in tuning.groupby(keys[:-1]):
        pool = group[group["converged"]] if group["converged"].any() else group
        best = pool.sort_values(["macro_f1", "C"], ascending=[False, True]).iloc[0]
        assert int(group["selected"].sum()) == 1
        assert bool(best["selected"])

    indexed = scores.set_index(keys)
    selected = tuning[tuning["selected"]].set_index(keys[:-1])
    for key, group in preds.groupby(keys):
        row = indexed.loc[key]
        assert len(group) == 2974
        assert float(row["C"]) == float(selected.loc[key[:-1], "C"])
        acc = 100.0 * float((group["intent"] == group["prediction"]).mean())
        mf1 = 100.0 * float(
            f1_score(
                group["intent"],
                group["prediction"],
                labels=sorted(group["intent"].unique()),
                average="macro",
                zero_division=0,
            )
        )
        assert abs(float(row["accuracy"]) - acc) < 1e-9
        assert abs(float(row["macro_f1"]) - mf1) < 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--dataset", choices=("mlama", "ntrex", "massive", "all"), default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = ("mlama", "ntrex", "massive") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        if (args.results_dir / dataset / "metrics.csv").is_file():
            verify_dataset_results(dataset, args.results_dir)
        if dataset == "mlama" and (args.results_dir / "mlama_debiased" / "metrics.csv").is_file():
            verify_dataset_results("mlama", args.results_dir, subdir_name="mlama_debiased")
    verify_labse_probe(args.results_dir / "massive_probe" / "labse")


if __name__ == "__main__":
    main()
