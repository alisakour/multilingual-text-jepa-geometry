from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from registry import (
    ALL_PAIRS,
    CHECKPOINT_SPECS,
    EN_PAIRS,
    K,
    LANGS,
    LAYERS,
    N_FOLDS,
    SEED,
    SPEC_BY_ID,
    atomic_csv,
    audit_uniqueness,
    load_dataset,
)


def compute_effective_rank(z: np.ndarray) -> float:
    z_f64 = np.asarray(z, dtype=np.float64)
    z_c = z_f64 - z_f64.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z_c, compute_uv=False)
    p = s / (float(np.sum(s)) + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_neighbors(z: np.ndarray, k: int = K) -> np.ndarray:
    z_f64 = np.asarray(z, dtype=np.float64)
    z_c = z_f64 - z_f64.mean(axis=0, keepdims=True)
    z_n = z_c / (np.linalg.norm(z_c, axis=1, keepdims=True) + 1e-8)
    sim = z_n @ z_n.T
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1)[:, :k]


def fit_apply_relation_debiasing(
    z_tr: np.ndarray,
    rel_tr: np.ndarray,
    z_te: Optional[np.ndarray] = None,
    rel_te: Optional[np.ndarray] = None,
) -> Any:
    z_tr_out = np.zeros_like(z_tr, dtype=np.float64)
    rel_means: Dict[Any, np.ndarray] = {}
    global_mean = z_tr.mean(axis=0, keepdims=True)

    for rel in np.unique(rel_tr):
        mask_tr = rel_tr == rel
        mu_r = z_tr[mask_tr].mean(axis=0, keepdims=True) if int(np.sum(mask_tr)) > 1 else global_mean
        rel_means[rel] = mu_r
        z_tr_out[mask_tr] = z_tr[mask_tr] - mu_r

    if z_te is None or rel_te is None:
        return z_tr_out

    z_te_out = np.zeros_like(z_te, dtype=np.float64)
    for rel in np.unique(rel_te):
        mask_te = rel_te == rel
        mu_r = rel_means.get(rel, global_mean)
        z_te_out[mask_te] = z_te[mask_te] - mu_r
    return z_tr_out, z_te_out


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(diff == 0.0):
        return 1.0
    return float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)


def _se(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def _apply_fdr(df: pd.DataFrame, p_col: str, q_col: str, group_cols: Optional[List[str]] = None) -> None:
    if df.empty:
        return
    df[q_col] = np.nan
    if not group_cols:
        _, q_vals, _, _ = multipletests(df[p_col].to_numpy(dtype=np.float64), method="fdr_bh")
        df[q_col] = q_vals
        return
    for _, idx in df.groupby(group_cols).groups.items():
        p_vals = df.loc[idx, p_col].to_numpy(dtype=np.float64)
        _, q_vals, _, _ = multipletests(p_vals, method="fdr_bh")
        df.loc[idx, q_col] = q_vals


def compute_pair_instance_metrics(
    z_src: np.ndarray,
    z_tgt: np.ndarray,
    nn_src: np.ndarray,
    nn_tgt: np.ndarray,
    folds: List[np.ndarray],
    relations: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    n = len(z_src)
    z_src_f = np.asarray(z_src, dtype=np.float64)
    z_tgt_f = np.asarray(z_tgt, dtype=np.float64)

    knn_i = (nn_src[:, :, None] == nn_tgt[:, None, :]).any(axis=2).mean(axis=1) * 100.0

    unrot_cos_i = np.zeros(n, dtype=np.float64)
    rot_cos_i = np.zeros(n, dtype=np.float64)
    unrot_top1_fwd_i = np.zeros(n, dtype=np.float64)
    unrot_top1_bwd_i = np.zeros(n, dtype=np.float64)
    rot_top1_fwd_i = np.zeros(n, dtype=np.float64)
    rot_top1_bwd_i = np.zeros(n, dtype=np.float64)
    rot_top5_fwd_i = np.zeros(n, dtype=np.float64)
    rot_top5_bwd_i = np.zeros(n, dtype=np.float64)

    for te_idx in folds:
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[te_idx] = False
        tr_idx = np.where(tr_mask)[0]

        if relations is not None:
            z1_tr_raw, z1_te_raw = fit_apply_relation_debiasing(
                z_src_f[tr_idx], relations[tr_idx], z_src_f[te_idx], relations[te_idx]
            )
            z2_tr_raw, z2_te_raw = fit_apply_relation_debiasing(
                z_tgt_f[tr_idx], relations[tr_idx], z_tgt_f[te_idx], relations[te_idx]
            )
        else:
            z1_tr_raw, z1_te_raw = z_src_f[tr_idx], z_src_f[te_idx]
            z2_tr_raw, z2_te_raw = z_tgt_f[tr_idx], z_tgt_f[te_idx]

        mu1_tr = z1_tr_raw.mean(axis=0, keepdims=True)
        mu2_tr = z2_tr_raw.mean(axis=0, keepdims=True)

        z1_tr = z1_tr_raw - mu1_tr
        z2_tr = z2_tr_raw - mu2_tr
        z1_tr = z1_tr / (np.linalg.norm(z1_tr, axis=1, keepdims=True) + 1e-8)
        z2_tr = z2_tr / (np.linalg.norm(z2_tr, axis=1, keepdims=True) + 1e-8)

        z1_te = z1_te_raw - mu1_tr
        z2_te = z2_te_raw - mu2_tr
        z1_te = z1_te / (np.linalg.norm(z1_te, axis=1, keepdims=True) + 1e-8)
        z2_te = z2_te / (np.linalg.norm(z2_te, axis=1, keepdims=True) + 1e-8)

        idx = np.arange(len(te_idx))
        true_col = idx[:, None]

        unrot_cos_i[te_idx] = np.sum(z1_te * z2_te, axis=1)
        sims_unrot = z1_te @ z2_te.T
        unrot_top1_fwd_i[te_idx] = (np.argmax(sims_unrot, axis=1) == idx).astype(np.float64) * 100.0
        unrot_top1_bwd_i[te_idx] = (np.argmax(sims_unrot.T, axis=1) == idx).astype(np.float64) * 100.0

        r_fold, _ = orthogonal_procrustes(z1_tr, z2_tr)
        z1_te_rot = z1_te @ r_fold
        rot_cos_i[te_idx] = np.sum(z1_te_rot * z2_te, axis=1)

        sims_rot = z1_te_rot @ z2_te.T
        ranks_fwd = np.argsort(-sims_rot, axis=1)
        ranks_bwd = np.argsort(-sims_rot.T, axis=1)

        rot_top1_fwd_i[te_idx] = (ranks_fwd[:, 0] == idx).astype(np.float64) * 100.0
        rot_top1_bwd_i[te_idx] = (ranks_bwd[:, 0] == idx).astype(np.float64) * 100.0
        rot_top5_fwd_i[te_idx] = np.any(ranks_fwd[:, :5] == true_col, axis=1).astype(np.float64) * 100.0
        rot_top5_bwd_i[te_idx] = np.any(ranks_bwd[:, :5] == true_col, axis=1).astype(np.float64) * 100.0

    return {
        "knn_i": knn_i,
        "unrot_cos_i": unrot_cos_i,
        "rot_cos_i": rot_cos_i,
        "rot_gain_i": rot_cos_i - unrot_cos_i,
        "unrot_top1_fwd_i": unrot_top1_fwd_i,
        "unrot_top1_bwd_i": unrot_top1_bwd_i,
        "unrot_top1_bidir_i": 0.5 * (unrot_top1_fwd_i + unrot_top1_bwd_i),
        "rot_top1_fwd_i": rot_top1_fwd_i,
        "rot_top1_bwd_i": rot_top1_bwd_i,
        "rot_top1_bidir_i": 0.5 * (rot_top1_fwd_i + rot_top1_bwd_i),
        "rot_top5_fwd_i": rot_top5_fwd_i,
        "rot_top5_bwd_i": rot_top5_bwd_i,
        "rot_top5_bidir_i": 0.5 * (rot_top5_fwd_i + rot_top5_bwd_i),
    }


def evaluate_dataset(
    dataset: str,
    df: pd.DataFrame,
    specs: List[Dict[str, Any]],
    cache_dir: Path,
    out_dir: Path,
    k: int,
    n_folds: int,
    seed: int,
    relations: Optional[np.ndarray] = None,
    subdir_name: Optional[str] = None,
) -> None:
    ds_cache_dir = cache_dir / dataset
    ds_out_dir = out_dir / (subdir_name or dataset)
    ds_out_dir.mkdir(parents=True, exist_ok=True)

    n = len(df)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = list(np.array_split(perm, n_folds))
    fold_pool_mean = float(np.mean([len(f) for f in folds]))

    atomic_csv(audit_uniqueness(df, dataset), ds_out_dir / "uniqueness_audit.csv")

    metric_rows: List[Dict[str, Any]] = []
    instance_store: Dict[Tuple[str, str, int, str], Dict[str, np.ndarray]] = {}
    rank_store: Dict[Tuple[str, str, int, str], float] = {}

    for spec in specs:
        ckpt = spec["checkpoint"]
        npz_path = ds_cache_dir / f"{ckpt}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(str(npz_path))

        with np.load(npz_path) as data:
            pool_specs: List[Tuple[str, Tuple[int, ...]]] = [("cls", LAYERS), ("mean", LAYERS)]
            if f"{LANGS[0]}_cls_dense" in data.files:
                pool_specs.append(("cls_dense", (12,)))

            for pool, pool_layers in pool_specs:
                for layer_idx, layer in enumerate(pool_layers):
                    reps: Dict[str, np.ndarray] = {}
                    nns: Dict[str, np.ndarray] = {}
                    eranks: Dict[str, float] = {}

                    for lang in LANGS:
                        arr = data[f"{lang}_{pool}"][layer_idx]
                        if len(arr) != n:
                            raise ValueError(f"Row count mismatch for {dataset}/{ckpt}/{lang}_{pool}")
                        base = fit_apply_relation_debiasing(arr.astype(np.float64), relations) if relations is not None else arr
                        reps[lang] = arr
                        nns[lang] = compute_neighbors(base, k=k)
                        eranks[lang] = compute_effective_rank(base)
                        rank_store[(ckpt, pool, layer, lang)] = eranks[lang]

                    for src, tgt in ALL_PAIRS:
                        pair_label = f"{src.upper()}-{tgt.upper()}"
                        pair_type = "en_centric" if (src, tgt) in EN_PAIRS else "non_en"
                        inst = compute_pair_instance_metrics(
                            z_src=reps[src],
                            z_tgt=reps[tgt],
                            nn_src=nns[src],
                            nn_tgt=nns[tgt],
                            folds=folds,
                            relations=relations,
                        )
                        instance_store[(ckpt, pool, layer, pair_label)] = {
                            "knn_i": inst["knn_i"],
                            "unrot_cos_i": inst["unrot_cos_i"],
                            "rot_cos_i": inst["rot_cos_i"],
                            "rot_top1_fwd_i": inst["rot_top1_fwd_i"],
                            "rot_top1_bidir_i": inst["rot_top1_bidir_i"],
                            "rot_top5_bidir_i": inst["rot_top5_bidir_i"],
                        }
                        metric_rows.append(
                            {
                                "dataset": dataset,
                                "debiased": relations is not None,
                                "checkpoint": ckpt,
                                "group": spec["group"],
                                "lambda_metadata": spec["lambda_metadata"],
                                "epoch": spec["epoch"],
                                "recorded_steps": spec["recorded_steps"],
                                "pooling": pool,
                                "layer": layer,
                                "language_pair": pair_label,
                                "pair_type": pair_type,
                                "src_lang": src,
                                "tgt_lang": tgt,
                                "n_examples": n,
                                "fold_pool_mean": fold_pool_mean,
                                "knn_pct": float(inst["knn_i"].mean()),
                                "knn_se": _se(inst["knn_i"]),
                                "unrot_cos": float(inst["unrot_cos_i"].mean()),
                                "unrot_cos_se": _se(inst["unrot_cos_i"]),
                                "rot_cos": float(inst["rot_cos_i"].mean()),
                                "rot_cos_se": _se(inst["rot_cos_i"]),
                                "rot_gain": float(inst["rot_gain_i"].mean()),
                                "rot_gain_se": _se(inst["rot_gain_i"]),
                                "unrot_top1_fwd_pct": float(inst["unrot_top1_fwd_i"].mean()),
                                "unrot_top1_bwd_pct": float(inst["unrot_top1_bwd_i"].mean()),
                                "unrot_top1_bidir_pct": float(inst["unrot_top1_bidir_i"].mean()),
                                "rot_top1_fwd_pct": float(inst["rot_top1_fwd_i"].mean()),
                                "rot_top1_bwd_pct": float(inst["rot_top1_bwd_i"].mean()),
                                "rot_top1_bidir_pct": float(inst["rot_top1_bidir_i"].mean()),
                                "rot_top5_fwd_pct": float(inst["rot_top5_fwd_i"].mean()),
                                "rot_top5_bwd_pct": float(inst["rot_top5_bwd_i"].mean()),
                                "rot_top5_bidir_pct": float(inst["rot_top5_bidir_i"].mean()),
                                "erank_src": eranks[src],
                                "erank_tgt": eranks[tgt],
                            }
                        )

    metrics_df = pd.DataFrame(metric_rows)
    atomic_csv(metrics_df, ds_out_dir / "metrics.csv")

    shift_rows: List[Dict[str, Any]] = []
    for spec in specs:
        ckpt = spec["checkpoint"]
        for pool in ("cls", "mean"):
            for src, tgt in ALL_PAIRS:
                pair_label = f"{src.upper()}-{tgt.upper()}"
                pair_type = "en_centric" if (src, tgt) in EN_PAIRS else "non_en"
                k9 = (ckpt, pool, 9, pair_label)
                k12 = (ckpt, pool, 12, pair_label)
                if k9 not in instance_store or k12 not in instance_store:
                    continue
                v9 = instance_store[k9]
                v12 = instance_store[k12]
                r_src_9 = rank_store[(ckpt, pool, 9, src)]
                r_src_12 = rank_store[(ckpt, pool, 12, src)]
                r_tgt_9 = rank_store[(ckpt, pool, 9, tgt)]
                r_tgt_12 = rank_store[(ckpt, pool, 12, tgt)]
                shift_rows.append(
                    {
                        "dataset": dataset,
                        "debiased": relations is not None,
                        "checkpoint": ckpt,
                        "group": spec["group"],
                        "lambda_metadata": spec["lambda_metadata"],
                        "epoch": spec["epoch"],
                        "recorded_steps": spec["recorded_steps"],
                        "pooling": pool,
                        "language_pair": pair_label,
                        "pair_type": pair_type,
                        "knn_pct_l9": float(v9["knn_i"].mean()),
                        "knn_pct_l12": float(v12["knn_i"].mean()),
                        "knn_pct_shift": float((v12["knn_i"] - v9["knn_i"]).mean()),
                        "knn_pct_shift_se": _se(v12["knn_i"] - v9["knn_i"]),
                        "knn_shift_p": _paired_wilcoxon_p(v12["knn_i"], v9["knn_i"]),
                        "unrot_cos_l9": float(v9["unrot_cos_i"].mean()),
                        "unrot_cos_l12": float(v12["unrot_cos_i"].mean()),
                        "unrot_cos_shift": float((v12["unrot_cos_i"] - v9["unrot_cos_i"]).mean()),
                        "rot_cos_l9": float(v9["rot_cos_i"].mean()),
                        "rot_cos_l12": float(v12["rot_cos_i"].mean()),
                        "rot_cos_shift": float((v12["rot_cos_i"] - v9["rot_cos_i"]).mean()),
                        "rot_cos_shift_se": _se(v12["rot_cos_i"] - v9["rot_cos_i"]),
                        "rot_cos_shift_p": _paired_wilcoxon_p(v12["rot_cos_i"], v9["rot_cos_i"]),
                        "rot_top1_bidir_l9": float(v9["rot_top1_bidir_i"].mean()),
                        "rot_top1_bidir_l12": float(v12["rot_top1_bidir_i"].mean()),
                        "rot_top1_bidir_shift": float((v12["rot_top1_bidir_i"] - v9["rot_top1_bidir_i"]).mean()),
                        "rot_top1_bidir_shift_se": _se(v12["rot_top1_bidir_i"] - v9["rot_top1_bidir_i"]),
                        "rot_top1_bidir_shift_p": _paired_wilcoxon_p(v12["rot_top1_bidir_i"], v9["rot_top1_bidir_i"]),
                        "rot_top5_bidir_l9": float(v9["rot_top5_bidir_i"].mean()),
                        "rot_top5_bidir_l12": float(v12["rot_top5_bidir_i"].mean()),
                        "rot_top5_bidir_shift": float((v12["rot_top5_bidir_i"] - v9["rot_top5_bidir_i"]).mean()),
                        "erank_src_l9": r_src_9,
                        "erank_src_l12": r_src_12,
                        "erank_src_shift": r_src_12 - r_src_9,
                        "erank_tgt_l9": r_tgt_9,
                        "erank_tgt_l12": r_tgt_12,
                        "erank_tgt_shift": r_tgt_12 - r_tgt_9,
                    }
                )

    shifts_df = pd.DataFrame(shift_rows)
    for col in ("knn_shift_p", "rot_cos_shift_p", "rot_top1_bidir_shift_p"):
        stem = col[:-2]
        _apply_fdr(shifts_df, col, f"{stem}_q_by_pair_type", ["pooling", "pair_type"])
        _apply_fdr(shifts_df, col, f"{stem}_q_all", ["pooling"])
    atomic_csv(shifts_df, ds_out_dir / "layer_shifts.csv")

    contrast_rows: List[Dict[str, Any]] = []
    if any(s["checkpoint"] == "xlmr_base" for s in specs):
        for spec in specs:
            ckpt = spec["checkpoint"]
            if ckpt == "xlmr_base":
                continue
            pools = ("cls", "mean", "cls_dense") if spec["has_dense_head"] else ("cls", "mean")
            for pool in pools:
                base_pool = "mean" if pool == "mean" else "cls"
                for src, tgt in ALL_PAIRS:
                    pair_label = f"{src.upper()}-{tgt.upper()}"
                    pair_type = "en_centric" if (src, tgt) in EN_PAIRS else "non_en"
                    k_mod = (ckpt, pool, 12, pair_label)
                    k_base = ("xlmr_base", base_pool, 12, pair_label)
                    if k_mod not in instance_store or k_base not in instance_store:
                        continue
                    vm = instance_store[k_mod]
                    vb = instance_store[k_base]
                    contrast_rows.append(
                        {
                            "dataset": dataset,
                            "debiased": relations is not None,
                            "checkpoint": ckpt,
                            "group": spec["group"],
                            "pooling": pool,
                            "baseline_checkpoint": "xlmr_base",
                            "baseline_pooling": base_pool,
                            "language_pair": pair_label,
                            "pair_type": pair_type,
                            "knn_diff_pp": float((vm["knn_i"] - vb["knn_i"]).mean()),
                            "knn_diff_se": _se(vm["knn_i"] - vb["knn_i"]),
                            "knn_diff_p": _paired_wilcoxon_p(vm["knn_i"], vb["knn_i"]),
                            "rot_cos_diff": float((vm["rot_cos_i"] - vb["rot_cos_i"]).mean()),
                            "rot_cos_diff_se": _se(vm["rot_cos_i"] - vb["rot_cos_i"]),
                            "rot_cos_diff_p": _paired_wilcoxon_p(vm["rot_cos_i"], vb["rot_cos_i"]),
                            "rot_top1_bidir_diff_pp": float((vm["rot_top1_bidir_i"] - vb["rot_top1_bidir_i"]).mean()),
                            "rot_top1_bidir_diff_se": _se(vm["rot_top1_bidir_i"] - vb["rot_top1_bidir_i"]),
                            "rot_top1_bidir_diff_p": _paired_wilcoxon_p(vm["rot_top1_bidir_i"], vb["rot_top1_bidir_i"]),
                        }
                    )

    contrasts_df = pd.DataFrame(contrast_rows)
    if not contrasts_df.empty:
        for col in ("knn_diff_p", "rot_cos_diff_p", "rot_top1_bidir_diff_p"):
            stem = col[:-2]
            _apply_fdr(contrasts_df, col, f"{stem}_q_by_pair_type", ["baseline_pooling", "pair_type"])
            _apply_fdr(contrasts_df, col, f"{stem}_q_all", ["baseline_pooling"])
        atomic_csv(contrasts_df, ds_out_dir / "baseline_contrasts.csv")

    summary_cols = [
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
    pair_summary = (
        metrics_df.groupby(["dataset", "debiased", "checkpoint", "group", "pooling", "layer", "pair_type"], as_index=False)[
            summary_cols
        ]
        .mean()
        .sort_values(["checkpoint", "pooling", "layer", "pair_type"])
    )
    atomic_csv(pair_summary, ds_out_dir / "pair_group_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("mlama", "ntrex", "massive", "all"), default="all")
    parser.add_argument(
        "--mlama-benchmark",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "mlama_quad_parallel_benchmark.csv",
    )
    parser.add_argument("--raw-dir", type=Path, default=SCRIPT_DIR / "data_raw")
    parser.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / "cache")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--checkpoint", action="append", default=None)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mlama-debiased", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint:
        unknown = set(args.checkpoint) - set(SPEC_BY_ID)
        if unknown:
            raise ValueError(f"Unknown checkpoints: {sorted(unknown)}")
        specs = [SPEC_BY_ID[c] for c in args.checkpoint]
    else:
        specs = CHECKPOINT_SPECS

    datasets = ("mlama", "ntrex", "massive") if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        df = load_dataset(dataset, args.raw_dir, args.mlama_benchmark)
        evaluate_dataset(
            dataset=dataset,
            df=df,
            specs=specs,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            k=args.k,
            n_folds=args.n_folds,
            seed=args.seed,
            relations=None,
            subdir_name=dataset,
        )
        if dataset == "mlama" and args.mlama_debiased:
            evaluate_dataset(
                dataset=dataset,
                df=df,
                specs=specs,
                cache_dir=args.cache_dir,
                out_dir=args.out_dir,
                k=args.k,
                n_folds=args.n_folds,
                seed=args.seed,
                relations=df["relation"].to_numpy(),
                subdir_name="mlama_debiased",
            )


if __name__ == "__main__":
    main()
