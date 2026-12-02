from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModel, AutoTokenizer
from transformers import logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from registry import (
    BATCH_SIZE,
    CHECKPOINT_SPECS,
    DATASET_MAX_LENGTH,
    LANGS,
    LAYERS,
    SPEC_BY_ID,
    atomic_csv,
    atomic_json,
    load_dataset,
    sha256_file,
)


def _normalize_loading(loading: Dict[str, Any]) -> Dict[str, List[str]]:
    normalized: Dict[str, List[str]] = {}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        val = loading.get(key, [])
        if isinstance(val, (set, tuple, list)):
            normalized[key] = sorted(str(x) for x in val)
        else:
            normalized[key] = [str(val)] if val else []
    return normalized


def _load_encoder(snapshot: Path, device: str) -> Tuple[Any, Dict[str, List[str]]]:
    kwargs = dict(
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        add_pooling_layer=False,
    )
    try:
        model, loading = AutoModel.from_pretrained(snapshot, dtype=torch.float32, **kwargs)
    except TypeError:
        model, loading = AutoModel.from_pretrained(snapshot, torch_dtype=torch.float32, **kwargs)
    return model.to(device).eval(), _normalize_loading(loading)


def _load_dense_head(snapshot: Path, device: str) -> Tuple[torch.Tensor, torch.Tensor, str]:
    dense_dir = snapshot / "2_Dense"
    cfg_path = dense_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(str(cfg_path))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("activation_function") != "torch.nn.modules.activation.Tanh":
        raise ValueError(f"Unsupported dense activation: {cfg.get('activation_function')}")
    st_path = dense_dir / "model.safetensors"
    bin_path = dense_dir / "pytorch_model.bin"
    if st_path.is_file():
        state = load_safetensors(str(st_path))
        dense_sha = sha256_file(st_path)
    elif bin_path.is_file():
        state = torch.load(bin_path, map_location="cpu", weights_only=True)
        dense_sha = sha256_file(bin_path)
    else:
        raise FileNotFoundError(f"Missing 2_Dense weights under {dense_dir}")
    weight = state["linear.weight"].to(device=device, dtype=torch.float32)
    bias = state["linear.bias"].to(device=device, dtype=torch.float32)
    return weight, bias, dense_sha


@torch.inference_mode()
def extract_language(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    max_length: int,
    batch_size: int,
    device: str,
    dense_head: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, np.ndarray]:
    cls_chunks: Dict[int, List[np.ndarray]] = {layer: [] for layer in LAYERS}
    mean_chunks: Dict[int, List[np.ndarray]] = {layer: [] for layer in LAYERS}
    dense_chunks: List[np.ndarray] = []

    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        states = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"].unsqueeze(-1).float()
        denom = mask.sum(dim=1).clamp(min=1e-9)

        for layer in LAYERS:
            hs = states[layer].float()
            cls_vec = hs[:, 0, :]
            mean_vec = (hs * mask).sum(dim=1) / denom
            cls_chunks[layer].append(cls_vec.cpu().numpy())
            mean_chunks[layer].append(mean_vec.cpu().numpy())
            if dense_head is not None and layer == 12:
                proj = torch.tanh(F.linear(cls_vec, dense_head[0], dense_head[1]))
                proj = F.normalize(proj, p=2, dim=-1)
                dense_chunks.append(proj.cpu().numpy())

    out: Dict[str, np.ndarray] = {
        "cls": np.stack([np.concatenate(cls_chunks[l], axis=0) for l in LAYERS], axis=0).astype(np.float32),
        "mean": np.stack([np.concatenate(mean_chunks[l], axis=0) for l in LAYERS], axis=0).astype(np.float32),
    }
    if dense_head is not None:
        out["cls_dense"] = np.concatenate(dense_chunks, axis=0)[None, :, :].astype(np.float32)
    return out


def _expected_npz_keys(has_dense_head: bool) -> set[str]:
    pools = ("cls", "mean", "cls_dense") if has_dense_head else ("cls", "mean")
    return {f"{lang}_{pool}" for lang in LANGS for pool in pools}


def _atomic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract_checkpoint(
    spec: Dict[str, Any],
    dataset: str,
    df: pd.DataFrame,
    cache_dir: Path,
    out_dir: Path,
    max_length: int,
    batch_size: int,
    device: str,
    overwrite: bool,
) -> None:
    ckpt = spec["checkpoint"]
    ds_cache_dir = cache_dir / dataset
    ds_out_dir = out_dir / dataset
    npz_path = ds_cache_dir / f"{ckpt}.npz"
    meta_path = ds_out_dir / f"{ckpt}_meta.json"
    lengths_path = ds_out_dir / f"{ckpt}_lengths.csv"
    loading_path = ds_out_dir / f"{ckpt}_loading.json"

    if (
        not overwrite
        and npz_path.is_file()
        and meta_path.is_file()
        and lengths_path.is_file()
        and loading_path.is_file()
    ):
        with np.load(npz_path) as existing:
            if _expected_npz_keys(spec["has_dense_head"]).issubset(set(existing.files)):
                return

    snapshot = Path(
        snapshot_download(
            repo_id=spec["repo"],
            revision=spec["revision"],
            allow_patterns=["*.json", "*.model", "*.txt", "model.safetensors", "2_Dense/*"],
        )
    )

    weights_path = snapshot / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(str(weights_path))
    observed_sha = sha256_file(weights_path)
    if spec["weights_sha256"] is not None and observed_sha != spec["weights_sha256"]:
        raise RuntimeError(f"Weight SHA-256 mismatch for {ckpt}: {observed_sha}")

    if ckpt.startswith(("infonce_", "sigreg_")):
        dual_cfg = json.loads((snapshot / "dual_objective_config.json").read_text(encoding="utf-8"))
        expected_loss = ckpt.split("_")[0]
        if float(dual_cfg["lambda_alignment"]) != spec["lambda_metadata"] or dual_cfg["alignment_loss_type"] != expected_loss:
            raise RuntimeError(f"Objective metadata mismatch for {ckpt}")

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)

    length_rows: List[Dict[str, Any]] = []
    for lang in LANGS:
        texts = df[f"stmt_{lang}"].tolist()
        token_ids = tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
        lens = np.array([len(ids) for ids in token_ids], dtype=np.int64)
        n_over = int((lens > max_length).sum())
        length_rows.append(
            {
                "dataset": dataset,
                "checkpoint": ckpt,
                "language": lang,
                "n_examples": len(texts),
                "max_length": max_length,
                "n_over_limit": n_over,
                "pct_over_limit": float(100.0 * n_over / len(texts)),
                "max_tokens": int(lens.max()),
                "mean_tokens": float(lens.mean()),
            }
        )
    atomic_csv(pd.DataFrame(length_rows), lengths_path)

    model, loading = _load_encoder(snapshot, device)
    atomic_json(loading, loading_path)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"Invalid loading state for {ckpt}: {loading}")
    if model.config.num_hidden_layers != 12:
        raise RuntimeError(f"Expected 12 hidden layers for {ckpt}")

    dense_head: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    dense_sha: Optional[str] = None
    if spec["has_dense_head"]:
        w, b, dense_sha = _load_dense_head(snapshot, device)
        dense_head = (w, b)

    arrays: Dict[str, np.ndarray] = {}
    try:
        for lang in LANGS:
            extracted = extract_language(
                model=model,
                tokenizer=tokenizer,
                texts=df[f"stmt_{lang}"].tolist(),
                max_length=max_length,
                batch_size=batch_size,
                device=device,
                dense_head=dense_head,
            )
            for pool, arr in extracted.items():
                arrays[f"{lang}_{pool}"] = arr
    finally:
        del model, tokenizer, dense_head
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _atomic_npz(npz_path, arrays)
    atomic_json(
        {
            "dataset": dataset,
            "checkpoint": ckpt,
            "group": spec["group"],
            "repo": spec["repo"],
            "revision_requested": spec["revision"],
            "revision_resolved": snapshot.name,
            "lambda_metadata": spec["lambda_metadata"],
            "epoch": spec["epoch"],
            "recorded_steps": spec["recorded_steps"],
            "weights_sha256": observed_sha,
            "dense_sha256": dense_sha,
            "has_dense_head": spec["has_dense_head"],
            "layers": list(LAYERS),
            "n_examples": len(df),
            "max_length": max_length,
            "batch_size": batch_size,
            "dtype": "float32",
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        meta_path,
    )


def consolidate_metadata(dataset: str, out_dir: Path) -> None:
    ds_out_dir = out_dir / dataset
    length_frames = [pd.read_csv(p) for p in sorted(ds_out_dir.glob("*_lengths.csv"))]
    if length_frames:
        atomic_csv(pd.concat(length_frames, ignore_index=True), ds_out_dir / "token_length_audit.csv")
    meta_records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ds_out_dir.glob("*_meta.json"))]
    if meta_records:
        atomic_csv(pd.DataFrame(meta_records), ds_out_dir / "extraction_manifest.csv")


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
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    hf_logging.set_verbosity_error()
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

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
        max_length = DATASET_MAX_LENGTH[dataset]
        for spec in specs:
            extract_checkpoint(
                spec=spec,
                dataset=dataset,
                df=df,
                cache_dir=args.cache_dir,
                out_dir=args.out_dir,
                max_length=max_length,
                batch_size=args.batch_size,
                device=device,
                overwrite=args.overwrite,
            )
        consolidate_metadata(dataset, args.out_dir)


if __name__ == "__main__":
    main()
