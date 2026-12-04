from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

LANGS: Tuple[str, ...] = ("en", "ar", "zh", "fr")
EN_PAIRS: Tuple[Tuple[str, str], ...] = (("ar", "en"), ("zh", "en"), ("fr", "en"))
NON_EN_PAIRS: Tuple[Tuple[str, str], ...] = (("ar", "fr"), ("ar", "zh"), ("fr", "zh"))
ALL_PAIRS: Tuple[Tuple[str, str], ...] = EN_PAIRS + NON_EN_PAIRS
LAYERS: Tuple[int, ...] = (9, 12)
K: int = 10
N_FOLDS: int = 5
SEED: int = 42
BATCH_SIZE: int = 32

DATASET_MAX_LENGTH: Dict[str, int] = {
    "mlama": 64,
    "ntrex": 256,
    "massive": 128,
}

MLAMA_SHA256: str = "4a8fe28fb1a9ddb73e3431a60a200d80cbf31e0f4dc69967a83469495345404f"

NTREX_REV: str = "468c6b69c7f6a75d31d4743d9daba2af566cc18d"
NTREX_FILES: Dict[str, Tuple[str, str]] = {
    "en": ("newstest2019-src.eng.txt", "ebc28ab1a5b3561d7e6fee2173441a7d2bfa1edd"),
    "ar": ("newstest2019-ref.arb.txt", "bfe5e9fd9f1f89363ff5320a83a487cddf8412e5"),
    "zh": ("newstest2019-ref.zho-CN.txt", "20b794983bd59c10adb16714f9a7d880e8a8fba1"),
    "fr": ("newstest2019-ref.fra.txt", "74d0fa25e19f64580ef1d75d6188bdcd354c5b37"),
}

MASSIVE_URL: str = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
MASSIVE_TAR_SHA256: str = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
MASSIVE_LOCALES: Dict[str, str] = {
    "en": "en-US",
    "ar": "ar-SA",
    "zh": "zh-CN",
    "fr": "fr-FR",
}
MASSIVE_EXPECTED_COUNTS: Dict[str, Tuple[int, int]] = {
    "train": (11514, 60),
    "dev": (2033, 59),
    "test": (2974, 59),
}

CHECKPOINT_SPECS: List[Dict[str, Any]] = [
    {
        "checkpoint": "xlmr_base",
        "group": "baseline_mlm",
        "repo": "FacebookAI/xlm-roberta-base",
        "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
        "lambda_metadata": None,
        "epoch": 0,
        "recorded_steps": 0,
        "weights_sha256": "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
        "has_dense_head": False,
    },
    {
        "checkpoint": "flores_mono15",
        "group": "15lang_flores",
        "repo": "maktzgls/bert-jepa-infonce-monolingual-15lang-flores-flores-15lang-infonce-monolingual",
        "revision": "main",
        "lambda_metadata": 1.0,
        "epoch": 50,
        "recorded_steps": 21950,
        "weights_sha256": "4a35670f66b6da37a2197b74a1aae745ef5a84331e66d0a31553a55cc3d360aa",
        "has_dense_head": False,
    },
    {
        "checkpoint": "flores_biling15",
        "group": "15lang_flores",
        "repo": "maktzgls/bert-jepa-infonce-bilingual-15lang-flores-flores-15lang-infonce-bilingual",
        "revision": "main",
        "lambda_metadata": 1.0,
        "epoch": 50,
        "recorded_steps": 21950,
        "weights_sha256": "ce7f904aef930e7af5eb02a4aa8f29e480a4e712681b6e30b1b013eab0767216",
        "has_dense_head": False,
    },
    {
        "checkpoint": "opus_mono15",
        "group": "15lang_opus",
        "repo": "maktzgls/bert-jepa-infonce-monolingual-15lang-opus100-15lang-infonce-monolingual",
        "revision": "main",
        "lambda_metadata": 1.0,
        "epoch": 10,
        "recorded_steps": 21870,
        "weights_sha256": "641e7b341cdf703cc7b0969a3d4548dc2454a0da53cc5fd72a6c45a9ca00742d",
        "has_dense_head": False,
    },
    {
        "checkpoint": "opus_biling15",
        "group": "15lang_opus",
        "repo": "maktzgls/bert-jepa-infonce-bilingual-15lang-opus100-15lang-infonce-bilingual",
        "revision": "main",
        "lambda_metadata": 1.0,
        "epoch": 10,
        "recorded_steps": 21870,
        "weights_sha256": "cc35ee9adc0c2f83b1e6acdfa528c0314508f206ee1a7f3741d1ede453ffd03b",
        "has_dense_head": False,
    },
    {
        "checkpoint": "infonce_01_e1",
        "group": "5lang_infonce_01",
        "repo": "maktzgls/bert-jepa-infonce-opus100-5lang-infonce",
        "revision": "5d8a2bc46a2a09b8f0b68d1b1990ba14a5c3fe98",
        "lambda_metadata": 0.1,
        "epoch": 1,
        "recorded_steps": 781,
        "weights_sha256": "d9a48955edf1d97d4a9c54bf9408f79e2e9d5e405faf17d881dce38e52a3a406",
        "has_dense_head": False,
    },
    {
        "checkpoint": "infonce_01_e4",
        "group": "5lang_infonce_01",
        "repo": "maktzgls/bert-jepa-infonce-opus100-5lang-infonce",
        "revision": "6cdb7c65d6a636c73033cd72b096bf0fa5e3bdec",
        "lambda_metadata": 0.1,
        "epoch": 4,
        "recorded_steps": 3124,
        "weights_sha256": "b6b0393462abb87bcfff6d7d2eaf9ead00485e997d16463a4870fd0e5669dab7",
        "has_dense_head": False,
    },
    {
        "checkpoint": "infonce_01_e5",
        "group": "5lang_infonce_01",
        "repo": "maktzgls/bert-jepa-infonce-opus100-5lang-infonce",
        "revision": "ca1fe2239c9e22ff746e4e634ec33b15d617414f",
        "lambda_metadata": 0.1,
        "epoch": 5,
        "recorded_steps": 3905,
        "weights_sha256": "d88acfa56ff2459ab2f22a5641e9578227aec90d124a0aca237aeade6eefea11",
        "has_dense_head": False,
    },
    {
        "checkpoint": "infonce_1_e1",
        "group": "5lang_infonce_1",
        "repo": "maktzgls/bert-jepa-infonce-opus100-5lang-infonce",
        "revision": "c3fb7c6a7fc2c36f4648b33c91e2d464e6e237bb",
        "lambda_metadata": 1.0,
        "epoch": 1,
        "recorded_steps": 781,
        "weights_sha256": "9834d94ce2a4a199d1bbb1b6fa77a2d7ba6183e2bc1596763a1865d558ec297e",
        "has_dense_head": False,
    },
    {
        "checkpoint": "infonce_1_e4",
        "group": "5lang_infonce_1",
        "repo": "maktzgls/bert-jepa-infonce-opus100-5lang-infonce",
        "revision": "b9c8111a3f6dbe584103d1f589cce955fae503bc",
        "lambda_metadata": 1.0,
        "epoch": 4,
        "recorded_steps": 3124,
        "weights_sha256": "8944346f6ef54c20e3a42d95e6b0c5bcebd7d5085e4c6333157aee41e542bc91",
        "has_dense_head": False,
    },
    {
        "checkpoint": "sigreg_01_e1",
        "group": "5lang_sigreg_01",
        "repo": "maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg",
        "revision": "42bca7e62db0d8991d38e291e27a2eae567d5358",
        "lambda_metadata": 0.1,
        "epoch": 1,
        "recorded_steps": 3125,
        "weights_sha256": "6d9d552ffcfa2573d752b34016c3d86caf717a7256690030753e08f8273e667c",
        "has_dense_head": False,
    },
    {
        "checkpoint": "sigreg_01_e4",
        "group": "5lang_sigreg_01",
        "repo": "maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg",
        "revision": "b2848e5015557beb65746e3ddc5106b62730f411",
        "lambda_metadata": 0.1,
        "epoch": 4,
        "recorded_steps": 12500,
        "weights_sha256": "bf392d66b980e9c82ad0264e30bc82b4603e91b326acbf8a1f2238d50c4dc482",
        "has_dense_head": False,
    },
    {
        "checkpoint": "sigreg_01_e10",
        "group": "5lang_sigreg_01",
        "repo": "maktzgls/bert-jepa-sigreg-opus100-5lang-sigreg",
        "revision": "f9b40cbb84bf959313155d16fcdaff62176ca3a3",
        "lambda_metadata": 0.1,
        "epoch": 10,
        "recorded_steps": 31250,
        "weights_sha256": "f32f7ba9eb5c21ca41aeaece0617b0f871a420e9e3a91c9aca7a2f118a6c4e58",
        "has_dense_head": False,
    },
    {
        "checkpoint": "me5_base",
        "group": "supervised_upper_bound",
        "repo": "intfloat/multilingual-e5-base",
        "revision": "d128750597153bb5987e10b1c3493a34e5a4502a",
        "lambda_metadata": None,
        "epoch": 0,
        "recorded_steps": 0,
        "weights_sha256": "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7",
        "has_dense_head": False,
    },
    {
        "checkpoint": "labse",
        "group": "supervised_upper_bound",
        "repo": "sentence-transformers/LaBSE",
        "revision": "main",
        "lambda_metadata": None,
        "epoch": 0,
        "recorded_steps": 0,
        "weights_sha256": None,
        "has_dense_head": True,
    },
]

SPEC_BY_ID: Dict[str, Dict[str, Any]] = {s["checkpoint"]: s for s in CHECKPOINT_SPECS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def load_mlama(benchmark_path: Path) -> pd.DataFrame:
    if not benchmark_path.is_file():
        raise FileNotFoundError(str(benchmark_path))
    if sha256_file(benchmark_path) != MLAMA_SHA256:
        raise ValueError("mLAMA SHA-256 mismatch")
    df = pd.read_csv(benchmark_path)
    if len(df) != 1725 or df["relation"].nunique() != 25:
        raise ValueError("Unexpected mLAMA shape")
    required = ["relation"] + [f"stmt_{lang}" for lang in LANGS]
    if df[required].isna().any().any():
        raise ValueError("Missing values in mLAMA")
    return df


def load_ntrex(raw_dir: Path) -> pd.DataFrame:
    ntrex_dir = raw_dir / "ntrex"
    ntrex_dir.mkdir(parents=True, exist_ok=True)
    cols: Dict[str, List[str]] = {}
    for lang, (fname, expected_blob) in NTREX_FILES.items():
        local_path = ntrex_dir / fname
        if not local_path.is_file():
            url = f"https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/{NTREX_REV}/NTREX-128/{fname}"
            _atomic_download(url, local_path)
        raw = local_path.read_bytes()
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode("utf-8") + raw).hexdigest()
        if blob != expected_blob:
            raise ValueError(f"NTREX blob SHA-1 mismatch for {fname}")
        lines = raw.decode("utf-8-sig").splitlines()
        if len(lines) != 1997 or any(not line.strip() for line in lines):
            raise ValueError(f"Unexpected NTREX lines for {fname}")
        cols[f"stmt_{lang}"] = lines
    return pd.DataFrame(cols)


def load_massive(raw_dir: Path, partition: str = "test") -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / "amazon-massive-dataset-1.1.tar.gz"
    if not tar_path.is_file():
        _atomic_download(MASSIVE_URL, tar_path)
    if sha256_file(tar_path) != MASSIVE_TAR_SHA256:
        raise ValueError("MASSIVE archive SHA-256 mismatch")
    by_lang: Dict[str, Dict[str, Dict[str, str]]] = {lang: {} for lang in MASSIVE_LOCALES}
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        for lang, locale in MASSIVE_LOCALES.items():
            matches = [name for name in members if name.endswith(f"/{locale}.jsonl")]
            if not matches:
                raise FileNotFoundError(f"Missing {locale}.jsonl in archive")
            f_obj = tf.extractfile(members[matches[0]])
            if f_obj is None:
                raise RuntimeError(f"Cannot read {locale}.jsonl")
            for raw_line in f_obj:
                item = json.loads(raw_line.decode("utf-8"))
                if item.get("partition") == partition:
                    by_lang[lang][str(item["id"])] = {
                        "utt": str(item["utt"]).strip(),
                        "intent": str(item["intent"]).strip(),
                        "scenario": str(item["scenario"]).strip(),
                    }
    common_ids = sorted(
        set.intersection(*(set(by_lang[lang].keys()) for lang in MASSIVE_LOCALES)),
        key=lambda x: int(x) if x.isdigit() else x,
    )
    rows: List[Dict[str, str]] = []
    for uid in common_ids:
        intent = by_lang["en"][uid]["intent"]
        scenario = by_lang["en"][uid]["scenario"]
        if any(by_lang[lang][uid]["intent"] != intent for lang in MASSIVE_LOCALES):
            raise ValueError(f"Intent mismatch for id={uid}")
        rows.append(
            {
                "id": uid,
                "intent": intent,
                "scenario": scenario,
                "stmt_en": by_lang["en"][uid]["utt"],
                "stmt_ar": by_lang["ar"][uid]["utt"],
                "stmt_zh": by_lang["zh"][uid]["utt"],
                "stmt_fr": by_lang["fr"][uid]["utt"],
            }
        )
    df = pd.DataFrame(rows)
    if partition in MASSIVE_EXPECTED_COUNTS:
        expected_n, expected_intents = MASSIVE_EXPECTED_COUNTS[partition]
        if len(df) != expected_n or df["intent"].nunique() != expected_intents:
            raise ValueError(f"Unexpected MASSIVE {partition} shape")
    return df


def load_dataset(dataset: str, raw_dir: Path, mlama_benchmark: Optional[Path] = None) -> pd.DataFrame:
    if dataset == "mlama":
        if mlama_benchmark is None:
            raise ValueError("--mlama-benchmark is required for dataset=mlama")
        return load_mlama(mlama_benchmark)
    if dataset == "ntrex":
        return load_ntrex(raw_dir)
    if dataset == "massive":
        return load_massive(raw_dir, partition="test")
    raise ValueError(f"Unknown dataset: {dataset}")


def audit_uniqueness(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    n = len(df)
    for lang in LANGS:
        col = df[f"stmt_{lang}"]
        n_unique = int(col.nunique())
        n_dup = int(n - n_unique)
        rows.append(
            {
                "dataset": dataset,
                "language": lang,
                "n_examples": n,
                "n_unique": n_unique,
                "n_duplicates": n_dup,
                "pct_duplicates": float(100.0 * n_dup / n),
            }
        )
    return pd.DataFrame(rows)
