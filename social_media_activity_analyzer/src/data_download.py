"""Phase 2: Online dataset loading for Social Media Chats / Activity Analyzer.

Loads open, non-gated English public datasets directly from Hugging Face via Python
without manual browser downloads:
1. `rasheq/scam-shield-sms` (CC-BY-4.0) -> Fraud / Scams & Other (Normal)
2. `difraud/difraud` (`sms`, `phishing`, `job_scams`, MIT) -> Fraud / Scams & Other (Normal)
3. `Arsive/toxicity_classification_jigsaw` (Apache-2.0, train+validation) -> Violence (`threat`),
   Harassment/Hate (`toxic`/`severe_toxic`/`obscene`/`insult`/`identity_hate`), & Other (Normal)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"

DIFRAUD_SUBSETS = ("sms", "phishing", "job_scams")


def load_scam_shield_sms(streaming: bool = False) -> Any:
    """Load `rasheq/scam-shield-sms` (English SMS scam vs. safe, CC-BY-4.0)."""
    return load_dataset("rasheq/scam-shield-sms", streaming=streaming)


def load_difraud_subsets(
    subsets: tuple[str, ...] = DIFRAUD_SUBSETS,
    streaming: bool = False,
) -> dict[str, Any]:
    """Load selected `difraud/difraud` domains directly from JSONL files (MIT license).

    `difraud/difraud` contains a legacy `difraud.py` loading script that `datasets>=3`
    blocks when called by repo name alone, so we load the official `.jsonl` files directly.
    """
    loaded: dict[str, Any] = {}
    base_url = "https://huggingface.co/datasets/difraud/difraud/resolve/main"
    for subset in subsets:
        data_files = {
            "train": f"{base_url}/{subset}/train.jsonl",
            "validation": f"{base_url}/{subset}/validation.jsonl",
            "test": f"{base_url}/{subset}/test.jsonl",
        }
        loaded[subset] = load_dataset("json", data_files=data_files, streaming=streaming)
    return loaded


def load_jigsaw_english_toxicity(streaming: bool = False) -> DatasetDict | Any:
    """Load `Arsive/toxicity_classification_jigsaw` labeled splits (`train` & `validation`)."""
    if streaming:
        return {
            "train": load_dataset("Arsive/toxicity_classification_jigsaw", split="train", streaming=True),
            "validation": load_dataset("Arsive/toxicity_classification_jigsaw", split="validation", streaming=True),
        }
    return DatasetDict(
        {
            "train": load_dataset("Arsive/toxicity_classification_jigsaw", split="train"),
            "validation": load_dataset("Arsive/toxicity_classification_jigsaw", split="validation"),
        }
    )


def _dataset_to_dataframe(ds_dict_or_ds: Any, split_col: str = "original_split") -> pd.DataFrame:
    """Convert a non-streaming Dataset or DatasetDict into a single pandas DataFrame."""
    if isinstance(ds_dict_or_ds, Dataset):
        return ds_dict_or_ds.to_pandas()

    frames: list[pd.DataFrame] = []
    for split_name, split_ds in ds_dict_or_ds.items():
        df = split_ds.to_pandas()
        df[split_col] = split_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_all_datasets_as_dataframes() -> dict[str, pd.DataFrame]:
    """Load all verified online datasets into pandas DataFrames (cached automatically by HF)."""
    dataframes: dict[str, pd.DataFrame] = {}

    dataframes["scam_shield_sms"] = _dataset_to_dataframe(load_scam_shield_sms(streaming=False))

    for subset_name, ds_dict in load_difraud_subsets(streaming=False).items():
        df = _dataset_to_dataframe(ds_dict)
        df["domain"] = subset_name
        dataframes[f"difraud_{subset_name}"] = df

    dataframes["jigsaw_toxicity"] = _dataset_to_dataframe(load_jigsaw_english_toxicity(streaming=False))
    return dataframes


def run_stream_check(sample_size: int = 3) -> None:
    """Verify online access to each open dataset by streaming a tiny sample."""
    print("=== Running Online Streaming Verification (4-Category Setup) ===")

    scam_ds = load_scam_shield_sms(streaming=True)["train"]
    scam_samples = [row for _, row in zip(range(sample_size), scam_ds)]
    print(f"[OK] rasheq/scam-shield-sms (streamed {len(scam_samples)} rows). Keys: {list(scam_samples[0].keys())}")

    for subset in DIFRAUD_SUBSETS:
        d_ds = load_difraud_subsets(subsets=(subset,), streaming=True)[subset]["train"]
        d_samples = [row for _, row in zip(range(sample_size), d_ds)]
        print(f"[OK] difraud/difraud [{subset}] (streamed {len(d_samples)} rows). Keys: {list(d_samples[0].keys())}")

    jigsaw_ds = load_jigsaw_english_toxicity(streaming=True)["train"]
    jigsaw_samples = [row for _, row in zip(range(sample_size), jigsaw_ds)]
    print(f"[OK] Arsive/toxicity_classification_jigsaw (streamed {len(jigsaw_samples)} rows). Keys: {list(jigsaw_samples[0].keys())}")


def save_raw_snapshots() -> None:
    """Optionally save local CSV snapshots into `datasets/raw/`."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in load_all_datasets_as_dataframes().items():
        out_path = RAW_DIR / f"{name}.csv"
        df.to_csv(out_path, index=False)
        print(f"[SAVED] {out_path.name} ({len(df):,} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Load open English datasets online from Hugging Face."
    )
    parser.add_argument(
        "--mode",
        choices=("stream-check", "save-raw"),
        default="stream-check",
        help="`stream-check` verifies online access; `save-raw` exports CSV snapshots to datasets/raw/.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "stream-check":
        run_stream_check()
    else:
        save_raw_snapshots()
