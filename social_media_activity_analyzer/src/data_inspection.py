"""Phase 3: Dataset Inspection and Understanding for Social Media Chats / Activity Analyzer.

Loads all online datasets (via `src.data_download`), inspects schemas, missing values,
duplicates, preliminary 4-category mapping counts, and generates distribution charts in `reports/`.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Ensure project root is on sys.path when run as `python src/data_inspection.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_download import load_all_datasets_as_dataframes


REPORTS_DIR = PROJECT_ROOT / "reports"

TEXT_COLUMNS = {
    "scam_shield_sms": "text",
    "difraud_sms": "text",
    "difraud_phishing": "text",
    "difraud_job_scams": "text",
    "jigsaw_toxicity": "comment_text",
}

CATEGORY_LABELS = {
    "violence": "Fighting / Violence",
    "fraud": "Fraud / Scams",
    "harassment": "Harassment / Hate",
    "other": "Other / Normal",
}


def map_preliminary_category(dataset_name: str, df: pd.DataFrame) -> pd.Series:
    """Map raw dataset labels into the 4 project categories for inspection."""
    if dataset_name == "scam_shield_sms":
        return df["label"].map({"scam": "fraud", "safe": "other"}).fillna("other")

    if dataset_name.startswith("difraud_"):
        return df["label"].map({1: "fraud", 0: "other"}).fillna("other")

    if dataset_name == "jigsaw_toxicity":
        # Priority order: explicit violence threat -> harassment/toxicity -> normal/other
        toxic_cols = ["toxic", "severe_toxic", "obscene", "insult", "identity_hate"]
        is_threat = df["threat"].fillna(0).astype(int) == 1
        is_harass = df[toxic_cols].fillna(0).astype(int).max(axis=1) == 1

        categories = pd.Series("other", index=df.index)
        categories = categories.where(~is_harass, "harassment")
        categories = categories.where(~is_threat, "violence")
        return categories

    raise ValueError(f"Unknown dataset: {dataset_name}")


def inspect_datasets() -> None:
    """Inspect all datasets, print summary statistics, and save Phase 3 charts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets_map = load_all_datasets_as_dataframes()

    summary_lines: list[str] = []
    source_counts: dict[str, int] = {}
    combined_frames: list[pd.DataFrame] = []

    def log(msg: str = "") -> None:
        print(msg)
        summary_lines.append(msg)

    log("=" * 75)
    log("PHASE 3: DATASET INSPECTION AND UNDERSTANDING")
    log("=" * 75)

    for name, df in datasets_map.items():
        text_col = TEXT_COLUMNS[name]
        source_counts[name] = len(df)

        log(f"\n--- Dataset: {name} ---")
        log(f"Total records: {len(df):,}")
        log("\nColumn names and data types:")
        for col, dtype in df.dtypes.items():
            log(f"  - {col}: {dtype}")

        log("\nMissing values per column:")
        for col, null_cnt in df.isna().sum().items():
            log(f"  - {col}: {int(null_cnt):,}")

        empty_text_cnt = int((df[text_col].fillna("").astype(str).str.strip() == "").sum())
        exact_dup_cnt = int(df.duplicated(subset=[text_col]).sum())
        norm_series = df[text_col].fillna("").astype(str).str.strip().str.lower()
        norm_dup_cnt = int(norm_series.duplicated().sum())

        log(f"Empty/whitespace-only `{text_col}` rows: {empty_text_cnt:,}")
        log(f"Exact duplicate `{text_col}` messages (within dataset): {exact_dup_cnt:,}")
        log(f"Case-insensitive trimmed duplicate messages (within dataset): {norm_dup_cnt:,}")

        if "original_split" in df.columns:
            split_counts = df["original_split"].value_counts().to_dict()
            log(f"Original splits: {split_counts}")

        mapped_cats = map_preliminary_category(name, df)
        cat_counts = mapped_cats.value_counts().to_dict()
        log(f"Preliminary 4-category counts: {cat_counts}")

        log("\nFirst 5 rows (text truncated to 100 chars for readability):")
        preview = df.head(5).copy()
        preview[text_col] = preview[text_col].astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 100)
        log(preview.to_string(index=False))

        combined_frames.append(
            pd.DataFrame(
                {
                    "text": df[text_col].astype(str),
                    "category": mapped_cats,
                    "source_dataset": name,
                }
            )
        )

    combined = pd.concat(combined_frames, ignore_index=True)
    combined["text_norm"] = combined["text"].str.strip().str.lower()
    cross_dups = int(combined.duplicated(subset=["text_norm"]).sum())
    cat_totals = combined["category"].value_counts()

    log("\n" + "=" * 75)
    log("COMBINED RAW OVERVIEW (BEFORE CLEANING)")
    log("=" * 75)
    log(f"Total combined records: {len(combined):,}")
    log(f"Cross-dataset normalized duplicate messages: {cross_dups:,}")
    log("\nCombined category counts:")
    for cat_key in ["violence", "fraud", "harassment", "other"]:
        cnt = int(cat_totals.get(cat_key, 0))
        pct = (cnt / len(combined)) * 100 if len(combined) else 0.0
        log(f"  - {CATEGORY_LABELS[cat_key]} ({cat_key}): {cnt:,} ({pct:.2f}%)")

    # Chart 1: Dataset sizes by source
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    src_df = pd.DataFrame(
        {"Dataset": list(source_counts.keys()), "Records": list(source_counts.values())}
    ).sort_values("Records", ascending=False)
    bars = ax.bar(src_df["Dataset"], src_df["Records"], color="#FFC107", edgecolor="#333333")
    ax.set_title("Phase 3: Records Loaded Online by Source Dataset", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("Source Dataset")
    plt.xticks(rotation=20, ha="right")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h):,}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    chart1_path = REPORTS_DIR / "phase3_source_dataset_sizes.png"
    plt.savefig(chart1_path, dpi=150)
    plt.close(fig)

    # Chart 2: 4-category class distribution
    fig, ax = plt.subplots(figsize=(8.5, 5))
    order = ["violence", "fraud", "harassment", "other"]
    counts_ordered = [int(cat_totals.get(k, 0)) for k in order]
    labels_ordered = [CATEGORY_LABELS[k] for k in order]
    colors = ["#E65100", "#FFC107", "#FFB300", "#FFE082"]
    bars = ax.bar(labels_ordered, counts_ordered, color=colors, edgecolor="#333333")
    ax.set_title("Phase 3: Preliminary 4-Category Distribution (Raw Combined)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Messages")
    plt.xticks(rotation=12, ha="right")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h):,}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    chart2_path = REPORTS_DIR / "phase3_category_distribution.png"
    plt.savefig(chart2_path, dpi=150)
    plt.close(fig)

    summary_path = REPORTS_DIR / "phase3_inspection_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"\n[SAVED] {chart1_path}")
    print(f"[SAVED] {chart2_path}")
    print(f"[SAVED] {summary_path}")
    print("PHASE 3 INSPECTION COMPLETE!")


if __name__ == "__main__":
    inspect_datasets()
