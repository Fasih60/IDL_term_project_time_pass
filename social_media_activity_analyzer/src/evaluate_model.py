"""Phase 6 + DL Comparison: Held-Out Test Set Evaluation Across Traditional ML & Deep Learning.

Evaluates all available saved models on the untouched `datasets/processed/test.csv` (12,090 rows):
- TF-IDF + Logistic Regression
- TF-IDF + Calibrated Linear SVM
- TF-IDF + Random Forest
- PyTorch BiLSTM (when `models/bilstm/` checkpoint exists)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import ModelManager, ModelUnavailableError  # noqa: E402
from src.preprocessing import CATEGORY_ORDER, clean_text  # noqa: E402


PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRADITIONAL_SPECS = [
    ("logistic_regression", "TF-IDF + Logistic Regression"),
    ("linear_svm_calibrated", "TF-IDF + Calibrated Linear SVM"),
    ("random_forest", "TF-IDF + Random Forest"),
]

DL_SPECS = [
    ("bilstm", "PyTorch BiLSTM"),
]


def compute_fp_fn_per_class(cm: np.ndarray, labels: list[str]) -> list[dict[str, Any]]:
    """Compute TP, FP, FN, and TN for each class from a confusion matrix."""
    total = int(cm.sum())
    rows: list[dict[str, Any]] = []
    for idx, label in enumerate(labels):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        rows.append(
            {
                "category": label,
                "support": int(cm[idx, :].sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return rows


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    labels: list[str],
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Multiclass Brier Score."""
    cat_to_idx = {c: i for i, c in enumerate(labels)}
    y_idx = np.array([cat_to_idx[str(c)] for c in y_true])
    y_onehot = np.eye(len(labels))[y_idx]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_idx).astype(float)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if mask.any():
            ece += (mask.sum() / len(y_idx)) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece), brier


def evaluate_all_models() -> dict[str, Any]:
    """Run full evaluation on `test.csv` across Traditional ML and available DL models."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    test_df["raw_text"] = test_df["raw_text"].fillna("").astype(str)
    # Apply runtime clean_text() so test evaluation matches production inference preprocessing
    test_df["cleaned_text"] = test_df["raw_text"].map(clean_text)
    test_df["category"] = test_df["category"].astype(str)

    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

    X_test = vectorizer.transform(test_df["cleaned_text"])
    y_test = test_df["category"]

    report_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        report_lines.append(msg)

    log("=" * 78)
    log("PHASE 6 + DL: HELD-OUT TEST SET EVALUATION")
    log("=" * 78)
    log(f"Test set records: {len(test_df):,}")

    comparison_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}
    per_model_reports: dict[str, dict[str, Any]] = {}
    per_model_fp_fn: dict[str, list[dict[str, Any]]] = {}
    evaluated_specs: list[tuple[str, str]] = []

    def record_model_eval(key: str, display_name: str, preds: Any, probs: np.ndarray | None = None) -> None:
        evaluated_specs.append((key, display_name))
        acc = float(accuracy_score(y_test, preds))
        macro_p = float(precision_score(y_test, preds, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, preds, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        weighted_p = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        weighted_r = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        ece, brier = (
            compute_calibration_metrics(probs, y_test.to_numpy(), CATEGORY_ORDER)
            if probs is not None
            else (0.0, 0.0)
        )

        cls_dict = classification_report(
            y_test, preds, labels=CATEGORY_ORDER, output_dict=True, zero_division=0
        )
        cls_text = classification_report(
            y_test, preds, labels=CATEGORY_ORDER, digits=4, zero_division=0
        )
        cm = confusion_matrix(y_test, preds, labels=CATEGORY_ORDER)
        fp_fn_rows = compute_fp_fn_per_class(cm, CATEGORY_ORDER)

        confusion_matrices[key] = cm
        per_model_reports[key] = cls_dict
        per_model_fp_fn[key] = fp_fn_rows

        comparison_rows.append(
            {
                "model_key": key,
                "model_name": display_name,
                "accuracy": acc,
                "macro_precision": macro_p,
                "macro_recall": macro_r,
                "macro_f1": macro_f1,
                "weighted_precision": weighted_p,
                "weighted_recall": weighted_r,
                "weighted_f1": weighted_f1,
                "ece": ece,
                "multiclass_brier": brier,
                "violence_precision": float(cls_dict["violence"]["precision"]),
                "violence_recall": float(cls_dict["violence"]["recall"]),
                "violence_f1": float(cls_dict["violence"]["f1-score"]),
                "fraud_f1": float(cls_dict["fraud"]["f1-score"]),
                "harassment_f1": float(cls_dict["harassment"]["f1-score"]),
                "other_f1": float(cls_dict["other"]["f1-score"]),
            }
        )

        log("\n" + "-" * 78)
        log(f"MODEL: {display_name} ({key})")
        log("-" * 78)
        log(
            f"Accuracy: {acc:.4f} | Macro Precision: {macro_p:.4f} | "
            f"Macro Recall: {macro_r:.4f} | Macro F1: {macro_f1:.4f} | "
            f"Weighted F1: {weighted_f1:.4f} | ECE: {ece:.4f} | Brier: {brier:.4f}"
        )
        log("\nClassification Report:")
        log(cls_text)
        log("Confusion Matrix (rows=actual, cols=predicted, order=" + str(CATEGORY_ORDER) + "):")
        log(pd.DataFrame(cm, index=CATEGORY_ORDER, columns=CATEGORY_ORDER).to_string())
        log("\nFalse Positives / False Negatives per Category:")
        log(pd.DataFrame(fp_fn_rows).to_string(index=False))

        actual_susp = y_test != "other"
        pred_susp = pd.Series(preds, index=y_test.index) != "other"
        susp_fp = int((~actual_susp & pred_susp).sum())
        susp_fn = int((actual_susp & ~pred_susp).sum())
        log(
            f"\nSuspicious-vs-Normal Error Summary -> "
            f"False Positives (normal flagged suspicious): {susp_fp:,} | "
            f"False Negatives (suspicious missed as normal): {susp_fn:,}"
        )

    # 1. Traditional ML models
    for key, display_name in TRADITIONAL_SPECS:
        model = joblib.load(MODELS_DIR / f"{key}.joblib")
        preds = model.predict(X_test)
        probs_raw = model.predict_proba(X_test)
        cls_order = list(getattr(model, "classes_", CATEGORY_ORDER))
        probs_ordered = probs_raw[:, [cls_order.index(c) for c in CATEGORY_ORDER]]
        record_model_eval(key, display_name, preds, probs=probs_ordered)

    # 2. Deep Learning models (when trained checkpoints are available)
    manager = ModelManager(MODELS_DIR)
    for key, display_name in DL_SPECS:
        try:
            predictor = manager.get_predictor(key)
            print(f"\nEvaluating {display_name} on {len(test_df):,} test messages...")
            batch_preds = predictor.predict_batch(test_df["raw_text"].tolist())
            probs_dl = batch_preds[
                ["prob_violence", "prob_fraud", "prob_harassment", "prob_other"]
            ].to_numpy(dtype=float)
            record_model_eval(
                key, display_name, batch_preds["predicted_category"].to_numpy(), probs=probs_dl
            )
        except ModelUnavailableError as exc:
            log(f"\n[SKIPPED] {display_name}: {exc}")

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values("macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    comparison_df.to_csv(REPORTS_DIR / "phase6_test_comparison.csv", index=False)

    # Highlight overall top Macro F1 winner while preserving Logistic Regression baseline key
    best_overall_key = str(comparison_df.iloc[0]["model_key"])
    best_overall_name = str(comparison_df.iloc[0]["model_name"])
    baseline_key = metadata.get("best_model_key", "logistic_regression")

    best_cls = per_model_reports[best_overall_key]
    best_fp_fn = {row["category"]: row for row in per_model_fp_fn[best_overall_key]}
    best_per_class_rows = []
    for cat in CATEGORY_ORDER:
        best_per_class_rows.append(
            {
                "category": cat,
                "precision": float(best_cls[cat]["precision"]),
                "recall": float(best_cls[cat]["recall"]),
                "f1_score": float(best_cls[cat]["f1-score"]),
                "support": int(best_cls[cat]["support"]),
                "tp": best_fp_fn[cat]["tp"],
                "fp": best_fp_fn[cat]["fp"],
                "fn": best_fp_fn[cat]["fn"],
            }
        )
    pd.DataFrame(best_per_class_rows).to_csv(REPORTS_DIR / "phase6_best_model_per_class.csv", index=False)

    # Chart 1: Model comparison bar chart
    sns.set_theme(style="whitegrid")
    metrics_to_plot = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    plot_df = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=metrics_to_plot,
        var_name="Metric",
        value_name="Score",
    )
    plot_df["Metric"] = plot_df["Metric"].map(
        {
            "accuracy": "Accuracy",
            "macro_precision": "Macro Precision",
            "macro_recall": "Macro Recall",
            "macro_f1": "Macro F1",
        }
    )

    fig, ax = plt.subplots(figsize=(max(10, 2.4 * len(evaluated_specs)), 5.4))
    palette = ["#FFF176", "#FFD54F", "#FFB300", "#E65100"]
    sns.barplot(
        data=plot_df,
        x="model_name",
        y="Score",
        hue="Metric",
        palette=palette,
        edgecolor="#333333",
        ax=ax,
    )
    ax.set_ylim(0, 1.09)
    ax.set_title("Test Set Performance Comparison: Traditional ML vs Deep Learning", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score (0.0 - 1.0)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.xticks(rotation=12, ha="right")
    plt.legend(title="Metric", loc="upper right")
    plt.tight_layout()
    chart_comp_path = REPORTS_DIR / "phase6_model_comparison_chart.png"
    plt.savefig(chart_comp_path, dpi=150)
    plt.close(fig)

    # Chart 2: Side-by-side normalized confusion matrices for all evaluated models
    n_models = len(evaluated_specs)
    fig, axes = plt.subplots(1, n_models, figsize=(4.8 * n_models, 4.6))
    if n_models == 1:
        axes = [axes]
    for ax, (key, display_name) in zip(axes, evaluated_specs):
        cm = confusion_matrices[key]
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm[r, c]:,}\n({cm_norm[r, c]*100:.1f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="YlOrBr",
            vmin=0.0,
            vmax=1.0,
            xticklabels=CATEGORY_ORDER,
            yticklabels=CATEGORY_ORDER,
            cbar=False,
            ax=ax,
        )
        ax.set_title(display_name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Test Set Confusion Matrices (Counts & Row Recall %)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    chart_cms_path = REPORTS_DIR / "phase6_confusion_matrices.png"
    plt.savefig(chart_cms_path, dpi=150)
    plt.close(fig)

    # Chart 3: Best model confusion matrix
    best_cm = confusion_matrices[best_overall_key]
    best_cm_norm = best_cm.astype(float) / np.maximum(best_cm.sum(axis=1, keepdims=True), 1)
    annot_best = np.empty_like(best_cm, dtype=object)
    for r in range(best_cm.shape[0]):
        for c in range(best_cm.shape[1]):
            annot_best[r, c] = f"{best_cm[r, c]:,}\n({best_cm_norm[r, c]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    sns.heatmap(
        best_cm_norm,
        annot=annot_best,
        fmt="",
        cmap="YlOrBr",
        vmin=0.0,
        vmax=1.0,
        xticklabels=CATEGORY_ORDER,
        yticklabels=CATEGORY_ORDER,
        ax=ax,
    )
    ax.set_title(f"Top Macro-F1 Model Confusion Matrix: {best_overall_name}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    plt.tight_layout()
    chart_best_cm_path = REPORTS_DIR / "phase6_best_confusion_matrix.png"
    plt.savefig(chart_best_cm_path, dpi=150)
    plt.close(fig)

    summary_payload = {
        "test_size": int(len(test_df)),
        "selected_best_model_key": best_overall_key,
        "selected_best_model_name": best_overall_name,
        "baseline_model_key": baseline_key,
        "selection_criterion": "Macro F1-score (balances rare violence class alongside majority classes)",
        "model_comparison": comparison_rows,
        "best_model_per_class": best_per_class_rows,
        "best_model_confusion_matrix": best_cm.tolist(),
        "categories": CATEGORY_ORDER,
    }
    (REPORTS_DIR / "phase6_evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "phase6_evaluation_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("TEST SET MODEL COMPARISON SUMMARY")
    print("=" * 78)
    print(
        comparison_df[
            ["model_name", "accuracy", "macro_precision", "macro_recall", "macro_f1", "violence_f1"]
        ].to_string(index=False)
    )
    print("EVALUATION COMPLETE!")
    return summary_payload


if __name__ == "__main__":
    evaluate_all_models()
