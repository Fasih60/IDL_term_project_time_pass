"""Phase 5: Feature Extraction, Model Training, Hyperparameter Tuning, and Model Persistence.

Trains and compares three ML models using TF-IDF features:
1. TF-IDF + Logistic Regression
2. TF-IDF + Linear Support Vector Machine (calibrated with Platt/sigmoid scaling)
3. TF-IDF + Random Forest Classifier

Model selection is performed strictly on the `validation` split using Macro F1-score
so rare high-risk classes (such as `violence`) count equally alongside majority classes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import CATEGORY_ORDER, build_train_only_anchor_df, clean_text


PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_processed_splits(
    include_anchors: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load `train.csv`, `train_balanced.csv`, and `validation.csv` from `datasets/processed/`."""
    train_full = pd.read_csv(PROCESSED_DIR / "train.csv")
    train_bal = pd.read_csv(PROCESSED_DIR / "train_balanced.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    for df in (train_full, train_bal, val_df, test_df):
        df["raw_text"] = df["raw_text"].fillna("").astype(str)
        df["cleaned_text"] = df["raw_text"].map(clean_text)
        df["category"] = df["category"].astype(str)

    if include_anchors:
        forbidden = set(val_df["cleaned_text"]) | set(test_df["cleaned_text"])
        anchors = build_train_only_anchor_df(forbidden_cleaned=forbidden)
        if not anchors.empty:
            # Repeat compact conversational anchors inside full train (~1% of rows)
            # so SMS/Jigsaw domain priors don't overwhelm everyday greetings or negated threats.
            full_anchors = pd.concat([anchors] * 15, ignore_index=True)
            train_full = pd.concat([train_full, full_anchors], ignore_index=True)
            train_bal = pd.concat([train_bal, pd.concat([anchors] * 3, ignore_index=True)], ignore_index=True)

    return train_full, train_bal, val_df


def build_tfidf_vectorizer() -> FeatureUnion:
    """Create hybrid Word (1,2) + Char-wb (3,5) TF-IDF features for typo/leetspeak robustness."""
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def score_on_validation(model: Any, X_val: Any, y_val: pd.Series) -> dict[str, float]:
    """Compute key validation metrics for model comparison and selection."""
    preds = model.predict(X_val)
    report = classification_report(
        y_val, preds, labels=CATEGORY_ORDER, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_val, preds)),
        "macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_val, preds, average="weighted", zero_division=0)),
        "violence_f1": float(report["violence"]["f1-score"]),
        "fraud_f1": float(report["fraud"]["f1-score"]),
        "harassment_f1": float(report["harassment"]["f1-score"]),
        "other_f1": float(report["other"]["f1-score"]),
    }


def save_artifacts(
    vectorizer: TfidfVectorizer,
    models: dict[str, Any],
    best_model_key: str,
    comparison_df: pd.DataFrame,
    tuning_logs: list[dict[str, Any]],
) -> None:
    """Save vectorizer, all candidate models, best model, and metadata to `models/`."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    for key, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{key}.joblib")

    joblib.dump(models[best_model_key], MODELS_DIR / "best_model.joblib")

    best_row = comparison_df.loc[comparison_df["model_key"] == best_model_key].iloc[0].to_dict()
    metadata = {
        "best_model_key": best_model_key,
        "best_model_name": best_row["model_name"],
        "selection_metric": "validation_macro_f1",
        "validation_metrics": {
            k: float(best_row[k])
            for k in (
                "accuracy",
                "macro_f1",
                "weighted_f1",
                "violence_f1",
                "fraud_f1",
                "harassment_f1",
                "other_f1",
            )
        },
        "categories": CATEGORY_ORDER,
        "probabilities_calibrated": True,
        "preprocessing": {
            "use_lemmatization": True,
            "leetspeak_normalization": True,
            "tfidf_word_ngram_range": [1, 2],
            "tfidf_word_max_features": 30000,
            "tfidf_char_ngram_range": [3, 5],
            "tfidf_char_max_features": 20000,
        },
        "tuning_trials": tuning_logs,
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    comparison_df.to_csv(REPORTS_DIR / "phase5_model_comparison.csv", index=False)


def load_saved_artifacts(
    model_filename: str = "best_model.joblib",
) -> tuple[TfidfVectorizer, Any, dict[str, Any]]:
    """Load saved TF-IDF vectorizer, trained model, and metadata from `models/`."""
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    model = joblib.load(MODELS_DIR / model_filename)
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return vectorizer, model, metadata


def train_and_select_models() -> pd.DataFrame:
    """Train, tune, compare, and persist all Phase 5 models."""
    print("=" * 75)
    print("PHASE 5: MODEL TRAINING, TUNING, AND VALIDATION SELECTION")
    print("=" * 75)

    train_full, train_bal, val_df = load_processed_splits()
    print(
        f"Loaded splits -> train_full: {len(train_full):,} | "
        f"train_balanced: {len(train_bal):,} | validation: {len(val_df):,}"
    )

    # Fit TF-IDF strictly on training text to prevent data leakage
    vectorizer = build_tfidf_vectorizer()
    X_train_full = vectorizer.fit_transform(train_full["cleaned_text"])
    y_train_full = train_full["category"]

    X_train_bal = vectorizer.transform(train_bal["cleaned_text"])
    y_train_bal = train_bal["category"]

    X_val = vectorizer.transform(val_df["cleaned_text"])
    y_val = val_df["category"]

    n_feats = len(vectorizer.get_feature_names_out())
    print(f"Hybrid Word+Char TF-IDF Vocabulary Size: {n_feats:,} features")

    tuning_logs: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. TF-IDF + Logistic Regression (Hyperparameter tuning on C & split)
    # ------------------------------------------------------------------
    print("\n[1/3] Tuning Logistic Regression...")
    best_lr_model = None
    best_lr_score = -1.0
    best_lr_params: dict[str, Any] = {}

    for train_variant, X_tr, y_tr in (
        ("full", X_train_full, y_train_full),
        ("balanced", X_train_bal, y_train_bal),
    ):
        for c_val in (0.5, 1.0, 2.0, 5.0, 10.0):
            t0 = time.perf_counter()
            lr = LogisticRegression(
                C=c_val,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )
            lr.fit(X_tr, y_tr)
            train_preds = lr.predict(X_tr)
            train_acc = float(accuracy_score(y_tr, train_preds))
            train_macro_f1 = float(f1_score(y_tr, train_preds, average="macro", zero_division=0))
            metrics = score_on_validation(lr, X_val, y_val)
            elapsed = time.perf_counter() - t0
            trial = {
                "model": "logistic_regression",
                "train_variant": train_variant,
                "C": c_val,
                "seconds": round(elapsed, 2),
                "train_accuracy": train_acc,
                "train_macro_f1": train_macro_f1,
                **metrics,
            }
            tuning_logs.append(trial)
            print(
                f"  LR (split={train_variant:8s}, C={c_val:<4}) -> "
                f"val_macro_f1={metrics['macro_f1']:.4f}, violence_f1={metrics['violence_f1']:.4f}, "
                f"acc={metrics['accuracy']:.4f}, train_acc={train_acc:.4f} ({elapsed:.1f}s)"
            )
            if metrics["macro_f1"] > best_lr_score:
                best_lr_score = metrics["macro_f1"]
                best_lr_model = lr
                best_lr_params = {
                    "train_variant": train_variant,
                    "C": c_val,
                    "train_accuracy": train_acc,
                    "train_macro_f1": train_macro_f1,
                    **metrics,
                }

    trained_models["logistic_regression"] = best_lr_model
    comparison_rows.append(
        {
            "model_key": "logistic_regression",
            "model_name": f"TF-IDF + Logistic Regression (C={best_lr_params['C']}, {best_lr_params['train_variant']})",
            "accuracy": best_lr_params["accuracy"],
            "macro_f1": best_lr_params["macro_f1"],
            "weighted_f1": best_lr_params["weighted_f1"],
            "violence_f1": best_lr_params["violence_f1"],
            "fraud_f1": best_lr_params["fraud_f1"],
            "harassment_f1": best_lr_params["harassment_f1"],
            "other_f1": best_lr_params["other_f1"],
        }
    )

    # ------------------------------------------------------------------
    # 2. TF-IDF + Calibrated Linear SVM (tune C directly on calibrated CV)
    # ------------------------------------------------------------------
    print("\n[2/3] Tuning Calibrated Linear SVM (LinearSVC + Sigmoid CV)...")
    best_cal_svm = None
    best_svm_score = -1.0
    best_svm_params: dict[str, Any] = {}

    for train_variant, X_tr, y_tr in (
        ("full", X_train_full, y_train_full),
        ("balanced", X_train_bal, y_train_bal),
    ):
        for c_val in (0.25, 0.5, 1.0, 2.0):
            t0 = time.perf_counter()
            cal_svm = CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=c_val, class_weight="balanced", random_state=42
                ),
                method="sigmoid",
                cv=3,
            )
            cal_svm.fit(X_tr, y_tr)
            cal_metrics = score_on_validation(cal_svm, X_val, y_val)
            elapsed = time.perf_counter() - t0
            print(
                f"  Calibrated LinearSVC (split={train_variant:8s}, C={c_val:<4}) -> "
                f"val_macro_f1={cal_metrics['macro_f1']:.4f}, violence_f1={cal_metrics['violence_f1']:.4f}, "
                f"acc={cal_metrics['accuracy']:.4f} ({elapsed:.1f}s)"
            )
            tuning_logs.append(
                {
                    "model": "linear_svm_calibrated",
                    "train_variant": train_variant,
                    "C": c_val,
                    "seconds": round(elapsed, 2),
                    **cal_metrics,
                }
            )
            if cal_metrics["macro_f1"] > best_svm_score:
                best_svm_score = cal_metrics["macro_f1"]
                best_cal_svm = cal_svm
                best_svm_params = {"train_variant": train_variant, "C": c_val, **cal_metrics}

    trained_models["linear_svm_calibrated"] = best_cal_svm
    comparison_rows.append(
        {
            "model_key": "linear_svm_calibrated",
            "model_name": f"TF-IDF + Calibrated Linear SVM (C={best_svm_params['C']}, {best_svm_params['train_variant']})",
            "accuracy": best_svm_params["accuracy"],
            "macro_f1": best_svm_params["macro_f1"],
            "weighted_f1": best_svm_params["weighted_f1"],
            "violence_f1": best_svm_params["violence_f1"],
            "fraud_f1": best_svm_params["fraud_f1"],
            "harassment_f1": best_svm_params["harassment_f1"],
            "other_f1": best_svm_params["other_f1"],
        }
    )

    # ------------------------------------------------------------------
    # 3. TF-IDF + Random Forest (trained on balanced split for efficiency)
    # ------------------------------------------------------------------
    print("\n[3/3] Tuning Random Forest...")
    best_rf_model = None
    best_rf_score = -1.0
    best_rf_params: dict[str, Any] = {}

    for n_est, max_d in ((150, 40), (200, 80), (200, None)):
        t0 = time.perf_counter()
        rf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )
        rf.fit(X_train_bal, y_train_bal)
        metrics = score_on_validation(rf, X_val, y_val)
        elapsed = time.perf_counter() - t0
        trial = {
            "model": "random_forest",
            "train_variant": "balanced",
            "n_estimators": n_est,
            "max_depth": max_d,
            "seconds": round(elapsed, 2),
            **metrics,
        }
        tuning_logs.append(trial)
        print(
            f"  RF (n_estimators={n_est}, max_depth={str(max_d):4s}) -> "
            f"val_macro_f1={metrics['macro_f1']:.4f}, violence_f1={metrics['violence_f1']:.4f}, "
            f"acc={metrics['accuracy']:.4f} ({elapsed:.1f}s)"
        )
        if metrics["macro_f1"] > best_rf_score:
            best_rf_score = metrics["macro_f1"]
            best_rf_model = rf
            best_rf_params = {"n_estimators": n_est, "max_depth": max_d, **metrics}

    trained_models["random_forest"] = best_rf_model
    comparison_rows.append(
        {
            "model_key": "random_forest",
            "model_name": (
                f"TF-IDF + Random Forest (n={best_rf_params['n_estimators']}, "
                f"depth={best_rf_params['max_depth']}, balanced)"
            ),
            "accuracy": best_rf_params["accuracy"],
            "macro_f1": best_rf_params["macro_f1"],
            "weighted_f1": best_rf_params["weighted_f1"],
            "violence_f1": best_rf_params["violence_f1"],
            "fraud_f1": best_rf_params["fraud_f1"],
            "harassment_f1": best_rf_params["harassment_f1"],
            "other_f1": best_rf_params["other_f1"],
        }
    )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    best_model_key = str(comparison_df.iloc[0]["model_key"])

    print("\n" + "=" * 75)
    print("VALIDATION MODEL COMPARISON (SORTED BY MACRO F1)")
    print("=" * 75)
    print(comparison_df.to_string(index=False))
    print(f"\nSelected Best Model (Validation Macro F1): {comparison_df.iloc[0]['model_name']}")

    save_artifacts(vectorizer, trained_models, best_model_key, comparison_df, tuning_logs)

    # Verify load_saved_artifacts works cleanly
    loaded_vec, loaded_model, loaded_meta = load_saved_artifacts()
    sample_pred = loaded_model.predict(loaded_vec.transform(["send money now verify bank account"]))[0]
    sample_probs = loaded_model.predict_proba(loaded_vec.transform(["send money now verify bank account"]))[0]
    print(
        f"\n[VERIFIED LOAD] Best model `{loaded_meta['best_model_key']}` loaded from disk -> "
        f"smoke-test pred=`{sample_pred}`, max_prob={max(sample_probs):.3f}"
    )
    print("PHASE 5 TRAINING COMPLETE!")
    return comparison_df


if __name__ == "__main__":
    train_and_select_models()
