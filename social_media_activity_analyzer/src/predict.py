"""Phase 7 + DL Extension: Unified Prediction System for Traditional ML & Deep Learning.

Supports:
- `logistic_regression` (Default TF-IDF + Logistic Regression)
- `bilstm` (PyTorch Embedding -> BiLSTM -> Dropout -> Dense -> Softmax)

Caches loaded models once per process, preserves calibrated/softmax probability
outputs, flags uncertain/suspicious messages for human review, and attaches the
ethical disclaimer and prediction timestamp.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import CATEGORY_ORDER, clean_text


MODELS_DIR = PROJECT_ROOT / "models"

CATEGORY_DISPLAY_NAMES = {
    "violence": "Fighting / Violence-Related",
    "fraud": "Fraud / Scam / Suspicious Financial",
    "harassment": "Harassment / Bullying / Hate Speech",
    "other": "Other / Normal / Unclear",
}

ETHICAL_DISCLAIMER = (
    "Notice: Automated predictions are preliminary indicators for human review only. "
    "They are not proof of wrongdoing, guilt, or criminal activity."
)

SUPPORTED_MODELS = ("logistic_regression", "bilstm")

MODEL_LABELS = {
    "logistic_regression": "TF-IDF + Logistic Regression",
    "bilstm": "PyTorch BiLSTM",
}


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model checkpoint or runtime dependency is missing."""


def utc_timestamp_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PredictionResult:
    """Structured prediction output for a single message."""

    raw_text: str
    cleaned_text: str
    predicted_category: str
    display_category: str
    confidence: float
    second_category: str
    second_confidence: float
    probabilities: dict[str, float]
    is_uncertain: bool
    needs_human_review: bool
    review_status: str
    warning_message: str
    disclaimer: str
    top_tokens: list[dict[str, Any]] | None = None
    model_key: str = "logistic_regression"
    model_name: str = MODEL_LABELS["logistic_regression"]
    prediction_timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_result_from_probabilities(
    *,
    raw_text: str,
    cleaned: str,
    prob_map: dict[str, float] | None,
    confidence_threshold: float,
    margin_threshold: float,
    model_key: str,
    model_name: str,
    pred_label: str | None = None,
    top_tokens: list[dict[str, Any]] | None = None,
) -> PredictionResult:
    """Shared probability, uncertainty, human-review, and disclaimer builder."""
    ts = utc_timestamp_iso()
    if not cleaned.strip():
        empty_probs = {cat: 0.0 for cat in CATEGORY_ORDER}
        return PredictionResult(
            raw_text=raw_text,
            cleaned_text="",
            predicted_category="other",
            display_category=CATEGORY_DISPLAY_NAMES["other"],
            confidence=0.0,
            second_category="other",
            second_confidence=0.0,
            probabilities=empty_probs,
            is_uncertain=True,
            needs_human_review=True,
            review_status="Needs Human Review (Unclear / Empty Text)",
            warning_message=(
                "Warning: Message is empty or contains no analyzable words after cleaning. "
                "Marked as Unclear for human review."
            ),
            disclaimer=ETHICAL_DISCLAIMER,
            top_tokens=[],
            model_key=model_key,
            model_name=model_name,
            prediction_timestamp=ts,
        )

    if prob_map is not None:
        ordered_probs = {cat: float(prob_map.get(cat, 0.0)) for cat in CATEGORY_ORDER}
        sorted_items = sorted(ordered_probs.items(), key=lambda x: x[1], reverse=True)
        top_cat, top_prob = sorted_items[0]
        second_cat, second_prob = sorted_items[1]
        margin = top_prob - second_prob
        is_uncertain = (
            (top_prob < confidence_threshold)
            or (margin < margin_threshold)
            or (top_cat == "other" and second_prob >= 0.25)
        )
    else:
        top_cat = str(pred_label or "other")
        top_prob = float("nan")
        second_cat = "other"
        second_prob = float("nan")
        ordered_probs = {cat: float("nan") for cat in CATEGORY_ORDER}
        is_uncertain = True

    if is_uncertain:
        needs_review = True
        review_status = "Needs Human Review (Uncertain Prediction)"
        if np.isnan(top_prob):
            warning = "Warning: Model does not provide calibrated probabilities; marked for human review."
        else:
            warning = (
                f"Warning: Uncertain prediction ({top_prob*100:.1f}% for "
                f"'{CATEGORY_DISPLAY_NAMES[top_cat]}', close to '{CATEGORY_DISPLAY_NAMES[second_cat]}' "
                f"at {second_prob*100:.1f}%). Marked for human review."
            )
    elif top_cat != "other":
        needs_review = True
        review_status = "Flagged for Human Review"
        warning = (
            f"Suspicious content indicator detected ({CATEGORY_DISPLAY_NAMES[top_cat]}, "
            f"{top_prob*100:.1f}% confidence). Human review required before any action."
        )
    else:
        needs_review = False
        review_status = "Likely Normal (No Review Needed)"
        warning = ""

    return PredictionResult(
        raw_text=raw_text,
        cleaned_text=cleaned,
        predicted_category=top_cat,
        display_category=CATEGORY_DISPLAY_NAMES.get(top_cat, top_cat),
        confidence=0.0 if np.isnan(top_prob) else round(float(top_prob), 4),
        second_category=second_cat,
        second_confidence=0.0 if np.isnan(second_prob) else round(float(second_prob), 4),
        probabilities={
            k: (0.0 if np.isnan(v) else round(float(v), 4)) for k, v in ordered_probs.items()
        },
        is_uncertain=is_uncertain,
        needs_human_review=needs_review,
        review_status=review_status,
        warning_message=warning,
        disclaimer=ETHICAL_DISCLAIMER,
        top_tokens=top_tokens or [],
        model_key=model_key,
        model_name=model_name,
        prediction_timestamp=ts,
    )


def _rows_from_results(results: list[PredictionResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame(
            columns=[
                "raw_text",
                "cleaned_text",
                "predicted_category",
                "display_category",
                "confidence",
                "is_uncertain",
                "needs_human_review",
                "review_status",
                "warning_message",
                "model_key",
                "model_name",
                "prediction_timestamp",
            ]
        )
    rows = []
    for res in results:
        rows.append(
            {
                "raw_text": res.raw_text,
                "cleaned_text": res.cleaned_text,
                "predicted_category": res.predicted_category,
                "display_category": res.display_category,
                "confidence": res.confidence,
                "prob_violence": res.probabilities["violence"],
                "prob_fraud": res.probabilities["fraud"],
                "prob_harassment": res.probabilities["harassment"],
                "prob_other": res.probabilities["other"],
                "is_uncertain": res.is_uncertain,
                "needs_human_review": res.needs_human_review,
                "review_status": res.review_status,
                "warning_message": res.warning_message,
                "model_key": res.model_key,
                "model_name": res.model_name,
                "prediction_timestamp": res.prediction_timestamp,
            }
        )
    return pd.DataFrame(rows)


def _safe_raw_list(texts: Iterable[Any]) -> list[str]:
    return [
        "" if t is None or (isinstance(t, float) and pd.isna(t)) else str(t)
        for t in texts
    ]


class ActivityPredictor:
    """Traditional ML predictor (default TF-IDF + Logistic Regression)."""

    model_key = "logistic_regression"

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        model_filename: str = "best_model.joblib",
        confidence_threshold: float = 0.60,
        margin_threshold: float = 0.15,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

        vectorizer_path = self.models_dir / "tfidf_vectorizer.joblib"
        model_path = self.models_dir / model_filename
        metadata_path = self.models_dir / "model_metadata.json"

        if not vectorizer_path.exists() or not model_path.exists():
            raise ModelUnavailableError(
                f"Saved model artifacts not found in `{self.models_dir}`. "
                "Please run Phase 5 (`python src/train_model.py`) first."
            )

        self.vectorizer = joblib.load(vectorizer_path)
        self.model = joblib.load(model_path)
        self.metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )
        self.model_name = self.metadata.get("best_model_name", MODEL_LABELS[self.model_key])
        self.model_classes = [str(c) for c in getattr(self.model, "classes_", CATEGORY_ORDER)]
        self.supports_probabilities = hasattr(self.model, "predict_proba")
        self.feature_names = (
            self.vectorizer.get_feature_names_out()
            if hasattr(self.vectorizer, "get_feature_names_out")
            else None
        )

    def _explain_top_tokens(
        self, X_row: Any, target_category: str, top_k: int = 6
    ) -> list[dict[str, Any]]:
        if (
            self.feature_names is None
            or not hasattr(self.model, "coef_")
            or target_category not in self.model_classes
        ):
            return []

        cls_idx = self.model_classes.index(target_category)
        coefs = self.model.coef_[cls_idx]
        nz_cols = X_row.nonzero()[1]
        if len(nz_cols) == 0:
            return []

        word_scored: list[dict[str, Any]] = []
        char_scored: list[dict[str, Any]] = []
        for col_idx in nz_cols:
            weight = float(X_row[0, col_idx] * coefs[col_idx])
            if weight <= 0:
                continue
            raw_feat = str(self.feature_names[col_idx])
            if raw_feat.startswith("char__"):
                clean_tok = raw_feat[6:].strip()
                if len(clean_tok) >= 3:
                    char_scored.append({"token": clean_tok, "contribution": round(weight, 4)})
            else:
                clean_tok = raw_feat[6:] if raw_feat.startswith("word__") else raw_feat
                word_scored.append({"token": clean_tok, "contribution": round(weight, 4)})
        word_scored.sort(key=lambda item: item["contribution"], reverse=True)
        if word_scored:
            return word_scored[:top_k]
        char_scored.sort(key=lambda item: item["contribution"], reverse=True)
        return char_scored[:top_k]

    def _to_result(
        self,
        raw_text: str,
        cleaned: str,
        prob_vector: np.ndarray | None,
        pred_label: str | None = None,
        X_row: Any = None,
    ) -> PredictionResult:
        prob_map = (
            {cls: float(prob_vector[idx]) for idx, cls in enumerate(self.model_classes)}
            if (self.supports_probabilities and prob_vector is not None)
            else None
        )
        top_cat = (
            max(prob_map.items(), key=lambda x: x[1])[0]
            if prob_map is not None
            else str(pred_label or "other")
        )
        top_tokens = (
            self._explain_top_tokens(X_row, top_cat)
            if (X_row is not None and cleaned.strip())
            else []
        )
        return build_result_from_probabilities(
            raw_text=raw_text,
            cleaned=cleaned,
            prob_map=prob_map,
            confidence_threshold=self.confidence_threshold,
            margin_threshold=self.margin_threshold,
            model_key=self.model_key,
            model_name=self.model_name,
            pred_label=pred_label,
            top_tokens=top_tokens,
        )

    def predict_one(self, text: Any) -> PredictionResult:
        raw_text = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
        cleaned = clean_text(raw_text)
        if not cleaned.strip():
            return self._to_result(raw_text, cleaned, prob_vector=None)

        X = self.vectorizer.transform([cleaned])
        if self.supports_probabilities:
            probs = self.model.predict_proba(X)[0]
            return self._to_result(raw_text, cleaned, prob_vector=probs, X_row=X)
        pred = self.model.predict(X)[0]
        return self._to_result(raw_text, cleaned, prob_vector=None, pred_label=str(pred), X_row=X)

    def predict_batch(self, texts: Iterable[Any]) -> pd.DataFrame:
        raw_list = _safe_raw_list(texts)
        if not raw_list:
            return _rows_from_results([])

        cleaned_list = [clean_text(t) for t in raw_list]
        non_empty_indices = [i for i, c in enumerate(cleaned_list) if c.strip()]

        prob_matrix: np.ndarray | None = None
        preds_non_empty: list[str] = []
        if non_empty_indices:
            X = self.vectorizer.transform([cleaned_list[i] for i in non_empty_indices])
            if self.supports_probabilities:
                prob_matrix = self.model.predict_proba(X)
            else:
                preds_non_empty = [str(p) for p in self.model.predict(X)]

        pos_lookup = {orig_idx: pos for pos, orig_idx in enumerate(non_empty_indices)}
        results: list[PredictionResult] = []
        for i, (raw_t, clean_t) in enumerate(zip(raw_list, cleaned_list)):
            if i not in pos_lookup:
                results.append(self._to_result(raw_t, clean_t, prob_vector=None))
            elif prob_matrix is not None:
                results.append(self._to_result(raw_t, clean_t, prob_vector=prob_matrix[pos_lookup[i]]))
            else:
                results.append(
                    self._to_result(
                        raw_t, clean_t, prob_vector=None, pred_label=preds_non_empty[pos_lookup[i]]
                    )
                )
        return _rows_from_results(results)


class BiLSTMPredictor:
    """PyTorch BiLSTM predictor using saved checkpoint and word vocabulary."""

    model_key = "bilstm"

    def __init__(
        self,
        models_dir: Path = MODELS_DIR / "bilstm",
        confidence_threshold: float = 0.60,
        margin_threshold: float = 0.15,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

        ckpt_path = self.models_dir / "best_model.pt"
        tok_path = self.models_dir / "tokenizer.json"
        cfg_path = self.models_dir / "config.json"

        if not ckpt_path.exists() or not tok_path.exists() or not cfg_path.exists():
            raise ModelUnavailableError(
                f"BiLSTM checkpoint not found in `{self.models_dir}`. "
                "Please train BiLSTM first (`python src/train_bilstm.py`)."
            )

        try:
            import torch
            from src.train_bilstm import BiLSTMClassifier, encode_variable_sequence, prepare_bilstm_tokens
        except ImportError as exc:
            raise ModelUnavailableError(f"PyTorch is unavailable for BiLSTM: {exc}") from exc

        self._torch = torch
        self._encode_variable = encode_variable_sequence
        self._prepare_tokens = prepare_bilstm_tokens
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.vocab: dict[str, int] = json.loads(tok_path.read_text(encoding="utf-8"))
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.max_len: int = int(self.config.get("max_len", 256))
        self.categories: list[str] = list(self.config.get("categories", CATEGORY_ORDER))
        self.model_name: str = self.config.get("model_name", MODEL_LABELS[self.model_key])
        self.temperature: float = max(0.1, float(self.config.get("temperature", 1.0)))

        self.model = BiLSTMClassifier(
            vocab_size=int(self.config["vocab_size"]),
            embed_dim=int(self.config.get("embed_dim", 128)),
            hidden_dim=int(self.config.get("hidden_dim", 128)),
            num_classes=len(self.categories),
            dropout=float(self.config.get("dropout", 0.40)),
            embed_dropout=float(self.config.get("embed_dropout", 0.30)),
        )
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    def _predict_probs_batch(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        torch = self._torch
        seqs = [self._encode_variable(t, self.vocab, self.max_len) for t in texts]
        probs_all: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                chunk = seqs[start : start + batch_size]
                max_b = max((len(s) for s in chunk), default=1)
                batch_tensor = torch.zeros((len(chunk), max_b), dtype=torch.long, device=self.device)
                for i, s in enumerate(chunk):
                    batch_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                logits = self.model(batch_tensor) / self.temperature
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                probs_all.append(probs)
        return np.vstack(probs_all) if probs_all else np.zeros((0, len(self.categories)))

    def _explain_top_tokens(
        self, raw_text: str, base_probs: np.ndarray, top_idx: int, top_k: int = 6
    ) -> list[dict[str, Any]]:
        """Leave-one-token-out attribution across unique tokens in a single batched pass."""
        tokens = self._prepare_tokens(raw_text)[: self.max_len]
        if len(tokens) < 2:
            return []
        unk_id = self.vocab.get("<UNK>", 1)
        pad_id = self.vocab.get("<PAD>", 0)
        ids = [self.vocab.get(tok, unk_id) for tok in tokens]
        seen: set[str] = set()
        candidates: list[tuple[str, list[int]]] = []
        for tok in tokens:
            if tok in seen or tok not in self.vocab:
                continue
            seen.add(tok)
            tid = self.vocab[tok]
            masked = [pad_id if x == tid else x for x in ids]
            candidates.append((tok, masked))
            if len(candidates) >= 32:
                break
        if not candidates:
            return []

        torch = self._torch
        base_score = float(base_probs[top_idx])
        tensor_in = torch.tensor([m for _, m in candidates], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(tensor_in) / self.temperature
            masked_probs = torch.softmax(logits, dim=-1)[:, top_idx].cpu().numpy()

        scored = []
        for (tok, _), mp in zip(candidates, masked_probs):
            delta = base_score - float(mp)
            if delta > 0.005:
                scored.append({"token": tok, "contribution": round(delta, 4)})
        scored.sort(key=lambda item: item["contribution"], reverse=True)
        return scored[:top_k]

    def predict_one(self, text: Any) -> PredictionResult:
        raw_text = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
        tokens = self._prepare_tokens(raw_text)
        cleaned = " ".join(tokens)
        if not cleaned.strip():
            return build_result_from_probabilities(
                raw_text=raw_text,
                cleaned="",
                prob_map=None,
                confidence_threshold=self.confidence_threshold,
                margin_threshold=self.margin_threshold,
                model_key=self.model_key,
                model_name=self.model_name,
            )

        probs = self._predict_probs_batch([raw_text])[0]
        top_idx = int(np.argmax(probs))
        top_tokens = self._explain_top_tokens(raw_text, probs, top_idx=top_idx)
        prob_map = {cat: float(probs[idx]) for idx, cat in enumerate(self.categories)}
        return build_result_from_probabilities(
            raw_text=raw_text,
            cleaned=cleaned,
            prob_map=prob_map,
            confidence_threshold=self.confidence_threshold,
            margin_threshold=self.margin_threshold,
            model_key=self.model_key,
            model_name=self.model_name,
            top_tokens=top_tokens,
        )

    def predict_batch(self, texts: Iterable[Any]) -> pd.DataFrame:
        raw_list = _safe_raw_list(texts)
        if not raw_list:
            return _rows_from_results([])

        cleaned_list = [" ".join(self._prepare_tokens(t)) for t in raw_list]
        non_empty_indices = [i for i, c in enumerate(cleaned_list) if c.strip()]
        prob_matrix = (
            self._predict_probs_batch([raw_list[i] for i in non_empty_indices])
            if non_empty_indices
            else np.zeros((0, len(self.categories)))
        )
        pos_lookup = {orig_idx: pos for pos, orig_idx in enumerate(non_empty_indices)}

        results: list[PredictionResult] = []
        for i, (raw_t, clean_t) in enumerate(zip(raw_list, cleaned_list)):
            if i not in pos_lookup:
                prob_map = None
            else:
                vec = prob_matrix[pos_lookup[i]]
                prob_map = {cat: float(vec[idx]) for idx, cat in enumerate(self.categories)}
            results.append(
                build_result_from_probabilities(
                    raw_text=raw_t,
                    cleaned=clean_t,
                    prob_map=prob_map,
                    confidence_threshold=self.confidence_threshold,
                    margin_threshold=self.margin_threshold,
                    model_key=self.model_key,
                    model_name=self.model_name,
                )
            )
        return _rows_from_results(results)


class ModelManager:
    """Loads and caches Logistic Regression and BiLSTM predictors once."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self._cache: dict[str, Any] = {}

    def is_model_available(self, model_key: str) -> tuple[bool, str]:
        if model_key == "logistic_regression":
            ok = (
                (self.models_dir / "tfidf_vectorizer.joblib").exists()
                and (self.models_dir / "best_model.joblib").exists()
            )
            return ok, ("ready" if ok else "missing_checkpoint")
        if model_key == "bilstm":
            b_dir = self.models_dir / "bilstm"
            ok = (
                (b_dir / "best_model.pt").exists()
                and (b_dir / "tokenizer.json").exists()
                and (b_dir / "config.json").exists()
            )
            return ok, ("ready" if ok else "missing_checkpoint")
        return False, "unsupported_model"

    def list_models(self) -> list[dict[str, Any]]:
        items = []
        for key in SUPPORTED_MODELS:
            avail, status = self.is_model_available(key)
            items.append(
                {
                    "model_key": key,
                    "model_name": MODEL_LABELS[key],
                    "available": avail,
                    "status": status,
                    "is_default": key == "logistic_regression",
                }
            )
        return items

    def get_predictor(self, model_key: str = "logistic_regression", confidence_threshold: float = 0.60) -> Any:
        key = (model_key or "logistic_regression").strip().lower()
        if key not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model '{model_key}'. Choose one of: {', '.join(SUPPORTED_MODELS)}"
            )

        if key not in self._cache:
            if key == "logistic_regression":
                self._cache[key] = ActivityPredictor(
                    models_dir=self.models_dir, confidence_threshold=confidence_threshold
                )
            elif key == "bilstm":
                self._cache[key] = BiLSTMPredictor(
                    models_dir=self.models_dir / "bilstm",
                    confidence_threshold=confidence_threshold,
                )

        predictor = self._cache[key]
        predictor.confidence_threshold = confidence_threshold
        return predictor

    def predict_one(
        self,
        text: Any,
        model_key: str = "logistic_regression",
        confidence_threshold: float = 0.60,
    ) -> PredictionResult:
        predictor = self.get_predictor(model_key=model_key, confidence_threshold=confidence_threshold)
        return predictor.predict_one(text)

    def predict_batch(
        self,
        texts: Iterable[Any],
        model_key: str = "logistic_regression",
        confidence_threshold: float = 0.60,
    ) -> pd.DataFrame:
        predictor = self.get_predictor(model_key=model_key, confidence_threshold=confidence_threshold)
        return predictor.predict_batch(texts)


def format_prediction_text(res: PredictionResult) -> str:
    """Format a PredictionResult into readable terminal output."""
    lines = [
        f"Model Used        : {res.model_name} ({res.model_key})",
        f"Input Message     : {res.raw_text!r}",
        f"Cleaned Text      : {res.cleaned_text!r}",
        f"Predicted Category: {res.display_category} ({res.predicted_category})",
        f"Confidence Score  : {res.confidence * 100:.2f}%",
        "Class Probabilities: "
        + ", ".join(f"{k}={v * 100:.1f}%" for k, v in res.probabilities.items()),
        f"Human Review      : {res.review_status}",
    ]
    if res.warning_message:
        lines.append(f"Alert             : {res.warning_message}")
    lines.append(f"Disclaimer        : {res.disclaimer}")
    return "\n".join(lines)


def run_demo_samples(model_key: str = "logistic_regression") -> None:
    manager = ModelManager()
    sample_messages = [
        ("Normal sample", "Hey, are we still meeting at the library at 3pm for our group project?"),
        ("Fraud sample", "URGENT: Your bank account is suspended! Click http://verify-bank-now.com and send your OTP."),
        ("Violence sample", "I am going to find you tonight and kill you if you come near my house."),
        ("Harassment sample", "You are such a pathetic idiot, nobody wants you here, shut up."),
        ("Ambiguous sample", "I am going to hit the bank later and destroy that exam."),
        ("Empty sample", "   !!! ???   "),
    ]
    print("=" * 78)
    print(f"PHASE 7: PREDICTION VERIFICATION ({model_key})")
    print("=" * 78)
    for label, msg in sample_messages:
        print(f"\n[{label}]")
        res = manager.predict_one(msg, model_key=model_key)
        print(format_prediction_text(res))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict message category.")
    parser.add_argument("--text", type=str, default=None, help="Single message to analyze.")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default="logistic_regression")
    parser.add_argument("--interactive", action="store_true", help="Interactive prompt loop.")
    args = parser.parse_args()

    if args.text is not None:
        manager = ModelManager()
        print(format_prediction_text(manager.predict_one(args.text, model_key=args.model)))
    elif args.interactive:
        manager = ModelManager()
        print(f"Social Media Chats / Activity Analyzer (Model: {args.model})")
        print("Type a message and press Enter (or 'quit' to exit).\n")
        while True:
            user_input = input("Message> ")
            if user_input.strip().lower() in {"quit", "exit"}:
                break
            print("-" * 60)
            print(format_prediction_text(manager.predict_one(user_input, model_key=args.model)))
            print("-" * 60)
    else:
        run_demo_samples(model_key=args.model)


if __name__ == "__main__":
    main()
