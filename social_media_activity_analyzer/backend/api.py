"""FastAPI backend exposing Traditional ML and Deep Learning models.

Supports model selection (`logistic_regression`, `bilstm`), defaulting
to `logistic_regression` when unspecified. Caches loaded models once in `ModelManager`
so no model is reloaded per request, and handles missing checkpoints gracefully.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chat_manager import ChatSessionStore, TurnConflictError  # noqa: E402
from src.image_ocr import extract_text_from_image  # noqa: E402
from src.predict import (  # noqa: E402
    ETHICAL_DISCLAIMER,
    MODEL_LABELS,
    ModelManager,
    ModelUnavailableError,
)
from src.preprocessing import CATEGORY_ORDER  # noqa: E402


REPORTS_DIR = PROJECT_ROOT / "reports"

app = FastAPI(
    title="Social Media Chats / Activity Analyzer API",
    version="2.0.0",
    description="REST API serving Traditional ML and Deep Learning text classification.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton model manager (loads & caches models once, never per request)
_MANAGER: ModelManager | None = None
_CHAT_STORE: ChatSessionStore | None = None


def get_manager() -> ModelManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ModelManager()
    return _MANAGER


def get_chat_store() -> ChatSessionStore:
    global _CHAT_STORE
    if _CHAT_STORE is None:
        _CHAT_STORE = ChatSessionStore()
    return _CHAT_STORE


def _resolve_predictor(model: str | None, confidence_threshold: float) -> tuple[str, Any]:
    """Validate requested model key and return (model_key, cached predictor)."""
    manager = get_manager()
    model_key = (model or "logistic_regression").strip().lower()
    try:
        predictor = manager.get_predictor(
            model_key=model_key, confidence_threshold=confidence_threshold
        )
        return model_key, predictor
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class PredictRequest(BaseModel):
    text: str = ""
    confidence_threshold: float = Field(default=0.60, ge=0.40, le=0.95)
    model: str = Field(default="logistic_regression")
    line_escalation: bool = Field(default=False)


_RE_TIMESTAMP_LINE = re.compile(r"^\d{1,2}:\d{2}\s*(?:[AP]\.?M\.?)?$", re.IGNORECASE)
_UI_CHROME_LINES = {
    "direct chat",
    "conversation thread",
    "unverified contact",
    "account support notice",
    "group chat",
    "message thread",
}


def _is_chat_metadata_line(text: str) -> bool:
    """Detect pure chat UI timestamps/badges that should not drive risk escalation."""
    stripped = text.strip()
    if not stripped:
        return True
    low = stripped.lower()
    if _RE_TIMESTAMP_LINE.match(stripped):
        return True
    if low.startswith("last seen ") or low in _UI_CHROME_LINES:
        return True
    return False


def _apply_multiline_escalation(
    overall: Any,
    line_predictions: list[dict[str, Any]],
    confidence_threshold: float,
) -> Any:
    """Escalate multi-line chats when any genuine content line is confidently flagged."""
    sev_priority = {"violence": 0, "fraud": 1, "harassment": 2, "other": 3}
    flagged_lines = [
        lp
        for lp in line_predictions
        if lp["predicted_category"] != "other"
        and lp["confidence"] >= confidence_threshold
        and not _is_chat_metadata_line(lp["raw_text"])
        and (
            len(str(lp.get("cleaned_text", "")).split()) >= 2
            or lp["predicted_category"] == "violence"
        )
    ]
    if flagged_lines:
        top_line = min(
            flagged_lines,
            key=lambda lp: (sev_priority.get(lp["predicted_category"], 3), -lp["confidence"]),
        )
        if sev_priority.get(top_line["predicted_category"], 3) < sev_priority.get(
            overall.predicted_category, 3
        ):
            overall.predicted_category = top_line["predicted_category"]
            overall.display_category = top_line["display_category"]
            overall.confidence = top_line["confidence"]
            overall.probabilities = {
                "violence": float(top_line["prob_violence"]),
                "fraud": float(top_line["prob_fraud"]),
                "harassment": float(top_line["prob_harassment"]),
                "other": float(top_line["prob_other"]),
            }
            overall.is_uncertain = False
            overall.needs_human_review = True
            overall.review_status = "Flagged for Human Review (From Chat Line)"
            overall.warning_message = (
                f"Suspicious content detected in chat line #{top_line['line_number']} "
                f"({top_line['display_category']}, {top_line['confidence']*100:.1f}% confidence). "
                "Human review required before any action."
            )
    return overall


@app.get("/api/health")
def health() -> dict[str, Any]:
    manager = get_manager()
    lr_predictor = manager.get_predictor("logistic_regression")
    return {
        "status": "ok",
        "model_name": lr_predictor.model_name,
        "model_key": "logistic_regression",
        "probabilities_calibrated": bool(lr_predictor.metadata.get("probabilities_calibrated", False)),
        "categories": CATEGORY_ORDER,
        "available_models": manager.list_models(),
    }


@app.post("/api/predict")
def predict_single(req: PredictRequest) -> dict[str, Any]:
    _, predictor = _resolve_predictor(req.model, req.confidence_threshold)
    lines = [ln.strip() for ln in req.text.splitlines() if ln.strip()]
    content_lines = [ln for ln in lines if not _is_chat_metadata_line(ln)]
    target_text = "\n".join(content_lines) if (req.line_escalation and content_lines) else req.text
    res = predictor.predict_one(target_text)
    if req.line_escalation and len(lines) > 1:
        batch_df = predictor.predict_batch(lines)
        line_preds: list[dict[str, Any]] = []
        for idx in range(len(lines)):
            row = batch_df.iloc[idx].to_dict()
            row["line_number"] = idx + 1
            line_preds.append(row)
        res = _apply_multiline_escalation(res, line_preds, req.confidence_threshold)
    return res.to_dict()


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    summary_path = REPORTS_DIR / "phase6_evaluation_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation summary not found.")
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.post("/api/predict-image")
async def predict_image(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(default=0.60),
    model: str = Form(default="logistic_regression"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        ocr_res = extract_text_from_image(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resolved_key, predictor = _resolve_predictor(model, confidence_threshold)

    if not ocr_res.extracted_text.strip():
        overall = predictor.predict_one("")
        overall.warning_message = (
            "No readable text found in the uploaded image. "
            "If this is a text-free photo, manual visual review is required."
        )
        overall.review_status = "Needs Human Review (No Text Detected)"
        return {
            "filename": file.filename or "image",
            "image_format": ocr_res.image_format,
            "width": ocr_res.width,
            "height": ocr_res.height,
            "ocr_confidence": 0.0,
            "extracted_text": "",
            "lines_count": 0,
            "model_key": resolved_key,
            "model_name": getattr(predictor, "model_name", MODEL_LABELS.get(resolved_key, resolved_key)),
            "overall_prediction": overall.to_dict(),
            "line_predictions": [],
        }

    content_lines = [line.text for line in ocr_res.lines if not _is_chat_metadata_line(line.text)]
    combined_for_overall = "\n".join(content_lines) if content_lines else ocr_res.extracted_text
    overall = predictor.predict_one(combined_for_overall)

    line_predictions: list[dict[str, Any]] = []
    if ocr_res.lines:
        batch_df = predictor.predict_batch([line.text for line in ocr_res.lines])
        for idx, line in enumerate(ocr_res.lines):
            row = batch_df.iloc[idx].to_dict()
            row["ocr_confidence"] = line.ocr_confidence
            row["line_number"] = idx + 1
            line_predictions.append(row)

    overall = _apply_multiline_escalation(overall, line_predictions, confidence_threshold)

    return {
        "filename": file.filename or "image",
        "image_format": ocr_res.image_format,
        "width": ocr_res.width,
        "height": ocr_res.height,
        "ocr_confidence": ocr_res.ocr_confidence,
        "extracted_text": ocr_res.extracted_text,
        "lines_count": len(ocr_res.lines),
        "model_key": resolved_key,
        "model_name": getattr(predictor, "model_name", MODEL_LABELS.get(resolved_key, resolved_key)),
        "overall_prediction": overall.to_dict(),
        "line_predictions": line_predictions,
    }


class ChatMessageRequest(BaseModel):
    room_id: str = Field(default="default")
    sender: str = Field(..., description="'A' or 'B'")
    sender_name: str | None = None
    text: str = ""
    confidence_threshold: float = Field(default=0.60, ge=0.40, le=0.95)
    model: str = Field(default="logistic_regression")


class ChatResetRequest(BaseModel):
    room_id: str = Field(default="default")
    person_a_name: str | None = None
    person_b_name: str | None = None


@app.get("/api/chat/session")
def get_chat_session(room_id: str = "default") -> dict[str, Any]:
    return get_chat_store().get_session(room_id=room_id)


@app.post("/api/chat/message")
def post_chat_message(req: ChatMessageRequest) -> dict[str, Any]:
    _, predictor = _resolve_predictor(req.model, req.confidence_threshold)
    try:
        session, latest_message = get_chat_store().add_turn_message(
            room_id=req.room_id,
            sender=req.sender,
            text=req.text,
            predictor=predictor,
            confidence_threshold=req.confidence_threshold,
            sender_name=req.sender_name,
        )
    except TurnConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "session": session,
        "latest_message": latest_message,
    }


@app.post("/api/chat/reset")
def reset_chat_session(req: ChatResetRequest) -> dict[str, Any]:
    return get_chat_store().reset_session(
        room_id=req.room_id,
        person_a_name=req.person_a_name,
        person_b_name=req.person_b_name,
    )
