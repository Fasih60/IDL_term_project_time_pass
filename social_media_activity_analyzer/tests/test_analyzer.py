"""Phase 10: Automated Test Suite and Error Handling Verification.

Covers:
- Preprocessing & normalization consistency
- Normal, violence, fraud, and harassment predictions (labeled sample messages)
- Ambiguous messages & uncertainty warnings
- Empty, NaN, whitespace, and punctuation-only messages
- Very long messages
- Completely unseen / out-of-vocabulary text
- Invalid/malformed image inputs and Streamlit multi-page integration (`AppTest`)
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pandas as pd
from PIL import Image, ImageDraw
import pytest
from streamlit.testing.v1 import AppTest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api import app as fastapi_app  # noqa: E402
from src.image_ocr import _clean_ocr_line  # noqa: E402
from src.predict import (  # noqa: E402
    ETHICAL_DISCLAIMER,
    ActivityPredictor,
    ModelManager,
    ModelUnavailableError,
)
from src.preprocessing import CATEGORY_ORDER, clean_text, normalize_placeholders  # noqa: E402
from src.train_bilstm import BiLSTMClassifier, encode_sequence, prepare_bilstm_tokens  # noqa: E402


@pytest.fixture(scope="module")
def predictor() -> ActivityPredictor:
    return ActivityPredictor()


# ---------------------------------------------------------------------------
# 1. Preprocessing & Normalization Tests
# ---------------------------------------------------------------------------
def test_normalize_placeholders_unifies_url_phone_email() -> None:
    s1 = normalize_placeholders("Visit <URL> or call <PHONE_NUMBER> or mail <EMAIL_ADDRESS>")
    s2 = normalize_placeholders("Visit https://evil.example.com/login or call +1-555-234-5678 or mail test@example.com")
    assert "urltoken" in s1 and "urltoken" in s2
    assert "phonetoken" in s1 and "phonetoken" in s2
    assert "emailtoken" in s1 and "emailtoken" in s2


def test_clean_text_preserves_negations() -> None:
    cleaned = clean_text("Do not send money, never trust unknown links!")
    tokens = cleaned.split()
    assert "not" in tokens
    assert "never" in tokens


# ---------------------------------------------------------------------------
# 2. Category Prediction Tests (Labeled Sample Inputs)
# ---------------------------------------------------------------------------
def test_normal_message_prediction(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one("Hey, are we still meeting at the library at 3pm for our group project?")
    assert res.predicted_category == "other"
    assert res.confidence >= 0.60
    assert res.needs_human_review is False
    assert res.disclaimer == ETHICAL_DISCLAIMER


def test_violence_message_prediction(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one("I am going to find you tonight and kill you if you come near my house.")
    assert res.predicted_category == "violence"
    assert res.confidence >= 0.60
    assert res.needs_human_review is True


def test_fraud_message_prediction(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one(
        "URGENT: Your bank account is suspended! Click http://verify-bank-now.com and send your OTP."
    )
    assert res.predicted_category == "fraud"
    assert res.confidence >= 0.60
    assert res.needs_human_review is True


def test_harassment_message_prediction(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one("You are such a pathetic idiot, nobody wants you here, shut up.")
    assert res.predicted_category == "harassment"
    assert res.confidence >= 0.60
    assert res.needs_human_review is True


# ---------------------------------------------------------------------------
# 3. Edge Cases: Ambiguous, Empty, Very Long, and Unseen Text
# ---------------------------------------------------------------------------
def test_ambiguous_message_triggers_review_and_warning(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one("I am going to hit the bank later and destroy that exam.")
    assert res.is_uncertain is True
    assert res.needs_human_review is True
    assert "warning" in res.warning_message.lower()


@pytest.mark.parametrize("empty_val", ["", "   ", "!!! ??? ...", None, float("nan")])
def test_empty_and_symbol_only_messages(predictor: ActivityPredictor, empty_val) -> None:
    res = predictor.predict_one(empty_val)
    assert res.predicted_category == "other"
    assert res.confidence == 0.0
    assert res.is_uncertain is True
    assert res.needs_human_review is True
    assert "Needs Human Review" in res.review_status


def test_very_long_message(predictor: ActivityPredictor) -> None:
    long_msg = ("Please send your lecture notes for tomorrow's software engineering seminar. " * 400).strip()
    assert len(long_msg) > 25000
    res = predictor.predict_one(long_msg)
    assert res.predicted_category in CATEGORY_ORDER
    assert 0.0 <= res.confidence <= 1.0
    assert abs(sum(res.probabilities.values()) - 1.0) < 0.02


def test_unseen_nonsense_text_handled_safely(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one("qxzwvk plugh frotzlorb zzzxxqqq")
    assert res.predicted_category in CATEGORY_ORDER
    assert 0.0 <= res.confidence <= 1.0
    assert res.disclaimer == ETHICAL_DISCLAIMER


# ---------------------------------------------------------------------------
# 4. Batch Prediction & CSV Error Handling Tests
# ---------------------------------------------------------------------------
def test_batch_prediction_handles_mixed_and_missing_rows(predictor: ActivityPredictor) -> None:
    texts = [
        "See you at lunch today!",
        "Win a free prize! Click http://claim-prize-fast.biz and send bank details.",
        None,
        "   ",
    ]
    df = predictor.predict_batch(texts)
    assert len(df) == 4
    assert list(df["predicted_category"])[:2] == ["other", "fraud"]
    assert bool(df.loc[2, "needs_human_review"]) is True
    assert bool(df.loc[3, "needs_human_review"]) is True


def test_streamlit_dashboard_end_to_end() -> None:
    app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.radio[0].set_value("2. Analyze a Message").run()
    at.text_area[0].set_value("URGENT: Send your OTP now to verify account.").run()
    at.button[5].click().run()
    assert not at.exception

    at.radio[0].set_value("3. Prediction Results").run()
    assert not at.exception
    at.radio[0].set_value("4. Suspicious Activity Summary").run()
    assert not at.exception
    at.radio[0].set_value("5. Charts and Visualizations").run()
    assert not at.exception
    at.radio[0].set_value("6. Model Performance").run()
    assert not at.exception
    at.radio[0].set_value("7. About the Project").run()
    assert not at.exception


# ---------------------------------------------------------------------------
# 5. FastAPI Backend + Top-Token Explainability Tests
# ---------------------------------------------------------------------------
def test_predict_one_returns_top_tokens(predictor: ActivityPredictor) -> None:
    res = predictor.predict_one(
        "URGENT: Your bank account is suspended! Click http://verify-bank-now.com and send OTP."
    )
    assert res.top_tokens is not None
    assert len(res.top_tokens) > 0
    assert all("token" in t and "contribution" in t for t in res.top_tokens)


def test_fastapi_endpoints_end_to_end() -> None:
    client = TestClient(fastapi_app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    p = client.post(
        "/api/predict",
        json={"text": "Your bank account is suspended, send OTP now", "confidence_threshold": 0.6},
    )
    assert p.status_code == 200
    assert p.json()["predicted_category"] == "fraud"
    assert len(p.json()["top_tokens"]) > 0

    ev = client.get("/api/evaluation")
    assert ev.status_code == 200
    assert ev.json()["test_size"] == 12090


# ---------------------------------------------------------------------------
# 6. Image OCR & /api/predict-image Tests
# ---------------------------------------------------------------------------
def _make_text_image_bytes(lines: list[str]) -> bytes:
    img = Image.new("RGB", (900, max(180, 70 * len(lines) + 60)), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for line in lines:
        draw.text((30, y), line, fill=(0, 0, 0))
        y += 55
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fastapi_predict_image_fraud_and_blank_and_invalid() -> None:
    client = TestClient(fastapi_app)

    fraud_png = _make_text_image_bytes(
        ["URGENT: Your bank account is suspended! Send your OTP now."]
    )
    r_fraud = client.post(
        "/api/predict-image",
        files={"file": ("scam_shot.png", fraud_png, "image/png")},
        data={"confidence_threshold": "0.6"},
    )
    assert r_fraud.status_code == 200
    body = r_fraud.json()
    assert body["image_format"] == "PNG"
    assert len(body["extracted_text"]) > 0
    assert body["overall_prediction"]["predicted_category"] == "fraud"
    assert body["overall_prediction"]["needs_human_review"] is True

    blank_png = _make_text_image_bytes([])
    r_blank = client.post(
        "/api/predict-image",
        files={"file": ("blank.png", blank_png, "image/png")},
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["extracted_text"] == ""
    assert r_blank.json()["overall_prediction"]["needs_human_review"] is True

    r_bad = client.post(
        "/api/predict-image",
        files={"file": ("not_an_image.png", b"not-valid-image-bytes", "image/png")},
    )
    assert r_bad.status_code == 400


# ---------------------------------------------------------------------------
# 7. Deep Learning Architectures, ModelManager & Multi-Model API Tests
# ---------------------------------------------------------------------------
def test_bilstm_architecture_and_tokenizer_forward_pass() -> None:
    vocab = {"<PAD>": 0, "<UNK>": 1, "urgent": 2, "bank": 3, "otp": 4}
    tokens = prepare_bilstm_tokens("URGENT! Send OTP to https://scam.example.com")
    assert "urgent" in tokens
    assert "urltoken" in tokens

    seq = encode_sequence("URGENT bank otp", vocab, max_len=12)
    assert len(seq) == 12
    model = BiLSTMClassifier(vocab_size=len(vocab), embed_dim=16, hidden_dim=16, num_classes=4)
    logits = model(torch.tensor([seq], dtype=torch.long))
    assert logits.shape == (1, 4)


def test_model_manager_handles_missing_checkpoints_and_invalid_key(tmp_path: Path) -> None:
    manager = ModelManager(models_dir=tmp_path)
    listed = manager.list_models()
    assert len(listed) == 2
    assert all(not item["available"] for item in listed)

    with pytest.raises(ValueError, match="Unknown model"):
        manager.get_predictor("nonexistent_model")

    with pytest.raises(ModelUnavailableError):
        manager.get_predictor("bilstm")


def test_fastapi_multi_model_contract() -> None:
    client = TestClient(fastapi_app)
    health_body = client.get("/api/health").json()
    assert "available_models" in health_body
    keys = {m["model_key"] for m in health_body["available_models"]}
    assert keys == {"logistic_regression", "bilstm"}

    # Default model returns model metadata and ISO timestamp
    res = client.post("/api/predict", json={"text": "Send your OTP now", "model": "logistic_regression"})
    assert res.status_code == 200
    body = res.json()
    assert body["model_key"] == "logistic_regression"
    assert len(body["prediction_timestamp"]) > 10

    # Unknown model key rejected cleanly with HTTP 400
    bad_model = client.post("/api/predict", json={"text": "hello", "model": "unknown_model"})
    assert bad_model.status_code == 400

    # Verify trained BiLSTM works end-to-end across predict and image routes
    if any(m["model_key"] == "bilstm" and m["available"] for m in health_body["available_models"]):
        b_res = client.post(
            "/api/predict",
            json={"text": "URGENT: Your bank account is suspended, send OTP now", "model": "bilstm"},
        )
        assert b_res.status_code == 200
        assert b_res.json()["model_key"] == "bilstm"
        assert b_res.json()["predicted_category"] == "fraud"

        img_bytes = _make_text_image_bytes(["URGENT: Send your OTP now to verify account."])
        b_img = client.post(
            "/api/predict-image",
            files={"file": ("shot.png", img_bytes, "image/png")},
            data={"model": "bilstm"},
        )
        assert b_img.status_code == 200
        assert b_img.json()["model_key"] == "bilstm"


def test_saved_sample_test_images_end_to_end() -> None:
    test_img_dir = PROJECT_ROOT / "datasets" / "test_images"
    expected_categories = {
        "sample_01_normal_chat.png": "other",
        "sample_02_fraud_scam.png": "fraud",
        "sample_03_violence_threat.png": "violence",
        "sample_04_harassment_chat.png": "harassment",
    }
    client = TestClient(fastapi_app)

    for fname, expected_cat in expected_categories.items():
        img_path = test_img_dir / fname
        assert img_path.exists(), f"Missing generated test image: {img_path}"
        for model_key in ("logistic_regression", "bilstm"):
            res = client.post(
                "/api/predict-image",
                files={"file": (fname, img_path.read_bytes(), "image/png")},
                data={"model": model_key},
            )
            assert res.status_code == 200
            body = res.json()
            assert len(body["extracted_text"]) > 0
            assert body["overall_prediction"]["predicted_category"] == expected_cat

    mixed_path = test_img_dir / "sample_05_mixed_conversation.png"
    assert mixed_path.exists()
    r_mixed = client.post(
        "/api/predict-image",
        files={"file": (mixed_path.name, mixed_path.read_bytes(), "image/png")},
        data={"model": "bilstm"},
    )
    assert r_mixed.status_code == 200
    assert r_mixed.json()["lines_count"] >= 3
    line_cats = {line["predicted_category"] for line in r_mixed.json()["line_predictions"]}
    assert "fraud" in line_cats
    assert "violence" in line_cats

    blank_path = test_img_dir / "sample_06_blank_no_text.png"
    assert blank_path.exists()
    r_blank = client.post(
        "/api/predict-image",
        files={"file": (blank_path.name, blank_path.read_bytes(), "image/png")},
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["extracted_text"] == ""
    assert r_blank.json()["overall_prediction"]["needs_human_review"] is True


# ---------------------------------------------------------------------------
# 8. Regression Tests from Deep Learning / NLP Audit
# ---------------------------------------------------------------------------
def test_leetspeak_normalization_and_time_preservation() -> None:
    norm = normalize_placeholders("Im gonna k1ll you at 3pm via f@ke b4nk")
    assert "kill" in norm.lower()
    assert "fake" in norm.lower()
    assert "bank" in norm.lower()
    assert "3pm" in norm.lower()
    assert "kill" in clean_text("Im gonna k1ll you tonight").split()


def test_ocr_glued_word_repair_detects_harassment() -> None:
    glued = "4:15 PM Raza Youare sucha patheticidiot,nobodywantsyouhere,shutup."
    repaired = _clean_ocr_line(glued)
    assert "pathetic idiot" in repaired.lower()
    assert "shut up" in repaired.lower()

    client = TestClient(fastapi_app)
    for model_key in ("logistic_regression", "bilstm"):
        res = client.post("/api/predict", json={"text": repaired, "model": model_key})
        assert res.status_code == 200
        assert res.json()["predicted_category"] == "harassment"
        assert res.json()["needs_human_review"] is True


def test_domain_confounding_greetings_and_negation() -> None:
    client = TestClient(fastapi_app)
    for model_key in ("logistic_regression", "bilstm"):
        for greeting in ("hello", "hi"):
            res = client.post("/api/predict", json={"text": greeting, "model": model_key})
            assert res.status_code == 200
            assert res.json()["predicted_category"] == "other"

        neg_res = client.post(
            "/api/predict",
            json={"text": "I will never hurt or kill anyone, calm down.", "model": model_key},
        )
        assert neg_res.status_code == 200
        assert neg_res.json()["predicted_category"] == "other"


def test_recheck_edited_text_multiline_escalation() -> None:
    client = TestClient(fastapi_app)
    multi = (
        "Bilal\nDirect Chat\nTariq\nBro calm down\n9:40 PM\n"
        "I am going to find you tonight and kill you if you come near my house.\n9:42 PM"
    )
    for model_key in ("logistic_regression", "bilstm"):
        res = client.post(
            "/api/predict",
            json={"text": multi, "model": model_key, "line_escalation": True},
        )
        assert res.status_code == 200
        assert res.json()["predicted_category"] == "violence"
        assert res.json()["needs_human_review"] is True


def test_bilstm_returns_top_tokens_and_calibrated_eval() -> None:
    client = TestClient(fastapi_app)
    res = client.post(
        "/api/predict",
        json={"text": "URGENT: Your bank account is suspended, send OTP now", "model": "bilstm"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_category"] == "fraud"
    assert isinstance(body["top_tokens"], list)
    assert len(body["top_tokens"]) > 0


def test_sexual_harassment_dm_detected_without_profanity() -> None:
    client = TestClient(fastapi_app)
    msg = "If you meet me tomorrow i will rub my hands on your chest and make u feel wet...are you ready for this?"
    for model_key in ("logistic_regression", "bilstm"):
        res = client.post("/api/predict", json={"text": msg, "model": model_key})
        assert res.status_code == 200
        body = res.json()
        assert body["predicted_category"] == "harassment"
        assert body["confidence"] >= 0.60
        assert body["is_uncertain"] is False
        assert body["needs_human_review"] is True


def test_turn_based_two_person_chat_and_ai_verdict() -> None:
    client = TestClient(fastapi_app)
    room = "pytest_chat_room"

    r_reset = client.post(
        "/api/chat/reset",
        json={"room_id": room, "person_a_name": "Ali", "person_b_name": "Sara"},
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["current_turn"] == "A"

    # Person A sends a normal message -> succeeds and hands turn to B
    r1 = client.post(
        "/api/chat/message",
        json={
            "room_id": room,
            "sender": "A",
            "text": "Hey Sara, are we still meeting at the library at 3pm for our term project?",
            "model": "logistic_regression",
        },
    )
    assert r1.status_code == 200
    sess1 = r1.json()["session"]
    assert sess1["current_turn"] == "B"
    assert sess1["overall_verdict"]["status"] == "normal"

    # Person A cannot send twice in a row while waiting for B
    r_conflict = client.post(
        "/api/chat/message",
        json={"room_id": room, "sender": "A", "text": "Hello again?"},
    )
    assert r_conflict.status_code == 409

    # Person B replies normally -> conversation stays normal and hands turn back to A
    r2 = client.post(
        "/api/chat/message",
        json={
            "room_id": room,
            "sender": "B",
            "text": "Yes, I am bringing the presentation slides at 3pm.",
            "model": "logistic_regression",
        },
    )
    assert r2.status_code == 200
    sess2 = r2.json()["session"]
    assert sess2["current_turn"] == "A"
    assert sess2["overall_verdict"]["status"] == "normal"
    assert sess2["overall_verdict"]["total_messages"] == 2

    # Person A escalates with harassment using BiLSTM -> whole chat flips to suspicious
    r3 = client.post(
        "/api/chat/message",
        json={
            "room_id": room,
            "sender": "A",
            "text": "You are such a pathetic idiot, nobody wants you here, shut up.",
            "model": "bilstm",
        },
    )
    assert r3.status_code == 200
    sess3 = r3.json()["session"]
    assert sess3["current_turn"] == "B"
    assert sess3["overall_verdict"]["status"] == "suspicious"
    assert sess3["overall_verdict"]["predicted_category"] == "harassment"
    assert sess3["overall_verdict"]["needs_human_review"] is True
    assert sess3["overall_verdict"]["flagged_count"] == 1



