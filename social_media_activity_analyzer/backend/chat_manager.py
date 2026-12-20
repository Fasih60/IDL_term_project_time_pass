"""Turn-based 2-person local chat session store & AI conversation analyzer.

Enforces strict alternating turns on the same local machine:
Person A sends -> waits for Person B -> Person B sends -> waits for Person A.
Every message and the cumulative conversation are analyzed by the selected
ML/DL predictor (`logistic_regression` or `bilstm`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any


SEVERITY_PRIORITY: dict[str, int] = {
    "violence": 0,
    "fraud": 1,
    "harassment": 2,
    "other": 3,
}


class TurnConflictError(Exception):
    """Raised when a speaker attempts to send while waiting for the other person."""


def _empty_verdict() -> dict[str, Any]:
    return {
        "status": "waiting",
        "display_status": "Waiting to Start",
        "predicted_category": "other",
        "display_category": "Other / Normal / Unclear",
        "confidence": 0.0,
        "needs_human_review": False,
        "flagged_count": 0,
        "uncertain_count": 0,
        "total_messages": 0,
        "trigger_message_id": None,
        "trigger_sender_name": None,
        "summary_message": "No messages yet. Person A can send the first message.",
        "model_key": None,
        "model_name": None,
    }


def compute_conversation_verdict(
    messages: list[dict[str, Any]],
    confidence_threshold: float,
) -> dict[str, Any]:
    """Aggregate per-turn and 2-turn context predictions into a whole-chat verdict."""
    if not messages:
        return _empty_verdict()

    last_pred = messages[-1]["prediction"]
    model_key = last_pred.get("model_key")
    model_name = last_pred.get("model_name")

    harmful_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    uncertain_candidates: list[dict[str, Any]] = []

    for msg in messages:
        pred = msg["prediction"]
        ctx = msg.get("context_prediction")
        if pred["predicted_category"] != "other" and pred["confidence"] >= confidence_threshold:
            harmful_candidates.append((msg, pred))
        elif ctx and ctx["predicted_category"] != "other" and ctx["confidence"] >= confidence_threshold:
            harmful_candidates.append((msg, ctx))
        elif pred.get("is_uncertain") or pred.get("needs_human_review"):
            uncertain_candidates.append(msg)

    flagged_count = len(harmful_candidates)
    uncertain_count = len(uncertain_candidates)

    if harmful_candidates:
        worst_msg, worst_pred = min(
            harmful_candidates,
            key=lambda item: (
                SEVERITY_PRIORITY.get(item[1]["predicted_category"], 3),
                -float(item[1]["confidence"]),
            ),
        )
        return {
            "status": "suspicious",
            "display_status": f"Suspicious Chat Detected ({worst_pred['display_category']})",
            "predicted_category": worst_pred["predicted_category"],
            "display_category": worst_pred["display_category"],
            "confidence": float(worst_pred["confidence"]),
            "needs_human_review": True,
            "flagged_count": flagged_count,
            "uncertain_count": uncertain_count,
            "total_messages": len(messages),
            "trigger_message_id": worst_msg["id"],
            "trigger_sender_name": worst_msg["sender_name"],
            "summary_message": (
                f"Flagged at message #{worst_msg['id']} from {worst_msg['sender_name']}: "
                f"{worst_pred['display_category']} ({worst_pred['confidence'] * 100:.1f}% confidence). "
                "Human review recommended."
            ),
            "model_key": model_key,
            "model_name": model_name,
        }

    if uncertain_candidates:
        latest_unc = uncertain_candidates[-1]
        unc_pred = latest_unc["prediction"]
        return {
            "status": "uncertain",
            "display_status": "Uncertain — Human Review Needed",
            "predicted_category": unc_pred["predicted_category"],
            "display_category": unc_pred["display_category"],
            "confidence": float(unc_pred["confidence"]),
            "needs_human_review": True,
            "flagged_count": 0,
            "uncertain_count": uncertain_count,
            "total_messages": len(messages),
            "trigger_message_id": latest_unc["id"],
            "trigger_sender_name": latest_unc["sender_name"],
            "summary_message": (
                f"Message #{latest_unc['id']} from {latest_unc['sender_name']} had low or borderline "
                "confidence and is routed for human verification."
            ),
            "model_key": model_key,
            "model_name": model_name,
        }

    avg_conf = sum(float(m["prediction"]["confidence"]) for m in messages) / len(messages)
    return {
        "status": "normal",
        "display_status": "Normal Conversation",
        "predicted_category": "other",
        "display_category": "Other / Normal / Unclear",
        "confidence": round(avg_conf, 4),
        "needs_human_review": False,
        "flagged_count": 0,
        "uncertain_count": 0,
        "total_messages": len(messages),
        "trigger_message_id": None,
        "trigger_sender_name": None,
        "summary_message": (
            f"All {len(messages)} message(s) look normal with high confidence. "
            "No suspicious indicators found."
        ),
        "model_key": model_key,
        "model_name": model_name,
    }


@dataclass
class ChatRoom:
    room_id: str
    person_a_name: str = "Person A"
    person_b_name: str = "Person B"
    current_turn: str = "A"
    version: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    overall_verdict: dict[str, Any] = field(default_factory=_empty_verdict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_dict(self) -> dict[str, Any]:
        waiting_for = self.person_a_name if self.current_turn == "A" else self.person_b_name
        return {
            "room_id": self.room_id,
            "person_a_name": self.person_a_name,
            "person_b_name": self.person_b_name,
            "current_turn": self.current_turn,
            "waiting_for_name": waiting_for,
            "version": self.version,
            "messages": [
                {k: v for k, v in m.items() if k != "context_prediction"}
                for m in self.messages
            ],
            "overall_verdict": self.overall_verdict,
        }


class ChatSessionStore:
    """In-memory multi-room store managing local turn-based chat sessions."""

    def __init__(self) -> None:
        self._rooms: dict[str, ChatRoom] = {}
        self._store_lock = threading.Lock()

    @staticmethod
    def _normalize_room_id(room_id: str | None) -> str:
        clean = (room_id or "default").strip()
        if not clean:
            clean = "default"
        return clean[:48]

    def get_or_create_room(self, room_id: str | None = "default") -> ChatRoom:
        rid = self._normalize_room_id(room_id)
        with self._store_lock:
            room = self._rooms.get(rid)
            if room is None:
                room = ChatRoom(room_id=rid)
                self._rooms[rid] = room
            return room

    def get_session(self, room_id: str | None = "default") -> dict[str, Any]:
        room = self.get_or_create_room(room_id)
        with room.lock:
            return room.to_dict()

    def reset_session(
        self,
        room_id: str | None = "default",
        person_a_name: str | None = None,
        person_b_name: str | None = None,
    ) -> dict[str, Any]:
        room = self.get_or_create_room(room_id)
        with room.lock:
            room.messages.clear()
            room.current_turn = "A"
            room.version += 1
            if person_a_name and person_a_name.strip():
                room.person_a_name = person_a_name.strip()[:40]
            if person_b_name and person_b_name.strip():
                room.person_b_name = person_b_name.strip()[:40]
            room.overall_verdict = _empty_verdict()
            return room.to_dict()

    def add_turn_message(
        self,
        room_id: str | None,
        sender: str,
        text: str,
        predictor: Any,
        confidence_threshold: float,
        sender_name: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        role = sender.strip().upper()
        if role not in ("A", "B"):
            raise ValueError("Sender must be 'A' or 'B'.")

        cleaned_input = text.strip()
        if not cleaned_input:
            raise ValueError("Message text cannot be empty.")

        room = self.get_or_create_room(room_id)
        with room.lock:
            if room.current_turn != role:
                active_name = room.person_a_name if room.current_turn == "A" else room.person_b_name
                raise TurnConflictError(
                    f"It is currently {active_name} (Person {room.current_turn})'s turn. "
                    "Please wait for their message before replying."
                )

            if sender_name and sender_name.strip():
                clean_name = sender_name.strip()[:40]
                if role == "A":
                    room.person_a_name = clean_name
                else:
                    room.person_b_name = clean_name

            active_sender_name = room.person_a_name if role == "A" else room.person_b_name

            # 1. Analyze this message independently
            single_pred = predictor.predict_one(cleaned_input).to_dict()

            # 2. Check 2-turn sliding context when replying to catch split attacks
            context_pred: dict[str, Any] | None = None
            if room.messages:
                pair_text = f"{room.messages[-1]['text']}\n{cleaned_input}"
                context_pred = predictor.predict_one(pair_text).to_dict()

            msg_record: dict[str, Any] = {
                "id": len(room.messages) + 1,
                "sender": role,
                "sender_name": active_sender_name,
                "text": cleaned_input,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "prediction": single_pred,
                "context_prediction": context_pred,
            }
            room.messages.append(msg_record)
            room.current_turn = "B" if role == "A" else "A"
            room.version += 1
            room.overall_verdict = compute_conversation_verdict(
                room.messages, confidence_threshold=confidence_threshold
            )
            return room.to_dict(), {k: v for k, v in msg_record.items() if k != "context_prediction"}
