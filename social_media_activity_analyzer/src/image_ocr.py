"""Image OCR Extraction Module for Chat Screenshots and Text-in-Image Analysis.

Validates uploaded images (PNG, JPG, JPEG, WEBP) and extracts readable text
using `rapidocr-onnxruntime` (pure Python ONNX wheels, no external Tesseract binary needed).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from rapidocr_onnxruntime import RapidOCR


MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}

_OCR_ENGINE: RapidOCR | None = None
_WORD_COST: dict[str, float] | None = None
_MAX_WORD_LEN = 20

_FALLBACK_COMMON_WORDS = (
    "i you he she it we they me him her us them my your his our their mine yours "
    "am is are was were be been being have has had do does did will would shall should "
    "can could may might must the a an and or but if because as while when where who "
    "what which whom whose why how this that these those there here all any both each "
    "few more most other some such no nor not only own same so than too very just now "
    "in on at by for with about against between into through during before after above "
    "below to from up down out off over under again further then once here group shut "
    "nobody wants everyone hates loser idiot pathetic worthless kill stab attack urgent "
    "bank account otp pin verify suspended click link prize claim fee send pay stop calm"
).split()


def _get_word_cost_dict() -> dict[str, float]:
    """Build an offline word-cost table from the trained vocabulary for glued-OCR repair."""
    global _WORD_COST, _MAX_WORD_LEN
    if _WORD_COST is not None:
        return _WORD_COST

    costs: dict[str, float] = {}
    tok_path = Path(__file__).resolve().parent.parent / "models" / "bilstm" / "tokenizer.json"
    if tok_path.exists():
        try:
            vocab: dict[str, int] = json.loads(tok_path.read_text(encoding="utf-8"))
            # Vocab IDs >= 2 are ordered most-common first (Zipf-like log rank cost)
            n = max(100, len(vocab))
            for word, idx in vocab.items():
                if idx >= 2 and word.isalpha():
                    # Keep rank-based log cost; guard 1-char tokens so we don't over-split into single letters
                    if len(word) == 1 and word not in {"a", "i"}:
                        continue
                    costs[word] = math.log((idx + 1) * math.log(n))
        except Exception:
            costs = {}

    for rank, w in enumerate(_FALLBACK_COMMON_WORDS, start=1):
        base_cost = math.log((rank + 1) * 10.0)
        if w not in costs or base_cost < costs[w]:
            costs[w] = base_cost

    # Penalize unknown/single-letter fragments except 'a' and 'i'
    costs["a"] = min(costs.get("a", 5.0), 4.2)
    costs["i"] = min(costs.get("i", 5.0), 4.2)
    _MAX_WORD_LEN = max((len(w) for w in costs), default=20)
    _MAX_WORD_LEN = min(_MAX_WORD_LEN, 24)
    _WORD_COST = costs
    return _WORD_COST


def _split_glued_word(token: str) -> str:
    """Split glued OCR alpha tokens like `patheticidiot` or `Youare` into known words."""
    low = token.lower()
    costs = _get_word_cost_dict()
    # Never split words already recognized in dictionary or short tokens
    if len(low) < 6 or low in costs:
        return token

    n = len(low)
    dp_cost = [0.0] + [1e9] * n
    dp_back = [0] * (n + 1)
    unk_penalty = 16.0

    for i in range(1, n + 1):
        best_c = 1e9
        best_j = i - 1
        start_j = max(0, i - _MAX_WORD_LEN)
        for j in range(start_j, i):
            part = low[j:i]
            if part in costs:
                cand_c = dp_cost[j] + costs[part]
            elif len(part) >= 3:
                cand_c = dp_cost[j] + unk_penalty + len(part) * 1.5
            else:
                continue
            if cand_c < best_c:
                best_c = cand_c
                best_j = j
        dp_cost[i] = best_c
        dp_back[i] = best_j

    if dp_cost[n] >= 1e8:
        return token

    parts: list[str] = []
    idx = n
    while idx > 0:
        prev = dp_back[idx]
        parts.append(low[prev:idx])
        idx = prev
    parts.reverse()

    # Only accept split when multiple genuine dictionary words form the token
    known_parts = sum(1 for p in parts if p in costs and len(p) >= 2)
    if len(parts) <= 1 or known_parts < 2:
        return token

    if token[0].isupper() and parts:
        parts[0] = parts[0].capitalize()
    return " ".join(parts)


def _clean_ocr_line(text: str) -> str:
    """Repair glued punctuation and missing spaces in OCR lines without breaking URLs."""
    # Preserve URLs untouched while cleaning surrounding text
    url_pattern = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
    chunks = url_pattern.split(text.strip())
    rebuilt: list[str] = []
    for i, chunk in enumerate(chunks):
        if i % 2 == 1:
            rebuilt.append(chunk)
            continue
        cleaned = re.sub(r"([,;!?])([A-Za-z])", r"\1 \2", chunk)
        cleaned = re.sub(
            r"\b[A-Za-z]{6,}\b",
            lambda m: _split_glued_word(m.group(0)),
            cleaned,
        )
        rebuilt.append(cleaned)
    return re.sub(r"\s+", " ", "".join(rebuilt)).strip()


def get_ocr_engine() -> RapidOCR:
    """Return a cached RapidOCR instance so models load only once."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


@dataclass
class OcrLine:
    text: str
    ocr_confidence: float


@dataclass
class OcrExtractionResult:
    extracted_text: str
    ocr_confidence: float
    width: int
    height: int
    image_format: str
    lines: list[OcrLine]


def validate_and_load_image(image_bytes: bytes) -> tuple[Image.Image, str]:
    """Validate byte size, decode image safely, and verify format."""
    if not image_bytes:
        raise ValueError("The uploaded image file is empty (0 bytes).")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB maximum size limit."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{fmt or 'unknown'}'. "
                    "Please upload PNG, JPG/JPEG, or WEBP."
                )
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            return normalized, fmt
    except UnidentifiedImageError as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read the uploaded image: {exc}") from exc




def extract_text_from_image(image_bytes: bytes) -> OcrExtractionResult:
    """Run OCR on validated image bytes and return combined text and per-line results."""
    pil_img, fmt = validate_and_load_image(image_bytes)
    width, height = pil_img.size

    # Upscale chat screenshots under 1800px wide so small fonts retain word spacing
    if width < 1800:
        scale = min(2.0, 1800.0 / max(width, 1))
        pil_img = pil_img.resize(
            (int(width * scale), int(height * scale)), Image.Resampling.LANCZOS
        )

    rgb_array = np.array(pil_img)
    engine = get_ocr_engine()
    ocr_raw, _ = engine(rgb_array)

    lines: list[OcrLine] = []
    if ocr_raw:
        for item in ocr_raw:
            # RapidOCR returns [box, text, score]
            if len(item) >= 3 and str(item[1]).strip():
                lines.append(
                    OcrLine(
                        text=_clean_ocr_line(str(item[1])),
                        ocr_confidence=round(float(item[2]), 4),
                    )
                )

    combined_text = "\n".join(line.text for line in lines)
    avg_conf = (
        round(sum(line.ocr_confidence for line in lines) / len(lines), 4)
        if lines
        else 0.0
    )

    return OcrExtractionResult(
        extracted_text=combined_text,
        ocr_confidence=avg_conf,
        width=width,
        height=height,
        image_format=fmt,
        lines=lines,
    )
