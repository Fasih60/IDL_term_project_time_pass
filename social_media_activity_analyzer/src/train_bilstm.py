"""Phase 2 (DL): Train and save a PyTorch Bidirectional LSTM (BiLSTM) text classifier.

Uses ONLY the existing processed `train` and `validation` splits (`datasets/processed/`),
preserving the exact 70/15/15 split with zero test-set leakage.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    CATEGORY_ORDER,
    build_train_only_anchor_df,
    clean_text,
    normalize_placeholders,
)


PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "bilstm"
REPORTS_DIR = PROJECT_ROOT / "reports"

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
_RE_SEQ_TOKENS = re.compile(r"[a-z]+")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_bilstm_tokens(text: Any) -> list[str]:
    """Normalize placeholders and tokenize text consistently for BiLSTM."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    norm = normalize_placeholders(str(text)).lower().replace("'", "").replace("’", "")
    return _RE_SEQ_TOKENS.findall(norm)


def build_vocab(
    texts: list[str],
    max_vocab_size: int = 25000,
    min_freq: int = 2,
) -> dict[str, int]:
    """Build a word-to-id vocabulary strictly from training messages."""
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(prepare_bilstm_tokens(t))

    vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common():
        if freq < min_freq:
            break
        if len(vocab) >= max_vocab_size:
            break
        vocab[word] = len(vocab)
    return vocab


def encode_variable_sequence(text: Any, vocab: dict[str, int], max_len: int = 256) -> list[int]:
    """Convert raw text into a variable-length token ID list (capped at `max_len`)."""
    unk_id = vocab[UNK_TOKEN]
    pad_id = vocab[PAD_TOKEN]
    tokens = prepare_bilstm_tokens(text)[:max_len]
    ids = [vocab.get(tok, unk_id) for tok in tokens]
    return ids if ids else [pad_id]


def encode_sequence(text: Any, vocab: dict[str, int], max_len: int = 256) -> list[int]:
    """Convert raw text into a fixed-length padded token ID sequence."""
    pad_id = vocab[PAD_TOKEN]
    ids = encode_variable_sequence(text, vocab, max_len=max_len)
    if len(ids) < max_len:
        ids = ids + [pad_id] * (max_len - len(ids))
    return ids[:max_len]


class SequenceDataset(Dataset):
    """PyTorch Dataset wrapping variable-length token ID sequences and integer labels."""

    def __init__(self, sequences: list[list[int]], labels: np.ndarray) -> None:
        self.sequences = sequences
        self.lengths = [len(s) for s in sequences]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


def collate_padded_batch(
    batch: list[tuple[list[int], torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad each batch dynamically to its longest sequence for fast CPU/GPU execution."""
    max_b = max(len(seq) for seq, _ in batch)
    padded = torch.zeros((len(batch), max_b), dtype=torch.long)
    labels = torch.stack([lbl for _, lbl in batch])
    for i, (seq, _) in enumerate(batch):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return padded, labels


class BucketBatchSampler(Sampler[list[int]]):
    """Yield shuffled batches of roughly similar lengths to minimize padding waste."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        noisy_indices = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i] + rng.uniform(-12.0, 12.0),
        )
        batches = [
            noisy_indices[i : i + self.batch_size]
            for i in range(0, len(noisy_indices), self.batch_size)
        ]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class BiLSTMClassifier(nn.Module):
    """Embedding -> Bidirectional LSTM -> Mean+Max Pool -> Dropout -> Dense -> 4 logits."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.40,
        embed_dropout: float = 0.30,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_drop = nn.Dropout(embed_dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).unsqueeze(-1).float()  # (B, L, 1)
        emb = self.embed_drop(self.embedding(input_ids))
        out, _ = self.lstm(emb)  # (B, L, 2*H) — vectorized CPU/GPU kernel (~5x faster than pack on CPU)

        # Masked mean pooling + max pooling over non-padding tokens
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (out * mask).sum(dim=1) / denom

        masked_for_max = out.masked_fill(mask == 0, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        all_pad = (mask.sum(dim=1) == 0).expand_as(max_pool)
        max_pool = torch.where(all_pad, torch.zeros_like(max_pool), max_pool)

        features = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(features)


def compute_smoothed_class_weights(labels: np.ndarray, num_classes: int = 4) -> torch.Tensor:
    """Compute square-root smoothed inverse class weights to stabilize minority-class gradients."""
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels,
    )
    smoothed = np.sqrt(raw_weights)
    smoothed = smoothed / smoothed.mean()
    return torch.tensor(smoothed, dtype=torch.float32)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            total_loss += float(loss.item()) * len(y_batch)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().tolist())
            all_logits.append(logits.cpu())

    avg_loss = total_loss / max(1, len(all_labels))
    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    rep = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(CATEGORY_ORDER))),
        target_names=CATEGORY_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "violence_f1": float(rep["violence"]["f1-score"]),
        "logits": torch.cat(all_logits, dim=0) if all_logits else torch.zeros((0, len(CATEGORY_ORDER))),
        "labels": torch.tensor(all_labels, dtype=torch.long),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit scalar Temperature T > 0 on validation logits to calibrate softmax confidences."""
    if len(labels) == 0:
        return 1.0
    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    nll_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.5, max=10.0)
        loss = nll_criterion(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(_closure)
    fitted_t = float(torch.exp(log_temp).clamp(min=0.5, max=10.0).item())
    return round(fitted_t, 4)


def save_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss", color="#E65100")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss", color="#FFC107")
    axes[0].set_title("BiLSTM Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "train_accuracy" in history[0]:
        axes[1].plot(epochs, [h["train_accuracy"] for h in history], marker="^", linestyle="--", label="Train Accuracy", color="#9CA3AF")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], marker="o", label="Val Accuracy", color="#4B5563")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="s", label="Val Macro F1", color="#FFC107")
    axes[1].set_title("BiLSTM Train vs. Validation Metrics", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_bilstm(
    train_split: str = "train",
    epochs: int = 8,
    batch_size: int = 128,
    max_len: int = 256,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    lr: float = 1e-3,
    patience: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_file = "train.csv" if train_split == "train" else "train_balanced.csv"
    train_df = pd.read_csv(PROCESSED_DIR / train_file)
    val_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_df["raw_text"] = train_df["raw_text"].fillna("").astype(str)
    val_df["raw_text"] = val_df["raw_text"].fillna("").astype(str)
    test_df["raw_text"] = test_df["raw_text"].fillna("").astype(str)

    # Append curated everyday greeting / negation anchors strictly to TRAIN ONLY
    forbidden = set(val_df["raw_text"].map(clean_text)) | set(test_df["raw_text"].map(clean_text))
    anchors = build_train_only_anchor_df(forbidden_cleaned=forbidden)
    if not anchors.empty:
        rep_factor = 15 if train_split == "train" else 3
        train_df = pd.concat([train_df] + [anchors] * rep_factor, ignore_index=True)

    label_to_id = {cat: idx for idx, cat in enumerate(CATEGORY_ORDER)}
    y_train = train_df["category"].map(label_to_id).to_numpy(dtype=np.int64)
    y_val = val_df["category"].map(label_to_id).to_numpy(dtype=np.int64)

    print("=" * 75)
    print("PHASE 2 (DL): TRAINING PYTORCH BiLSTM CLASSIFIER (BUCKETED + CALIBRATED)")
    print("=" * 75)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Train rows ({train_file}): {len(train_df):,} | Val rows: {len(val_df):,}")

    vocab = build_vocab(train_df["raw_text"].tolist(), max_vocab_size=25000, min_freq=2)
    print(f"BiLSTM Vocabulary size: {len(vocab):,} | max_len={max_len}")

    X_train = [encode_variable_sequence(t, vocab, max_len) for t in train_df["raw_text"]]
    X_val = [encode_variable_sequence(t, vocab, max_len) for t in val_df["raw_text"]]

    train_ds = SequenceDataset(X_train, y_train)
    val_ds = SequenceDataset(X_val, y_val)
    train_sampler = BucketBatchSampler(train_ds.lengths, batch_size=batch_size, seed=seed)
    val_order = sorted(range(len(val_ds)), key=lambda i: val_ds.lengths[i])
    val_batches = [
        val_order[i : i + batch_size * 2] for i in range(0, len(val_order), batch_size * 2)
    ]
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_padded_batch)
    val_loader = DataLoader(val_ds, batch_sampler=val_batches, collate_fn=collate_padded_batch)

    class_weights = compute_smoothed_class_weights(y_train, len(CATEGORY_ORDER)).to(device)
    print("Smoothed class weights:", {cat: round(float(w), 3) for cat, w in zip(CATEGORY_ORDER, class_weights)})

    dropout = 0.35
    embed_dropout = 0.20
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=len(CATEGORY_ORDER),
        dropout=dropout,
        embed_dropout=embed_dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        train_preds_ep: list[int] = []
        train_labels_ep: list[int] = []
        total_batches = len(train_loader)
        for batch_idx, (x_batch, y_batch) in enumerate(train_loader, start=1):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(y_batch)
            seen += len(y_batch)
            train_preds_ep.extend(logits.detach().argmax(dim=1).cpu().tolist())
            train_labels_ep.extend(y_batch.cpu().tolist())
            if batch_idx % 150 == 0 or batch_idx == total_batches:
                print(
                    f"    Epoch {epoch} step {batch_idx}/{total_batches} "
                    f"({time.perf_counter() - ep_t0:.0f}s) - avg_loss={running_loss / seen:.4f}",
                    flush=True,
                )

        train_loss = running_loss / max(1, seen)
        train_acc = float(accuracy_score(train_labels_ep, train_preds_ep))
        train_macro_f1 = float(f1_score(train_labels_ep, train_preds_ep, average="macro", zero_division=0))

        val_metrics = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_metrics["macro_f1"])
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "train_macro_f1": round(train_macro_f1, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
            "val_violence_f1": round(val_metrics["violence_f1"], 4),
            "seconds": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"  Epoch {epoch}/{epochs} ({ep_sec:.1f}s) -> "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | violence_f1={val_metrics['violence_f1']:.4f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), MODELS_DIR / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    # Reload best checkpoint and fit Temperature Scaling on validation logits
    best_state = torch.load(MODELS_DIR / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    best_val = evaluate_loader(model, val_loader, criterion, device)
    temperature = fit_temperature(best_val["logits"], best_val["labels"])
    print(f"[CALIBRATION] Fitted validation Temperature Scaling T = {temperature:.4f}")

    total_seconds = round(time.perf_counter() - t_start, 2)
    config = {
        "model_key": "bilstm",
        "model_name": "PyTorch BiLSTM",
        "vocab_size": len(vocab),
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "max_len": max_len,
        "num_classes": len(CATEGORY_ORDER),
        "categories": CATEGORY_ORDER,
        "dropout": dropout,
        "embed_dropout": embed_dropout,
        "label_smoothing": 0.0,
        "temperature": temperature,
        "calibrated": True,
        "learning_rate": lr,
        "batch_size": batch_size,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_macro_f1, 4),
        "training_duration_seconds": total_seconds,
        "device_used": str(device),
        "train_split": train_file,
        "seed": seed,
    }
    (MODELS_DIR / "tokenizer.json").write_text(json.dumps(vocab), encoding="utf-8")
    (MODELS_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (MODELS_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curves(history, REPORTS_DIR / "bilstm_training_curves.png")

    print(
        f"\n[SAVED] BiLSTM artifacts in {MODELS_DIR} | Best epoch={best_epoch}, "
        f"Best val_macro_f1={best_macro_f1:.4f}, Total time={total_seconds:.1f}s"
    )
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch BiLSTM model.")
    parser.add_argument("--train-split", choices=("train", "balanced"), default="train")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_bilstm(
        train_split=args.train_split,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )
