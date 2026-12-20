# Final Project Report: Social Media Chats / Activity Analyzer

## 1. Project Introduction & Objectives
**Social Media Chats / Activity Analyzer** is an end-to-end AI/ML and Deep Learning triage system that inspects public or user-authorized chat messages, CSV chat exports, and chat screenshots (via OCR) to flag potential risks across four categories (`violence`, `fraud`, `harassment`, `other`), output calibrated/softmax probabilities, route uncertain items to human moderators, and strictly avoid automated accusations.

---

## 2. Dataset Review, Attributes & Leakage Prevention
- **Sources Loaded Online (`92,663` raw records):**
  - `rasheq/scam-shield-sms` (`24,072` rows, English, `CC BY 4.0`)
  - `difraud/difraud` (`sms`: `6,574`, `phishing`: `15,272`, `job_scams`: `14,295`, English, `MIT`)
  - `Arsive/toxicity_classification_jigsaw` (`32,450` rows from `train+validation`, English, `Apache-2.0`)
- **Deduplication & Splitting:** Removed `9,777` normalized raw duplicates plus post-cleaning duplicates **before** splitting (`80,598` unique cleaned records), preserving zero text overlap across the **70% Train (`56,418`) / 15% Validation (`12,090`) / 15% Test (`12,090`)** splits.
- **Class Imbalance Challenge:** `violence` contains only `386` unique records (`0.48%` of data: `270` train, `58` val, `58` test), compared to `48,042` `other` (`59.61%`). Traditional linear models used `class_weight="balanced"`, while Deep Learning models used square-root smoothed inverse class weights (`{'violence': 2.85, 'fraud': 0.406, 'harassment': 0.489, 'other': 0.255}`) in `CrossEntropyLoss`.

---

## 3. Traditional Machine Learning vs. Deep Learning

### Traditional ML Models (Baseline)
- **TF-IDF + Logistic Regression (`best_model.joblib`):** Represents text as `30,000` weighted unigram/bigram counts (`C=5.0`, `class_weight="balanced"`, `max_iter=1000`). Fast (`~10s` training) and directly interpretable via token weights.
- **TF-IDF + Calibrated Linear SVM:** `LinearSVC(C=1.0, balanced)` wrapped in 3-fold sigmoid `CalibratedClassifierCV`.
- **TF-IDF + Random Forest:** `200` decision trees trained on `train_balanced.csv` (`13,770` rows).

### Deep Learning Models
1. **PyTorch BiLSTM (`src/train_bilstm.py`):**
   - **Architecture:** `Embedding(25,000, 128)` → `Dropout(0.2)` → `Bidirectional LSTM(128, hidden=128)` → `Masked Mean + Max Pooling (512-dim)` → `Dropout(0.35)` → `Linear(512, 64) + ReLU` → `Dropout(0.25)` → `Linear(64, 4)` → `Softmax`.
   - **Why BiLSTM helps:** Unlike TF-IDF bag-of-ngrams, BiLSTM reads word order in both forward and backward directions, capturing sequential patterns in threats and scams.
   - **Training:** `8` epochs (`batch_size=128`, `max_len=128`, `AdamW lr=1e-3`, `ReduceLROnPlateau`), duration `2318.2s` (~38.6 min on CPU). Best checkpoint saved at **Epoch 7** (`val_accuracy=0.9092`, `val_macro_f1=0.7726`, `val_violence_f1=0.3971`).
2. **DistilBERT (`src/train_distilbert.py`):**
   - **Architecture:** Pretrained `distilbert-base-uncased` WordPiece tokenizer + 6-layer Transformer encoder + 4-class linear classification head (`max_length=96`–`128`, `AdamW lr=2e-5`, linear warmup, early stopping).
   - **Hardware Requirements & CPU Finding:** Verified on a `8`-logical-core / `16 GB` RAM Windows laptop with `Intel(R) UHD Graphics 620` (no CUDA GPU). Loading `distilbert-base-uncased` succeeded, and `100` batches required >6 minutes on CPU (~2+ hours for 3 epochs on `train_balanced.csv`); therefore full DistilBERT fine-tuning was deferred to GPU execution (`python src/train_distilbert.py --train-split full --epochs 3`).

---

## 4. Actual Measured Held-Out Test Set Results (`test.csv`, `12,090` Messages)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | `violence` P | `violence` R | `violence` F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch BiLSTM** | **90.97%** | 0.7699 | **0.8012** | **0.7841** | **0.9105** | **0.4058** | **0.4828** | **0.4409** |
| **TF-IDF + Logistic Regression** *(Baseline)* | 90.48% | 0.7488 | 0.7783 | 0.7625 | 0.9057 | 0.3433 | 0.3966 | 0.3680 |
| **TF-IDF + Calibrated Linear SVM** | **91.27%** | **0.7862** | 0.7035 | 0.7299 | 0.9109 | 0.4091 | 0.1552 | 0.2250 |
| **TF-IDF + Random Forest** | 78.93% | 0.7038 | 0.6725 | 0.6401 | 0.7954 | 0.5333 | 0.1379 | 0.2192 |

### Key Takeaways (Measured vs. Expected)
- **PyTorch BiLSTM outperformed Logistic Regression** on Macro F1 (`0.7841` vs. `0.7625`), Accuracy (`90.97%` vs. `90.48%`), and `violence` detection (`0.4409` F1 vs. `0.3680` F1; `28 / 58` threats caught directly, with only `1` missed as `other`), while also reducing normal-message False Positives (`587` vs. `660`).
- **Calibrated Linear SVM** achieved the highest raw accuracy (`91.27%`) due to the dominant `other` class, but missed `49 / 58` `violence` examples (`15.52%` recall).

### Generated Charts
- [BiLSTM Training Curves](bilstm_training_curves.png)
- [Model Comparison Chart](phase6_model_comparison_chart.png)
- [All Models Confusion Matrices](phase6_confusion_matrices.png)
- [Top Macro-F1 Confusion Matrix (BiLSTM)](phase6_best_confusion_matrix.png)

---

## 5. System Integration (FastAPI + Next.js + RapidOCR)
- **Backend (`backend/api.py`):** Exposes `/api/health`, `/api/predict`, `/api/predict-csv`, `/api/predict-sample-csv`, `/api/predict-image`, and `/api/evaluation`. Supports `model` selection (`logistic_regression`, `bilstm`, `distilbert`), caches loaded predictors in `ModelManager`, includes UTC timestamps, and rejects missing checkpoints cleanly (`HTTP 503`).
- **Frontend (`frontend/`):** Next.js 16 + TypeScript + Tailwind CSS UI in a Yellow (`#FFC107`) & White (`#FFFFFF`) theme with `<ModelSelector />` integrated across `/analyze`, `/image`, and `/upload`.

---

## 6. Limitations, Ethics & Future Work
1. **Rare `violence` Support (`386` unique rows):** Even with BiLSTM raising `violence` recall to `48.28%`, human review remains mandatory.
2. **Hardware Constraint:** Fine-tuning DistilBERT requires a CUDA GPU for fast multi-epoch iteration.
3. **Ethical Guardrail:** Predictions are strictly triage indicators for human review, never proof of guilt or criminal intent.
