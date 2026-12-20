# Social Media Chats / Activity Analyzer

An AI/ML and Deep Learning web application that inspects public or user-authorized chat messages, CSV exports, and chat screenshots (via RapidOCR) to flag potential safety or scam indicators across four categories:

1. **Fighting or violence-related content** (`violence`)
2. **Fraud, scams, or suspicious financial messages** (`fraud`)
3. **Harassment, bullying, or hate speech** (`harassment`)
4. **Other / Normal / Unclear content** (`other`)

> **Ethical Disclaimer:** Predictions are automated indicators for human review only and are **not** proof of wrongdoing or criminal activity. This project never accesses private WhatsApp, Instagram, Facebook, or other private accounts.

---

## 1. Traditional ML vs. Deep Learning Models Used

| Model | Type | Architecture / Features | Training Setup | Status |
| :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + Logistic Regression** *(Default)* | Traditional ML | 30,000 TF-IDF unigrams/bigrams | `C=5.0`, `class_weight="balanced"`, `max_iter=1000` | Trained & Saved (`models/best_model.joblib`) |
| **TF-IDF + Calibrated Linear SVM** | Traditional ML | 30,000 TF-IDF features | `LinearSVC(C=1.0, balanced)` + 3-fold sigmoid calibration | Trained & Saved (`models/linear_svm_calibrated.joblib`) |
| **TF-IDF + Random Forest** | Traditional ML | 30,000 TF-IDF features | `n_estimators=200`, `max_depth=None`, trained on `train_balanced` | Trained & Saved (`models/random_forest.joblib`) |
| **PyTorch BiLSTM** | Deep Learning | `Embedding(25k, 128)` → `BiLSTM(128)` → `Mean+Max Pool` → `Dropout(0.35)` → `Dense(64)` → `Softmax` | `8` epochs (`best_epoch=7`), `lr=1e-3`, smoothed class weights, `2318.2s` on CPU | Trained & Saved (`models/bilstm/`) |
| **DistilBERT (`distilbert-base-uncased`)** | Deep Learning (Transformer) | Pretrained WordPiece tokenizer + 6-layer Transformer + 4-class head | `src/train_distilbert.py` (`lr=2e-5`, 3–5 epochs, GPU/CPU) | Ready-to-train script *(requires GPU or ~2h CPU)* |
| **RapidOCR (`rapidocr-onnxruntime`)** | OCR Inference | Pretrained ONNX OCR engine | Inference only for `/image` screenshot text extraction | Active |

---

## 2. Dataset Sizes, Splits & Leakage Prevention

- **Raw Records Loaded Online (`92,663` total):**
  - `rasheq/scam-shield-sms` (`24,072` rows; `CC BY 4.0`)
  - `difraud/difraud` (`sms`: `6,574`, `phishing`: `15,272`, `job_scams`: `14,295`; `MIT`)
  - `Arsive/toxicity_classification_jigsaw` (`train+validation`: `32,450`; `Apache-2.0`)
- **Final Unique Cleaned Dataset (`80,598` rows):** Standardized to `raw_text`, `category`, `source_dataset`, `cleaned_text`.
- **Stratified Splits (`70% / 15% / 15%`, deduplicated prior to splitting):**
  - **Train (`train.csv`):** `56,418` (`violence`: `270`, `fraud`: `13,338`, `harassment`: `9,181`, `other`: `33,629`)
  - **Balanced Train (`train_balanced.csv`):** `13,770` (`violence`: `270`, `fraud`: `4,500`, `harassment`: `4,500`, `other`: `4,500`)
  - **Validation (`validation.csv`):** `12,090` (`violence`: `58`, `fraud`: `2,858`, `harassment`: `1,967`, `other`: `7,207`)
  - **Test (`test.csv`):** `12,090` (`violence`: `58`, `fraud`: `2,858`, `harassment`: `1,968`, `other`: `7,206`)

---

## 3. Actual Measured Test Set Results (`test.csv`, `12,090` Messages)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | `violence` P | `violence` R | `violence` F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch BiLSTM** | **90.97%** | 0.7699 | **0.8012** | **0.7841** | **0.9105** | **0.4058** | **0.4828** | **0.4409** |
| **TF-IDF + Logistic Regression** *(Baseline)* | 90.48% | 0.7488 | 0.7783 | 0.7625 | 0.9057 | 0.3433 | 0.3966 | 0.3680 |
| **TF-IDF + Calibrated Linear SVM** | **91.27%** | **0.7862** | 0.7035 | 0.7299 | 0.9109 | 0.4091 | 0.1552 | 0.2250 |
| **TF-IDF + Random Forest** | 78.93% | 0.7038 | 0.6725 | 0.6401 | 0.7954 | 0.5333 | 0.1379 | 0.2192 |

*Note on DistilBERT:* Local hardware has `8` CPU cores (`16 GB` RAM) and integrated Intel UHD Graphics 620 (no CUDA GPU). 100 steps of `distilbert-base-uncased` took >6 minutes on CPU (~2+ hours for 3 epochs), so DistilBERT was not run to completion on this CPU; `src/train_distilbert.py` is ready for GPU execution (`--train-split full --epochs 3`).

---

## 4. Setup & Running the Application (Windows PowerShell)

```powershell
cd social_media_activity_analyzer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Start FastAPI Backend + Next.js Frontend
1. **Terminal 1 (FastAPI API on port 8000):**
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.api:app --host 127.0.0.1 --port 8000
   ```
2. **Terminal 2 (Next.js UI on port 3000):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
3. Open `http://localhost:3000` (select between **Logistic Regression**, **BiLSTM**, and **DistilBERT** on `/analyze`, `/image`, or `/upload`).

### Train Models & Run Tests
```powershell
python src/train_model.py              # Traditional ML models
python src/train_bilstm.py             # PyTorch BiLSTM
python src/train_distilbert.py         # Fine-tune DistilBERT (GPU recommended)
python src/evaluate_model.py           # Compare all available models on test.csv
pytest tests/test_analyzer.py -v       # Run automated test suite
```

---

## 5. Future Improvements
1. Fine-tune `src/train_distilbert.py` on a CUDA GPU (e.g., Google Colab / Kaggle T4) to add Transformer test metrics alongside BiLSTM.
2. Expand `violence` training examples beyond `386` unique rows to raise `violence` precision/recall further.
3. Add multilingual / Roman-Urdu support and conversation-thread context modeling.

See [reports/FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md) for full methodology and error analysis.
