# Social Media Chats / Activity Analyzer

An offline-capable AI/ML and Deep Learning moderation assistant that inspects chat messages and uploaded chat screenshots (via offline RapidOCR) across four categories:

1. **Fighting / Violence-Related** (`violence`)
2. **Fraud / Scam / Financial** (`fraud`)
3. **Harassment / Bullying / Hate** (`harassment`)
4. **Other / Normal / Unclear** (`other`)

> **Ethical Disclaimer:** Predictions are automated indicators for human review only and never constitute proof of wrongdoing. Messages below the confidence threshold (default `60%`) or uncertain edge cases are flagged for human review.

---

## Project Structure

```text
term project/
├── README.md                          # This setup & run guide
├── .gitignore                         # Ignores venvs, caches, and oversized (>100 MB) artifacts
├── Deep_Learning_Project_Report.docx  # Updated course documentation (Word)
├── Deep_Learning_Project_Report.pdf   # Updated course documentation (PDF)
└── social_media_activity_analyzer/    # Main application & ML codebase
    ├── backend/api.py                 # FastAPI REST API (port 8000)
    ├── frontend/                      # Next.js + TypeScript + Tailwind UI (port 3000)
    ├── dashboard/app.py               # Optional Streamlit UI
    ├── src/                           # Preprocessing, ML/BiLSTM training, OCR & inference
    ├── models/                        # Pre-trained LogReg, Calibrated SVM & PyTorch BiLSTM weights
    ├── datasets/test_images/          # Sample chat screenshots for OCR testing
    ├── reports/                       # Evaluation metrics, confusion matrices & plots
    ├── tests/test_analyzer.py         # Automated pytest suite (29 tests)
    └── requirements.txt               # Python dependencies
```

---

## Prerequisites

- **Python** `3.10+` (developed & tested on Python `3.14`)
- **Node.js** `18+` (LTS `20+` / `22+` recommended) & **npm**
- **Git** (optional, if cloning from GitHub)

---

## Quick Start: Run the Web App Locally

Pre-trained model checkpoints (`TF-IDF + Logistic Regression` and `PyTorch BiLSTM`) are already included in `social_media_activity_analyzer/models/`, so you can run the application **immediately** without retraining.

### Step 1: Set Up the Python Environment

Open a terminal inside `social_media_activity_analyzer/`:

```powershell
cd social_media_activity_analyzer
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install uvicorn python-multipart
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install uvicorn python-multipart
```

### Step 2: Start the FastAPI Backend (Terminal 1)

From `social_media_activity_analyzer/` (with `.venv` activated):

```powershell
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Verify the API is healthy by opening [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) in your browser. Both `logistic_regression` and `bilstm` should show `"available": true`.

### Step 3: Start the Next.js Frontend (Terminal 2)

Open a **second terminal** inside `social_media_activity_analyzer/frontend/`:

```powershell
cd social_media_activity_analyzer\frontend
npm install
npm run dev
```

*(Note: `frontend/next.config.ts` automatically forwards `/api/*` requests to `http://127.0.0.1:8000/api/*`, so keep Terminal 1 running.)*

### Step 4: Open the App in Your Browser

Visit **[http://localhost:3000](http://localhost:3000)**:
- **Check a Message (`/analyze`):** Paste a text or pick a sample chip, switch between **Logistic Regression (Default)** and **BiLSTM**, and inspect class probabilities + influential words.
- **Check an Image (`/image`):** Upload a screenshot (samples available in `social_media_activity_analyzer/datasets/test_images/`), review extracted OCR text, edit if needed, and re-check.
- **Model Accuracy (`/performance`):** Inspect held-out test metrics (`12,090` messages), per-class F1 scores, and confusion matrices.

---

## Run Automated Tests

From `social_media_activity_analyzer/` (with `.venv` active):

```powershell
pytest tests/test_analyzer.py -v
```

*(Verifies preprocessing, negations, all 4 categories, ambiguity/empty/long/OOV edge cases, RapidOCR + glued-word repair, BiLSTM tensor shapes, FastAPI routes, and Streamlit pages across 29 test cases.)*

---

## Optional: Rebuild Datasets & Retrain Models from Scratch

Because `datasets/processed/*.csv` (`~119 MB`) and `models/random_forest.joblib` (`~100.5 MB`) are excluded from Git via `.gitignore`, only run these steps if you want to regenerate datasets or retrain models from scratch (**Step 1 requires internet** to download Hugging Face datasets; retraining all models on CPU takes ~25–30 minutes):

```powershell
cd social_media_activity_analyzer

# 1. Download, clean, deduplicate & create 70/15/15 splits (requires internet)
python src/preprocessing.py

# 2. Train Traditional ML models (LogReg, Calibrated Linear SVM, Random Forest)
python src/train_model.py

# 3. Train PyTorch BiLSTM + Temperature Scaling (CPU-friendly, ~21 min for 8 epochs)
python src/train_bilstm.py

# 4. Evaluate all 4 models on test.csv (12,090 rows) & generate charts in reports/
python src/evaluate_model.py
```

---

## Troubleshooting

- **Backend shows offline in the UI:** Make sure Terminal 1 (`uvicorn backend.api:app --host 127.0.0.1 --port 8000`) is still running and returning HTTP 200 at `http://127.0.0.1:8000/api/health`.
- **`No module named multipart` on image upload:** Run `pip install python-multipart` inside your active `.venv`.
- **NLTK WordNet download error offline:** If running `clean_text` in a fresh offline environment, `src/preprocessing.py` automatically falls back to built-in scikit-learn stopwords and rule-based lemmatization, or run once with internet: `python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords'); nltk.download('omw-1.4')"`.
- **PowerShell script execution policy error on `Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke Python directly via `.\.venv\Scripts\python.exe`.
