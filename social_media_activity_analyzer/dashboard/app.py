"""Phase 8 & 9: Streamlit Web Dashboard for Social Media Chats / Activity Analyzer.

Connects saved ML artifacts (`models/`), `src/predict.py`, `src/preprocessing.py`,
CSV upload/export, interactive visualizations, and Phase 6 evaluation reports using a
clean Yellow (#FFC107) and White (#FFFFFF) university project theme.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (  # noqa: E402
    CATEGORY_DISPLAY_NAMES,
    ETHICAL_DISCLAIMER,
    MODEL_LABELS,
    ModelManager,
    ModelUnavailableError,
    PredictionResult,
)
from src.preprocessing import CATEGORY_ORDER  # noqa: E402


REPORTS_DIR = PROJECT_ROOT / "reports"

NAV_SECTIONS = [
    "1. Home Dashboard",
    "2. Analyze a Message",
    "3. Prediction Results",
    "4. Suspicious Activity Summary",
    "5. Charts and Visualizations",
    "6. Model Performance",
    "7. About the Project",
]


def inject_custom_css() -> None:
    """Apply the Yellow (#FFC107) and White (#FFFFFF) theme with cards and table highlights."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #1F2937;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFF8E1;
            border-right: 2px solid #FFE082;
        }
        /* Primary and download buttons: Yellow with dark text */
        .stButton > button,
        .stDownloadButton > button {
            background-color: #FFC107 !important;
            color: #111827 !important;
            font-weight: 700 !important;
            border: 1px solid #E0A800 !important;
            border-radius: 8px !important;
            padding: 0.5rem 1.1rem !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background-color: #FFB300 !important;
            color: #000000 !important;
        }
        /* White cards with subtle shadows */
        .analyzer-card {
            background-color: #FFFFFF;
            border: 1px solid #FFE082;
            border-left: 6px solid #FFC107;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 3px 12px rgba(0, 0, 0, 0.06);
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #FDE68A;
            border-top: 4px solid #FFC107;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            text-align: center;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #111827;
            margin: 0.15rem 0;
        }
        .kpi-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #4B5563;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .disclaimer-banner {
            background-color: #FFF8E1;
            border: 1px solid #FFC107;
            border-left: 6px solid #F59E0B;
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            color: #1F2937;
            margin-bottom: 1rem;
            font-size: 0.95rem;
        }
        .badge-review {
            display: inline-block;
            background-color: #FFF8E1;
            border: 1px solid #F59E0B;
            color: #92400E;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
        }
        .badge-safe {
            display: inline-block;
            background-color: #ECFDF5;
            border: 1px solid #10B981;
            color: #065F46;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
        }
        /* Tables: white with yellow header accent */
        div[data-testid="stDataFrame"] {
            background-color: #FFFFFF;
            border: 1px solid #FFE082;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model_manager() -> ModelManager:
    """Load cached ModelManager once per Streamlit process (never retrain at startup)."""
    return ModelManager()


@st.cache_data
def load_evaluation_summary() -> dict[str, Any] | None:
    """Load saved Phase 6 evaluation summary JSON if available."""
    summary_path = REPORTS_DIR / "phase6_evaluation_summary.json"
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def render_disclaimer() -> None:
    """Show ethical disclaimer banner on every analytical page."""
    st.markdown(
        f"""
        <div class="disclaimer-banner">
            <strong>Important Ethical Notice:</strong> {ETHICAL_DISCLAIMER}
            False positives can occur on sarcasm, slang, or benign discussions containing sensitive keywords.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[tuple[str, str]]) -> None:
    """Render a responsive row of white KPI cards with yellow top borders."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def style_results_table(df: pd.DataFrame) -> Any:
    """Style prediction dataframe with white rows and light-yellow highlights on review flags."""
    def highlight_row(row: pd.Series) -> list[str]:
        if row.get("needs_human_review", False):
            return ["background-color: #FFF8E1; color: #111827;" for _ in row]
        return ["background-color: #FFFFFF; color: #1F2937;" for _ in row]

    return df.style.apply(highlight_row, axis=1)


def page_home(predictor: Any, eval_summary: dict[str, Any] | None) -> None:
    st.title("Social Media Chats / Activity Analyzer")
    st.caption(
        "AI-assisted text classification & human-review triage dashboard (Traditional ML & Deep Learning)"
    )
    render_disclaimer()

    batch_df: pd.DataFrame | None = st.session_state.get("batch_results")
    if batch_df is not None and not batch_df.empty:
        total_msgs = len(batch_df)
        flagged_msgs = int((batch_df["predicted_category"] != "other").sum())
        review_msgs = int(batch_df["needs_human_review"].sum())
        avg_conf = float(batch_df["confidence"].mean() * 100)
        render_kpi_row(
            [
                ("Uploaded Messages Analyzed", f"{total_msgs:,}"),
                ("Suspicious Indicators", f"{flagged_msgs:,}"),
                ("Needs Human Review", f"{review_msgs:,}"),
                ("Avg Confidence", f"{avg_conf:.1f}%"),
            ]
        )
    elif eval_summary is not None:
        best_metrics = next(
            (
                m
                for m in eval_summary["model_comparison"]
                if m["model_key"] == eval_summary["selected_best_model_key"]
            ),
            eval_summary["model_comparison"][0],
        )
        render_kpi_row(
            [
                ("Top Test Model", str(best_metrics["model_name"])),
                ("Test Accuracy", f"{best_metrics['accuracy']*100:.2f}%"),
                ("Test Macro F1", f"{best_metrics['macro_f1']:.4f}"),
                ("Evaluated Test Rows", f"{eval_summary['test_size']:,}"),
            ]
        )

    st.markdown("### Monitored Categories")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="analyzer-card">
                <strong>1. Fighting / Violence-Related (<code>violence</code>)</strong><br/>
                Detects explicit threats of physical harm or violence indicators for urgent human review.
            </div>
            <div class="analyzer-card">
                <strong>2. Fraud / Scams / Suspicious Financial (<code>fraud</code>)</strong><br/>
                Flags phishing links, OTP/bank scams, prize fraud, and deceptive job/financial messages.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="analyzer-card">
                <strong>3. Harassment / Bullying / Hate Speech (<code>harassment</code>)</strong><br/>
                Identifies abusive remarks, insults, and identity-based hate speech indicators.
            </div>
            <div class="analyzer-card">
                <strong>4. Other / Normal / Unclear (<code>other</code>)</strong><br/>
                Everyday conversations, benign messages, or unclear inputs routed for review when uncertain.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### System Integration Status")
    st.success(
        f"Active Prediction Model: `{predictor.model_name}` loaded from `models/`. "
        "No retraining occurs on dashboard startup."
    )
    st.info(
        "Use the sidebar on the left to **Analyze a Message**, inspect **Prediction Results**, "
        "review the **Suspicious Activity Summary**, or inspect **Model Performance**."
    )


def page_analyze_message(predictor: Any) -> None:
    st.title("Analyze a Single Message")
    render_disclaimer()

    st.markdown("Choose a **labeled sample message** or paste any authorized chat/text message below:")
    sample_cols = st.columns(5)
    samples = {
        "Normal": "Hey, are we still meeting at the library at 3pm for our group project?",
        "Fraud": "URGENT: Your bank account is suspended! Click http://verify-bank-now.com and send your OTP.",
        "Violence": "I am going to find you tonight and kill you if you come near my house.",
        "Harassment": "You are such a pathetic idiot, nobody wants you here, shut up.",
        "Ambiguous": "I am going to hit the bank later and destroy that exam.",
    }
    for col, (btn_label, sample_txt) in zip(sample_cols, samples.items()):
        with col:
            if st.button(f"Sample: {btn_label}", width="stretch"):
                st.session_state["single_msg_input"] = sample_txt

    msg_input = st.text_area(
        "Enter or paste message text:",
        key="single_msg_input",
        height=130,
        placeholder="Paste a chat message here to inspect category prediction, confidence, and review status...",
    )

    if st.button("Analyze Message", type="primary"):
        res: PredictionResult = predictor.predict_one(msg_input)
        st.session_state["last_single_result"] = res
        row_df = pd.DataFrame(
            [
                {
                    "raw_text": res.raw_text,
                    "cleaned_text": res.cleaned_text,
                    "predicted_category": res.predicted_category,
                    "display_category": res.display_category,
                    "confidence": res.confidence,
                    "is_uncertain": res.is_uncertain,
                    "needs_human_review": res.needs_human_review,
                    "review_status": res.review_status,
                    "warning_message": res.warning_message,
                }
            ]
        )
        prev_df: pd.DataFrame | None = st.session_state.get("batch_results")
        st.session_state["batch_results"] = (
            row_df if prev_df is None else pd.concat([row_df, prev_df], ignore_index=True)
        )

    res: PredictionResult | None = st.session_state.get("last_single_result")
    if res is not None:
        st.markdown("---")
        c_left, c_right = st.columns([1.2, 1.0])
        with c_left:
            badge_cls = "badge-review" if res.needs_human_review else "badge-safe"
            st.markdown(
                f"""
                <div class="analyzer-card">
                    <div style="font-size:0.9rem; color:#4B5563;">Predicted Category</div>
                    <h3 style="margin:0.2rem 0 0.5rem 0;">{res.display_category} (<code>{res.predicted_category}</code>)</h3>
                    <div style="margin-bottom:0.5rem;"><strong>Confidence (Calibrated Probability):</strong> {res.confidence*100:.2f}%</div>
                    <span class="{badge_cls}">{res.review_status}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if res.warning_message:
                st.warning(res.warning_message)
            else:
                st.success("High-confidence normal indicator. No suspicious activity flagged.")

            with st.expander("View Preprocessed Tokens (Transparency)"):
                st.code(res.cleaned_text if res.cleaned_text else "(empty after cleaning)", language="text")

        with c_right:
            prob_df = pd.DataFrame(
                {
                    "Category": [CATEGORY_DISPLAY_NAMES[c] for c in CATEGORY_ORDER],
                    "Probability (%)": [res.probabilities[c] * 100 for c in CATEGORY_ORDER],
                }
            )
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            bars = ax.barh(prob_df["Category"], prob_df["Probability (%)"], color="#FFC107", edgecolor="#333333")
            ax.set_xlim(0, 108)
            ax.set_xlabel("Probability (%)")
            ax.set_title("Class Probability Breakdown", fontweight="bold")
            ax.invert_yaxis()
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def page_prediction_results() -> None:
    st.title("Prediction Results (Filter & Export)")
    render_disclaimer()

    df: pd.DataFrame | None = st.session_state.get("batch_results")
    if df is None or df.empty:
        st.info("No results yet. Go to **2. Analyze a Message** to check messages first.")
        return

    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.0, 1.4])
    with f1:
        cat_filter = st.multiselect(
            "Filter by Category",
            options=CATEGORY_ORDER,
            default=CATEGORY_ORDER,
        )
    with f2:
        review_filter = st.selectbox(
            "Human Review Status",
            ["All", "Needs Human Review Only", "Likely Normal Only"],
        )
    with f3:
        min_conf = st.slider("Min Confidence (%)", 0, 100, 0) / 100.0
    with f4:
        search_q = st.text_input("Keyword Search", placeholder="e.g., bank, kill, meeting...")

    filtered = df[df["predicted_category"].isin(cat_filter)].copy()
    if review_filter == "Needs Human Review Only":
        filtered = filtered[filtered["needs_human_review"] == True]  # noqa: E712
    elif review_filter == "Likely Normal Only":
        filtered = filtered[filtered["needs_human_review"] == False]  # noqa: E712

    filtered = filtered[filtered["confidence"] >= min_conf]
    if search_q.strip():
        filtered = filtered[
            filtered["raw_text"].astype(str).str.contains(search_q.strip(), case=False, na=False)
        ]

    st.write(f"Showing **{len(filtered):,}** of **{len(df):,}** analyzed messages (rows needing human review are highlighted in light yellow).")
    display_cols = [
        "raw_text",
        "predicted_category",
        "display_category",
        "confidence",
        "needs_human_review",
        "review_status",
        "warning_message",
    ]
    st.dataframe(style_results_table(filtered[display_cols]), width="stretch", height=420)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Filtered Results to CSV",
        data=csv_bytes,
        file_name="analyzed_chat_predictions.csv",
        mime="text/csv",
    )


def page_suspicious_summary() -> None:
    st.title("Suspicious Activity Summary")
    render_disclaimer()

    df: pd.DataFrame | None = st.session_state.get("batch_results")
    if df is None or df.empty:
        st.info("Check messages in **2. Analyze a Message** to view the suspicious activity triage summary.")
        return

    total = len(df)
    violence_cnt = int((df["predicted_category"] == "violence").sum())
    fraud_cnt = int((df["predicted_category"] == "fraud").sum())
    harass_cnt = int((df["predicted_category"] == "harassment").sum())
    uncertain_cnt = int(df["is_uncertain"].sum())

    render_kpi_row(
        [
            ("Violence Indicators", f"{violence_cnt:,}"),
            ("Fraud Indicators", f"{fraud_cnt:,}"),
            ("Harassment Indicators", f"{harass_cnt:,}"),
            ("Uncertain / Unclear", f"{uncertain_cnt:,}"),
        ]
    )

    st.markdown("### Priority Human-Review Queue")
    queue = df[df["needs_human_review"] == True].copy()  # noqa: E712
    # Sort severity: violence -> fraud -> harassment -> other, then confidence descending
    sev_rank = {"violence": 0, "fraud": 1, "harassment": 2, "other": 3}
    queue["_rank"] = queue["predicted_category"].map(sev_rank)
    queue = queue.sort_values(["_rank", "confidence"], ascending=[True, False]).drop(columns=["_rank"])

    if queue.empty:
        st.success(f"Out of {total:,} messages, none were flagged for human review.")
    else:
        st.warning(
            f"{len(queue):,} of {total:,} messages ({len(queue)/total*100:.1f}%) are queued for human review. "
            "Remember: automated flags can contain false positives and require human context verification."
        )
        st.dataframe(
            style_results_table(
                queue[["raw_text", "display_category", "confidence", "review_status", "warning_message"]]
            ),
            width="stretch",
            height=380,
        )


def page_charts() -> None:
    st.title("Charts and Visualizations")
    render_disclaimer()

    df: pd.DataFrame | None = st.session_state.get("batch_results")
    if df is not None and not df.empty:
        st.subheader("Uploaded Batch Analysis Charts")
        c1, c2 = st.columns(2)
        with c1:
            counts = df["predicted_category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(counts.index, counts.values, color=["#E65100", "#FFC107", "#FFB300", "#FFE082"], edgecolor="#333333")
            ax.set_title("Category-Wise Message Counts", fontweight="bold")
            ax.set_ylabel("Messages")
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h, f"{int(h)}", ha="center", va="bottom", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(df["confidence"] * 100, bins=10, range=(0, 100), color="#FFC107", edgecolor="#333333")
            ax.axvline(60, color="#DC2626", linestyle="--", label="Uncertainty Threshold (60%)")
            ax.set_title("Prediction Confidence Distribution", fontweight="bold")
            ax.set_xlabel("Confidence (%)")
            ax.set_ylabel("Message Count")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        rev_counts = df["review_status"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 3.3))
        bars = ax.barh(rev_counts.index, rev_counts.values, color="#FFD54F", edgecolor="#333333")
        ax.set_title("Human Review Queue Breakdown", fontweight="bold")
        ax.set_xlabel("Messages")
        ax.invert_yaxis()
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.1, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No CSV batch analyzed yet — showing the training dataset distribution charts from Phases 3 & 4.")
        for title, filename in (
            ("Raw Combined Category Distribution (Phase 3)", "phase3_category_distribution.png"),
            ("Train vs. Balanced Train Distribution (Phase 4)", "phase4_split_distribution.png"),
        ):
            img_path = REPORTS_DIR / filename
            if img_path.exists():
                st.subheader(title)
                st.image(str(img_path), width="stretch")


def page_model_performance(eval_summary: dict[str, Any] | None) -> None:
    st.title("Model Performance & Evaluation")
    render_disclaimer()

    if eval_summary is None:
        st.warning("Evaluation summary not found. Run `python src/evaluate_model.py` first.")
        return

    st.markdown(
        f"""
        <div class="analyzer-card">
            <strong>Selected Best Model:</strong> {eval_summary['selected_best_model_name']}<br/>
            <strong>Selection Criterion:</strong> {eval_summary['selection_criterion']}<br/>
            <strong>Held-Out Test Set Size:</strong> {eval_summary['test_size']:,} messages
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Model Comparison on Held-Out Test Set")
    comp_df = pd.DataFrame(eval_summary["model_comparison"]).sort_values("macro_f1", ascending=False)
    st.dataframe(
        comp_df[
            ["model_name", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "violence_f1"]
        ].style.format(
            {
                "accuracy": "{:.4f}",
                "macro_precision": "{:.4f}",
                "macro_recall": "{:.4f}",
                "macro_f1": "{:.4f}",
                "weighted_f1": "{:.4f}",
                "violence_f1": "{:.4f}",
            }
        ),
        width="stretch",
    )

    st.subheader("Best Model Per-Class Metrics & Error Counts")
    per_class_df = pd.DataFrame(eval_summary["best_model_per_class"])
    st.dataframe(
        per_class_df.style.format(
            {"precision": "{:.4f}", "recall": "{:.4f}", "f1_score": "{:.4f}"}
        ),
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        p1 = REPORTS_DIR / "phase6_model_comparison_chart.png"
        if p1.exists():
            st.image(str(p1), caption="Test Set Model Comparison", width="stretch")
    with c2:
        p2 = REPORTS_DIR / "phase6_best_confusion_matrix.png"
        if p2.exists():
            st.image(str(p2), caption="Best Model Confusion Matrix", width="stretch")

    best_metrics = next(
        (
            m
            for m in eval_summary["model_comparison"]
            if m["model_key"] == eval_summary["selected_best_model_key"]
        ),
        eval_summary["model_comparison"][0],
    )
    best_viol = next(
        (r for r in eval_summary["best_model_per_class"] if r["category"] == "violence"),
        None,
    )
    viol_recall_txt = f"{best_viol['recall']*100:.2f}%" if best_viol else "N/A"
    st.markdown("### Why False Positives and False Negatives Have Different Risks")
    st.markdown(
        f"""
        - **False Positive (Normal message flagged as suspicious):** Can unfairly flag innocent users or create alert fatigue for reviewers.
        - **False Negative (Suspicious message missed as Normal):** Allows genuine scams, harassment, or physical threats to slip through unreviewed.
        - **Why Macro F1 Was Used Instead of Accuracy Alone:** Normal (`other`) messages make up ~60% of the test set, while `violence` is only ~0.48%. Selection by **Macro F1** picks **{best_metrics['model_name']}** (`Macro F1 = {best_metrics['macro_f1']:.4f}`, `violence` recall = `{viol_recall_txt}`) rather than over-conservative majority-biased baselines.
        """
    )


def page_about() -> None:
    st.title("About the Project")
    render_disclaimer()

    st.markdown(
        """
        <div class="analyzer-card">
            <h3>Social Media Chats / Activity Analyzer</h3>
            <p>
                A university final-year AI/ML web application that classifies public or user-authorized text messages
                into four categories (<strong>Fighting/Violence</strong>, <strong>Fraud/Scams</strong>,
                <strong>Harassment/Hate Speech</strong>, and <strong>Other/Normal/Unclear</strong>) to assist human reviewers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Public Datasets & Licences Used")
    st.markdown(
        """
        | Dataset | Source | Language | Licence | Role in Project |
        | :--- | :--- | :--- | :--- | :--- |
        | **ScamShield SMS** | `rasheq/scam-shield-sms` | English | CC BY 4.0 | SMS financial scams & safe messages |
        | **DIFrauD (`sms`, `phishing`, `job_scams`)** | `difraud/difraud` | English | MIT | Deceptive phishing/job/SMS scams & normal texts |
        | **Jigsaw Toxicity (`train+validation`)** | `Arsive/toxicity_classification_jigsaw` | English | Apache-2.0 | Threats (`violence`), harassment/hate (`harassment`), clean comments (`other`) |
        """
    )

    st.subheader("Known Limitations & Ethical Principles")
    st.markdown(
        """
        1. **No Private Platform Access:** Designed strictly for public datasets and user-authorized text/image inputs; never accesses private WhatsApp, Instagram, or Facebook accounts.
        2. **Indicators Only, Not Proof:** High confidence does not prove intent or guilt. Sarcasm, idioms (*"destroy that exam"*), and slang can trigger false positives.
        3. **Rare-Class Constraint:** `violence` represents only `386` unique source examples (`0.48%`), making human review essential for high-stakes decisions.
        4. **English-Only Scope:** Trained on English text; non-English or code-mixed messages may be misclassified or marked uncertain.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Social Media Chats / Activity Analyzer",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    manager = get_model_manager()
    avail_models = [m for m in manager.list_models() if m["available"]]
    avail_keys = [m["model_key"] for m in avail_models] or ["logistic_regression"]

    with st.sidebar:
        st.markdown("## Activity Analyzer")
        st.caption("Yellow & White Edition")
        page = st.radio("Navigation", NAV_SECTIONS, label_visibility="collapsed")
        st.markdown("---")
        selected_model_key = st.selectbox(
            "Prediction Model",
            options=avail_keys,
            format_func=lambda k: MODEL_LABELS.get(k, k),
        )
        conf_thresh = st.slider(
            "Uncertainty Review Threshold (%)",
            min_value=40,
            max_value=85,
            value=60,
            step=5,
            help="Predictions below this probability are automatically flagged as uncertain for human review.",
        ) / 100.0
        st.markdown(
            """
            <div style="font-size:0.8rem; color:#4B5563; margin-top:0.5rem;">
                <strong>Human-in-the-Loop Mode:</strong><br/>
                All suspicious & uncertain predictions are routed for human verification.
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        predictor = manager.get_predictor(
            model_key=selected_model_key, confidence_threshold=conf_thresh
        )
    except (FileNotFoundError, ModelUnavailableError, ValueError) as exc:
        st.error(str(exc))
        return

    eval_summary = load_evaluation_summary()

    if page == NAV_SECTIONS[0]:
        page_home(predictor, eval_summary)
    elif page == NAV_SECTIONS[1]:
        page_analyze_message(predictor)
    elif page == NAV_SECTIONS[2]:
        page_prediction_results()
    elif page == NAV_SECTIONS[3]:
        page_suspicious_summary()
    elif page == NAV_SECTIONS[4]:
        page_charts()
    elif page == NAV_SECTIONS[5]:
        page_model_performance(eval_summary)
    else:
        page_about()


if __name__ == "__main__":
    main()
