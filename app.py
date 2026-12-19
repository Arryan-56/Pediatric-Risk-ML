"""Pediatric Disease Risk Stratification - Streamlit decision-support interface.

Run:  python -m streamlit run app.py   (or double-click run.bat)
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import RESULTS_DIR, RISK_LEVELS, SYMPTOMS  # noqa: E402
from src.predict import RiskPredictor  # noqa: E402

st.set_page_config(
    page_title="Pediatric Disease Risk Stratification",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RISK_STYLES = {
    "High": {"accent": "#B91C1C", "bg": "#FEF2F2", "border": "#FCA5A5", "text": "#7F1D1D"},
    "Moderate": {"accent": "#B45309", "bg": "#FFFBEB", "border": "#FCD34D", "text": "#78350F"},
    "Low": {"accent": "#15803D", "bg": "#F0FDF4", "border": "#86EFAC", "text": "#14532D"},
}

ADVICE = {
    "High": "Prioritise for immediate review by a senior clinician.",
    "Moderate": "Needs clinical assessment in normal queue order; re-check if the child worsens.",
    "Low": "Likely minor illness; staff should still confirm with a clinical assessment.",
}

SYMPTOM_GROUPS = [
    (
        "Respiratory & Breathing",
        [
            "cough", "barking_cough", "whooping_fits", "post_cough_vomiting",
            "wheezing", "stridor", "difficulty_breathing", "chest_indrawing",
            "cyanosis", "chest_pain",
        ],
    ),
    (
        "Upper Airway, Throat & Ear",
        [
            "runny_nose", "nasal_congestion", "sneezing", "sore_throat",
            "drooling", "painful_swallowing", "muffled_voice", "hoarse_voice",
            "leaning_forward", "ear_pain", "ear_tugging",
        ],
    ),
    (
        "General & Constitutional",
        ["fever", "headache", "dizziness", "fatigue", "poor_feeding", "irritability"],
    ),
    (
        "Skin, Allergy & Eyes",
        [
            "rash", "blister_rash", "dry_itchy_skin", "hives", "facial_swelling",
            "allergen_exposure", "itchy_eyes", "red_eye", "eye_discharge",
        ],
    ),
    (
        "Gastrointestinal & Urinary",
        ["vomiting", "diarrhea", "abdominal_pain", "painful_urination", "frequent_urination"],
    ),
]

_grouped_keys = [k for _, keys in SYMPTOM_GROUPS for k in keys]
assert len(_grouped_keys) == len(SYMPTOMS) and set(_grouped_keys) == set(SYMPTOMS), (
    "SYMPTOM_GROUPS must partition src.config.SYMPTOMS exactly."
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.25rem;
        max-width: 1320px;
    }
    .page-header {
        border-bottom: 1px solid #DCE3EA;
        padding-bottom: 0.75rem;
        margin-bottom: 0.9rem;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F2942;
        margin: 0;
        line-height: 1.25;
    }
    .page-subtitle {
        font-size: 0.94rem;
        color: #475569;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .clinical-notice {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #B45309;
        border-radius: 6px;
        padding: 0.65rem 0.95rem;
        color: #78350F;
        font-size: 0.88rem;
        line-height: 1.45;
        margin-bottom: 1rem;
    }
    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
        margin-top: 0.35rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid #EEF2F6;
        padding-bottom: 0.2rem;
    }
    .risk-card {
        border-radius: 8px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .risk-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.15rem;
    }
    .risk-value {
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }
    .risk-meta {
        font-size: 0.92rem;
        font-weight: 500;
    }
    .advice-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4E89;
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        color: #1E293B;
        font-size: 0.91rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
    }
    div[data-testid="stCheckbox"] label p {
        font-size: 0.89rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#334155",
            titleColor="#334155",
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#1E293B",
            titleColor="#1E293B",
            labelFontSize=12,
        )
    )


def build_probability_chart(probabilities: dict, threshold: float) -> alt.Chart:
    df = pd.DataFrame(
        {
            "Risk": RISK_LEVELS,
            "Probability": [probabilities[r] for r in RISK_LEVELS],
            "Label": [f"{probabilities[r]:.1%}" for r in RISK_LEVELS],
        }
    )
    color_scale = alt.Scale(
        domain=RISK_LEVELS,
        range=[RISK_STYLES["Low"]["accent"], RISK_STYLES["Moderate"]["accent"], RISK_STYLES["High"]["accent"]],
    )
    bars = (
        alt.Chart(df)
        .mark_bar(height=24, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Risk:N", sort=RISK_LEVELS, title=None),
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1.08]),
                axis=alt.Axis(format="%", title="Predicted probability", values=[0, 0.25, 0.5, 0.75, 1.0]),
            ),
            color=alt.Color("Risk:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("Risk:N", title="Category"),
                alt.Tooltip("Probability:Q", title="Probability", format=".1%"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=12, fontWeight="bold", color="#1E293B")
        .encode(
            y=alt.Y("Risk:N", sort=RISK_LEVELS),
            x="Probability:Q",
            text="Label:N",
        )
    )
    rule_df = pd.DataFrame({"threshold": [threshold], "note": [f"High-risk threshold ({threshold:.0%})"]})
    rule = (
        alt.Chart(rule_df)
        .mark_rule(color="#B91C1C", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="threshold:Q")
    )
    rule_label = (
        alt.Chart(rule_df)
        .mark_text(align="left", dx=5, dy=-66, fontSize=11, color="#991B1B", fontWeight="bold")
        .encode(x="threshold:Q", text="note:N")
    )
    return _style_chart((bars + labels + rule + rule_label).properties(height=165))


def build_explanation_chart(explanation: list, accent_color: str) -> alt.Chart:
    df = pd.DataFrame(
        [
            {
                "Feature": item["text"],
                "Strength": item["contribution"] * 100.0,
                "Label": f"{item['contribution'] * 100.0:.0f} / 100",
            }
            for item in explanation
        ]
    )
    max_val = max(float(df["Strength"].max()) * 1.28, 15.0)
    bars = (
        alt.Chart(df)
        .mark_bar(height=22, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=accent_color)
        .encode(
            y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X(
                "Strength:Q",
                scale=alt.Scale(domain=[0, max_val]),
                title="Contribution strength (0–100 scale)",
            ),
            tooltip=[
                alt.Tooltip("Feature:N", title="Input factor"),
                alt.Tooltip("Strength:Q", title="Contribution", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=12, fontWeight="bold", color="#1E293B")
        .encode(
            y=alt.Y("Feature:N", sort="-x"),
            x="Strength:Q",
            text="Label:N",
        )
    )
    return _style_chart((bars + labels).properties(height=max(110, 42 * len(df))))


def build_model_comparison_chart(comp_df: pd.DataFrame) -> alt.Chart:
    model_order = comp_df["model"].tolist()
    melted = comp_df.melt(
        id_vars=["model"],
        value_vars=["accuracy", "high_recall", "macro_f1"],
        var_name="metric_key",
        value_name="score",
    )
    metric_names = {
        "accuracy": "Accuracy",
        "high_recall": "High-risk recall",
        "macro_f1": "Macro F1",
    }
    melted["Metric"] = melted["metric_key"].map(metric_names)
    metric_order = ["Accuracy", "High-risk recall", "Macro F1"]
    color_scale = alt.Scale(
        domain=metric_order,
        range=["#1D4E89", "#B91C1C", "#0F766E"],
    )
    bars = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("model:N", sort=model_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Metric:N", sort=metric_order),
            y=alt.Y(
                "score:Q",
                scale=alt.Scale(domain=[0.70, 1.0], clamp=True),
                axis=alt.Axis(format="%", title="Test-set score"),
            ),
            color=alt.Color(
                "Metric:N",
                sort=metric_order,
                scale=color_scale,
                legend=alt.Legend(orient="top", direction="horizontal", title=None),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("Metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".1%"),
            ],
        )
    )
    limits_df = pd.DataFrame(
        [
            {"y": 0.92, "label": "High-risk recall limit (92%)", "color": "#B91C1C"},
            {"y": 0.85, "label": "Accuracy limit (85%)", "color": "#1D4E89"},
        ]
    )
    recall_rule = (
        alt.Chart(limits_df.iloc[[0]])
        .mark_rule(color="#B91C1C", strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y:Q")
    )
    acc_rule = (
        alt.Chart(limits_df.iloc[[1]])
        .mark_rule(color="#1D4E89", strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y:Q")
    )
    return _style_chart((bars + recall_rule + acc_rule).properties(height=310))


def build_confusion_matrix_chart(cm: list, title: str) -> alt.Chart:
    rows = []
    for i, actual in enumerate(RISK_LEVELS):
        row_total = sum(cm[i])
        for j, pred in enumerate(RISK_LEVELS):
            count = int(cm[i][j])
            rows.append(
                {
                    "Actual": actual,
                    "Predicted": pred,
                    "Count": count,
                    "RowPct": count / row_total if row_total else 0.0,
                }
            )
    df = pd.DataFrame(rows)
    max_count = max(int(df["Count"].max()), 1)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=RISK_LEVELS, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Actual:N", sort=RISK_LEVELS),
    )
    rects = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(domain=[0, max_count], range=["#EFF6FF", "#1D4E89"]),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("Actual:N", title="Actual"),
            alt.Tooltip("Predicted:N", title="Predicted"),
            alt.Tooltip("Count:Q", title="Patients"),
            alt.Tooltip("RowPct:Q", title="Share of actual class", format=".1%"),
        ],
    )
    texts = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(
            alt.datum.Count > max_count * 0.55,
            alt.value("#FFFFFF"),
            alt.value("#0F172A"),
        ),
    )
    return _style_chart((rects + texts).properties(title=title, height=210))


def build_feature_importance_chart(fi_df: pd.DataFrame) -> alt.Chart:
    top = fi_df.head(15).copy()
    top["lo"] = (top["importance"] - top["std"]).clip(lower=0.0)
    top["hi"] = top["importance"] + top["std"]
    order = top["label"].tolist()

    bars = (
        alt.Chart(top)
        .mark_bar(height=16, cornerRadiusTopRight=3, cornerRadiusBottomRight=3, color="#1D4E89")
        .encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X("importance:Q", title="Drop in macro-F1 when feature is shuffled"),
            tooltip=[
                alt.Tooltip("label:N", title="Feature"),
                alt.Tooltip("importance:Q", title="Mean drop in macro-F1", format=".4f"),
                alt.Tooltip("std:Q", title="Std dev", format=".4f"),
            ],
        )
    )
    err = (
        alt.Chart(top)
        .mark_rule(color="#0F172A", strokeWidth=1.5)
        .encode(
            y=alt.Y("label:N", sort=order),
            x="lo:Q",
            x2="hi:Q",
        )
    )
    return _style_chart((bars + err).properties(height=360))


def build_fairness_chart(bias_data: dict) -> alt.Chart:
    strategy_map = [
        ("baseline", "Baseline (no mitigation)"),
        ("mitigation_A", "Mitigation A: Age-balanced training"),
        ("mitigation_B", "Mitigation B: Age-group thresholds"),
    ]
    rows = []
    for key, label in strategy_map:
        if key not in bias_data:
            continue
        for entry in bias_data[key]["table"]:
            rows.append(
                {
                    "Strategy": label,
                    "Group": entry["group"],
                    "Attribute": entry["attribute"],
                    "n": entry["n"],
                    "n_high": entry["n_high"],
                    "high_recall": entry["high_recall"],
                    "accuracy": entry["accuracy"],
                    "macro_f1": entry["macro_f1"],
                }
            )
    df = pd.DataFrame(rows)
    group_order = ["F", "M", "<1 year", "1-4 years", "5-12 years"]
    strat_order = [label for _, label in strategy_map if any(r["Strategy"] == label for r in rows)]
    color_scale = alt.Scale(
        domain=strat_order,
        range=["#64748B", "#1D4E89", "#0F766E"][: len(strat_order)],
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Group:N", sort=group_order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Strategy:N", sort=strat_order),
            y=alt.Y(
                "high_recall:Q",
                scale=alt.Scale(domain=[0.70, 1.0], clamp=True),
                axis=alt.Axis(format="%", title="High-risk recall (test)"),
            ),
            color=alt.Color(
                "Strategy:N",
                sort=strat_order,
                scale=color_scale,
                legend=alt.Legend(orient="top", direction="horizontal", title=None),
            ),
            tooltip=[
                alt.Tooltip("Strategy:N", title="Strategy"),
                alt.Tooltip("Group:N", title="Subgroup"),
                alt.Tooltip("n:Q", title="Patients (n)"),
                alt.Tooltip("n_high:Q", title="High-risk cases"),
                alt.Tooltip("high_recall:Q", title="High-risk recall", format=".1%"),
                alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%"),
                alt.Tooltip("macro_f1:Q", title="Macro F1", format=".3f"),
            ],
        )
    )
    target_rule = (
        alt.Chart(pd.DataFrame({"y": [0.92]}))
        .mark_rule(color="#B91C1C", strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y:Q")
    )
    return _style_chart((bars + target_rule).properties(height=300))


@st.cache_resource
def get_predictor() -> RiskPredictor:
    return RiskPredictor()


predictor = get_predictor()
meta = predictor.meta

st.markdown(
    """
    <div class="page-header">
        <h1 class="page-title">Pediatric Disease Risk Stratification</h1>
        <p class="page-subtitle">Triage decision-support for the pediatric outpatient department (illustrative PIMS Children's Hospital scenario).</p>
    </div>
    <div class="clinical-notice">
        <strong>Decision-support tool only.</strong> This system does not diagnose and does not replace a doctor.
        A clinician must make every triage decision. Trained on a synthetic DDXPlus-style dataset (ages 0–12), not real patient records.
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_perf = st.tabs(["Patient Triage", "Model Performance & Fairness"])

with tab_predict:
    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Patient Information")
            c1, c2, c3, c4 = st.columns(4)
            years = c1.number_input("Age (years)", 0, 12, 3)
            months = c2.number_input("Extra months", 0, 11, 0)
            sex = c3.selectbox("Sex", ["M", "F"], format_func=lambda s: {"M": "Male", "F": "Female"}[s])
            vacc = c4.selectbox(
                "Vaccination status",
                ["up_to_date", "partial", "none"],
                format_func=lambda s: s.replace("_", " ").capitalize(),
            )

        with st.container(border=True):
            st.subheader("Vital Signs")
            st.caption("Untick any measurement not taken yet; missing vitals are handled by the pipeline imputer.")
            v1, v2, v3 = st.columns(3)
            use_t = v1.checkbox("Temperature measured", True)
            temp = v1.number_input("Temperature (°C)", 34.0, 42.0, 37.0, 0.1, disabled=not use_t)
            use_r = v2.checkbox("Breathing rate measured", True)
            rr = v2.number_input("Breaths / min", 8, 90, 24, disabled=not use_r)
            use_o = v3.checkbox("SpO2 measured", True)
            spo2 = v3.number_input("SpO2 (%)", 70, 100, 98, disabled=not use_o)

        with st.container(border=True):
            st.subheader("Reported Symptoms")
            st.caption("Tick all symptoms reported for the child.")
            selected = []
            for group_title, keys in SYMPTOM_GROUPS:
                st.markdown(f"<div class='section-label'>{group_title}</div>", unsafe_allow_html=True)
                cols = st.columns(3)
                for idx, key in enumerate(keys):
                    if cols[idx % 3].checkbox(SYMPTOMS[key], key=f"sym_{key}"):
                        selected.append(key)

        go = st.button("Assess risk", type="primary", width="stretch")

    current_signature = (
        years,
        months,
        sex,
        vacc,
        use_t,
        temp if use_t else None,
        use_r,
        rr if use_r else None,
        use_o,
        spo2 if use_o else None,
        tuple(selected),
    )

    if go:
        row = predictor.make_row(
            years + months / 12,
            sex,
            vacc,
            selected,
            temp if use_t else None,
            rr if use_r else None,
            spo2 if use_o else None,
        )
        st.session_state["triage_result"] = predictor.predict(row)
        st.session_state["triage_signature"] = current_signature

    with right:
        with st.container(border=True):
            st.subheader("Triage Assessment Result")
            stored_out = st.session_state.get("triage_result")
            stored_sig = st.session_state.get("triage_signature")

            if stored_out is not None and stored_sig == current_signature:
                out = stored_out
                risk = out["risk"]
                style = RISK_STYLES[risk]

                st.markdown(
                    f"""
                    <div class="risk-card" style="background:{style['bg']};border:1px solid {style['border']};border-left:5px solid {style['accent']};color:{style['text']};">
                        <div class="risk-kicker">Predicted risk category</div>
                        <div class="risk-value" style="color:{style['accent']};">{risk.upper()} RISK</div>
                        <div class="risk-meta">Predicted class probability (confidence): <strong>{out['confidence']:.1%}</strong></div>
                    </div>
                    <div class="advice-box">
                        <strong>Recommended action:</strong> {ADVICE[risk]}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Probability by risk category**")
                st.altair_chart(
                    build_probability_chart(out["probabilities"], float(meta["threshold"])),
                    width="stretch",
                    theme=None,
                )
                st.caption(
                    f"Safety rule: High risk is triggered whenever P(High) >= {meta['threshold']:.0%}; "
                    "otherwise the higher probability between Low and Moderate is chosen."
                )

                st.markdown("**Top reasons behind this prediction**")
                if out["explanation"]:
                    st.altair_chart(
                        build_explanation_chart(out["explanation"], style["accent"]),
                        width="stretch",
                        theme=None,
                    )
                    st.caption("Two-sided occlusion strength (0–100 scale) towards the predicted risk category.")
                else:
                    st.write("No single reported feature dominates; the result comes from the overall pattern.")

                st.caption(
                    f"Prediction time: {out['latency_s'] * 1000:.0f} ms (limit: {meta['constraints']['latency_s'] * 1000:.0f} ms)  |  "
                    f"Model: {meta['model']}"
                )
            elif stored_out is not None and stored_sig != current_signature:
                st.info("Patient inputs were modified. Press **Assess risk** to update the assessment.")
            else:
                st.write("Enter the patient's age, vital signs, and symptoms, then press **Assess risk**.")
                st.caption(
                    f"Active model: {meta['model']}  |  High-risk threshold: P(High) >= {meta['threshold']:.0%}  |  "
                    f"Test high-risk recall: {meta['test']['high_recall']:.1%}"
                )

with tab_perf:
    summ_path = RESULTS_DIR / "summary.json"
    comp_path = RESULTS_DIR / "model_comparison.csv"
    fi_path = RESULTS_DIR / "feature_importance.csv"

    if summ_path.exists() and comp_path.exists():
        summ = json.loads(summ_path.read_text())
        t = meta["test"]

        st.subheader(f"Selected Model: {meta['model']}")
        st.caption(
            f"Selection rule: {summ['selection']['rule']} "
            f"(Candidates meeting all constraints on validation: {', '.join(summ['selection']['candidates_meeting_constraints'])}.)"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{t['accuracy']:.1%}", f"limit >= {meta['constraints']['accuracy']:.0%}")
        k2.metric("High-Risk Recall", f"{t['high_recall']:.1%}", f"limit >= {meta['constraints']['high_recall']:.0%}")
        k3.metric("Macro F1", f"{t['macro_f1']:.3f}", f"High-risk F1: {t['high_f1']:.3f}")
        k4.metric(
            "Latency (p95)",
            f"{meta['latency']['p95_s'] * 1000:.0f} ms",
            f"limit <= {meta['constraints']['latency_s'] * 1000:.0f} ms",
        )

        st.markdown("---")
        with st.container(border=True):
            st.subheader("Model Comparison (Test Set)")
            comp_raw = pd.read_csv(comp_path)
            c_chart, c_table = st.columns([1.25, 1.0], gap="large")
            with c_chart:
                st.altair_chart(build_model_comparison_chart(comp_raw), width="stretch", theme=None)
                st.caption("Dashed horizontal lines indicate the 92% high-risk recall floor and 85% accuracy floor.")
            with c_table:
                comp_display = pd.DataFrame(
                    {
                        "Model": comp_raw["model"],
                        "Accuracy": (comp_raw["accuracy"] * 100).map(lambda x: f"{x:.1f}%"),
                        "Macro F1": comp_raw["macro_f1"].map(lambda x: f"{x:.3f}"),
                        "High Recall": (comp_raw["high_recall"] * 100).map(lambda x: f"{x:.1f}%"),
                        "High Precision": (comp_raw["high_precision"] * 100).map(lambda x: f"{x:.1f}%"),
                        "Threshold": comp_raw["threshold"].map(lambda x: f"{x:.2f}"),
                        "p95 (ms)": comp_raw["p95_latency_ms"].map(lambda x: f"{x:.1f}"),
                    }
                )
                st.dataframe(comp_display, hide_index=True, width="stretch")

        with st.container(border=True):
            st.subheader("Test-Set Confusion Matrices (All 5 Models)")
            st.caption("Rows show actual triage class; columns show predicted class (n = 3,814 test patients).")
            model_names = list(summ["models"].keys())
            row1 = st.columns(3)
            for idx, m_name in enumerate(model_names[:3]):
                title = f"{m_name} (Selected)" if m_name == meta["model"] else m_name
                cm = summ["models"][m_name]["test"]["confusion_matrix"]
                row1[idx].altair_chart(build_confusion_matrix_chart(cm, title), width="stretch", theme=None)

            row2 = st.columns(3)
            for idx, m_name in enumerate(model_names[3:]):
                title = f"{m_name} (Selected)" if m_name == meta["model"] else m_name
                cm = summ["models"][m_name]["test"]["confusion_matrix"]
                row2[idx].altair_chart(build_confusion_matrix_chart(cm, title), width="stretch", theme=None)

        c_fi, c_bias = st.columns(2, gap="large")
        with c_fi:
            with st.container(border=True):
                st.subheader(f"Top 15 Features ({meta['model']})")
                st.caption("Permutation importance measured as drop in macro-F1 when each feature is shuffled (bars show +/- 1 SD).")
                if fi_path.exists():
                    fi_df = pd.read_csv(fi_path)
                    st.altair_chart(build_feature_importance_chart(fi_df), width="stretch", theme=None)

        with c_bias:
            with st.container(border=True):
                st.subheader("Subgroup Fairness & Bias Mitigations")
                st.caption("High-risk recall across sex and age groups relative to the 92% safety limit (dashed line).")
                st.altair_chart(build_fairness_chart(summ["bias"]), width="stretch", theme=None)

        with st.container(border=True):
            st.subheader("Baseline Subgroup Metrics (Test Set)")
            base_tbl = pd.DataFrame(summ["bias"]["baseline"]["table"])
            base_display = pd.DataFrame(
                {
                    "Attribute": base_tbl["attribute"].replace({"sex": "Sex", "age_group": "Age group"}),
                    "Subgroup": base_tbl["group"],
                    "Patients (n)": base_tbl["n"],
                    "High-Risk (n)": base_tbl["n_high"],
                    "Accuracy": (base_tbl["accuracy"] * 100).map(lambda x: f"{x:.1f}%"),
                    "High-Risk Recall": (base_tbl["high_recall"] * 100).map(lambda x: f"{x:.1f}%"),
                    "High-Risk F1": base_tbl["high_f1"].map(lambda x: f"{x:.3f}"),
                    "Macro F1": base_tbl["macro_f1"].map(lambda x: f"{x:.3f}"),
                }
            )
            st.dataframe(base_display, hide_index=True, width="stretch")
    else:
        st.write("Run `python run_all.py` first to generate the results.")
