"""
Human Stress Detection — Weighted Ensemble Streamlit App
Models: KNN + Random Forest + SVM
Place this file beside:
    scaler.pkl
    knn.pkl
    random_forest.pkl
    svm.pkl
    ensemble_weights.pkl

Run:
    streamlit run stress_detection_app_fixed.py
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ----------------------------- Configuration -----------------------------
st.set_page_config(
    page_title="Human Stress Detection",
    page_icon="🫧",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILES = {
    "scaler": "scaler.pkl",
    "knn": "knn.pkl",
    "random_forest": "random_forest.pkl",
    "svm": "svm.pkl",
    "weights": "ensemble_weights.pkl",
}
LABELS = {
    0: "No Stress",
    1: "Low Stress",
    2: "Medium Stress",
    3: "High Stress",
    4: "Very High Stress",
}
LABEL_COLORS = {
    "No Stress": "#22c55e",
    "Low Stress": "#eab308",
    "Medium Stress": "#f97316",
    "High Stress": "#ef4444",
    "Very High Stress": "#ec4899",
}
FEATURES = ["sr", "rr", "t", "lm", "bo", "rem", "sh", "hr"]
CLASS_IDS = [0, 1, 2, 3, 4]
# From the supplied evaluation output: KNN 100%, RF 97.62%, SVM 100%.
# Prefer a separate validation set for final model-weight selection.
VALIDATION_ACCURACY = {"knn": 1.0000, "random_forest": 0.9762, "svm": 1.0000}

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #0d1016; color: #f3f4f6; }
    [data-testid="stSidebar"] {
        background: #0d1016;
        border-right: 1px solid #242834;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    .block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1600px; }
    .eyebrow {
        color: #81889a; text-transform: uppercase; letter-spacing: 2px;
        font-size: 9px; font-weight: 800; margin-bottom: 8px;
    }
    .main-title { font-size: 28px; line-height: 1.2; font-weight: 800; margin: 0; color: #f8fafc; }
    .sub-title { color: #858c9c; font-size: 12px; margin-top: 8px; }
    .rule { border: 0; border-top: 1px solid #242834; margin: 28px 0 18px 0; }
    .result-card {
        background: #131620; border: 1px solid #252938; border-radius: 13px;
        padding: 22px 24px; margin: 0 0 15px 0;
    }
    .result-label { color: #8b92a4; font-size: 9px; letter-spacing: 2px; font-weight: 800; text-transform: uppercase; }
    .result-name { color: #f8fafc; font-size: 22px; font-weight: 800; margin-top: 9px; }
    .result-note { color: #858c9c; font-size: 11px; margin-top: 8px; }
    .probability { font-size: 28px; font-weight: 800; text-align: right; }
    .metric-card {
        background: #131620; border: 1px solid #252938; border-radius: 10px;
        padding: 15px 16px; min-height: 78px;
    }
    .metric-label { color: #858c9c; font-size: 9px; letter-spacing: 1.6px; font-weight: 800; text-transform: uppercase; }
    .metric-value { color: #f8fafc; font-size: 17px; font-weight: 800; margin-top: 9px; }
    .section-heading { font-size: 14px; font-weight: 700; color: #f1f5f9; margin: 24px 0 12px 0; }
    .recommendation {
        background: #131620; border: 1px solid #252938; border-radius: 11px;
        padding: 12px 17px; color: #cbd0dc; font-size: 11px;
    }
    .recommendation-row { padding: 8px 0; border-bottom: 1px solid #252938; }
    .recommendation-row:last-child { border-bottom: 0; }
    .dot { color: #ff4d55; font-weight: 900; padding-right: 9px; }
    .small-muted { color: #697184; font-size: 10px; }
    div.stButton > button {
        background: #ff4b50; color: white; border: 0; border-radius: 6px;
        font-weight: 700; min-height: 40px;
    }
    div.stButton > button:hover { background: #e83c43; color: white; border: 0; }
    [data-testid="stNumberInput"] button { color: #d7dbe5 !important; }
    [data-testid="stNumberInput"] input { color: #f3f4f6 !important; }
    h1, h2, h3, p, label { color: inherit; }
</style>
""", unsafe_allow_html=True)


# ----------------------------- Load artifacts -----------------------------
@st.cache_resource
def load_artifacts():
    """Load the scaler, three classifiers, and ensemble weights safely."""
    loaded = {}
    missing = []
    for key, filename in MODEL_FILES.items():
        artifact_path = BASE_DIR / filename
        if not artifact_path.is_file():
            missing.append(filename)
            continue
        try:
            loaded[key] = joblib.load(artifact_path)
        except Exception as exc:
            return None, [], f"Could not load {filename}: {type(exc).__name__}: {exc}"
    if missing:
        return None, missing, None
    return loaded, [], None


artifacts, missing_files, artifact_error = load_artifacts()

# ----------------------------- Sidebar inputs -----------------------------
with st.sidebar:
    st.markdown("### Sleep profile")
    st.caption("Enter the measurements used by your trained model.")
    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    st.markdown('<div class="eyebrow">Respiratory</div>', unsafe_allow_html=True)
    sr = st.number_input("Snoring rate (sr)", min_value=0.0, max_value=150.0, value=60.0, step=0.5, format="%.2f")
    rr = st.number_input("Respiration rate (rr)", min_value=0.0, max_value=60.0, value=20.0, step=0.5, format="%.2f")

    st.markdown('<div class="eyebrow" style="margin-top:18px">Body</div>', unsafe_allow_html=True)
    t = st.number_input("Body temperature (t)", min_value=0.0, max_value=120.0, value=96.0, step=0.5, format="%.2f")
    lm = st.number_input("Limb movement (lm)", min_value=0.0, max_value=50.0, value=10.0, step=0.5, format="%.2f")
    bo = st.number_input("Blood oxygen (bo)", min_value=0.0, max_value=100.0, value=95.0, step=0.5, format="%.2f")

    st.markdown('<div class="eyebrow" style="margin-top:18px">Sleep</div>', unsafe_allow_html=True)
    rem = st.number_input("REM sleep (rem)", min_value=0.0, max_value=150.0, value=85.0, step=0.5, format="%.2f")
    sh = st.number_input("Hours of sleep (sh)", min_value=0.0, max_value=24.0, value=7.0, step=0.25, format="%.2f")
    hr = st.number_input("Heart rate (hr)", min_value=0.0, max_value=200.0, value=60.0, step=1.0, format="%.2f")

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    run_assessment = st.button("Run stress assessment", use_container_width=True)
    st.markdown(
        '<p class="small-muted">This prototype is for educational use and is not a medical diagnostic tool.</p>',
        unsafe_allow_html=True
    )

# ----------------------------- Header -----------------------------
st.markdown('<div class="eyebrow">Sleep analytics&nbsp; / &nbsp;<span style="color:#8b5cf6">ML ensemble</span></div>', unsafe_allow_html=True)
st.markdown('<div class="main-title">Human Stress Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Explore how sleep-related measurements map to the model’s predicted stress category.</div>', unsafe_allow_html=True)
st.markdown('<hr class="rule">', unsafe_allow_html=True)

if artifacts is None:
    if artifact_error:
        st.error("A model file exists but could not be loaded.")
        st.code(artifact_error)
        st.info("Use the .pkl files generated by the same training pipeline and compatible Python/scikit-learn versions.")
    else:
        st.error("Some model files are missing. Place all five files in the same folder as app.py:")
        for filename in missing_files:
            st.write(f"- `{filename}`")
        st.caption(f"App folder: {BASE_DIR}")
    st.stop()


# ----------------------------- Prediction helpers -----------------------------
def ordered_probability(model, scaled_row, all_classes):
    """Return model probabilities aligned to class IDs 0..4."""
    raw = model.predict_proba(scaled_row)[0]
    model_classes = list(model.classes_)
    aligned = np.zeros(len(all_classes), dtype=float)
    for i, class_id in enumerate(model_classes):
        if int(class_id) in all_classes:
            aligned[all_classes.index(int(class_id))] = float(raw[i])
    return aligned


def get_weights(_raw_weights=None):
    """Normalize weights proportional to the supplied evaluation accuracies."""
    total = sum(max(0.0, value) for value in VALIDATION_ACCURACY.values())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Model accuracy weights are invalid.")
    return {name: max(0.0, value) / total
            for name, value in VALIDATION_ACCURACY.items()}


# Recompute on every Streamlit rerun so changes to inputs update predictions immediately.
values = [sr, rr, t, lm, bo, rem, sh, hr]
input_df = pd.DataFrame([values], columns=FEATURES)
try:
    scaled = artifacts["scaler"].transform(input_df)
    weights = get_weights(artifacts["weights"])
    model_probabilities = {
        "knn": ordered_probability(artifacts["knn"], scaled, CLASS_IDS),
        "random_forest": ordered_probability(artifacts["random_forest"], scaled, CLASS_IDS),
        "svm": ordered_probability(artifacts["svm"], scaled, CLASS_IDS),
    }
    ensemble = sum(weights[name] * model_probabilities[name] for name in model_probabilities)
    if not np.isfinite(ensemble).all() or ensemble.sum() <= 0:
        raise ValueError("The models returned invalid probabilities. Check that model and scaler files came from the same training run.")
    ensemble = ensemble / ensemble.sum()
    predicted_id = CLASS_IDS[int(np.argmax(ensemble))]
    individual_predictions = {
        name: CLASS_IDS[int(np.argmax(probs))]
        for name, probs in model_probabilities.items()
    }
    st.session_state.assessment_result = {
        "input": values,
        "probabilities": ensemble,
        "predicted_id": predicted_id,
        "weights": weights,
        "model_probabilities": model_probabilities,
        "individual_predictions": individual_predictions,
    }
except Exception as exc:
    st.error("Prediction failed. Check that the model files match the eight input features and were created by your training pipeline.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

result = st.session_state.assessment_result
probabilities = result["probabilities"]
predicted_id = result["predicted_id"]
predicted_label = LABELS[predicted_id]
accent = LABEL_COLORS[predicted_label]
top_probability = float(probabilities[predicted_id] * 100)

# ----------------------------- Result card -----------------------------
left, right = st.columns([4, 1])
with st.container():
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    c1, c2 = st.columns([4, 1])
    with c1:
        st.markdown('<div class="result-label">Ensemble result</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-name"><span style="color:{accent}">●</span>&nbsp; {predicted_label}</div>',
            unsafe_allow_html=True
        )
        st.markdown('<div class="result-note">Predicted category from the weighted probabilities of three models.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="result-label" style="text-align:right">Top-class probability</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="probability" style="color:{accent}">{top_probability:.1f}%</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
metrics = [
    ("Predicted category", predicted_label, accent),
    ("Top-class probability", f"{top_probability:.1f}%", "#f8fafc"),
    ("Models combined", "3", "#f8fafc"),
    ("Stress score", f"{predicted_id}/4", "#f8fafc"),
]
for col, (label, value, color) in zip([m1, m2, m3, m4], metrics):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value" style="color:{color}">{value}</div></div>',
            unsafe_allow_html=True
        )

# ----------------------------- Charts -----------------------------
st.markdown('<div class="section-heading">Stress level &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Probability distribution</div>', unsafe_allow_html=True)
chart1, chart2 = st.columns([1, 1])

with chart1:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_id,
        number={"suffix": " / 4", "font": {"size": 23, "color": "#f8fafc"}},
        title={"text": "Predicted stress score", "font": {"size": 11, "color": "#858c9c"}},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 4], "tickmode": "array", "tickvals": [0, 1, 2, 3, 4],
                     "ticktext": ["None", "Low", "Medium", "High", "Very high"],
                     "tickfont": {"size": 8, "color": "#858c9c"}},
            "bar": {"color": accent, "thickness": 0.22},
            "bgcolor": "#131620",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 0.8], "color": "#22c55e"},
                {"range": [0.8, 1.6], "color": "#eab308"},
                {"range": [1.6, 2.4], "color": "#f97316"},
                {"range": [2.4, 3.2], "color": "#ef4444"},
                {"range": [3.2, 4], "color": "#a855f7"},
            ],
            "threshold": {"line": {"color": "#f8fafc", "width": 3}, "thickness": 0.8, "value": predicted_id},
        }
    ))
    gauge.update_layout(
        height=270, margin=dict(l=18, r=18, t=45, b=12),
        paper_bgcolor="#131620", plot_bgcolor="#131620",
        font=dict(color="#e5e7eb"), autosize=True,
    )
    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})

with chart2:
    prob_df = pd.DataFrame({
        "Stress category": [LABELS[i] for i in CLASS_IDS],
        "Probability": probabilities * 100,
    }).sort_values("Probability", ascending=True)
    bar_colors = [LABEL_COLORS[name] if name == predicted_label else "#303444" for name in prob_df["Stress category"]]
    bars = go.Figure(go.Bar(
        x=prob_df["Probability"], y=prob_df["Stress category"], orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.1f}%" for v in prob_df["Probability"]],
        textposition="outside", textfont={"size": 10, "color": "#aeb5c5"},
        cliponaxis=False,
    ))
    bars.update_layout(
        height=270, margin=dict(l=10, r=50, t=18, b=38),
        paper_bgcolor="#131620", plot_bgcolor="#131620",
        xaxis=dict(title={"text": "Probability (%)", "font": {"size": 10, "color": "#cbd0dc"}},
                   range=[0, max(110, float(probabilities.max() * 100 + 12))],
                   gridcolor="#252938", zeroline=False,
                   tickfont={"size": 9, "color": "#858c9c"}),
        yaxis=dict(tickfont={"size": 9, "color": "#cbd0dc"}, gridcolor="#131620"),
        font=dict(color="#e5e7eb"),
        showlegend=False,
    )
    st.plotly_chart(bars, use_container_width=True, config={"displayModeBar": False})

# ----------------------------- Per-model probabilities -----------------------------
st.markdown('<div class="section-heading">Individual model predictions and probabilities</div>', unsafe_allow_html=True)
st.caption("See each model's probability for all five classes and compare it with the weighted ensemble.")
model_display_names = {"knn": "KNN", "random_forest": "Random Forest", "svm": "SVM"}
model_rows = []
for model_key, model_name in model_display_names.items():
    probs = result["model_probabilities"][model_key]
    row = {
        "Model": model_name,
        "Accuracy used for weight": f"{VALIDATION_ACCURACY[model_key] * 100:.2f}%",
        "Ensemble weight": f"{result['weights'][model_key] * 100:.2f}%",
        "Model prediction": LABELS[result["individual_predictions"][model_key]],
    }
    for class_id in CLASS_IDS:
        row[f"{LABELS[class_id]} probability"] = f"{probs[class_id] * 100:.2f}%"
    model_rows.append(row)

ensemble_row = {
    "Model": "Weighted Ensemble",
    "Accuracy used for weight": "Combined",
    "Ensemble weight": "100% combined",
    "Model prediction": LABELS[result["predicted_id"]],
}
for class_id in CLASS_IDS:
    ensemble_row[f"{LABELS[class_id]} probability"] = f"{result['probabilities'][class_id] * 100:.2f}%"
model_rows.append(ensemble_row)
st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

probability_comparison = []
for model_key, model_name in model_display_names.items():
    for class_id in CLASS_IDS:
        probability_comparison.append({
            "Stress category": LABELS[class_id],
            "Model": model_name,
            "Probability (%)": float(result["model_probabilities"][model_key][class_id] * 100),
        })
for class_id in CLASS_IDS:
    probability_comparison.append({
        "Stress category": LABELS[class_id],
        "Model": "Weighted Ensemble",
        "Probability (%)": float(result["probabilities"][class_id] * 100),
    })
comparison_fig = px.bar(
    pd.DataFrame(probability_comparison),
    x="Stress category", y="Probability (%)", color="Model", barmode="group",
    category_orders={"Stress category": [LABELS[i] for i in CLASS_IDS]},
    color_discrete_map={
        "KNN": "#60a5fa", "Random Forest": "#a78bfa",
        "SVM": "#22c55e", "Weighted Ensemble": "#ff4b50",
    },
)
comparison_fig.update_layout(
    height=340, margin=dict(l=10, r=15, t=20, b=55),
    paper_bgcolor="#131620", plot_bgcolor="#131620",
    font=dict(color="#e5e7eb", size=10),
    xaxis=dict(title="", tickfont=dict(color="#cbd0dc")),
    yaxis=dict(title="Probability (%)", range=[0, 105], gridcolor="#252938"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(comparison_fig, use_container_width=True, config={"displayModeBar": False})


# ----------------------------- SHAP explainability -----------------------------
st.markdown(
    '<div class="section-heading">Why did the model make this prediction?</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"How each of your 8 sleep parameters influenced the "
    f"<span style='color:{accent};font-weight:700'>{predicted_label}</span> prediction.",
    unsafe_allow_html=True,
)

with st.expander("View SHAP explanation", expanded=True):
    explain_clicked = st.button(
        "Generate / refresh SHAP explanation",
        key="generate_shap_explanation",
        use_container_width=True,
    )

    # Cache the explanation for the exact current input to avoid recalculating on every rerun.
    current_input_key = tuple(float(v) for v in values)
    cached_explanation = st.session_state.get("shap_explanation")
    cached_key = st.session_state.get("shap_explanation_input")

    if explain_clicked or (cached_explanation is None) or (cached_key != current_input_key):
        if explain_clicked or cached_key != current_input_key:
            try:
                import shap

                background = pd.DataFrame(
                    [
                        [47.5, 17.0, 97.5, 6.0, 96.0, 70.0, 8.0, 52.5],
                        [55.0, 19.0, 95.0, 9.0, 93.5, 82.5, 6.0, 57.5],
                        [70.0, 21.0, 93.0, 11.0, 91.0, 90.0, 3.5, 62.5],
                        [87.5, 24.0, 91.0, 14.5, 89.0, 97.5, 1.0, 70.0],
                        [98.0, 28.0, 87.5, 18.0, 85.0, 102.5, 0.0, 80.0],
                    ],
                    columns=FEATURES,
                )
                explained_class_id = int(predicted_id)

                def ensemble_probability_for_target(raw_rows):
                    raw_df = pd.DataFrame(raw_rows, columns=FEATURES)
                    scaled_rows = artifacts["scaler"].transform(raw_df)
                    combined = np.zeros((len(raw_rows), len(CLASS_IDS)), dtype=float)
                    for model_key in ("knn", "random_forest", "svm"):
                        model = artifacts[model_key]
                        model_raw = model.predict_proba(scaled_rows)
                        aligned = np.zeros((len(raw_rows), len(CLASS_IDS)), dtype=float)
                        for col_index, class_value in enumerate(model.classes_):
                            if int(class_value) in CLASS_IDS:
                                aligned[:, CLASS_IDS.index(int(class_value))] = model_raw[:, col_index]
                        combined += weights[model_key] * aligned
                    row_sums = combined.sum(axis=1, keepdims=True)
                    row_sums[row_sums == 0] = 1.0
                    combined = combined / row_sums
                    return combined[:, explained_class_id]

                with st.spinner("Generating SHAP explanation..."):
                    explainer = shap.KernelExplainer(
                        ensemble_probability_for_target,
                        background.to_numpy(),
                    )
                    shap_result = explainer.shap_values(
                        np.asarray([values], dtype=float),
                        nsamples=100,
                        l1_reg="num_features(8)",
                    )

                if isinstance(shap_result, list):
                    shap_array = np.asarray(shap_result[0], dtype=float)
                else:
                    shap_array = np.asarray(shap_result, dtype=float)
                shap_array = np.squeeze(shap_array)

                if shap_array.ndim != 1 or shap_array.size != len(FEATURES):
                    raise ValueError(
                        f"Unexpected SHAP output shape {shap_array.shape}; expected 8 feature values."
                    )

                st.session_state["shap_explanation"] = shap_array.tolist()
                st.session_state["shap_explanation_input"] = current_input_key
                st.session_state["shap_explanation_class"] = explained_class_id
                cached_explanation = shap_array.tolist()
                cached_key = current_input_key

            except ImportError:
                st.error("SHAP is not installed. In your terminal run: pip install shap")
                cached_explanation = None
            except Exception as exc:
                st.error("Could not calculate the SHAP explanation.")
                st.code(f"{type(exc).__name__}: {exc}")
                cached_explanation = None

    if cached_explanation is not None and cached_key == current_input_key:
        shap_array = np.asarray(cached_explanation, dtype=float)
        display_names = {
            "sr": "Snoring Rate",
            "rr": "Respiration Rate",
            "t": "Body Temperature",
            "lm": "Limb Movement",
            "bo": "Blood Oxygen",
            "rem": "REM Sleep",
            "sh": "Hours of Sleep",
            "hr": "Heart Rate",
        }

        explanation_df = pd.DataFrame({
            "Feature key": FEATURES,
            "Feature": [display_names[f] for f in FEATURES],
            "Input value": values,
            "SHAP value": shap_array,
        })
        explanation_df["Absolute influence"] = explanation_df["SHAP value"].abs()
        explanation_df["Direction"] = np.where(
            explanation_df["SHAP value"] >= 0,
            f"Supports {predicted_label}",
            f"Away from {predicted_label}",
        )
        explanation_df["Influence"] = pd.cut(
            explanation_df["Absolute influence"],
            bins=[-np.inf, 0.002, 0.01, 0.025, np.inf],
            labels=["Minimal", "Low", "Moderate", "Very strong"],
        ).astype(str)
        explanation_df = explanation_df.sort_values("Absolute influence", ascending=False)

        # Three summary cards, similar to the supplied design.
        top_features = explanation_df.head(3)
        card_cols = st.columns(3)
        for rank, (col, (_, feature_row)) in enumerate(zip(card_cols, top_features.iterrows()), start=1):
            direction_color = accent if feature_row["SHAP value"] >= 0 else "#9aa8c7"
            with col:
                st.markdown(
                    f"""
                    <div style="background:#131620;border:1px solid #252938;border-radius:10px;
                                padding:16px;min-height:108px">
                      <div style="font-size:9px;letter-spacing:1.5px;color:#858c9c;font-weight:800">
                        #{rank} INFLUENCE
                      </div>
                      <div style="font-size:14px;font-weight:800;color:#f8fafc;margin-top:10px">
                        {feature_row['Feature']}
                      </div>
                      <div style="font-size:10px;color:{direction_color};margin-top:8px">
                        {feature_row['Direction']}
                      </div>
                      <div style="font-size:10px;color:#858c9c;margin-top:6px">
                        {feature_row['Influence']} impact
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Horizontal SHAP bar chart, with zero as the centre line.
        chart_df = explanation_df.sort_values("SHAP value", ascending=True)
        # Use the predicted stress class colour for positive contributions.
        # Negative contributions use a muted shade so direction remains clear.
        class_colour = LABEL_COLORS[predicted_label]
        negative_colour = {
            "No Stress": "#245c3a",
            "Low Stress": "#74600d",
            "Medium Stress": "#87400e",
            "High Stress": "#812d32",
            "Very High Stress": "#78264f",
        }[predicted_label]
        bar_colors = [
            class_colour if value >= 0 else negative_colour
            for value in chart_df["SHAP value"]
        ]
        fig_shap = go.Figure(go.Bar(
            x=chart_df["SHAP value"],
            y=chart_df["Feature"],
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:+.4f}" for v in chart_df["SHAP value"]],
            textposition="outside",
            textfont={"size": 9, "color": "#aeb5c5"},
            cliponaxis=False,
        ))
        max_abs = max(0.01, float(np.max(np.abs(shap_array))) * 1.25)
        fig_shap.update_layout(
            title={
                "text": f"Feature contributions to {predicted_label}",
                "font": {"size": 13, "color": "#f3f4f6"},
            },
            height=330,
            margin=dict(l=10, r=55, t=45, b=40),
            paper_bgcolor="#131620",
            plot_bgcolor="#131620",
            font=dict(color="#e5e7eb", size=10),
            xaxis=dict(
                title={
                    "text": f"SHAP value (negative = away from {predicted_label} | positive = toward {predicted_label})",
                    "font": {"size": 9, "color": "#cbd0dc"},
                },
                range=[-max_abs, max_abs],
                zeroline=True,
                zerolinecolor="#858c9c",
                gridcolor="#252938",
                tickfont={"size": 9, "color": "#858c9c"},
            ),
            yaxis=dict(title="", tickfont={"size": 9, "color": "#cbd0dc"}),
            showlegend=False,
        )
        st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})

        st.markdown("**All 8 parameters ranked by influence**")
        table_df = explanation_df[["Feature", "Direction", "Influence"]].copy()
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        st.caption(
            "Colour follows the predicted class: green = No Stress, yellow = Low Stress, "
            "orange = Medium Stress, red = High Stress, and pink = Very High Stress. "
            "Bright bars are positive contributions; darker bars are negative contributions. "
            "SHAP values are not forced to appear on both sides: if every value is positive, "
            "the current input's features all increased this class probability relative to the chosen baseline. "
            "For the most reliable explanations, replace the class-average background with representative "
            "rows from the actual training dataset. SHAP describes model behavior, not medical causation."
        )

# ----------------------------- Next steps -----------------------------
st.markdown('<div class="section-heading">Suggested next steps</div>', unsafe_allow_html=True)
advice = {
    0: [
        "Your inputs map to the No Stress class in this model.",
        "Keep a consistent sleep routine and continue monitoring how you feel.",
        "Treat this result as a model estimate, not a medical assessment.",
    ],
    1: [
        "Your inputs map to the Low Stress class in this model.",
        "Maintain regular sleep and relaxation habits where possible.",
        "If stress continues to affect daily life, consider talking with a trusted person or health professional.",
    ],
    2: [
        "Your inputs map to the Medium Stress class in this model.",
        "Consider a calming wind-down routine and regular sleep timing.",
        "If concerns persist or affect daily life, seek advice from a qualified professional.",
    ],
    3: [
        "The model has classified these inputs as High Stress.",
        "Consider prioritizing rest, regular sleep timing, and manageable daily routines.",
        "If you feel persistently overwhelmed, consider speaking with a trusted person or qualified professional.",
    ],
    4: [
        "The model has classified these inputs as Very High Stress.",
        "Consider prioritizing rest and reaching out for support if you are feeling overwhelmed.",
        "A qualified health professional can help assess concerns that persist or affect daily life.",
    ],
}
st.markdown(
    '<div class="recommendation">' +
    ''.join(f'<div class="recommendation-row"><span class="dot">•</span>{item}</div>' for item in advice[predicted_id]) +
    '</div>',
    unsafe_allow_html=True
)

# Optional transparency section: show exactly how the 3 models contributed.
with st.expander("Model contribution and input summary"):
    weight_cols = st.columns(3)
    model_titles = [("knn", "KNN"), ("random_forest", "Random Forest"), ("svm", "SVM")]
    for col, (key, title) in zip(weight_cols, model_titles):
        with col:
            st.metric(f"{title} weight", f"{result['weights'][key] * 100:.2f}%")
            st.caption(f"Predicted: {LABELS[int(np.argmax(result['model_probabilities'][key]))]}")
    st.caption("Weights are proportional to the supplied test accuracies: KNN 100%, Random Forest 97.62%, SVM 100%.")
    st.markdown("**Input values used for this prediction**")
    input_table = pd.DataFrame([result["input"]], columns=FEATURES)
    input_table = input_table.rename(columns={
        "sr": "Snoring rate", "rr": "Respiration rate", "t": "Body temperature",
        "lm": "Limb movement", "bo": "Blood oxygen", "rem": "REM sleep",
        "sh": "Hours of sleep", "hr": "Heart rate"
    })
    st.dataframe(input_table, use_container_width=True, hide_index=True)

st.markdown(
    '<p class="small-muted" style="margin-top:20px">Educational prototype only. Model probability is not the same as a clinically validated probability of stress. Results depend on the training dataset and should not be used as a diagnosis.</p>',
    unsafe_allow_html=True
)
