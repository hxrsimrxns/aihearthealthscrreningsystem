"""
AI-Powered Heart Disease Risk Screening  -  Streamlit app
Run with:  streamlit run app.py
"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import train_model as tm  # shared feature lists + data cleaning (single source of truth)

BASE = Path(__file__).parent
DB_PATH = BASE / "medical_records.db"
MODEL_PATH = BASE / "heart_model.joblib"
REPORT_PATH = BASE / "model_report.json"

st.set_page_config(page_title="Heart Risk Screening", page_icon="🫀", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.risk-card {border-radius: 14px; padding: 18px 22px; margin-bottom: 10px; color: #111;}
.risk-low  {background:#e3f6e8; border-left:8px solid #2e9e4f;}
.risk-mod  {background:#fff4d6; border-left:8px solid #e0a100;}
.risk-high {background:#fde4e1; border-left:8px solid #d63a2f;}
.risk-card h3 {margin:0 0 4px 0;}
.small-note {font-size:0.85rem; color:#666;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ labels (plain-language)
# Coding below was verified against the dataset (see README). Order = value in the CSV.
CP_LABELS = {0: "Asymptomatic (no chest pain)", 1: "Atypical angina",
             2: "Non-anginal pain", 3: "Typical angina"}
ECG_LABELS = {0: "Left ventricular hypertrophy", 1: "Normal", 2: "ST-T wave abnormality"}
SLOPE_LABELS = {0: "Downsloping", 1: "Flat", 2: "Upsloping"}
THAL_LABELS = {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"}
SEX_LABELS = {0: "Female", 1: "Male"}
YESNO = {0: "No", 1: "Yes"}

FRIENDLY = {"age": "Age", "sex": "Sex", "cp": "Chest pain type", "trestbps": "Resting blood pressure",
            "chol": "Cholesterol", "fbs": "Fasting blood sugar > 120", "restecg": "Resting ECG",
            "thalach": "Max heart rate", "exang": "Exercise-induced angina", "oldpeak": "ST depression",
            "slope": "ST slope", "ca": "Blocked major vessels", "thal": "Thalassemia (stress test)"}

LOW_T, HIGH_T = 0.35, 0.65  # risk bands on the predicted probability

PRESETS = {
    "Healthy example": dict(age=42, sex=0, cp=2, trestbps=115, chol=190, fbs=0, restecg=1,
                            thalach=175, exang=0, oldpeak=0.0, slope=2, ca=0, thal=2),
    "Borderline example": dict(age=56, sex=1, cp=1, trestbps=135, chol=250, fbs=0, restecg=1,
                               thalach=140, exang=0, oldpeak=1.4, slope=1, ca=1, thal=2),
    "High-risk example": dict(age=63, sex=1, cp=0, trestbps=150, chol=280, fbs=1, restecg=0,
                              thalach=115, exang=1, oldpeak=3.0, slope=1, ca=2, thal=3),
}
DEFAULTS = PRESETS["Borderline example"]


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    if not (MODEL_PATH.exists() and REPORT_PATH.exists()):
        tm.main()  # trains from data/heart.csv on first run
    model = joblib.load(MODEL_PATH)
    report = json.loads(REPORT_PATH.read_text())
    train_df = tm.load_clean_data(str(BASE / "data" / "heart.csv"))
    ranges = {c: (float(train_df[c].min()), float(train_df[c].max())) for c in tm.NUMERIC}
    prep = model.named_steps["prep"]
    mean_vec = np.asarray(prep.transform(train_df[tm.FEATURES])).mean(axis=0)
    feat_names = prep.get_feature_names_out().tolist()
    return model, report, ranges, mean_vec, feat_names


model, REPORT, TRAIN_RANGES, MEAN_VEC, FEAT_NAMES = load_model()
MODEL_VERSION = REPORT["model_version"]


def predict(values: dict) -> float:
    row = pd.DataFrame([values])[tm.FEATURES]
    return float(model.predict_proba(row)[0, 1])


def explain(values: dict) -> pd.DataFrame | None:
    """Per-patient contribution of each feature vs. an average patient (Logistic Regression only)."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    x = np.asarray(model.named_steps["prep"].transform(pd.DataFrame([values])[tm.FEATURES]))[0]
    contrib = (x - MEAN_VEC) * clf.coef_[0]
    out = {}
    for name, c in zip(FEAT_NAMES, contrib):
        base = name.split("__")[1]
        base = base.split("_")[0] if name.startswith("cat__") else base
        out[base] = out.get(base, 0.0) + float(c)
    df = pd.DataFrame({"feature": [FRIENDLY[k] for k in out], "effect": list(out.values())})
    return df.reindex(df.effect.abs().sort_values(ascending=False).index)


def risk_level(p: float):
    if p < LOW_T:
        return "Low Risk", "risk-low", "✅"
    if p < HIGH_T:
        return "Moderate Risk", "risk-mod", "🟡"
    return "High Risk", "risk-high", "⚠️"


# ------------------------------------------------------------------ database
COLUMNS = {"patient_ref": "TEXT", "model_version": "TEXT"}


def db_conn():
    return sqlite3.connect(DB_PATH)  # one short-lived connection per operation (thread-safe)


@st.cache_resource
def init_db():
    with closing(db_conn()) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT, age INTEGER, sex INTEGER, cp INTEGER,
            trestbps INTEGER, chol INTEGER, fbs INTEGER, restecg INTEGER, thalach INTEGER,
            exang INTEGER, oldpeak REAL, slope INTEGER, ca INTEGER, thal INTEGER,
            prediction TEXT, prob REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        have = {r[1] for r in conn.execute("PRAGMA table_info(patients)")}
        for col, typ in COLUMNS.items():  # upgrade databases created by the old app version
            if col not in have:
                conn.execute(f"ALTER TABLE patients ADD COLUMN {col} {typ}")
        conn.commit()
    return True


init_db()


def read_records() -> pd.DataFrame:
    with closing(db_conn()) as conn:
        return pd.read_sql_query("SELECT * FROM patients ORDER BY id DESC", conn)


def save_record(values: dict, level: str, prob: float, ref: str):
    with closing(db_conn()) as conn:
        conn.execute(
            """INSERT INTO patients (age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,
                                     prediction,prob,patient_ref,model_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (*[values[f] for f in tm.FEATURES], level, prob, ref or None, MODEL_VERSION))
        conn.commit()


def delete_records(ids: list[int]):
    with closing(db_conn()) as conn:
        conn.executemany("DELETE FROM patients WHERE id = ?", [(int(i),) for i in ids])
        conn.commit()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🫀 Heart Risk Screening")
page = st.sidebar.radio("Navigate", ["Risk Check", "Analytics Dashboard", "Patient Records", "About the Model"],
                        label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(f"Model: **{REPORT['final_model']}**  \nTrained on {REPORT['n_samples']} patients  \n"
                   f"Cross-validated AUC ≈ {REPORT['cv_comparison'][REPORT['final_model']]['roc_auc']:.2f}")
st.sidebar.warning("Educational prototype. **Not** a medical device or a diagnosis. "
                   "Always consult a qualified doctor.")


# ================================================================== PAGE 1
def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v


if page == "Risk Check":
    st.title("Heart Disease Risk Check")
    st.write("Enter the patient's details. The result updates instantly as you change any value.")

    for k, v in DEFAULTS.items():
        st.session_state.setdefault(f"in_{k}", v)

    pc = st.columns([1, 1, 1, 3])
    for col, name in zip(pc[:3], PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    left, right = st.columns([1.15, 1])

    with left:
        with st.container(border=True):
            st.subheader("👤 Basic information")
            a, b = st.columns(2)
            age = a.slider("Age (years)", 18, 90, key="in_age")
            sex = b.radio("Sex", list(SEX_LABELS), format_func=SEX_LABELS.get, horizontal=True, key="in_sex")

        with st.container(border=True):
            st.subheader("🩺 Vitals & blood tests")
            a, b = st.columns(2)
            trestbps = a.slider("Resting blood pressure (mm Hg)", 80, 220, key="in_trestbps",
                                help="Systolic pressure measured at rest. Normal is below ~120.")
            chol = b.slider("Serum cholesterol (mg/dl)", 100, 600, key="in_chol",
                            help="Total cholesterol. Desirable is below 200 mg/dl.")
            thalach = a.slider("Maximum heart rate achieved (bpm)", 60, 220, key="in_thalach",
                               help="Highest heart rate reached during the exercise stress test.")
            fbs = b.radio("Fasting blood sugar > 120 mg/dl?", list(YESNO), format_func=YESNO.get,
                          horizontal=True, key="in_fbs")

        with st.container(border=True):
            st.subheader("📈 Heart tests & symptoms")
            a, b = st.columns(2)
            cp = a.selectbox("Chest pain type", list(CP_LABELS), format_func=CP_LABELS.get, key="in_cp")
            exang = b.radio("Exercise-induced angina?", list(YESNO), format_func=YESNO.get,
                            horizontal=True, key="in_exang",
                            help="Chest pain brought on by exercise.")
            restecg = a.selectbox("Resting ECG result", list(ECG_LABELS), format_func=ECG_LABELS.get,
                                  key="in_restecg")
            slope = b.selectbox("Slope of peak exercise ST segment", list(SLOPE_LABELS),
                                format_func=SLOPE_LABELS.get, key="in_slope")
            oldpeak = a.slider("ST depression (oldpeak)", 0.0, 7.0, step=0.1, key="in_oldpeak",
                               help="ST depression induced by exercise relative to rest.")
            ca = b.select_slider("Major vessels with blockage (fluoroscopy)", [0, 1, 2, 3], key="in_ca",
                                 help="Number of major vessels (0-3) coloured by fluoroscopy.")
            thal = a.selectbox("Thalassemia (stress-test result)", list(THAL_LABELS),
                               format_func=THAL_LABELS.get, key="in_thal")

    values = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs, restecg=restecg,
                  thalach=thalach, exang=exang, oldpeak=float(oldpeak), slope=slope, ca=ca, thal=thal)
    prob = predict(values)
    level, css, icon = risk_level(prob)

    with right:
        st.markdown(f'<div class="risk-card {css}"><h3>{icon} {level}</h3>'
                    f'Estimated probability of heart disease: <b>{prob:.0%}</b></div>', unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333", "thickness": 0.25},
                   "steps": [{"range": [0, LOW_T * 100], "color": "#8fd19e"},
                             {"range": [LOW_T * 100, HIGH_T * 100], "color": "#ffd966"},
                             {"range": [HIGH_T * 100, 100], "color": "#f1948a"}]}))
        gauge.update_layout(height=230, margin=dict(l=30, r=45, t=10, b=0))
        st.plotly_chart(gauge, width="stretch")

        # out-of-range warnings
        warn = [f"{FRIENDLY[c]} ({values[c]}) is outside the training range "
                f"{TRAIN_RANGES[c][0]:.0f}–{TRAIN_RANGES[c][1]:.0f}"
                for c in tm.NUMERIC if c != "ca" and not (TRAIN_RANGES[c][0] <= values[c] <= TRAIN_RANGES[c][1])]
        if warn:
            st.warning("Less reliable estimate:\n\n" + "\n".join(f"- {w}" for w in warn))

        eff = explain(values)
        if eff is not None:
            st.markdown("**What is driving this result?**")
            top = eff.head(6).iloc[::-1]
            fig = go.Figure(go.Bar(x=top.effect, y=top.feature, orientation="h",
                                   marker_color=["#d63a2f" if v > 0 else "#2e9e4f" for v in top.effect]))
            fig.update_layout(height=280, margin=dict(l=0, r=10, t=5, b=30),
                              xaxis_title="← lowers risk | raises risk →")
            st.plotly_chart(fig, width="stretch")
            st.caption("Compared with an average patient in the training data.")

        with st.container(border=True):
            st.markdown("**Save this assessment**")
            ref = st.text_input("Patient name / reference (optional)", placeholder="e.g. P-0042",
                                help="Avoid real names if this is a demo.")
            if st.button("💾 Save to records", type="primary", width="stretch"):
                save_record(values, level, prob, ref.strip())
                st.toast("Record saved", icon="✅")

    if level == "High Risk":
        st.error("A high estimated risk suggests this person should be evaluated by a cardiologist soon.")
    elif level == "Moderate Risk":
        st.warning("Borderline result. A routine check-up and lifestyle review are advisable.")
    else:
        st.success("Low estimated risk. Keep up a healthy lifestyle and routine check-ups.")


# ================================================================== PAGE 2
elif page == "Analytics Dashboard":
    st.title("📊 Clinical Data Analytics")
    df = read_records()
    legacy = df["model_version"].isna().sum() if not df.empty else 0
    if legacy:
        st.info(f"{legacy} older record(s) were produced by the previous untrained model and are hidden here. "
                "You can remove them on the *Patient Records* page.")
    df = df[df["model_version"].notna()] if not df.empty else df

    if df.empty:
        st.warning("No assessments saved yet. Go to **Risk Check** and save a few.")
    else:
        levels = st.multiselect("Risk level", ["Low Risk", "Moderate Risk", "High Risk"],
                                default=["Low Risk", "Moderate Risk", "High Risk"])
        df = df[df["prediction"].isin(levels)]
        cmap = {"Low Risk": "#2e9e4f", "Moderate Risk": "#e0a100", "High Risk": "#d63a2f"}

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Patients assessed", len(df))
        k2.metric("High-risk cases", int((df.prediction == "High Risk").sum()))
        k3.metric("Average age", f"{df.age.mean():.1f} yrs" if len(df) else "–")
        k4.metric("Average risk", f"{df.prob.mean():.0%}" if len(df) else "–")
        st.divider()

        if len(df):
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.pie(df, names="prediction", hole=0.45, color="prediction",
                                   color_discrete_map=cmap, title="Distribution of risk levels"), width="stretch")
            c2.plotly_chart(px.scatter(df, x="age", y="chol", color="prediction", size="prob",
                                       color_discrete_map=cmap, hover_data=["trestbps", "thalach"],
                                       title="Age vs cholesterol",
                                       labels={"chol": "Cholesterol (mg/dl)", "age": "Age"}), width="stretch")
            c3, c4 = st.columns(2)
            c3.plotly_chart(px.histogram(df, x="age", color="prediction", barmode="stack", nbins=12,
                                         color_discrete_map=cmap, title="Age by risk level"), width="stretch")
            c4.plotly_chart(px.box(df, x="prediction", y="thalach", color="prediction", color_discrete_map=cmap,
                                   title="Max heart rate by risk level",
                                   labels={"thalach": "Max heart rate (bpm)", "prediction": ""}), width="stretch")


# ================================================================== PAGE 3
elif page == "Patient Records":
    st.title("🗄️ Patient Records")
    df = read_records()
    if df.empty:
        st.info("The database is empty.")
    else:
        q = st.text_input("🔍 Search by reference", placeholder="type to filter…")
        view = df.copy()
        if q:
            view = view[view["patient_ref"].fillna("").str.contains(q, case=False)]
        shown = view.assign(
            sex=view.sex.map(SEX_LABELS), cp=view.cp.map(CP_LABELS), restecg=view.restecg.map(ECG_LABELS),
            slope=view.slope.map(SLOPE_LABELS), thal=view.thal.map(THAL_LABELS),
            fbs=view.fbs.map(YESNO), exang=view.exang.map(YESNO),
            prob=(view.prob * 100).round(1)
        ).rename(columns={"prob": "risk %", "patient_ref": "reference"})
        st.dataframe(shown, width="stretch", hide_index=True)
        st.download_button("⬇️ Download as CSV", df.to_csv(index=False).encode(), "patient_records.csv",
                           "text/csv")

        st.divider()
        st.subheader("Delete records")
        ids = st.multiselect("Select record ID(s)", df["id"].tolist())
        confirm = st.checkbox("I understand this cannot be undone")
        if st.button("🗑️ Delete selected", disabled=not (ids and confirm)):
            delete_records(ids)
            st.rerun()

        n_legacy = int(df["model_version"].isna().sum())
        if n_legacy:
            st.divider()
            st.warning(f"{n_legacy} record(s) were created by the old random-data model and are not reliable.")
            if st.button("Remove these legacy records"):
                delete_records(df.loc[df.model_version.isna(), "id"].tolist())
                st.rerun()


# ================================================================== PAGE 4
else:
    st.title("🧠 About the Model")
    tm_ = REPORT["test_metrics"]
    cv = REPORT["cv_comparison"][REPORT["final_model"]]
    st.write(f"**{REPORT['final_model']}** trained on the Cleveland heart-disease dataset "
             f"({REPORT['n_samples']} patients after cleaning, {REPORT['prevalence']:.0%} with disease). "
             "Numeric inputs are standardised, categorical inputs one-hot encoded, inside one scikit-learn pipeline.")

    st.subheader("Cross-validated performance (most reliable)")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{cv['accuracy']:.1%}")
    b.metric("ROC-AUC", f"{cv['roc_auc']:.3f}")
    c.metric("Sensitivity (recall)", f"{cv['recall']:.1%}")
    d.metric("Precision", f"{cv['precision']:.1%}")
    st.caption("Repeated 5-fold cross-validation on the training split (3 repeats).")

    st.subheader(f"Hold-out test set ({tm_['n_test']} unseen patients)")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{tm_['accuracy']:.1%}")
    b.metric("ROC-AUC", f"{tm_['roc_auc']:.3f}")
    c.metric("Sensitivity", f"{tm_['recall_sensitivity']:.1%}")
    d.metric("Specificity", f"{tm_['specificity']:.1%}")
    st.caption("With only 60 test patients these numbers are noisy; treat the cross-validated figures as the headline.")

    c1, c2 = st.columns(2)
    cm = tm_["confusion_matrix"]
    fig_cm = px.imshow([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], text_auto=True,
                       x=["Predicted healthy", "Predicted disease"], y=["Actually healthy", "Actually disease"],
                       color_continuous_scale="Blues", title="Confusion matrix (test set)")
    fig_cm.update_coloraxes(showscale=False)
    c1.plotly_chart(fig_cm, width="stretch")
    fig_roc = go.Figure([go.Scatter(x=REPORT["roc_curve"]["fpr"], y=REPORT["roc_curve"]["tpr"], name="Model"),
                         go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="Chance")])
    fig_roc.update_layout(title="ROC curve (test set)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
    c2.plotly_chart(fig_roc, width="stretch")

    comp = pd.DataFrame(REPORT["cv_comparison"]).T.reset_index().rename(columns={"index": "Model"})
    st.plotly_chart(px.bar(comp, x="Model", y="roc_auc", text=comp.roc_auc.round(3), range_y=[0.5, 1],
                           title="Model comparison – cross-validated ROC-AUC",
                           labels={"roc_auc": "ROC-AUC"}), width="stretch")

    st.subheader("Limitations")
    st.markdown("""
- Trained on only ~300 patients from a single (1980s Cleveland) cohort – it may not generalise to other populations.
- The labels come from angiography in a hospital population, so this is a *screening aid*, not a diagnosis.
- Sensitivity at the default threshold is not perfect: some patients with disease will be rated lower risk.
- Not validated clinically; do not use for real medical decisions.
""")
