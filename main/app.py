"""Heart disease risk estimator: Streamlit front end for the notebook's Random Forest."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import streamlit as st

ROOT = Path(__file__).parent
GREEN, PURPLE, INK = "#95ED80", "#DBABFF", "#1F1F2E"
 

#st.set_page_config(page_title="Heart Disease Risk Estimator", page_icon="❤️", layout="wide")


st.markdown(f"""
<style>
.risk-card {{padding:1.4rem 1.6rem; border-radius:16px; border:2px solid {INK}; color:{INK};}}
.risk-card h2 {{margin:0; font-size:2.6rem;}}
.risk-card p {{margin:.2rem 0 0 0; font-size:1.05rem;}}
</style>""", unsafe_allow_html=True)

# Friendly label -> raw code used in the dataset
SEX = {"Male": "M", "Female": "F"}
CHEST = {"Typical angina": "TA", "Atypical angina": "ATA",
         "Non-anginal pain": "NAP", "Asymptomatic (no chest pain)": "ASY"}
ECG = {"Normal": "Normal", "ST-T wave abnormality": "ST", "Left ventricular hypertrophy": "LVH"}
YESNO = {"No": "N", "Yes": "Y"}
SLOPE = {"Upsloping": "Up", "Flat": "Flat", "Downsloping": "Down"}
NAMES = {"Age": "Age", "Sex": "Sex", "ChestPainType": "Chest pain", "RestingBP": "Resting BP",
         "Cholesterol": "Cholesterol", "FastingBS": "Fasting blood sugar",
         "RestingECG": "Resting ECG", "MaxHR": "Max heart rate",
         "ExerciseAngina": "Exercise angina", "Oldpeak": "ST depression", "ST_Slope": "ST slope"}


@st.cache_resource
def load_artifacts():
    return (joblib.load(ROOT / "model.joblib"),
            json.loads((ROOT / "model_card.json").read_text()))


def risk_band(p: float):
    if p < 0.35:
        return "Lower estimated risk", GREEN, "Inputs resemble patients without heart disease."
    if p < 0.65:
        return "Moderate estimated risk", "#F3E6FF", "Mixed signals: the model is unsure for this profile."
    return "Higher estimated risk", PURPLE, "Inputs resemble patients with heart disease."


def explain(model, row: pd.DataFrame, ref: dict) -> pd.Series:
    """Change in estimated risk when each input is swapped for a typical patient's value."""
    base = model.predict_proba(row)[0, 1]
    out = {}
    for col in row.columns:
        alt = row.copy()
        alt[col] = ref[col]
        out[col] = base - model.predict_proba(alt)[0, 1]
    return pd.Series(out)


try:
    model, card = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first to create "
             "`model.joblib` and `model_card.json`.")
    st.stop()

if card["sklearn_version"] != sklearn.__version__:
    st.warning(f"Model trained with scikit-learn {card['sklearn_version']}, running "
               f"{sklearn.__version__}. Pin the trained version in requirements.txt.")

# ------------------------------------------------------------------ Title card

col1, col2 = st.columns([1, 10], vertical_alignment="center")
img_path = Path(__file__).parent / "imgs" / "heart.png"
#st.image(str(img_path), width=60)

with col1:
    # Replace with your local path or image URL
    st.image(str(img_path), width=60)

with col2:
    st.title("Heart Disease Risk Estimator")

#st.title("Heart Disease Risk Estimator")
st.caption("A machine-learning demo built from 918 patient records.")
tab_check, tab_model = st.tabs(["Risk check", "About the model"])

# ------------------------------------------------------------------ Risk check
with tab_check:
    st.info("Most inputs come from a clinic **exercise stress test and ECG**, not a home blood test. "
            "Use values from a real clinical report, or explore with the defaults.")

    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Patient")
            age = st.slider("Age (years)", 18, 100, 54)
            sex = st.radio("Sex", list(SEX), horizontal=True)
            bp = st.slider("Resting blood pressure (mm Hg)", 80, 220, 130)
            ecg = st.selectbox("Resting ECG result", list(ECG))
        with c2:
            st.subheader("Blood tests")
            chol = st.number_input("Serum cholesterol (mg/dl)", 80, 620, 220, step=5)
            chol_unknown = st.checkbox("I don't know my cholesterol (value above is ignored)")
            fbs = st.radio("Fasting blood sugar above 120 mg/dl?", list(YESNO), horizontal=True)
        with c3:
            st.subheader("Stress test & symptoms")
            cp = st.selectbox("Chest pain type", list(CHEST), index=3)
            ex = st.radio("Exercise-induced angina", list(YESNO), horizontal=True)
            hr = st.slider("Maximum heart rate reached (bpm)", 60, 202, 138)
            old = st.slider("ST depression (Oldpeak)", -3.0, 6.5, 0.6, step=0.1)
            slope = st.selectbox("ST slope at peak exercise", list(SLOPE), index=1)
        submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "Age": age, "Sex": SEX[sex], "ChestPainType": CHEST[cp], "RestingBP": bp,
            "Cholesterol": float("nan") if chol_unknown else chol,
            "FastingBS": int(fbs == "Yes"), "RestingECG": ECG[ecg], "MaxHR": hr,
            "ExerciseAngina": YESNO[ex], "Oldpeak": old, "ST_Slope": SLOPE[slope]}])
        p = float(model.predict_proba(row)[0, 1])
        band, colour, msg = risk_band(p)

        left, right = st.columns([1, 1.2], gap="large")
        with left:
            st.markdown(f"<div class='risk-card' style='background:{colour}'>"
                        f"<p><b>{band}</b></p><h2>{p:.0%}</h2><p>{msg}</p></div>",
                        unsafe_allow_html=True)
            st.progress(p)
            st.caption("The percentage is the model's estimated probability of heart disease for "
                       "this profile. It is a screening-style indicator, **not a diagnosis**. "
                       "Please speak to a clinician about any health concern.")
        with right:
            shown = {"Age": f"{age}", "Sex": sex, "ChestPainType": cp.split(" (")[0],
                     "RestingBP": f"{bp}", "Cholesterol": "not given" if chol_unknown else f"{chol}",
                     "FastingBS": fbs, "RestingECG": ecg, "MaxHR": f"{hr}",
                     "ExerciseAngina": ex, "Oldpeak": f"{old}", "ST_Slope": slope}
            d = explain(model, row, card["reference"])
            top = d.reindex(d.abs().sort_values(ascending=False).index)[:5][::-1]
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.barh([f"{NAMES[c]}: {shown[c]}" for c in top.index], top.values * 100,
                    color=[PURPLE if v > 0 else GREEN for v in top.values], edgecolor="black")
            ax.axvline(0, color="black", linewidth=1)
            ax.set_xlabel("Effect on estimated risk (percentage points)")
            ax.set_title("What moved this estimate most", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Each bar shows how much that input raises (purple) or lowers (green) the "
                       "estimate compared with a typical patient, other inputs unchanged. It "
                       "describes the model's behaviour, not medical cause and effect.")

# ------------------------------------------------------------------ About
with tab_model:
    t = card["test"]
    st.subheader("How well does it work?")
    st.caption(f"Measured on {card['n_test']} patients the model never saw during training.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{t['accuracy']:.0%}")
    m2.metric("Recall (disease caught)", f"{t['recall']:.0%}")
    m3.metric("Precision", f"{t['precision']:.0%}")
    m4.metric("ROC-AUC", f"{t['roc_auc']:.2f}")

    st.subheader("How it was built")
    st.markdown(f"""
- **Data:** {card['n_total']} patients, 11 clinical features; {card['disease_rate']:.0%} have heart disease.
- **Preprocessing:** impossible zero readings treated as missing, median imputation, scaling and one-hot encoding.
- **Model:** {card['model']}, chosen from seven candidates by cross-validated AUC ({card['cv_auc']:.3f}) and tuned with a grid search.
- **Final model:** refitted on all patients after evaluation was complete.
""")
    st.subheader("Limitations")
    st.markdown("""
- About 900 patients, roughly one-fifth women, so estimates are less certain for women.
- Cholesterol had multiple missing values that were imputed (as median).
- No external validation; the probabilities are not calibrated clinical risks.
""")
    st.markdown("Dataset: [Heart Failure Prediction (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)")
    st.markdown("Further EDA and model findings: [GitHub repository](https://github.com/xpre9cur8-y/heart-failure-prediction)")
st.divider()
st.caption("Educational project. Not medical advice, diagnosis or treatment.")
