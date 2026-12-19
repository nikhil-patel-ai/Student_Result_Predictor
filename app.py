from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(
    page_title="Student Result Predictor",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Student Result Predictor")
st.write(
    "This tool predicts whether a student is likely to **Pass** or **Fail** "
    "based on study habits and background info. Fill in the fields below "
    "and click **Predict**."
)

# ---------- Load model safely ----------
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


@st.cache_resource
def load_model(model_path: str):
    """Load the trained model bundle from the app's directory."""
    bundle = joblib.load(model_path)

    required_keys = {"model", "encoders", "columns"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError(
            "model.pkl must contain a dictionary with: "
            "'model', 'encoders', and 'columns'."
        )

    model = bundle["model"]
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise ValueError("The saved model must support predict() and predict_proba().")

    return bundle


try:
    bundle = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("The prediction model could not be loaded.")
    st.exception(exc)
    st.info(
        "Check that model.pkl is present beside app.py and that the "
        "scikit-learn version matches the version used to train the model."
    )
    st.stop()

model = bundle["model"]
encoders = bundle["encoders"]
columns = list(bundle["columns"])

if not columns:
    st.error("The saved model does not contain any input feature columns.")
    st.stop()

# ---------- Build input form ----------
st.subheader("Enter student details")

col1, col2 = st.columns(2)
inputs = {}

field_config = {
    "study_hours": {
        "label": "Study hours per week",
        "min": 0.0,
        "max": 40.0,
        "default": 10.0,
    },
    "attendance_pct": {
        "label": "Attendance (%)",
        "min": 0.0,
        "max": 100.0,
        "default": 75.0,
    },
    "previous_score": {
        "label": "Previous exam score",
        "min": 0.0,
        "max": 100.0,
        "default": 60.0,
    },
    "extra_curricular": {
        "label": "Participates in extracurricular activities?"
    },
    "internet_access": {
        "label": "Has internet access at home?"
    },
}

for index, feature in enumerate(columns):
    target_col = col1 if index % 2 == 0 else col2
    config = field_config.get(feature, {})
    label = config.get("label", feature.replace("_", " ").title())

    if feature in encoders:
        options = list(encoders[feature].classes_)
        if not options:
            st.error(f"No categories are available for '{label}'.")
            st.stop()
        inputs[feature] = target_col.selectbox(label, options)
    else:
        minimum = float(config.get("min", 0.0))
        maximum = float(config.get("max", 100.0))
        default = float(config.get("default", minimum))
        default = min(max(default, minimum), maximum)

        inputs[feature] = target_col.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=default,
        )

st.divider()

# ---------- Predict ----------
if st.button("🔮 Predict Result", type="primary", use_container_width=True):
    try:
        row = {}
        for feature in columns:
            if feature in encoders:
                row[feature] = encoders[feature].transform([inputs[feature]])[0]
            else:
                row[feature] = inputs[feature]

        input_df = pd.DataFrame([row], columns=columns)
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        confidence = float(max(probabilities)) * 100

        if str(prediction).strip().lower() == "pass":
            st.success(f"### ✅ Prediction: {prediction}")
        elif str(prediction).strip().lower() == "fail":
            st.error(f"### ❌ Prediction: {prediction}")
        else:
            st.info(f"### Prediction: {prediction}")

        st.write(f"**Confidence:** {confidence:.1f}%")
        st.progress(min(max(confidence / 100, 0.0), 1.0))

        with st.expander("See details"):
            st.write("Input used for prediction:")
            st.dataframe(pd.DataFrame([inputs]))

    except Exception as exc:
        st.error("Prediction failed. Please check the input values and model files.")
        st.exception(exc)

st.divider()
st.caption(
    "Built with a Random Forest model · For educational demonstration purposes only."
)
