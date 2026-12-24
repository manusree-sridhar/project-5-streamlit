from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = Path(__file__).with_name("model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger dataset.")

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex_label = st.radio("Sex", ["female", "male"], horizontal=True)
sex = 1 if sex_label == "female" else 0
age = st.slider("Age", min_value=1, max_value=80, value=30)
fare = st.slider("Fare paid", min_value=0, max_value=500, value=30)

if st.button("Predict"):
    if not MODEL_PATH.is_file():
        st.error("The model file is missing. Add model.joblib beside app.py.")
        st.stop()

    try:
        model = load_model()
        row = pd.DataFrame([[pclass, sex, age, fare]], columns=FEATURES)
        probability = float(model.predict_proba(row)[0][1])
        st.metric("Estimated chance of survival", f"{probability:.1%}")
        st.caption(
            "This is a learning exercise based on historical Titanic data. "
            "It is not advice and should not be used to make real-world decisions."
        )
    except FileNotFoundError:
        st.error("The model file is missing. Add model.joblib beside app.py.")
    except (ValueError, TypeError, AttributeError) as exc:
        st.error(f"The model could not make a prediction from these inputs: {exc}")
    except Exception as exc:
        st.error(f"The model could not be loaded. Check the installed package versions. Details: {exc}")
