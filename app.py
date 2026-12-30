"""
Lung Cancer Prediction - Streamlit app

Run it on your computer with:   streamlit run app.py
Keep "survey lung cancer.csv" in the same folder as this file.
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------

# The data file is in the same folder as this app
DATA_FILE = Path(__file__).parent / "survey lung cancer.csv"

# The 13 yes/no questions: column name -> text shown in the app
BACKGROUND = {
    "SMOKING": "Smokes",
    "ALCOHOL_CONSUMING": "Drinks alcohol",
    "PEER_PRESSURE": "Feels peer pressure",
    "ANXIETY": "Feels anxious",
    "CHRONIC_DISEASE": "Chronic disease",
    "ALLERGY": "Has an allergy",
}
SYMPTOMS = {
    "COUGHING": "Coughing",
    "WHEEZING": "Wheezing",
    "SHORTNESS_OF_BREATH": "Shortness of breath",
    "CHEST_PAIN": "Chest pain",
    "SWALLOWING_DIFFICULTY": "Swallowing trouble",
    "FATIGUE": "Fatigue",
    "YELLOW_FINGERS": "Yellow fingers",
}
QUESTIONS = list(BACKGROUND) + list(SYMPTOMS)


# ---------------------------------------------------------------
# 2. Load the data and train the model
# ---------------------------------------------------------------

@st.cache_data
def load_data():
    """Read the CSV file and clean it in the same way as the notebook."""
    data = pd.read_csv(DATA_FILE)

    # Fix the column names and remove duplicate rows
    data.columns = data.columns.str.strip().str.replace(" ", "_")
    data = data.drop_duplicates().reset_index(drop=True)

    # Change 1/2 into 0/1 and change text into numbers
    data[QUESTIONS] = data[QUESTIONS] - 1
    data["GENDER"] = data["GENDER"].map({"M": 0, "F": 1})
    data["LUNG_CANCER"] = data["LUNG_CANCER"].map({"NO": 0, "YES": 1})

    # New column: how many questions were answered with YES
    data["TOTAL_YES"] = data[QUESTIONS].sum(axis=1)
    return data


@st.cache_resource
def train_model():
    """Train Naive Bayes with the best parameters found in the notebook."""
    data = load_data()
    X = data.drop(columns="LUNG_CANCER")
    y = data["LUNG_CANCER"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianNB(priors=[0.4, 0.6], var_smoothing=1)),
    ])
    model.fit(X, y)
    return model, list(X.columns)


# ---------------------------------------------------------------
# 3. Page header
# ---------------------------------------------------------------

st.set_page_config(page_title="Lung Cancer Prediction", page_icon="🫁")

data = load_data()
model, columns = train_model()

st.title("🫁 Lung Cancer Prediction")
st.write("Answer a short survey and see which group a machine learning model puts the answers in.")
st.info("This is a learning project, **not a medical test**. It cannot tell you if you have cancer.", icon="ℹ️")

predict_tab, insights_tab, about_tab = st.tabs(["Predict", "Insights", "About the model"])


# ---------------------------------------------------------------
# 4. Predict tab
# ---------------------------------------------------------------

with predict_tab:
    # A form waits for the button, so the page does not reload on every click
    with st.form("survey"):
        left, right = st.columns(2)
        age = left.slider("Age", min_value=20, max_value=90, value=60)
        gender = right.radio("Gender", ["Male", "Female"], horizontal=True)

        # Show one switch per question and save the answers as 0 or 1
        answers = {}
        left, right = st.columns(2)
        left.subheader("Background")
        for column, label in BACKGROUND.items():
            answers[column] = int(left.toggle(label, key=column))
        right.subheader("Symptoms")
        for column, label in SYMPTOMS.items():
            answers[column] = int(right.toggle(label, key=column))

        clicked = st.form_submit_button("Predict", type="primary", width="stretch")

    if clicked:
        # Build one row with the same columns as the training data
        total_yes = sum(answers.values())
        person = {**answers, "AGE": age, "GENDER": int(gender == "Female"), "TOTAL_YES": total_yes}
        person = pd.DataFrame([person])[columns]

        # Ask the model for its answer and its score
        prediction = model.predict(person)[0]
        score = model.predict_proba(person)[0][1]

        if prediction == 1:
            st.warning("These answers look more like the **lung cancer group** in the survey.", icon="🟠")
        else:
            st.success("These answers look more like the **no lung cancer group** in the survey.", icon="🟢")

        # Find the people in the survey with the same number of YES answers
        similar = data[data["TOTAL_YES"] == total_yes]
        if len(similar) > 0:
            similar_text = f"{similar['LUNG_CANCER'].sum()} of {len(similar)}"
        else:
            similar_text = "No match"

        first, second, third = st.columns(3)
        first.metric("YES answers", f"{total_yes} of 13")
        second.metric("Model score", f"{score:.0%}",
                      help="Above 50% means the lung cancer group. This is NOT your chance of having cancer.")
        third.metric("Had cancer in the survey", similar_text,
                     help="People in the survey who gave the same number of YES answers.")

        if age < 45:
            st.caption("The survey has almost nobody under 45, so this result is less reliable for younger people.")
        st.caption("The model makes mistakes in both directions. If you have any of these symptoms or feel worried, "
                   "please talk to a doctor, whatever this page says.")


# ---------------------------------------------------------------
# 5. Insights tab
# ---------------------------------------------------------------

with insights_tab:
    first, second, third = st.columns(3)
    first.metric("People", len(data))
    second.metric("With lung cancer", f"{data['LUNG_CANCER'].mean():.0%}")
    third.metric("Average age", f"{data['AGE'].mean():.0f}")

    st.subheader("More YES answers, more lung cancer")
    st.write("Everyone in the survey with 7 or more YES answers has lung cancer.")
    by_total = data.groupby("TOTAL_YES")["LUNG_CANCER"].mean() * 100
    st.bar_chart(by_total, x_label="Number of YES answers", y_label="% with lung cancer", color="#eb6834")

    st.subheader("Which answers separate the two groups?")
    st.write("The gap between the % of YES answers in the cancer group and in the no-cancer group.")
    yes_percent = data.groupby("LUNG_CANCER")[QUESTIONS].mean() * 100
    gap = (yes_percent.loc[1] - yes_percent.loc[0]).round(0)
    gap = pd.DataFrame({"Question": [{**BACKGROUND, **SYMPTOMS}[q] for q in QUESTIONS], "Gap": gap.values})
    st.bar_chart(gap, x="Question", y="Gap", horizontal=True, sort="-Gap",
                 x_label="", y_label="Gap in percentage points", color="#338ced")
    st.caption("Smoking shows almost no gap here, although it is a leading cause of lung cancer in real life. "
               "This is a sign that the survey does not represent the real world well.")


# ---------------------------------------------------------------
# 6. About tab
# ---------------------------------------------------------------

with about_tab:
    st.subheader("The model")
    st.write("Gaussian Naive Bayes with `priors=[0.4, 0.6]` and `var_smoothing=1`. "
             "It was tested on 20 different splits of the data in the notebook.")

    # These scores come from step 11 of the notebook
    first, second, third = st.columns(3)
    first.metric("Balanced accuracy", "86%")
    second.metric("Cancer found", "90%")
    third.metric("No-cancer found", "82%")

    st.subheader("Limitations")
    st.markdown(
        "- The survey is small: 276 people, and only 38 without lung cancer.\n"
        "- 86% of the people in it have lung cancer, which is very different from the real world.\n"
        "- Many people gave exactly the same answers, so there is less information than it seems.\n"
        "- The model has not been tested on data from any other source."
    )
