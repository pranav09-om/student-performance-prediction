
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# -------------------------------
# PROJECT SETTINGS
# -------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/"
    "ml/machine-learning-databases/00320/student-mat.csv"
)

FEATURES = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "age",
    "Medu",
    "Fedu",
    "health"
]

# -------------------------------
# LOAD DATA AND TRAIN MODEL
# -------------------------------

@st.cache_resource
def load_model():

    df = pd.read_csv(DATA_URL, sep=";")

    # Convert final grade into project categories
    conditions = [
        df["G3"] < 10,
        df["G3"] < 14,
        df["G3"] < 17
    ]

    categories = [
        "Needs Improvement",
        "Average",
        "Good"
    ]

    df["Performance"] = np.select(
        conditions,
        categories,
        default="Excellent"
    )

    X = df[FEATURES]
    y = df["Performance"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return model, accuracy, importance


# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------

try:
    model, accuracy, importance = load_model()
except Exception as e:
    st.error("Unable to load the dataset or train the model.")
    st.error(str(e))
    st.stop()


# -------------------------------
# WEBSITE HEADER
# -------------------------------

st.title("🎓 Student Performance Prediction System")

st.write(
    "An interactive machine learning application "
    "that predicts student academic performance "
    "using historical student data."
)

st.info(
    "Enter the student's information below "
    "and click Predict Performance."
)

# -------------------------------
# INPUT FORM
# -------------------------------

st.header("Student Information")

with st.form("student_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        studytime = st.selectbox(
            "Study time category",
            [1, 2, 3, 4],
            index=2,
            help="1: Under 2 hours, 2: 2-5 hours, "
                 "3: 5-10 hours, 4: Over 10 hours weekly"
        )

        failures = st.selectbox(
            "Past class failures",
            [0, 1, 2, 3, 4],
            index=0
        )

        absences = st.number_input(
            "Number of absences",
            min_value=0,
            max_value=93,
            value=3
        )

    with col2:
        g1 = st.slider(
            "First period grade (G1)",
            0, 20, 14
        )

        g2 = st.slider(
            "Second period grade (G2)",
            0, 20, 15
        )

        age = st.slider(
            "Student age",
            15, 22, 17
        )

    with col3:
        medu = st.selectbox(
            "Mother's education code",
            [0, 1, 2, 3, 4],
            index=3
        )

        fedu = st.selectbox(
            "Father's education code",
            [0, 1, 2, 3, 4],
            index=2
        )

        health = st.slider(
            "Health status code",
            1, 5, 4
        )

    submitted = st.form_submit_button(
        "🔍 Predict Performance",
        use_container_width=True
    )


# -------------------------------
# MAKE PREDICTION
# -------------------------------

if submitted:

    input_data = pd.DataFrame(
        [[
            studytime,
            failures,
            absences,
            g1,
            g2,
            age,
            medu,
            fedu,
            health
        ]],
        columns=FEATURES
    )

    prediction = model.predict(input_data)[0]

    st.divider()
    st.header("Prediction Result")

    st.success(
        f"Predicted Performance: {prediction}"
    )

    probabilities = model.predict_proba(input_data)[0]

    probability_data = pd.DataFrame({
        "Category": model.classes_,
        "Model score (%)": probabilities * 100
    }).set_index("Category")

    st.subheader("Model scores by category")
    st.bar_chart(probability_data)

    st.caption(
        "These scores are model probability estimates, "
        "not guarantees of a student's actual outcome."
    )


# -------------------------------
# MODEL INFORMATION
# -------------------------------

st.divider()
st.header("About the Machine Learning Model")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Test accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        "Number of features",
        len(FEATURES)
    )

st.subheader("Feature Importance")

st.bar_chart(
    importance.set_index("Feature")
)

st.write(
    "The chart shows the relative feature importance "
    "reported by the Random Forest model. It does not "
    "show cause and effect."
)

# -------------------------------
# PROJECT LIMITATIONS
# -------------------------------

st.divider()

st.subheader("Important Note")

st.write(
    "This application is an educational demonstration "
    "based on a relatively small historical dataset. "
    "Its predictions should not be used for actual "
    "academic decisions or treated as a reliable "
    "assessment of an individual student."
)

st.caption(
    "Dataset: UCI Student Performance Dataset | "
    "Algorithm: Random Forest Classifier"
)
