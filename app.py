
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Application heading
st.title("🎓 Student Performance Predictor")
st.write(
    "Enter student information to estimate their final academic grade."
)

# Load trained model and feature names
try:
    model = joblib.load("student_performance_model.pkl")
    features = joblib.load("model_features.pkl")
except FileNotFoundError:
    st.error(
        "Model files not found. Please run train_model.py first."
    )
    st.stop()

st.divider()

# Student information
st.subheader("📚 Academic Information")

studytime = st.selectbox(
    "Weekly Study Time",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "Less than 2 hours",
        2: "2 to 5 hours",
        3: "5 to 10 hours",
        4: "More than 10 hours"
    }[x]
)

failures = st.number_input(
    "Number of Past Class Failures",
    min_value=0,
    max_value=3,
    value=0,
    step=1
)

absences = st.number_input(
    "Number of School Absences",
    min_value=0,
    max_value=93,
    value=0,
    step=1
)

G1 = st.slider(
    "First Period Grade (0-20)",
    min_value=0,
    max_value=20,
    value=10
)

G2 = st.slider(
    "Second Period Grade (0-20)",
    min_value=0,
    max_value=20,
    value=10
)

st.divider()

st.subheader("👨‍👩‍👧 Family and Lifestyle Information")

Medu = st.selectbox(
    "Mother's Education Level",
    options=[0, 1, 2, 3, 4],
    format_func=lambda x: {
        0: "None",
        1: "Primary education",
        2: "5th to 9th grade",
        3: "Secondary education",
        4: "Higher education"
    }[x]
)

Fedu = st.selectbox(
    "Father's Education Level",
    options=[0, 1, 2, 3, 4],
    format_func=lambda x: {
        0: "None",
        1: "Primary education",
        2: "5th to 9th grade",
        3: "Secondary education",
        4: "Higher education"
    }[x]
)

goout = st.slider(
    "Going Out With Friends (1-5)",
    min_value=1,
    max_value=5,
    value=3
)

health = st.slider(
    "Current Health Status (1-5)",
    min_value=1,
    max_value=5,
    value=3
)

st.divider()

# Prediction button
if st.button("Predict Final Grade", use_container_width=True):

    input_data = {
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "G1": G1,
        "G2": G2,
        "Medu": Medu,
        "Fedu": Fedu,
        "goout": goout,
        "health": health
    }

    input_df = pd.DataFrame([input_data])
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    st.success("Prediction completed successfully!")

    
# Display prediction result
    st.success("Prediction completed successfully!")

    st.metric(
    label="Estimated Final Grade",
    value=f"{prediction:.2f} / 20"
    )

# Grade progress visualization
    st.subheader("📊 Prediction Visualization")

    grade_percentage = max(0, min(100, prediction / 20 * 100))

    st.progress(grade_percentage / 100)

    st.write(f"Estimated grade: {prediction:.2f} out of 20")

# Actual prediction chart
    chart_data = pd.DataFrame({
     "Grade": [prediction],
     "Maximum Grade": [20]
    }, index=["Prediction"])

    st.bar_chart(chart_data)

# Download prediction report
    report = pd.DataFrame([{
      "Study Time": studytime,
      "Past Failures": failures,
      "Absences": absences,
      "First Period Grade": G1,
      "Second Period Grade": G2,
     "Predicted Final Grade": round(float(prediction), 2)
    }])

    csv_report = report.to_csv(index=False)

    st.download_button(
    label="📥 Download Prediction Report",
    data=csv_report,
    file_name="student_prediction_report.csv",
    mime="text/csv"
    )

    st.info(
    "This prediction is an estimate based on historical student data. "
    "It is not a guaranteed result or an official academic assessment."
    )


    st.info(
        "This is an estimate based on historical student data. "
        "It is not a guaranteed result or an official academic assessment."
    )

st.caption(
    "Machine Learning Project | Random Forest Regression | Streamlit"
)
