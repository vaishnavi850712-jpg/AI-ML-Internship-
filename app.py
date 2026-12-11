import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import json
import os

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model(format_type):
    if format_type == "joblib":
        return joblib.load("models/iris_model.joblib")
    else:
        with open("models/iris_model.pickle", "rb") as f:
            return pickle.load(f)

# Load model information
@st.cache_data
def load_model_info():
    with open("models/model_info.json", "r") as f:
        return json.load(f)

# Check model files
if not os.path.exists("models/iris_model.joblib"):
    st.error("Model file not found. Check your models folder.")
    st.stop()

if not os.path.exists("models/model_info.json"):
    st.error("Model information file not found.")
    st.stop()

model_info = load_model_info()

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    model_format = st.radio(
        "Model Format",
        ["joblib", "pickle"]
    )

    st.subheader("📊 Model Information")
    st.write("Model:", model_info["model_type"])
    st.write("Accuracy:", f"{model_info['accuracy']:.1%}")
    st.write("Features:", len(model_info["feature_names"]))
    st.write("Classes:", len(model_info["target_names"]))

# Load selected model
try:
    model = load_model(model_format)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Main heading
st.title("🌸 Iris Flower Classification")

st.write(
    "Predict the species of an Iris flower "
    "using its measurements."
)

# Input features
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📝 Input Features")

    sepal_length = st.slider(
        "Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1
    )

    sepal_width = st.slider(
        "Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1
    )

    petal_length = st.slider(
        "Petal Length (cm)", 1.0, 7.0, 4.0, 0.1
    )

    petal_width = st.slider(
        "Petal Width (cm)", 0.1, 2.5, 1.2, 0.1
    )

with col2:
    st.header("📊 Current Values")

    features_df = pd.DataFrame({
        "Feature": [
            "Sepal Length",
            "Sepal Width",
            "Petal Length",
            "Petal Width"
        ],
        "Value (cm)": [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    })

    st.dataframe(features_df, hide_index=True)

# Prediction
input_features = np.array([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]])

if st.button("🎯 Predict Species", type="primary"):

    prediction = model.predict(input_features)
    prediction_proba = model.predict_proba(input_features)[0]

    predicted_class = model_info["target_names"][prediction[0]]

    st.success(f"Predicted Species: {predicted_class}")

    st.subheader("📈 Confidence Scores")

    for i, prob in enumerate(prediction_proba):
        species = model_info["target_names"][i]

        st.write(f"{species}: {prob * 100:.1f}%")
        st.progress(float(prob))

# About dataset
with st.expander("📚 About the Iris Dataset"):

    st.write("""
    Dataset Characteristics:
    - 150 samples
    - 4 features
    - 3 species

    Species:
    - Iris Setosa
    - Iris Versicolor
    - Iris Virginica

    Features:
    1. Sepal length
    2. Sepal width
    3. Petal length
    4. Petal width

    Model: Random Forest Classifier
    """)

st.markdown("---")
st.write("Built with Streamlit and Scikit-learn")