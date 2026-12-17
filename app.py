# IMPORT LIBRARIES
import streamlit as st
import pandas as pd
import mysql.connector
import numpy as np
import cv2
import os
import joblib
from dotenv import load_dotenv
from tensorflow.keras.models import load_model

# LOAD DATABASE SETTINGS FROM .env
load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME", "DigitalTwinDB")
    )

# PAGE CONFIG
st.set_page_config(page_title="Digital Twin Dashboard",layout="wide")
st.title("Tongue-Image Analysis Digital Twin (Research Prototype)")
st.caption(
    "Research prototype for demonstration only. Results are tongue-pattern groups "
    "and are not a medical diagnosis."
)

# LOAD SAVED MODELS
rf_model = joblib.load("rf_model.pkl")
pca = joblib.load("pca.pkl")
scaler = joblib.load("scaler.pkl")
feature_model = load_model("cnn_feature_model.keras")

# IMAGE PREPROCESSING FUNCTION
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    img = cv2.resize(img,(224,224))
    img = img / 255.0
    return np.array([img])

# PATIENT FORM
st.subheader("Enter Patient Details")
patient_id = st.text_input("Patient ID")
name = st.text_input("Name")
age = st.number_input("Age",min_value=1,max_value=120)
gender = st.selectbox("Gender",["Male","Female"])
uploaded_file = st.file_uploader("Upload Tongue Image",type=["jpg","jpeg","png"])

# PREDICTION BUTTON
if st.button("Analyse Tongue Pattern"):
    if uploaded_file is None:
        st.warning("Please upload a tongue image.")
    else:

        # SAVE IMAGE
        os.makedirs("uploads",exist_ok=True)
        save_path = os.path.join("uploads",uploaded_file.name)
        with open(save_path,"wb") as f:
            f.write(uploaded_file.getbuffer())

        # DISPLAY IMAGE
        st.image(
            save_path,
            caption="Uploaded Tongue Image",
            width=350
        )

        # FEATURE EXTRACTION
        image = preprocess_image(save_path)
        features = feature_model.predict(image)
        features = features.reshape(1,-1)
        scaled_features = scaler.transform(features)
        reduced_features = pca.transform(scaled_features)
        predicted_cluster = rf_model.predict(reduced_features)[0]
        probability = rf_model.predict_proba(reduced_features)[0]

        # CLUSTER TO GROUP MAPPING
        risk_mapping = {
            0: "Low Risk",
            1: "Moderate Risk",
            2: "High Risk"
        }
        risk_level = risk_mapping[predicted_cluster]

        # DISPLAY RESULT
        st.subheader("Analysis Result")
        if predicted_cluster == 0:
            st.success("Low pattern group (research prototype)")
            recommendation = "No further action suggested by this prototype"
        elif predicted_cluster == 1:
            st.warning("Moderate pattern group (research prototype)")
            recommendation = "Repeat observation to track changes (demonstration only)"
        else:
            st.error("High pattern group (research prototype)")
            recommendation = "Group flagged for further review (demonstration only)"
        st.write(
            "Pattern Group:",
            risk_level
        )
        st.write(
            "Group Confidence Score:",
            round(
                max(probability)*100,
                2
            ),
            "%"
        )
        st.write("Note:",recommendation)

        # STORE IN MYSQL
        conn = get_connection()
        cursor = conn.cursor()
        query = """
        INSERT INTO PatientTwin
        (
        patient_id,
        name,
        age,
        gender,
        prediction,
        image_path
        )
        VALUES
        (%s,%s,%s,%s,%s,%s)
        """
        values = (
            patient_id,
            name,
            age,
            gender,
            risk_level,
            save_path
        )
        cursor.execute(query,values)
        conn.commit()
        cursor.close()
        conn.close()
        st.success("Patient Record Stored Successfully")

# VIEW DATABASE RECORDS
st.subheader("Patient Digital Twin Records")
if st.button("Show Records"):
    conn = get_connection()
    query = """
    SELECT
    patient_id,
    name,
    age,
    gender,
    prediction,
    image_path
    FROM PatientTwin
    """
    df = pd.read_sql(query,conn)
    st.dataframe(df)
    st.metric("Total Patients",len(df))
    conn.close()