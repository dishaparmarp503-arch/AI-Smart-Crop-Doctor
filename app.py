
import io
import os
import sqlite3
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "potato_disease_model.keras"
DB_PATH = BASE_DIR / "scans.db"

IMAGE_SIZE = (180, 180)

# These class names MUST match the order used during training.
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

st.set_page_config(
    page_title="AI Smart Crop Doctor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# PROFESSIONAL UI
# =========================================================
st.markdown("""
<style>
.stApp {
    background: #f5f8f4;
}
[data-testid="stSidebar"] {
    background: #e8f1e6;
}
.main-title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #174d2b;
    margin-bottom: 0;
}
.subtitle {
    color: #587260;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #dce9da;
    box-shadow: 0 3px 12px rgba(30, 70, 35, 0.05);
}
.section-card {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #dce9da;
    margin-bottom: 12px;
}
div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATABASE
# =========================================================
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS crop_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                filename TEXT NOT NULL
            )
        """)
        conn.commit()


def save_scan(disease, confidence, filename):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO crop_scans
            (scanned_at, disease, confidence, filename)
            VALUES (?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            disease,
            float(confidence),
            filename,
        ))
        conn.commit()


def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT id, scanned_at, disease, confidence, filename "
            "FROM crop_scans ORDER BY id DESC",
            conn,
        )


init_db()

# =========================================================
# LOAD TRAINED MODEL
# =========================================================
@st.cache_resource
def load_model(model_path, modified_time):
    return tf.keras.models.load_model(
        model_path,
        compile=False,
    )


def get_model():
    if not MODEL_PATH.is_file():
        return None, (
            f"Model file not found: {MODEL_PATH.name}. "
            "Train the model first."
        )

    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        return model, None
    except Exception as exc:
        return None, f"Could not load model: {exc}"


# =========================================================
# DISEASE INFORMATION
# =========================================================
DISEASE_INFO = {
    "Potato___Early_blight": {
        "label": "Potato Early Blight",
        "emoji": "🍂",
        "status": "Possible disease detected",
        "description": (
            "Early blight is commonly associated with "
            "Alternaria solani. Older leaves may develop "
            "brown spots, sometimes with concentric rings."
        ),
        "symptoms": [
            "Brown spots that may have ring-like patterns",
            "Yellowing around affected areas",
            "Older leaves may show symptoms first",
        ],
        "care": [
            "Remove badly affected plant material where practical.",
            "Avoid overhead watering when possible.",
            "Water near the soil and allow foliage to dry.",
            "Keep suitable spacing for airflow.",
            "Ask a local agricultural expert before choosing a fungicide.",
        ],
    },
    "Potato___Late_blight": {
        "label": "Potato Late Blight",
        "emoji": "🟤",
        "status": "Possible disease detected",
        "description": (
            "Late blight is associated with Phytophthora infestans. "
            "It can spread rapidly in favourable, cool and humid "
            "conditions and can seriously affect potato crops."
        ),
        "symptoms": [
            "Irregular dark or water-soaked-looking leaf patches",
            "Pale growth may sometimes appear near lesion edges in humid conditions",
            "Rapidly worsening leaf damage may occur",
        ],
        "care": [
            "Inspect nearby plants for similar symptoms.",
            "Avoid moving wet, potentially infected foliage between plants.",
            "Reduce prolonged leaf wetness where practical.",
            "Seek prompt advice from a local agricultural extension service.",
            "Use crop protection products only according to local guidance and label directions.",
        ],
    },
    "Potato___healthy": {
        "label": "Potato Leaf — Healthy Class",
        "emoji": "🌿",
        "status": "Predicted healthy class",
        "description": (
            "The model classified this image as the healthy potato "
            "class. This does not rule out every plant disease "
            "or nutrient problem."
        ),
        "symptoms": [
            "No target disease was identified by this model.",
            "Check both sides of leaves and inspect the whole plant.",
        ],
        "care": [
            "Continue regular plant monitoring.",
            "Use appropriate watering and soil drainage.",
            "Keep plants adequately spaced.",
            "Recheck if spots, wilting or unusual yellowing appear.",
        ],
    },
}


def predict_leaf(image, model):
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize(IMAGE_SIZE)

    # The training model includes Rescaling(1/255), so
    # pass pixel values in the 0–255 range.
    array = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)

    predictions = np.asarray(model.predict(batch, verbose=0))[0]

    if len(predictions) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returns {len(predictions)} classes, but "
            f"app expects {len(CLASS_NAMES)}. Check training labels."
        )

    index = int(np.argmax(predictions))
    confidence = float(predictions[index])

    return CLASS_NAMES[index], confidence, image


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 🌿 Crop Doctor")
    st.caption("AI-assisted potato leaf screening")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Scan a Leaf", "Scan History", "About"],
    )
    st.divider()
    st.caption("Model: Potato leaf classifier")
    st.caption("Classes: Early blight · Late blight · Healthy")

# =========================================================
# HEADER
# =========================================================
st.markdown(
    '<div class="main-title">🌱 AI Smart Crop Doctor</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Smart, AI-assisted potato leaf screening</div>',
    unsafe_allow_html=True,
)

# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":
    history = get_history()

    total = len(history)
    diseased = (
        int(history["disease"].isin([
            "Potato___Early_blight",
            "Potato___Late_blight",
        ]).sum())
        if total else 0
    )
    healthy = (
        int((history["disease"] == "Potato___healthy").sum())
        if total else 0
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Total scans", total)
    with c2:
        st.metric("Disease-class predictions", diseased)
    with c3:
        st.metric("Healthy-class predictions", healthy)

    st.markdown("### Welcome to your Crop Doctor")
    st.markdown("""
    Upload a potato leaf photo or capture one using your device camera.
    The trained model will estimate which of its three classes best
    matches the image.
    """)

    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 📷 Scan a leaf")
        st.write("Upload an image or capture a new photo.")
        if st.button("Open Leaf Scanner", use_container_width=True):
            st.session_state["navigation_request"] = "Scan a Leaf"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("#### 📊 Review your scans")
        st.write("View earlier predictions and download a CSV report.")
        if st.button("Open Scan History", use_container_width=True):
            st.session_state["navigation_request"] = "Scan History"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    if history.empty:
        st.info("No scans recorded yet. Start by scanning a leaf.")
    else:
        st.markdown("### Recent scans")
        display = history.head(5).copy()
        display["confidence"] = (
            display["confidence"] * 100
        ).round(2).astype(str) + "%"
        display["disease"] = display["disease"].map(
            lambda x: DISEASE_INFO.get(x, {}).get("label", x)
        )
        display = display.rename(columns={
            "scanned_at": "Date and time",
            "disease": "Prediction",
            "confidence": "Confidence",
            "filename": "Image filename",
        })
        st.dataframe(
            display[["Date and time", "Prediction", "Confidence", "Image filename"]],
            use_container_width=True,
            hide_index=True,
        )

# =========================================================
# LEAF SCANNER
# =========================================================
elif page == "Scan a Leaf":
    st.markdown("### 📷 Upload or capture a potato leaf")

    method = st.radio(
        "Choose image source",
        ["Upload image", "Use camera"],
        horizontal=True,
    )

    uploaded = None
    filename = "camera_capture.jpg"

    if method == "Upload image":
        uploaded = st.file_uploader(
            "Choose a leaf photo",
            type=["jpg", "jpeg", "png"],
            help="Use a clear, well-lit photo of one potato leaf.",
        )
        if uploaded is not None:
            filename = Path(uploaded.name).name
    else:
        uploaded = st.camera_input(
            "Capture a potato leaf",
            help="Allow camera access if your browser asks.",
        )

    if uploaded is not None:
        try:
            image_bytes = uploaded.getvalue()
            original = Image.open(io.BytesIO(image_bytes))
            original = ImageOps.exif_transpose(original).convert("RGB")

            left, right = st.columns([1, 1])

            with left:
                st.image(
                    original,
                    caption="Selected leaf image",
                    use_container_width=True,
                )

            with right:
                st.markdown("#### Ready to analyse?")
                st.write("Check that the leaf is clear and well lit.")

                if st.button(
                    "🔍 Analyse Leaf",
                    type="primary",
                    use_container_width=True,
                ):
                    model, error = get_model()

                    if error:
                        st.error(error)
                    else:
                        try:
                            with st.spinner("Analysing leaf image..."):
                                disease, confidence, clean_image = predict_leaf(
                                    original, model
                                )

                            st.session_state["latest_result"] = {
                                "disease": disease,
                                "confidence": confidence,
                                "filename": filename,
                            }
                            save_scan(disease, confidence, filename)
                            st.success("Analysis completed!")
                        except Exception as exc:
                            st.error(f"Prediction failed: {exc}")

        except Exception as exc:
            st.error(f"Could not read the image: {exc}")

    result = st.session_state.get("latest_result")

    if result:
        disease = result["disease"]
        confidence = result["confidence"]
        info = DISEASE_INFO.get(disease)

        st.divider()
        st.markdown("## 🧪 Prediction Result")

        if info:
            st.markdown(f"### {info['emoji']} {info['label']}")
            st.write(info["status"])
        else:
            st.markdown(f"### {disease}")

        st.metric("Model confidence", f"{confidence * 100:.2f}%")
        st.progress(max(0.0, min(1.0, confidence)))

        if confidence < 0.60:
            st.warning(
                "The model is not very confident. Try a clearer photo "
                "and consider expert review."
            )

        if info:
            st.markdown("### About this result")
            st.write(info["description"])

            st.markdown("### Possible symptoms to check")
            for symptom in info["symptoms"]:
                st.markdown(f"- {symptom}")

            st.markdown("### Suggested care and prevention")
            for recommendation in info["care"]:
                st.markdown(f"- {recommendation}")

        st.info(
            "AI screening only: the confidence score is not a guarantee "
            "of diagnostic accuracy. Confirm concerning symptoms with "
            "a qualified agricultural expert."
        )

        report = pd.DataFrame([{
            "Scanned at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Image": result["filename"],
            "Prediction": info["label"] if info else disease,
            "Confidence percent": round(confidence * 100, 2),
        }])

        st.download_button(
            "⬇️ Download this scan report (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="crop_doctor_scan_report.csv",
            mime="text/csv",
        )

# =========================================================
# SCAN HISTORY
# =========================================================
elif page == "Scan History":
    st.markdown("### 📊 Scan History")
    history = get_history()

    if history.empty:
        st.info("No scan history available yet.")
    else:
        total = len(history)
        st.metric("Saved scan records", total)

        display = history.copy()
        display["disease"] = display["disease"].map(
            lambda x: DISEASE_INFO.get(x, {}).get("label", x)
        )
        display["confidence"] = (
            display["confidence"] * 100
        ).round(2).astype(str) + "%"

        display = display.rename(columns={
            "id": "Scan ID",
            "scanned_at": "Date and time",
            "disease": "Prediction",
            "confidence": "Confidence",
            "filename": "Image filename",
        })

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇️ Download full history (CSV)",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="crop_doctor_history.csv",
            mime="text/csv",
        )

        if st.button("Refresh history"):
            st.rerun()

# =========================================================
# ABOUT
# =========================================================
elif page == "About":
    st.markdown("### 🌿 About AI Smart Crop Doctor")
    st.write("""
    AI Smart Crop Doctor is an educational project that uses a trained
    image-classification model to screen potato leaf photos.

    **Supported classes**
    - Potato Early Blight
    - Potato Late Blight
    - Potato Healthy

    **Technology**
    - Python
    - Streamlit
    - TensorFlow / Keras
    - Pillow and NumPy
    - SQLite scan history

    **Limitations**
    - The model only predicts the classes used during training.
    - Performance on real-world photos may differ from dataset results.
    - It may incorrectly classify other plants, poor-quality images,
      or leaves with different problems.
    - Results are not a substitute for agricultural diagnosis.
    """)

st.divider()
st.caption(
    "AI Smart Crop Doctor · Educational prototype · "
    "Confirm important crop-health decisions with an agricultural expert."
)
