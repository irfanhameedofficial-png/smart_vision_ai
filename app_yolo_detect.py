import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="YOLOv8 Object Detection",
    layout="centered"
)

st.title("🔍 YOLOv8 Object Detection")
st.write("Upload an image and detect objects using your trained YOLOv8 model.")

# -----------------------------
# Load YOLOv8 Model
# -----------------------------
@st.cache_resource
def load_model():
    model_path = "models/yolov8/yolov8s_train/weights/best.pt"
    return YOLO(model_path)

model = load_model()

st.success("✅ YOLOv8 model loaded successfully")

# -----------------------------
# Image Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Read image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Save to temp file (YOLO expects file path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        image_path = tmp.name

    # -----------------------------
    # Run Detection
    # -----------------------------
    with st.spinner("Running object detection..."):
        results = model(image_path, conf=0.25)

    # -----------------------------
    # Visualize Results
    # -----------------------------
    result_img = results[0].plot()  # BGR image
    result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

    st.image(
        result_img,
        caption="Detection Result",
        use_container_width=True
    )

    # -----------------------------
    # Show Detection Details
    # -----------------------------
    st.subheader("📋 Detected Objects")

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        st.warning("No objects detected.")
    else:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            st.write(f"• **{label}** — confidence: `{conf:.2f}`")

    # Cleanup temp file
    os.remove(image_path)
