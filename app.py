import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os

# ----------------------
# CLASSIFICATION IMPORTS
# ----------------------
from utils.models import (
    build_efficientnet_model,
    build_mobilenet_model,
    build_vgg16_model
)
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# ----------------------
# YOLO IMPORT
# ----------------------
from ultralytics import YOLO

# ----------------------
# PAGE CONFIG
# ----------------------
st.set_page_config(
    page_title="SmartVision AI",
    layout="centered"
)

st.title("🚀 SmartVision AI")

# =====================================================
# TABS
# =====================================================
tab1, tab2 = st.tabs(["🖼️ Image Classification", "🔍 Object Detection"])

# =====================================================
# TAB 1 — IMAGE CLASSIFICATION
# =====================================================
with tab1:
    st.header("🖼️ Image Classification")

    IMG_SIZE = (224, 224)

    CLASS_NAMES = [
        "airplane", "bed", "bench", "bicycle", "bird",
        "bottle", "bowl", "bus", "cake", "car",
        "cat", "chair", "couch", "cow", "cup",
        "dog", "elephant", "horse", "motorcycle", "person",
        "pizza", "potted plant", "stop sign", "traffic light", "truck"
    ]

    WEIGHTS = {
        "EfficientNetB0": "saved_models/efficientnetb0_stage2_best.weights.h5",
        "MobileNetV2": "saved_models/mobilenetv2_stage2_best.weights.h5",
        "VGG16": "saved_models/vgg16_stage2_best.weights.h5",
        "ResNet50": "saved_models/resnet50_stage2_best.keras"
    }

    model_choice = st.selectbox(
        "Choose Classification Model",
        ["EfficientNetB0", "MobileNetV2", "VGG16", "ResNet50"]
    )

    @st.cache_resource
    def load_classification_model(choice):
        if choice == "EfficientNetB0":
            return build_efficientnet_model(WEIGHTS[choice])
        elif choice == "MobileNetV2":
            return build_mobilenet_model(WEIGHTS[choice])
        elif choice == "VGG16":
            return build_vgg16_model(WEIGHTS[choice])
        else:
            return load_model(WEIGHTS[choice], compile=False)

    clf_model = load_classification_model(model_choice)
    st.success(f"{model_choice} model loaded!")

    uploaded_file = st.file_uploader(
        "Upload an image for classification",
        type=["jpg", "jpeg", "png"],
        key="classification"
    )

    def preprocess_image(image, model_name):
        image = image.resize(IMG_SIZE)
        img_array = np.array(image)
        img_array = np.expand_dims(img_array, axis=0)

        if model_name == "ResNet50":
            img_array = resnet_preprocess(img_array)

        return img_array

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        img_array = preprocess_image(image, model_choice)
        preds = clf_model.predict(img_array)

        class_idx = np.argmax(preds)
        confidence = float(preds[0][class_idx])

        st.write(
            f"### ✅ Prediction: **{CLASS_NAMES[class_idx]}**"
        )
        st.write(
            f"Confidence: **{confidence:.2f}**"
        )

# =====================================================
# TAB 2 — YOLO OBJECT DETECTION
# =====================================================
with tab2:
    st.header("🔍 YOLOv8 Object Detection")
    st.write("Upload an image to detect objects using YOLOv8.")

    @st.cache_resource
    def load_yolo_model():
        model_path = "saved_models/best.pt"
        return YOLO(model_path)

    yolo_model = load_yolo_model()
    st.success("YOLOv8 model loaded successfully")

    uploaded_file = st.file_uploader(
        "Upload an image for detection",
        type=["jpg", "jpeg", "png"],
        key="detection"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            image.save(tmp.name)
            image_path = tmp.name

        with st.spinner("Running object detection..."):
            results = yolo_model(image_path, conf=0.25)

        result_img = results[0].plot()
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        st.image(
            result_img,
            caption="Detection Result",
            use_column_width=True
        )

        st.subheader("📋 Detected Objects")

        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            st.warning("No objects detected.")
        else:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = yolo_model.names[cls_id]
                st.write(f"• **{label}** — confidence: `{conf:.2f}`")

        os.remove(image_path)
