# app.py
import streamlit as st
from PIL import Image
import numpy as np
from utils.models import build_efficientnet_model, build_mobilenet_model, build_vgg16_model
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# ----------------------
# Config
# ----------------------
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
    "ResNet50": "saved_models/resnet50_stage2_best.keras"   # Keras format
}

# ----------------------
# Streamlit UI
# ----------------------
st.title("SmartVision AI - Image Classification")
model_choice = st.selectbox(
    "Choose Model",
    ["EfficientNetB0", "MobileNetV2", "VGG16", "ResNet50"]
)

@st.cache_resource
def load_model_choice(choice):
    if choice == "EfficientNetB0":
        return build_efficientnet_model(WEIGHTS[choice])
    elif choice == "MobileNetV2":
        return build_mobilenet_model(WEIGHTS[choice])
    elif choice == "VGG16":
        return build_vgg16_model(WEIGHTS[choice])
    else:  # ResNet50
        return load_model(WEIGHTS[choice], compile=False)

model = load_model_choice(model_choice)
st.success(f"{model_choice} model loaded!")

# ----------------------
# Image upload
# ----------------------
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

def preprocess_image(image: Image.Image, model_name: str):
    image = image.resize(IMG_SIZE)
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)

    if model_name == "ResNet50":
        img_array = resnet_preprocess(img_array)
    # For EfficientNet, MobileNet, VGG16 -> preprocessing is inside the model
    return img_array

# ----------------------
# Prediction
# ----------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = preprocess_image(image, model_choice)
    preds = model.predict(img_array)
    
    class_idx = np.argmax(preds)
    confidence = float(preds[0][class_idx])
    
    st.write(f"**Prediction:** {CLASS_NAMES[class_idx]} ({confidence:.2f} confidence)")
