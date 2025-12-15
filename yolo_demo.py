"""
Simple YOLOv8 Detection Streamlit App
======================================
Test your trained YOLO model with image upload

Usage:
    streamlit run yolo_demo.py
"""

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import tempfile
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Your model path
MODEL_PATH = r"C:\Users\hameedbf\Documents\Python\smart_vision_ai\saved_models\best.pt"

# COCO class names (25 classes)
CLASS_NAMES = [
    "airplane", "bed", "bench", "bicycle", "bird",
    "bottle", "bowl", "bus", "cake", "car",
    "cat", "chair", "couch", "cow", "cup",
    "dog", "elephant", "horse", "motorcycle", "person",
    "pizza", "potted plant", "stop sign", "traffic light", "truck"
]

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🎯",
    layout="wide"
)

# ============================================================================
# LOAD MODEL (CACHED)
# ============================================================================

@st.cache_resource
def load_model():
    """Load YOLO model (cached for performance)"""
    try:
        model = YOLO(MODEL_PATH)
        return model, None
    except Exception as e:
        return None, str(e)

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_image(model, image, conf_threshold):
    """Run YOLO prediction on image"""
    
    # Convert PIL to numpy array
    img_array = np.array(image)
    
    # Run prediction
    results = model.predict(
        img_array,
        conf=conf_threshold,
        verbose=False
    )[0]
    
    # Get annotated image
    annotated_img = results.plot()
    
    # Convert BGR to RGB
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    # Extract detection info
    detections = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        
        detections.append({
            'class_id': class_id,
            'class_name': CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class {class_id}",
            'confidence': confidence,
            'bbox': bbox
        })
    
    return annotated_img, detections

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    
    # Header
    st.title("🎯 YOLO Object Detection Demo")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Confidence threshold
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence for detection"
        )
        
        st.markdown("---")
        
        # Model info
        st.subheader("📊 Model Info")
        st.info(f"**Path:** {Path(MODEL_PATH).name}")
        st.info(f"**Classes:** {len(CLASS_NAMES)}")
        
        st.markdown("---")
        
        # Instructions
        st.subheader("📖 Instructions")
        st.markdown("""
        1. Upload an image
        2. Adjust confidence threshold
        3. View detections
        4. Download results
        """)
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image to detect objects"
        )
    
    # Load model
    model, error = load_model()
    
    if error:
        st.error(f"❌ Error loading model: {error}")
        st.info(f"Please check if the model exists at: {MODEL_PATH}")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Process uploaded image
    if uploaded_file is not None:
        
        # Load image
        image = Image.open(uploaded_file).convert('RGB')
        
        # Display original image
        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
            st.caption(f"Size: {image.size[0]} × {image.size[1]} pixels")
        
        # Run detection
        with st.spinner("🔍 Detecting objects..."):
            try:
                annotated_img, detections = predict_image(model, image, conf_threshold)
                
                # Display results
                with col2:
                    st.subheader("Detection Results")
                    st.image(annotated_img, use_container_width=True)
                    st.caption(f"Found {len(detections)} object(s)")
                
                # Display detections table
                st.markdown("---")
                st.subheader(f"🎯 Detected Objects: {len(detections)}")
                
                if detections:
                    # Create columns for detection details
                    for idx, det in enumerate(detections):
                        with st.expander(f"#{idx+1}: {det['class_name']} ({det['confidence']:.2%})"):
                            col_a, col_b = st.columns(2)
                            
                            with col_a:
                                st.metric("Class", det['class_name'])
                                st.metric("Confidence", f"{det['confidence']:.2%}")
                            
                            with col_b:
                                bbox = det['bbox']
                                st.write("**Bounding Box:**")
                                st.write(f"- Top-Left: ({bbox[0]:.0f}, {bbox[1]:.0f})")
                                st.write(f"- Bottom-Right: ({bbox[2]:.0f}, {bbox[3]:.0f})")
                                st.write(f"- Size: {bbox[2]-bbox[0]:.0f} × {bbox[3]-bbox[1]:.0f} px")
                    
                    # Summary statistics
                    st.markdown("---")
                    col_s1, col_s2, col_s3 = st.columns(3)
                    
                    with col_s1:
                        st.metric("Total Objects", len(detections))
                    
                    with col_s2:
                        avg_conf = sum(d['confidence'] for d in detections) / len(detections)
                        st.metric("Avg Confidence", f"{avg_conf:.2%}")
                    
                    with col_s3:
                        unique_classes = len(set(d['class_name'] for d in detections))
                        st.metric("Unique Classes", unique_classes)
                    
                    # Download button
                    st.markdown("---")
                    
                    # Convert annotated image to bytes
                    import io
                    buf = io.BytesIO()
                    Image.fromarray(annotated_img).save(buf, format='PNG')
                    byte_im = buf.getvalue()
                    
                    st.download_button(
                        label="📥 Download Result",
                        data=byte_im,
                        file_name="detection_result.png",
                        mime="image/png"
                    )
                
                else:
                    st.warning("No objects detected. Try lowering the confidence threshold.")
                
            except Exception as e:
                st.error(f"❌ Error during detection: {str(e)}")
    
    else:
        # Show sample instructions when no image uploaded
        st.info("👆 Please upload an image to start detection")
        
        # Show example
        st.markdown("---")
        st.subheader("💡 Try it out!")
        st.markdown("""
        Upload an image containing:
        - **People** (person)
        - **Vehicles** (car, bicycle, motorcycle, bus, truck)
        - **Animals** (dog, cat, bird, horse, cow, elephant)
        - **Indoor objects** (chair, couch, bed, table, bottle, cup)
        - And more...
        """)

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == "__main__":
    main()