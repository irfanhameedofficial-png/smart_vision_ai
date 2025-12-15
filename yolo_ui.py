"""
Simple YOLO Object Detection UI
================================
Clean, minimal interface for image detection only

Usage:
    streamlit run yolo_ui.py
"""

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model path
MODEL_PATH = r"C:\Users\hameedbf\Documents\Python\smart_vision_ai\saved_models\best.pt"

# Exact class names from your YAML (in order)
CLASS_NAMES = [
    'airplane', 'bed', 'bench', 'bicycle', 'bird', 'bottle', 'bowl', 'bus',
    'cake', 'car', 'cat', 'chair', 'couch', 'cow', 'cup', 'dog', 'elephant',
    'horse', 'motorcycle', 'person', 'pizza', 'potted plant', 'stop sign',
    'traffic light', 'truck'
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
# LOAD MODEL
# ============================================================================

@st.cache_resource
def load_model():
    """Load YOLO model (cached)"""
    try:
        model = YOLO(MODEL_PATH)
        return model, None
    except Exception as e:
        return None, str(e)

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def detect_objects(model, image, conf_threshold):
    """Run detection on image"""
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Run prediction
    results = model.predict(
        img_array,
        conf=conf_threshold,
        verbose=False
    )[0]
    
    # Get annotated image
    annotated_img = results.plot()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    # Extract detections
    detections = []
    for box in results.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()
        
        detections.append({
            'class_id': class_id,
            'class_name': CLASS_NAMES[class_id],
            'confidence': confidence,
            'bbox': bbox
        })
    
    return annotated_img, detections

# ============================================================================
# MAIN UI
# ============================================================================

def main():
    
    # Title
    st.title("🎯 YOLO Object Detection")
    st.markdown("### Upload an image to detect objects")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Confidence slider
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Lower = more detections, Higher = fewer but confident"
        )
        
        st.markdown("---")
        
        # Model info
        st.subheader("📊 Model Info")
        st.info(f"**Model:** {Path(MODEL_PATH).name}")
        st.info(f"**Classes:** {len(CLASS_NAMES)}")
        
        st.markdown("---")
        
        # Show classes
        with st.expander("📋 Detectable Objects"):
            for idx, name in enumerate(CLASS_NAMES):
                st.text(f"{idx}: {name}")
    
    # Load model
    model, error = load_model()
    
    if error:
        st.error(f"❌ Error loading model: {error}")
        st.info(f"Please check model path: {MODEL_PATH}")
        return
    
    st.success("✅ Model loaded successfully!")
    st.markdown("---")
    
    # File uploader
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=['jpg', 'jpeg', 'png'],
            help="Supported: JPG, JPEG, PNG"
        )
    
    # Process uploaded image
    if uploaded_file is not None:
        
        # Load image
        image = Image.open(uploaded_file).convert('RGB')
        
        # Display original
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
            st.caption(f"Size: {image.size[0]} × {image.size[1]} pixels")
        
        # Run detection
        with st.spinner("🔍 Detecting objects..."):
            try:
                annotated_img, detections = detect_objects(model, image, conf_threshold)
                
                # Display result
                with col2:
                    st.subheader("🎯 Detection Results")
                    st.image(annotated_img, caption="Detected Objects", use_container_width=True)
                    st.caption(f"Found: {len(detections)} object(s)")
                
                # Show statistics
                if detections:
                    st.markdown("---")
                    st.subheader("📊 Detection Summary")
                    
                    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                    
                    with col_s1:
                        st.metric("Total Objects", len(detections))
                    
                    with col_s2:
                        avg_conf = sum(d['confidence'] for d in detections) / len(detections)
                        st.metric("Avg Confidence", f"{avg_conf:.1%}")
                    
                    with col_s3:
                        unique_classes = len(set(d['class_name'] for d in detections))
                        st.metric("Unique Classes", unique_classes)
                    
                    with col_s4:
                        max_conf = max(d['confidence'] for d in detections)
                        st.metric("Best Detection", f"{max_conf:.1%}")
                    
                    # Detailed detections
                    st.markdown("---")
                    st.subheader("🎯 Detailed Detections")
                    
                    # Create a table
                    for idx, det in enumerate(detections):
                        with st.expander(
                            f"#{idx+1}: {det['class_name']} - {det['confidence']:.1%} confidence",
                            expanded=(idx < 3)  # Expand first 3
                        ):
                            col_a, col_b = st.columns(2)
                            
                            with col_a:
                                st.markdown("**Object Information**")
                                st.write(f"🏷️ Class: **{det['class_name']}**")
                                st.write(f"🎯 Class ID: {det['class_id']}")
                                st.write(f"📊 Confidence: **{det['confidence']:.2%}**")
                            
                            with col_b:
                                bbox = det['bbox']
                                st.markdown("**Bounding Box**")
                                st.write(f"📍 Position: ({bbox[0]:.0f}, {bbox[1]:.0f})")
                                st.write(f"📏 Width: {bbox[2]-bbox[0]:.0f} px")
                                st.write(f"📏 Height: {bbox[3]-bbox[1]:.0f} px")
                    
                    # Download button
                    st.markdown("---")
                    
                    import io
                    buf = io.BytesIO()
                    Image.fromarray(annotated_img).save(buf, format='PNG')
                    
                    st.download_button(
                        label="📥 Download Annotated Image",
                        data=buf.getvalue(),
                        file_name="detection_result.png",
                        mime="image/png",
                        use_container_width=True
                    )
                
                else:
                    st.warning("⚠️ No objects detected. Try lowering the confidence threshold.")
                
            except Exception as e:
                st.error(f"❌ Detection failed: {str(e)}")
    
    else:
        # Instructions when no image uploaded
        st.info("👆 Upload an image to start detecting objects")
        
        st.markdown("---")
        st.subheader("💡 Tips")
        
        col_t1, col_t2, col_t3 = st.columns(3)
        
        with col_t1:
            st.markdown("**🎯 Best Results**")
            st.markdown("""
            - Good lighting
            - Clear images
            - Objects not too small
            - High resolution
            """)
        
        with col_t2:
            st.markdown("**🔧 Confidence**")
            st.markdown("""
            - 0.3-0.4: More detections
            - 0.5: Balanced (default)
            - 0.6-0.7: Confident only
            - 0.8+: Very confident
            """)
        
        with col_t3:
            st.markdown("**📦 Detectable**")
            st.markdown("""
            - People & Animals
            - Vehicles
            - Furniture
            - Common objects
            - 25 classes total
            """)

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    main()