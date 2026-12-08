import time
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Configure page layout and title
st.set_page_config(page_title="Weld Defect Detection Comparison", layout="wide")
st.title("Weld Defect Detection Comparison: YOLOv8n vs YOLOv11 vs YOLOv26")


# Load and cache all three trained models once per session
@st.cache_resource
def load_models():
    return {
        "YOLOv8n": YOLO("models/yolov8n_best.pt"),
        "YOLOv11": YOLO("models/yolo11_best.pt"),
        "YOLOv26": YOLO("models/yolo26_best.pt"),
    }


models = load_models()

# Sidebar controls for shared inference thresholds
st.sidebar.header("Inference Settings")
conf_thres = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
iou_thres = st.sidebar.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05)

# Upload an external weld image for evaluation
uploaded_file = st.file_uploader("Upload a weld inspection image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded image to RGB format
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Input Image", width=400)
    st.divider()

    # Create three side-by-side columns for model comparison
    cols = st.columns(3)
    summary_data = []

    for col, (name, model) in zip(cols, models.items()):
        with col:
            st.subheader(name)

            # Run inference and measure execution time in milliseconds
            start_time = time.perf_counter()
            results = model.predict(image, conf=conf_thres, iou=iou_thres, verbose=False)[0]
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Convert plotted BGR image to RGB for Streamlit display
            annotated_img = results.plot()[:, :, ::-1]
            st.image(annotated_img, use_container_width=True)

            # Count detected bounding boxes per class
            cls_ids = results.boxes.cls.cpu().numpy().astype(int) if len(results.boxes) > 0 else []
            counts = {}
            for cid in cls_ids:
                cname = model.names[cid]
                counts[cname] = counts.get(cname, 0) + 1

            # Display inference speed and per-class detection counts
            st.caption(f"Inference Time: **{elapsed_ms:.1f} ms** | Total Detections: **{len(cls_ids)}**")
            if counts:
                for k, v in counts.items():
                    st.write(f"- **{k}**: {v}")
            else:
                st.write("No defects detected.")

            # Append metrics to summary table
            summary_data.append({
                "Model": name,
                "Inference Time (ms)": round(elapsed_ms, 1),
                "Total Boxes": len(cls_ids),
                "Breakdown": ", ".join([f"{k}: {v}" for k, v in counts.items()]) if counts else "None",
            })

    # Render summary comparison table below the three columns
    st.divider()
    st.subheader("Comparison Summary")
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)