import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="AI Crowd Counting", page_icon="👥", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(145deg,#f8f9ff,#f1f7ff 55%,#fff7fb);}
h1,h2,h3 {color:#29265f;}
[data-testid="stMetric"] {background:#fff;padding:16px;border-radius:15px;border:1px solid #e2e7f5;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

st.sidebar.title("CROWD ANALYTICS")
capacity = st.sidebar.number_input("Venue capacity", min_value=1, value=200)
alert_threshold = st.sidebar.slider("Overcrowding alert threshold (%)", 50, 100, 80, 5)
confidence_threshold = st.sidebar.slider("Detection confidence", 0.05, 0.5, 0.1, 0.05)
image_size = st.sidebar.select_slider("Inference image size", options=[640, 960, 1280, 1600], value=1280)
iou_threshold = st.sidebar.slider("NMS IoU threshold", 0.3, 0.9, 0.7, 0.05)

st.title("👥 AI Crowd Counting")
st.caption("People detection, crowd occupancy and video-based crowd tracking.")

tab_image, tab_video = st.tabs(["📷 Image Analysis", "🎥 Video Analysis"])

def show_occupancy(count, capacity_value, threshold):
    occupancy = count / capacity_value * 100
    c1, c2 = st.columns(2)
    c1.metric("Estimated people", int(count))
    c2.metric("Venue occupancy", f"{occupancy:.1f}%")
    st.progress(min(occupancy / 100, 1.0))
    if occupancy >= threshold:
        st.error(f"🚨 OVERCROWDING ALERT — estimated occupancy is {occupancy:.1f}%.")
    elif occupancy >= threshold * 0.75:
        st.warning(f"Crowd approaching alert level: {occupancy:.1f}%.")
    else:
        st.success("LOW CROWD — below the warning level.")
    return occupancy

with tab_image:
    st.subheader("Upload a crowd photograph")
    image_file = st.file_uploader("Choose JPG, JPEG or PNG", type=["jpg", "jpeg", "png"], key="image_upload")
    if image_file:
        image = Image.open(image_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("ANALYZE IMAGE", type="primary"):
            with st.spinner("Detecting people..."):
                model = load_model()
                result = model.predict(
                    source=np.array(image), classes=[0], conf=confidence_threshold,
                    imgsz=image_size, iou=iou_threshold, max_det=1000, verbose=False
                )[0]
                count = len(result.boxes)
                annotated = result.plot()[:, :, ::-1]
                confidence = result.boxes.conf.cpu().numpy() if count else np.array([])
                st.session_state["image_result"] = {
                    "count": count, "annotated": annotated, "confidence": confidence
                }
        if "image_result" in st.session_state:
            data = st.session_state["image_result"]
            show_occupancy(data["count"], capacity, alert_threshold)
            avg_conf = float(np.mean(data["confidence"])) * 100 if data["count"] else 0
            st.metric("Average detection confidence", f"{avg_conf:.1f}%")
            st.image(data["annotated"], caption="YOLO person detections", use_container_width=True)

with tab_video:
    st.subheader("Upload a crowd video")
    st.info("For reliable processing on the free Streamlit Cloud tier, start with a short video (up to 2 minutes).")
    video_file = st.file_uploader("Choose MP4, MOV or AVI", type=["mp4", "mov", "avi"], key="video_upload")
    frame_step = st.slider("Analyze every Nth frame", min_value=1, max_value=10, value=2,
                           help="A larger interval is faster but may miss brief appearances.")
    if video_file and st.button("ANALYZE VIDEO", type="primary"):
        input_path = None
        output_path = None
        cap = None
        writer = None
        try:
            suffix = Path(video_file.name).suffix.lower() or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                f.write(video_file.getbuffer())
                input_path = f.name

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not open this video. Please try an MP4 file.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if fps and fps > 0 else 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if total_frames > 0 else 0

            if duration > 120:
                st.error("This video is longer than 2 minutes. Please upload a shorter clip.")
                st.stop()
            if width <= 0 or height <= 0:
                st.error("The video dimensions could not be read.")
                st.stop()

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
                output_path = f.name

            output_fps = max(fps / frame_step, 1.0)
            writer = cv2.VideoWriter(
                output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                output_fps, (width, height)
            )
            if not writer.isOpened():
                st.error("The video encoder could not start. Try converting the clip to MP4.")
                st.stop()

            model = load_model()
            progress = st.progress(0)
            status = st.empty()
            frame_counts = []
            unique_track_ids = set()
            frame_number = 0
            sampled_number = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_number % frame_step == 0:
                    result = model.track(
                        source=frame, persist=True, tracker="bytetrack.yaml",
                        classes=[0], conf=confidence_threshold, imgsz=image_size,
                        iou=iou_threshold, max_det=1000, verbose=False
                    )[0]

                    count = len(result.boxes)
                    frame_counts.append({
                        "Sampled frame": sampled_number + 1,
                        "Video time (seconds)": round(frame_number / fps, 2),
                        "People detected": count
                    })
                    if result.boxes.id is not None:
                        ids = result.boxes.id.int().cpu().tolist()
                        unique_track_ids.update(ids)

                    annotated = result.plot()
                    writer.write(annotated)
                    sampled_number += 1

                frame_number += 1
                if total_frames > 0:
                    progress.progress(min(frame_number / total_frames, 1.0))
                if frame_number % max(int(fps), 1) == 0:
                    status.write(f"Processed {frame_number:,} of {total_frames:,} frames...")

            cap.release()
            cap = None
            writer.release()
            writer = None
            progress.progress(1.0)
            status.success("Video analysis completed.")

            if not frame_counts:
                st.warning("No frames could be analyzed.")
            else:
                stats = pd.DataFrame(frame_counts)
                peak = int(stats["People detected"].max())
                average = float(stats["People detected"].mean())
                last_count = int(stats["People detected"].iloc[-1])
                st.markdown("### Video crowd results")
                show_occupancy(peak, capacity, alert_threshold)
                m1, m2, m3 = st.columns(3)
                m1.metric("Peak people in a frame", peak)
                m2.metric("Average people per sampled frame", f"{average:.1f}")
                m3.metric("Approx. unique tracked IDs", len(unique_track_ids))
                st.caption("Unique tracked IDs are an estimate, not a guaranteed count of distinct people. Tracking can lose or reassign IDs when people are occluded or leave the frame.")
                st.markdown("### Crowd count over time")
                chart_data = stats.set_index("Video time (seconds)")["People detected"]
                st.line_chart(chart_data)
                st.markdown("### Frame-by-frame results")
                st.dataframe(stats, use_container_width=True)
                st.download_button(
                    "Download crowd statistics (CSV)",
                    data=stats.to_csv(index=False).encode("utf-8"),
                    file_name="crowd_video_analysis.csv",
                    mime="text/csv"
                )
                with open(output_path, "rb") as processed:
                    st.video(processed.read())
                st.download_button(
                    "Download annotated video",
                    data=Path(output_path).read_bytes(),
                    file_name="crowd_analysis_annotated.mp4",
                    mime="video/mp4"
                )
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            for path in (input_path, output_path):
                if path and Path(path).exists():
                    Path(path).unlink(missing_ok=True)

st.markdown("---")
st.caption("AI CROWD MONITORING | YOLOv8 | ByteTrack | OpenCV | Streamlit")
