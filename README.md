# AI Crowd Counting — Image + Video Analysis

This Streamlit app detects people in crowd photographs and videos using YOLOv8.

## Features
- Image-based person detection and annotated image output.
- Video-based person detection with ByteTrack tracking.
- Crowd count for sampled frames, peak and average count.
- Venue occupancy warning based on the configured capacity.
- Crowd count timeline and CSV export.
- Downloadable annotated MP4 output.

## Run locally (Windows)
1. Install Python 3.10–3.12 if possible.
2. Open Command Prompt in this project folder.
3. Create and activate a virtual environment:

   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

The first run downloads the YOLOv8n model weights automatically.

## Deploy on Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, and `README.md` to your GitHub repository.
2. In Streamlit Community Cloud, create/redeploy the app from that repository.
3. Set the main file path to `app.py`.

## Video guidance
- Supported uploads: MP4, MOV and AVI.
- The app limits videos to 2 minutes to reduce memory and processing issues on free hosting.
- “Analyze every Nth frame” controls speed versus temporal detail.
- Unique tracked IDs are approximate. They are not a guaranteed number of distinct individuals.
- Video output may be less smooth because only sampled frames are written to the annotated result.

## Notes
This is an AI-assisted estimate, not a certified safety or occupancy system. Camera angle, lighting, crowd density, occlusion and video quality affect accuracy. Do not use it as the sole basis for emergency or access-control decisions.
