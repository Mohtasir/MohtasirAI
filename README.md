# MohtasirAI: Smart Security, QR Access & Multimodal AI Hub

A modular Python & Streamlit project combining real-time Face Detection with Audio Alerts, a Styled QR Studio & Access Verifier, Multimodal AI Chat, and an SQLite Analytics Dashboard.

## Folder Structure
- `app.py` — Main Streamlit application (4 integrated modules)
- `vision_module.py` — Webcam face detection, HUD bounding boxes, privacy blur, filters & live QR scanner
- `qr_module.py` — Custom colored QR generator with optional logo, Wi-Fi QR & Visitor Pass builder
- `ai_module.py` — MohtasirAI chat & image analysis (with AI personas)
- `database.py` — SQLite logging for face detections and QR visitor passes (`mohtasir_ai.db`)
- `haarcascade_frontalface_default.xml` — OpenCV Haar Cascade face detection model
- `assets/alert.mp3` — Audio alert played on face detection
- `captures/` — Auto-saved security snapshots

## Quick Start
1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Make sure `.env` contains your valid `GOOGLE_API_KEY`.
3. Launch the app:
   ```bash
   python -m streamlit run app.py
   ```
