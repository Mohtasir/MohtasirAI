import base64
import os
import time
from datetime import datetime
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from database import (
    init_db,
    log_detection,
    update_detection_summary,
    save_qr_pass,
    verify_and_log_qr,
    get_detections_df,
    get_qr_passes_df,
)
from vision_module import load_face_cascade, process_frame, save_snapshot
from qr_module import ERROR_LEVELS, build_qr_payload, generate_styled_qr
from ai_module import PERSONAS, create_chat_session, analyze_image_with_ai

# Initialize DB & Page
init_db()
st.set_page_config(page_title="MohtasirAI Suite", page_icon="🛡️", layout="wide")

ALERT_AUDIO_PATH = "assets/alert.mp3"


def trigger_audio_alert(audio_path: str, placeholder):
    if not os.path.exists(audio_path):
        return
    with open(audio_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = os.path.splitext(audio_path)[1].lower().replace(".", "")
    mime = "audio/wav" if ext == "wav" else "audio/mpeg"
    placeholder.markdown(
        f"""
        <audio autoplay style="display:none;">
            <source src="data:{mime};base64,{b64}" type="{mime}">
        </audio>
        <!-- play-{time.time()} -->
        """,
        unsafe_allow_html=True,
    )


# Sidebar Navigation
st.sidebar.title("🛡️ MohtasirAI")
st.sidebar.caption("Security Vision • QR Access • Multimodal AI")
page = st.sidebar.radio(
    "Module Select Koro:",
    [
        "🎥 Live Security Monitor",
        "🔳 QR Studio & Verifier",
        "🤖 MohtasirAI Multimodal Chat",
        "📊 Analytics & Logs",
    ],
)

# ==========================================
# MODULE 1: LIVE SECURITY & FACE MONITOR
# ==========================================
if page == "🎥 Live Security Monitor":
    st.title("🎥 MohtasirAI — Live Face Detection & Security Monitor")

    col_ctrl, col_feed = st.columns([1, 2.4])
    with col_ctrl:
        st.subheader("⚙️ Controls")
        run_cam = st.toggle("Start Live Camera", value=False)
        blur_faces = st.checkbox("Privacy Mode (Blur Faces)", value=False)
        enable_qr = st.checkbox("Live QR Pass Scanner", value=True)
        enable_sound = st.checkbox("Play Sound Alert on Detection", value=True)
        auto_save = st.checkbox("Auto-Save Snapshots to DB", value=True)

        filter_mode = st.selectbox("Camera Filter", ["Normal", "Grayscale", "Night Vision", "Edge Detect"])
        cooldown_sec = st.slider("Alert / Capture Cooldown (sec)", 2, 15, 5)
        scale_factor = st.slider("Detection Scale Factor", 1.1, 1.5, 1.25, 0.05)
        min_neighbors = st.slider("Min Neighbors (Accuracy)", 3, 10, 5)

        if not os.path.exists(ALERT_AUDIO_PATH):
            st.info(f"Sound alert pete audio file `{ALERT_AUDIO_PATH}` folder-e rakho.")

    with col_feed:
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        audio_placeholder = st.empty()

    if run_cam:
        cascade = load_face_cascade()
        qr_detector = cv2.QRCodeDetector()
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Webcam open kora jacche na! Onno kono app camera use korche kina check koro.")
        else:
            last_alert_time = 0.0
            last_qr_seen = ""
            try:
                while run_cam:
                    ret, frame = cap.read()
                    if not ret:
                        status_placeholder.error("Failed to grab camera frame.")
                        break

                    annotated, face_count, qr_data = process_frame(
                        frame,
                        cascade,
                        qr_detector,
                        scale_factor=scale_factor,
                        min_neighbors=min_neighbors,
                        blur_faces=blur_faces,
                        filter_mode=filter_mode,
                        enable_qr_scan=enable_qr,
                    )

                    frame_placeholder.image(annotated, channels="BGR", use_container_width=True)

                    now = time.time()
                    if face_count > 0 and (now - last_alert_time) >= cooldown_sec:
                        last_alert_time = now
                        if enable_sound:
                            trigger_audio_alert(ALERT_AUDIO_PATH, audio_placeholder)
                        if auto_save:
                            snap_path = save_snapshot(annotated)
                            det_id = log_detection(face_count, snap_path)
                            st.session_state["last_snapshot"] = (det_id, snap_path)
                            status_placeholder.warning(
                                f"🚨 Alert: {face_count} face(s) detected & saved (`{snap_path}`)"
                            )
                        else:
                            status_placeholder.warning(f"🚨 Alert: {face_count} face(s) detected!")

                    if qr_data and qr_data != last_qr_seen:
                        last_qr_seen = qr_data
                        res = verify_and_log_qr(qr_data)
                        if res["verified"]:
                            status_placeholder.success(
                                f"✅ Verified Pass: **{res['label']}** ({res['pass_type']}) — Check-in #{res['scan_count']}"
                            )
                        else:
                            status_placeholder.info(f"🔎 Unregistered QR Detected: `{qr_data}`")

                    time.sleep(0.03)
            finally:
                cap.release()
    else:
        frame_placeholder.info("Webcam chalu korte bamer **Start Live Camera** toggle-ta ON koro.")

    # One-click AI analysis of latest snapshot
    if "last_snapshot" in st.session_state:
        det_id, snap_path = st.session_state["last_snapshot"]
        st.divider()
        st.subheader("🧠 Latest Snapshot — Instant AI Vision Check")
        c1, c2 = st.columns([1, 2])
        with c1:
            if os.path.exists(snap_path):
                st.image(snap_path, caption=f"Detection #{det_id}", use_container_width=True)
        with c2:
            if st.button("Analyze Latest Snapshot with MohtasirAI"):
                with st.spinner("MohtasirAI image analyze korche..."):
                    summary = analyze_image_with_ai(
                        snap_path,
                        "Describe this security camera snapshot briefly: number of people, setting, and anything notable.",
                    )
                    update_detection_summary(det_id, summary)
                    st.markdown(summary)

# ==========================================
# MODULE 2: QR STUDIO & VERIFIER
# ==========================================
elif page == "🔳 QR Studio & Verifier":
    st.title("🔳 MohtasirAI — Smart QR Code Studio & Access Verifier")
    tab_gen, tab_scan = st.tabs(["🎨 Generate QR / Visitor Pass", "📷 Scan & Verify QR Image"])

    with tab_gen:
        col1, col2 = st.columns([1.2, 1])
        with col1:
            qr_type = st.selectbox("QR Type", ["Visitor Pass", "URL / Text", "Wi-Fi"])
            fields = {}
            label = ""

            if qr_type == "URL / Text":
                fields["content"] = st.text_input("URL or Text", placeholder="https://example.com")
                label = st.text_input("Label (for history)", value="Custom URL")
            elif qr_type == "Wi-Fi":
                fields["ssid"] = st.text_input("Wi-Fi Name (SSID)")
                fields["password"] = st.text_input("Password", type="password")
                fields["security"] = st.selectbox("Security", ["WPA", "WEP", "nopass"])
                label = f"WiFi: {fields['ssid']}"
            elif qr_type == "Visitor Pass":
                fields["name"] = st.text_input("Visitor Name", placeholder="Rahim Ahmed")
                fields["pass_id"] = st.text_input(
                    "Pass ID", value=f"VP-{datetime.now().strftime('%H%M%S')}"
                )
                fields["purpose"] = st.text_input("Purpose", placeholder="Office Meeting")
                label = f"{fields['name']} ({fields['pass_id']})"

            c_col1, c_col2 = st.columns(2)
            with c_col1:
                fill_color = st.color_picker("QR Color", "#111827")
                box_size = st.slider("Size", 6, 16, 10)
            with c_col2:
                back_color = st.color_picker("Background Color", "#FFFFFF")
                err_level = st.selectbox("Error Correction", list(ERROR_LEVELS.keys()), index=3)

            logo_file = st.file_uploader("Optional Center Logo (PNG/JPG)", type=["png", "jpg", "jpeg"])
            gen_btn = st.button("✨ Generate QR Code", type="primary")

        with col2:
            if gen_btn:
                payload = build_qr_payload(qr_type, fields)
                if not payload or payload.endswith("||"):
                    st.error("Required field-gulo fill koro!")
                else:
                    qr_img, png_bytes = generate_styled_qr(
                        payload, fill_color, back_color, box_size, err_level, logo_file
                    )
                    save_qr_pass(label or qr_type, qr_type, payload)
                    st.image(qr_img, caption=f"Payload: {payload}", use_container_width=True)
                    st.download_button(
                        "⬇️ Download QR PNG",
                        data=png_bytes,
                        file_name=f"mohtasir_qr_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png",
                    )
                    st.success("QR Code generated & Database-e register kora hoyeche!")

    with tab_scan:
        uploaded_qr = st.file_uploader("QR Code Image Upload Koro", type=["png", "jpg", "jpeg"])
        if uploaded_qr:
            file_bytes = np.asarray(bytearray(uploaded_qr.read()), dtype=np.uint8)
            img_cv = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            detector = cv2.QRCodeDetector()
            data, _, _ = detector.detectAndDecode(img_cv)

            st.image(img_cv, channels="BGR", width=260)
            if data:
                st.code(data)
                res = verify_and_log_qr(data)
                if res["verified"]:
                    st.success(
                        f"✅ Valid Registered Pass: **{res['label']}** ({res['pass_type']}) | Total Scans: {res['scan_count']}"
                    )
                else:
                    st.warning("⚠️ Valid QR Code, kintu eta local database-e registered pass na.")
            else:
                st.error("Ei image-e kono QR code detect kora jayni.")

# ==========================================
# MODULE 3: MOHTASIR AI MULTIMODAL ASSISTANT
# ==========================================
elif page == "🤖 MohtasirAI Multimodal Chat":
    st.title("🤖 MohtasirAI Multimodal Assistant")

    col_p, col_r = st.columns([2, 1])
    with col_p:
        selected_persona = st.selectbox("AI Persona", list(PERSONAS.keys()))
    with col_r:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear Chat"):
            st.session_state.pop("mohtasir_chat", None)
            st.session_state["chat_messages"] = []
            st.rerun()

    if (
        "mohtasir_chat" not in st.session_state
        or st.session_state.get("active_persona") != selected_persona
    ):
        st.session_state["active_persona"] = selected_persona
        st.session_state["mohtasir_chat"] = create_chat_session(selected_persona)
        st.session_state["chat_messages"] = []

    if st.session_state["mohtasir_chat"] is None:
        st.warning("⚠️ `.env` file-e valid `GOOGLE_API_KEY` add kore app restart koro.")
    else:
        # Optional image upload for multimodal Q&A
        attached_img = st.file_uploader(
            "Optional: Image attach kore question koro (Vision Mode)",
            type=["png", "jpg", "jpeg"],
        )

        # Render chat history
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input("Ask MohtasirAI anything...")
        if user_prompt:
            st.session_state["chat_messages"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if attached_img is not None:
                        pil_img = Image.open(attached_img)
                        reply = analyze_image_with_ai(pil_img, user_prompt)
                    else:
                        response = st.session_state["mohtasir_chat"].send_message(user_prompt)
                        reply = response.text
                    st.markdown(reply)

            st.session_state["chat_messages"].append({"role": "assistant", "content": reply})

        # Export chat history
        if st.session_state["chat_messages"]:
            md_export = "\n\n".join(
                f"### {m['role'].upper()}\n{m['content']}" for m in st.session_state["chat_messages"]
            )
            st.download_button(
                "💾 Export Chat (.md)",
                data=md_export,
                file_name="mohtasir_ai_chat.md",
                mime="text/markdown",
            )

# ==========================================
# MODULE 4: ANALYTICS & LOGS DASHBOARD
# ==========================================
elif page == "📊 Analytics & Logs":
    st.title("📊 MohtasirAI — Security Analytics & Activity Logs")

    det_df = get_detections_df()
    qr_df = get_qr_passes_df()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Detection Events", len(det_df))
    m2.metric("Total Faces Spotted", int(det_df["face_count"].sum()) if not det_df.empty else 0)
    m3.metric("Registered QR Passes", len(qr_df))
    m4.metric("Total QR Check-ins", int(qr_df["scan_count"].sum()) if not qr_df.empty else 0)

    st.divider()
    tab_det, tab_qr, tab_gal = st.tabs(["🚨 Detection Logs", "🔳 QR Pass Registry", "🖼️ Snapshot Gallery"])

    with tab_det:
        if det_df.empty:
            st.info("Ekhono kono face detection log nei.")
        else:
            chart_df = det_df.copy()
            chart_df["timestamp"] = chart_df["timestamp"].str.slice(0, 16)
            st.bar_chart(chart_df.groupby("timestamp")["face_count"].sum())
            st.dataframe(det_df, use_container_width=True)
            st.download_button(
                "⬇️ Export Detections CSV",
                data=det_df.to_csv(index=False).encode("utf-8"),
                file_name="mohtasir_detection_logs.csv",
                mime="text/csv",
            )

    with tab_qr:
        if qr_df.empty:
            st.info("Ekhono kono QR pass generate kora hoyni.")
        else:
            st.dataframe(qr_df, use_container_width=True)
            st.download_button(
                "⬇️ Export QR Passes CSV",
                data=qr_df.to_csv(index=False).encode("utf-8"),
                file_name="mohtasir_qr_passes.csv",
                mime="text/csv",
            )

    with tab_gal:
        snaps = det_df[det_df["image_path"].notna() & (det_df["image_path"] != "")].head(12)
        if snaps.empty:
            st.info("Kono saved snapshot nei.")
        else:
            cols = st.columns(3)
            for idx, (_, row) in enumerate(snaps.iterrows()):
                if os.path.exists(row["image_path"]):
                    with cols[idx % 3]:
                        st.image(
                            row["image_path"],
                            caption=f"{row['timestamp']} | Faces: {row['face_count']}",
                            use_container_width=True,
                        )
                        if row["ai_summary"]:
                            with st.expander("AI Summary"):
                                st.write(row["ai_summary"])
