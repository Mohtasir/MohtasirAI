import os
import urllib.request
from datetime import datetime
import cv2

CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)
CASCADE_FILE = "haarcascade_frontalface_default.xml"
CAPTURES_DIR = "captures"


def load_face_cascade():
    if not os.path.exists(CASCADE_FILE):
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_FILE)
    return cv2.CascadeClassifier(CASCADE_FILE)


def draw_hud_box(frame, x, y, w, h, label="FACE", color=(0, 255, 160)):
    length = max(15, int(min(w, h) * 0.2))
    thickness = 3
    # Top-left
    cv2.line(frame, (x, y), (x + length, y), color, thickness)
    cv2.line(frame, (x, y), (x, y + length), color, thickness)
    # Top-right
    cv2.line(frame, (x + w, y), (x + w - length, y), color, thickness)
    cv2.line(frame, (x + w, y), (x + w, y + length), color, thickness)
    # Bottom-left
    cv2.line(frame, (x, y + h), (x + length, y + h), color, thickness)
    cv2.line(frame, (x, y + h), (x, y + h - length), color, thickness)
    # Bottom-right
    cv2.line(frame, (x + w, y + h), (x + w - length, y + h), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - length), color, thickness)

    cv2.putText(
        frame,
        label,
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


def apply_filter(frame, filter_mode: str):
    if filter_mode == "Grayscale":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif filter_mode == "Night Vision":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_SUMMER)
    elif filter_mode == "Edge Detect":
        edges = cv2.Canny(frame, 80, 180)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return frame


def process_frame(
    frame,
    cascade,
    qr_detector,
    scale_factor: float = 1.25,
    min_neighbors: int = 5,
    blur_faces: bool = False,
    filter_mode: str = "Normal",
    enable_qr_scan: bool = True,
):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)

    display = apply_filter(frame.copy(), filter_mode)

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        if blur_faces:
            roi = display[y : y + h, x : x + w]
            display[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (51, 51), 30)
        draw_hud_box(display, x, y, w, h, label=f"ID #{idx}")

    qr_data = ""
    if enable_qr_scan:
        data, points, _ = qr_detector.detectAndDecode(frame)
        if data:
            qr_data = data
            if points is not None:
                pts = points.astype(int).reshape(-1, 2)
                for i in range(len(pts)):
                    cv2.line(display, tuple(pts[i]), tuple(pts[(i + 1) % len(pts)]), (0, 165, 255), 3)
            cv2.putText(
                display,
                f"QR: {data[:30]}",
                (15, display.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 165, 255),
                2,
            )

    # Top HUD status bar
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.rectangle(display, (0, 0), (display.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(
        display,
        f"MOHTASIR AI LIVE | Faces: {len(faces)} | {timestamp}",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
    )

    return display, len(faces), qr_data


def save_snapshot(frame) -> str:
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(CAPTURES_DIR, filename)
    cv2.imwrite(path, frame)
    return path
