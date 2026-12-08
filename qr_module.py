import io
import qrcode
from PIL import Image

ERROR_LEVELS = {
    "Low (7%)": qrcode.constants.ERROR_CORRECT_L,
    "Medium (15%)": qrcode.constants.ERROR_CORRECT_M,
    "Quartile (25%)": qrcode.constants.ERROR_CORRECT_Q,
    "High (30% - Best for Logo)": qrcode.constants.ERROR_CORRECT_H,
}


def build_qr_payload(qr_type: str, fields: dict) -> str:
    if qr_type == "URL / Text":
        return fields.get("content", "").strip()
    elif qr_type == "Wi-Fi":
        ssid = fields.get("ssid", "").strip()
        password = fields.get("password", "").strip()
        security = fields.get("security", "WPA")
        return f"WIFI:T:{security};S:{ssid};P:{password};;"
    elif qr_type == "Visitor Pass":
        name = fields.get("name", "").strip()
        pass_id = fields.get("pass_id", "").strip()
        purpose = fields.get("purpose", "").strip()
        return f"MOHTASIRPASS|{pass_id}|{name}|{purpose}"
    return ""


def generate_styled_qr(
    payload: str,
    fill_color: str = "#000000",
    back_color: str = "#FFFFFF",
    box_size: int = 10,
    error_label: str = "High (30% - Best for Logo)",
    logo_file=None,
):
    qr = qrcode.QRCode(
        version=None,
        error_correction=ERROR_LEVELS.get(error_label, qrcode.constants.ERROR_CORRECT_H),
        box_size=box_size,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)

    img = qr.make_image(fill_color=fill_color, back_color=back_color).convert("RGBA")

    if logo_file is not None:
        logo = Image.open(logo_file).convert("RGBA")
        qr_w, qr_h = img.size
        logo_size = int(qr_w * 0.22)
        logo.thumbnail((logo_size, logo_size), Image.Resampling.LANCZOS)
        pos = ((qr_w - logo.size[0]) // 2, (qr_h - logo.size[1]) // 2)
        img.paste(logo, pos, mask=logo)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return img, buf.getvalue()
