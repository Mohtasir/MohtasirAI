import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv(override=True)

MODEL_NAME = "gemini-3.5-flash-lite"

PERSONAS = {
    "General AI Assistant": "You are MohtasirAI, a helpful, concise, and intelligent assistant.",
    "Security Analyst": (
        "You are MohtasirAI's expert CCTV and physical security analyst. Analyze camera snapshots, "
        "visitor logs, and security questions clearly and objectively."
    ),
    "Python & Dev Mentor": (
        "You are MohtasirAI's senior Python and Computer Vision mentor. Give practical, clean explanations and code."
    ),
}


def get_api_key():
    load_dotenv(override=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return api_key.strip()


class StatelessChatSession:
    """Stores chat history locally and opens a fresh client per request."""

    def __init__(self, api_key: str, instruction: str):
        self._api_key = api_key
        self._instruction = instruction
        self._history = []

    def send_message(self, message: str):
        self._history.append(
            types.Content(role="user", parts=[types.Part(text=message)])
        )
        client = genai.Client(api_key=self._api_key)
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=self._history,
                config=types.GenerateContentConfig(system_instruction=self._instruction),
            )
            self._history.append(
                types.Content(role="model", parts=[types.Part(text=response.text or "")])
            )
            return response
        except Exception:
            self._history.pop()
            raise
        finally:
            if hasattr(client, "close"):
                client.close()


def create_chat_session(persona_name: str):
    api_key = get_api_key()
    if api_key is None:
        return None
    instruction = PERSONAS.get(persona_name, PERSONAS["General AI Assistant"])
    return StatelessChatSession(api_key, instruction)


def analyze_image_with_ai(image_input, prompt: str) -> str:
    api_key = get_api_key()
    if api_key is None:
        return "⚠️ `GOOGLE_API_KEY` set kora nei. `.env` file-e tomar Gemini API key add koro."

    img = Image.open(image_input) if isinstance(image_input, str) else image_input
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prompt, img],
        )
        return response.text
    finally:
        if hasattr(client, "close"):
            client.close()
