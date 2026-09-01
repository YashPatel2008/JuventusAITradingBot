import os
from typing import Any, Dict, List

try:
    from google import genai
except Exception:  # pragma: no cover
    genai = None


def _is_available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY")) and genai is not None


def analyze_market_with_gemini(signals: List[Dict[str, Any]]) -> str:
    if not _is_available():
        return ""

    try:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        prompt = (
            "You are a trading analyst. Summarize the following candlestick pattern signals and explain the likely direction "
            "with a concise sentence. Focus on quality and confidence.\n\n"
            f"Signals: {signals}"
        )
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        response = client.models.generate_content(model=model, contents=prompt)
        return getattr(response, "text", str(response))
    except Exception:
        return ""
