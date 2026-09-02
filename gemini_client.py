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
            """
You are a Lead Quantitative Trading Analyst specializing in price action and technical market microstructure.

### TASK
Analyze the provided candlestick signals and synthesize them into a single, high-conviction market directive.

### ANALYSIS PROTOCOL
1. **Confluence Evaluation**: Weigh signal overlap, timeframe agreement, and pattern reliability.
2. **Directional Consensus**: Determine the net bias (Bullish, Bearish, or Neutral/Sideways).
3. **Confidence Scoring**: Assign a confidence score from 0% to 100% based on pattern strength and signal alignment.

### INPUT DATA
Signals: {signals}

### OUTPUT FORMAT
Provide your output strictly in the following structure without any introductory fluff:

**Directional Bias**: [Bullish | Bearish | Neutral]
**Confidence Score**: [0–100]%
**Executive Summary**: [Exactly ONE concise sentence (max 25 words) stating the predicted directional move, primary pattern driver, and key invalidation level or price trigger.]
"""
        )
        model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        response = client.models.generate_content(model=model, contents=prompt)
        return getattr(response, "text", str(response))
    except Exception:
        return ""
