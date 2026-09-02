from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

try:
    from google import genai
except Exception:  # pragma: no cover
    genai = None


def _resolve_credentials(api_key: Optional[str] = None, model: Optional[str] = None) -> tuple:
    key = api_key or os.getenv("GEMINI_API_KEY")
    mdl = model or os.getenv("GEMINI_MODEL")
    if not key:
        try:
            from config import load_config

            cfg = load_config(".env")
            key = key or cfg.get("GEMINI_API_KEY")
            mdl = mdl or cfg.get("GEMINI_MODEL")
        except Exception:
            pass
    return key or "", mdl or "gemma-4-31b-it"


def analyze_market_with_gemini(
    signals: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    key, mdl = _resolve_credentials(api_key, model)
    if not key or genai is None:
        return ""

    try:
        client = genai.Client(api_key=key)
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
        ).format(signals=signals)
        response = client.models.generate_content(model=mdl, contents=prompt)
        return getattr(response, "text", str(response))
    except Exception:
        return ""
