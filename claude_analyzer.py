"""
Sentiment analyzer powered by the Anthropic Claude API.
Provides nuanced sentiment classification, a confidence score,
key themes, and a one-line summary per review.

Requires the ANTHROPIC_API_KEY environment variable to be set, and
the `anthropic` python package (pip install anthropic --break-system-packages).
"""

import json
import time
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

try:
    import anthropic
except ImportError:
    anthropic = None

_SYSTEM_PROMPT = """You are a customer review sentiment analysis engine.
For each review you receive, respond with ONLY a JSON object (no markdown, no
preamble) with these exact keys:
  "label": one of "Positive", "Negative", "Neutral"
  "score": a float from -1.0 (very negative) to 1.0 (very positive)
  "themes": a short list of 1-3 topic keywords (e.g. ["battery life", "customer service"])
  "summary": a single short sentence summarizing the review's main point
"""


def _get_client():
    if anthropic is None:
        raise RuntimeError(
            "The 'anthropic' package is not installed. "
            "Run: pip install anthropic --break-system-packages"
        )
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def analyze_review(text: str, client=None) -> dict:
    """
    Analyze a single review using the Claude API.

    Returns:
        dict with keys: label, score, themes, summary
    """
    client = client or _get_client()

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=300,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Review: {text}"}],
    )

    raw_text = "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()

    # Strip potential markdown code fences
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError:
        result = {
            "label": "Neutral",
            "score": 0.0,
            "themes": [],
            "summary": "Could not parse model output.",
        }

    result.setdefault("label", "Neutral")
    result.setdefault("score", 0.0)
    result.setdefault("themes", [])
    result.setdefault("summary", "")
    return result


def analyze_batch(texts: list, delay: float = 0.2) -> list:
    """
    Analyze a list of review texts via the Claude API.
    `delay` adds a small pause between calls to be gentle on rate limits.
    """
    client = _get_client()
    results = []
    for text in texts:
        results.append(analyze_review(text, client=client))
        time.sleep(delay)
    return results
