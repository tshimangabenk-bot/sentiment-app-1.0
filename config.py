"""
Configuration for the Customer Review Sentiment Analysis System.

Set ANALYSIS_MODE to choose the sentiment engine:
  - "vader"  : fast, free, offline rule-based sentiment (no API key needed)
  - "claude" : uses the Anthropic Claude API for nuanced sentiment + summaries
               (requires ANTHROPIC_API_KEY environment variable)
"""

import os

# --- General settings ---
INPUT_CSV = "data/sample_reviews.csv"
OUTPUT_DIR = "output"

# --- Sentiment engine ---
# Options: "vader" or "claude"
ANALYSIS_MODE = os.environ.get("SENTIMENT_MODE", "vader")

# --- Claude API settings (only used if ANALYSIS_MODE == "claude") ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-sonnet-4-6"

# --- Sentiment score thresholds (VADER compound score: -1 to 1) ---
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05
