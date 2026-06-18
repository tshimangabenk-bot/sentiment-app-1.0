"""
Customer Review Sentiment Analysis System
===========================================

Reads customer reviews from a CSV, runs sentiment analysis (VADER or
Claude API), and produces:
  - output/analyzed_reviews.csv  (per-review results)
  - output/summary_report.txt    (aggregate stats)
  - output/sentiment_chart.png   (bar chart of sentiment distribution)

Usage:
    python main.py
    SENTIMENT_MODE=claude ANTHROPIC_API_KEY=sk-... python main.py
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import INPUT_CSV, OUTPUT_DIR, ANALYSIS_MODE


def load_reviews(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        sys.exit(f"Input file not found: {path}")
    df = pd.read_csv(path)
    if "review_text" not in df.columns:
        sys.exit("CSV must contain a 'review_text' column.")
    return df


def run_analysis(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    texts = df["review_text"].astype(str).tolist()

    if mode == "claude":
        from claude_analyzer import analyze_batch
        print("Running sentiment analysis using the Claude API...")
        results = analyze_batch(texts)
        df["sentiment"] = [r["label"] for r in results]
        df["score"] = [r["score"] for r in results]
        df["themes"] = [", ".join(r.get("themes", [])) for r in results]
        df["summary"] = [r.get("summary", "") for r in results]
    else:
        from vader_analyzer import analyze_batch
        print("Running sentiment analysis using VADER (offline)...")
        results = analyze_batch(texts)
        df["sentiment"] = [r["label"] for r in results]
        df["score"] = [r["score"] for r in results]
        df["pos"] = [r["pos"] for r in results]
        df["neu"] = [r["neu"] for r in results]
        df["neg"] = [r["neg"] for r in results]

    return df


def build_summary(df: pd.DataFrame) -> str:
    total = len(df)
    counts = df["sentiment"].value_counts()
    avg_score = df["score"].mean()

    lines = []
    lines.append("CUSTOMER REVIEW SENTIMENT ANALYSIS - SUMMARY REPORT")
    lines.append("=" * 52)
    lines.append(f"Total reviews analyzed: {total}")
    lines.append(f"Average sentiment score: {avg_score:.3f}")
    lines.append("")
    lines.append("Sentiment breakdown:")
    for label in ["Positive", "Neutral", "Negative"]:
        count = counts.get(label, 0)
        pct = (count / total * 100) if total else 0
        lines.append(f"  {label:<10}: {count:>3} ({pct:5.1f}%)")
    lines.append("")

    if "product" in df.columns:
        lines.append("Sentiment by product:")
        grouped = df.groupby("product")["sentiment"].value_counts().unstack(fill_value=0)
        for product, row in grouped.iterrows():
            parts = ", ".join(f"{s}: {row.get(s, 0)}" for s in ["Positive", "Neutral", "Negative"])
            lines.append(f"  {product}: {parts}")
        lines.append("")

    lines.append("Most negative reviews:")
    worst = df.nsmallest(3, "score")
    for idx, row in worst.iterrows():
        review_id = row.get("review_id", idx + 1)
        product = row.get("product", "Unknown product")
        snippet = row["review_text"][:80]
        lines.append(f"  #{review_id} ({product}, score={row['score']:.2f}): {snippet}...")
    lines.append("")

    lines.append("Most positive reviews:")
    best = df.nlargest(3, "score")
    for idx, row in best.iterrows():
        review_id = row.get("review_id", idx + 1)
        product = row.get("product", "Unknown product")
        snippet = row["review_text"][:80]
        lines.append(f"  #{review_id} ({product}, score={row['score']:.2f}): {snippet}...")

    return "\n".join(lines)


def build_chart(df: pd.DataFrame, output_path: str):
    counts = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    colors = {"Positive": "#4CAF50", "Neutral": "#FFC107", "Negative": "#F44336"}

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=[colors[c] for c in counts.index])
    ax.set_title("Customer Review Sentiment Distribution")
    ax.set_ylabel("Number of Reviews")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.1, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_reviews(INPUT_CSV)
    df = run_analysis(df, ANALYSIS_MODE)

    # Save per-review results
    results_path = os.path.join(OUTPUT_DIR, "analyzed_reviews.csv")
    df.to_csv(results_path, index=False)
    print(f"Saved per-review results to {results_path}")

    # Save summary report
    summary = build_summary(df)
    summary_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"Saved summary report to {summary_path}")
    print()
    print(summary)

    # Save chart
    chart_path = os.path.join(OUTPUT_DIR, "sentiment_chart.png")
    build_chart(df, chart_path)
    print(f"\nSaved sentiment chart to {chart_path}")


if __name__ == "__main__":
    main()
