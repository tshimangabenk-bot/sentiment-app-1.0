# Customer Review Sentiment Analysis System

Analyzes customer reviews from a CSV and produces sentiment labels, scores,
an aggregate summary report, and a chart of sentiment distribution.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Web dashboard

```bash
python app.py
```

Open `http://127.0.0.1:8501` after starting it. The dashboard lets you upload
a CSV, choose VADER or Claude API analysis, review sentiment charts and product
breakdowns, and download the analyzed CSV and summary report.

### Option 1: VADER (offline, free, no API key)

```bash
python main.py
```

### Option 2: Claude API (nuanced sentiment, themes, summaries)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export SENTIMENT_MODE=claude
python main.py
```

## Input format

`data/sample_reviews.csv` (replace with your own data — must contain a
`review_text` column; `review_id`, `product`, `customer_name`, `date` are
optional but used in the report):

```
review_id,customer_name,product,review_text,date
1,Alice Johnson,Wireless Headphones,"Absolutely love these headphones!",2026-05-01
```

To analyze your own file, edit `INPUT_CSV` in `config.py` or replace
`data/sample_reviews.csv`.

## Output (in `output/`)

- `analyzed_reviews.csv` — original data + sentiment label, score (and
  themes/summary if using Claude mode)
- `summary_report.txt` — overall stats, breakdown by product, top
  positive/negative reviews
- `sentiment_chart.png` — bar chart of Positive/Neutral/Negative counts

## Project structure

```
sentiment-app/
├── config.py            # settings (mode, thresholds, model)
├── main.py               # pipeline: load -> analyze -> report -> chart
├── vader_analyzer.py      # offline rule-based sentiment
├── claude_analyzer.py     # Claude API sentiment + themes + summary
├── data/sample_reviews.csv
├── output/                # generated results
└── requirements.txt
```

## Extending

- Swap in your own CSV (any size) — just keep the `review_text` column.
- Adjust `POSITIVE_THRESHOLD` / `NEGATIVE_THRESHOLD` in `config.py` to tune
  VADER classification.
- `claude_analyzer.py` also extracts themes (keywords) and a one-line
  summary per review — useful for spotting recurring complaints.
