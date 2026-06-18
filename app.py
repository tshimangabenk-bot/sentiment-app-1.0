"""
Web frontend for the Customer Review Sentiment Analysis System.

Run with:
    python app.py
"""

from io import StringIO
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from main import build_summary


HOST = "127.0.0.1"
PORT = 8501


def analyze_reviews(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    texts = df["review_text"].astype(str).tolist()
    analyzed = df.copy()

    if mode == "claude":
        from claude_analyzer import analyze_batch

        results = analyze_batch(texts)
        analyzed["sentiment"] = [r["label"] for r in results]
        analyzed["score"] = [r["score"] for r in results]
        analyzed["themes"] = [", ".join(r.get("themes", [])) for r in results]
        analyzed["summary"] = [r.get("summary", "") for r in results]
    else:
        from vader_analyzer import analyze_batch

        results = analyze_batch(texts)
        analyzed["sentiment"] = [r["label"] for r in results]
        analyzed["score"] = [r["score"] for r in results]
        analyzed["pos"] = [r["pos"] for r in results]
        analyzed["neu"] = [r["neu"] for r in results]
        analyzed["neg"] = [r["neg"] for r in results]

    return analyzed


def summarize(df: pd.DataFrame) -> dict:
    counts = df["sentiment"].value_counts()
    total = len(df)
    product_breakdown = []

    if "product" in df.columns:
        grouped = (
            df.groupby(["product", "sentiment"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
            .reset_index()
        )
        product_breakdown = grouped.to_dict(orient="records")

    return {
        "total": total,
        "average_score": round(float(df["score"].mean()), 4) if total else 0,
        "counts": {
            "Positive": int(counts.get("Positive", 0)),
            "Neutral": int(counts.get("Neutral", 0)),
            "Negative": int(counts.get("Negative", 0)),
        },
        "positive_pct": round((counts.get("Positive", 0) / total * 100), 1)
        if total
        else 0,
        "negative_pct": round((counts.get("Negative", 0) / total * 100), 1)
        if total
        else 0,
        "product_breakdown": product_breakdown,
    }


def analyze_payload(payload: dict) -> dict:
    csv_text = payload.get("csv", "")
    mode = payload.get("mode", "vader")

    if not csv_text.strip():
        raise ValueError("CSV content is empty.")

    df = pd.read_csv(StringIO(csv_text))
    if "review_text" not in df.columns:
        raise ValueError("The CSV must include a review_text column.")

    analyzed = analyze_reviews(df, mode)
    return {
        "records": analyzed.fillna("").to_dict(orient="records"),
        "columns": analyzed.columns.tolist(),
        "summary": summarize(analyzed),
        "report": build_summary(analyzed),
        "csv": analyzed.to_csv(index=False),
    }


class SentimentHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in {"/", "/index.html"}:
            self.send_html(INDEX_HTML)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        if self.path != "/api/analyze":
            self.send_error(404, "Not found")
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body)
            result = analyze_payload(payload)
            self.send_json(result)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)

    def send_html(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Review Sentiment Dashboard</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #172033;
      --muted: #667085;
      --line: #dfe4ee;
      --positive: #2e7d32;
      --neutral: #b7791f;
      --negative: #c62828;
      --accent: #2458a6;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }
    button, input, select { font: inherit; }
    .shell {
      display: grid;
      grid-template-columns: 300px minmax(0, 1fr);
      min-height: 100vh;
    }
    aside {
      background: #ffffff;
      border-right: 1px solid var(--line);
      padding: 24px;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    main { padding: 28px; }
    h1 { font-size: 30px; line-height: 1.15; margin: 0 0 6px; }
    h2 { font-size: 18px; margin: 0 0 14px; }
    p { color: var(--muted); line-height: 1.5; margin: 0; }
    label {
      display: block;
      color: #344054;
      font-size: 13px;
      font-weight: 700;
      margin: 18px 0 8px;
    }
    input[type="file"], select, input[type="range"] { width: 100%; }
    select {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--text);
      padding: 10px 12px;
    }
    .button {
      width: 100%;
      border: 0;
      border-radius: 8px;
      background: var(--accent);
      color: white;
      padding: 11px 14px;
      font-weight: 800;
      cursor: pointer;
      margin-top: 20px;
    }
    .button.secondary {
      background: #eef3fb;
      color: #17457d;
      border: 1px solid #cfd9ea;
    }
    .button:disabled { cursor: progress; opacity: 0.7; }
    .header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 18px;
      margin-bottom: 22px;
    }
    .status {
      color: var(--muted);
      font-size: 14px;
      min-height: 22px;
      margin-top: 14px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(140px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .metric, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }
    .metric { padding: 15px; }
    .metric span {
      display: block;
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 5px;
    }
    .metric strong { font-size: 26px; }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(320px, 0.75fr);
      gap: 18px;
      margin-bottom: 18px;
    }
    .panel { padding: 18px; overflow: hidden; }
    .bars { display: grid; gap: 14px; margin-top: 12px; }
    .bar-row {
      display: grid;
      grid-template-columns: 86px minmax(0, 1fr) 42px;
      gap: 12px;
      align-items: center;
    }
    .track {
      height: 24px;
      background: #eef1f6;
      border-radius: 999px;
      overflow: hidden;
    }
    .fill { height: 100%; border-radius: 999px; min-width: 2px; }
    .tabs {
      display: flex;
      gap: 8px;
      border-bottom: 1px solid var(--line);
      margin-top: 12px;
    }
    .tab {
      border: 0;
      background: transparent;
      color: var(--muted);
      padding: 12px 14px;
      font-weight: 800;
      cursor: pointer;
      border-bottom: 3px solid transparent;
    }
    .tab.active {
      color: var(--accent);
      border-color: var(--accent);
    }
    .tab-panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-top: 0;
      border-radius: 0 0 8px 8px;
      padding: 16px;
      overflow: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      border-bottom: 1px solid #edf0f5;
      padding: 10px 9px;
      text-align: left;
      vertical-align: top;
    }
    th {
      color: #344054;
      background: #f8fafd;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    .badge {
      display: inline-block;
      color: white;
      border-radius: 999px;
      padding: 3px 8px;
      font-size: 12px;
      font-weight: 800;
    }
    .review {
      border-bottom: 1px solid #edf0f5;
      padding: 12px 0;
    }
    .review-text {
      margin-top: 6px;
      color: #303642;
      line-height: 1.45;
    }
    .downloads {
      display: grid;
      grid-template-columns: repeat(3, minmax(150px, 1fr));
      gap: 10px;
      margin: 14px 0 4px;
    }
    pre {
      white-space: pre-wrap;
      margin: 0;
      color: #1f2937;
      line-height: 1.45;
    }
    .empty {
      padding: 48px 24px;
      text-align: center;
      color: var(--muted);
    }
    @media (max-width: 900px) {
      .shell { grid-template-columns: 1fr; }
      aside { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); }
      main { padding: 20px; }
      .header { display: block; }
      .metrics, .grid, .downloads { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside>
      <h2>Analysis</h2>
      <p>Upload a CSV or use the included sample reviews.</p>

      <label for="csvFile">CSV file</label>
      <input id="csvFile" type="file" accept=".csv,text/csv">

      <label for="mode">Engine</label>
      <select id="mode">
        <option value="vader">VADER offline</option>
        <option value="claude">Claude API</option>
      </select>

      <label for="scoreFilter">Minimum absolute score: <span id="scoreValue">0.00</span></label>
      <input id="scoreFilter" type="range" min="0" max="1" step="0.05" value="0">

      <label for="rowCount">Rows to show</label>
      <select id="rowCount">
        <option>10</option>
        <option selected>20</option>
        <option>50</option>
        <option>100</option>
      </select>

      <button id="runButton" class="button">Analyze reviews</button>
      <button id="sampleButton" class="button secondary">Load sample CSV</button>
      <div id="status" class="status"></div>
    </aside>

    <main>
      <div class="header">
        <div>
          <h1>Customer Review Sentiment Dashboard</h1>
          <p>Analyze customer feedback, inspect trends, and export results.</p>
        </div>
      </div>

      <section class="metrics">
        <div class="metric"><span>Reviews</span><strong id="metricTotal">0</strong></div>
        <div class="metric"><span>Average Score</span><strong id="metricAverage">0.000</strong></div>
        <div class="metric"><span>Positive</span><strong id="metricPositive">0.0%</strong></div>
        <div class="metric"><span>Negative</span><strong id="metricNegative">0.0%</strong></div>
      </section>

      <section class="grid">
        <div class="panel">
          <h2>Sentiment Distribution</h2>
          <div id="bars" class="bars"></div>
        </div>
        <div class="panel">
          <h2>Product Breakdown</h2>
          <div id="productBreakdown"></div>
        </div>
      </section>

      <div class="tabs">
        <button class="tab active" data-tab="results">Results</button>
        <button class="tab" data-tab="reviews">Review Explorer</button>
        <button class="tab" data-tab="report">Report</button>
      </div>
      <section class="tab-panel">
        <div id="resultsTab"></div>
        <div id="reviewsTab" hidden></div>
        <div id="reportTab" hidden></div>
      </section>
    </main>
  </div>

  <script>
    const sampleCsv = `review_id,customer_name,product,review_text,date
1,Alice Johnson,Wireless Headphones,"Absolutely love these headphones! The sound quality is amazing and battery life is great.",2026-05-01
2,Brian Smith,Wireless Headphones,"Terrible product. Stopped working after two days and customer service was unhelpful.",2026-05-02
3,Carla Mendes,Smart Watch,"It's okay, does what it says but nothing special. Battery drains faster than expected.",2026-05-03
4,David Lee,Smart Watch,"Best purchase I've made this year! The fitness tracking is incredibly accurate.",2026-05-04
5,Emma Wilson,Coffee Maker,"Decent coffee maker for the price. Setup was easy but the carafe leaks slightly.",2026-05-05
6,Frank Brown,Coffee Maker,"Horrible experience. The machine broke on first use and I had to return it immediately.",2026-05-06
7,Grace Kim,Bluetooth Speaker,"Great sound and very portable. Highly recommend to anyone looking for a travel speaker.",2026-05-07
8,Henry Davis,Bluetooth Speaker,"Average speaker, sound is muddy at high volumes. Not worth the price honestly.",2026-05-08
9,Isabel Garcia,Laptop Stand,"This is fine, nothing to complain about. Does the job as expected.",2026-05-09
10,Jack Thompson,Laptop Stand,"Excellent build quality and very sturdy. Wish I had bought this sooner!",2026-05-10`;

    const colors = { Positive: "#2e7d32", Neutral: "#b7791f", Negative: "#c62828" };
    let state = null;

    const els = {
      file: document.querySelector("#csvFile"),
      mode: document.querySelector("#mode"),
      run: document.querySelector("#runButton"),
      sample: document.querySelector("#sampleButton"),
      status: document.querySelector("#status"),
      score: document.querySelector("#scoreFilter"),
      scoreValue: document.querySelector("#scoreValue"),
      rowCount: document.querySelector("#rowCount"),
      bars: document.querySelector("#bars"),
      product: document.querySelector("#productBreakdown"),
      results: document.querySelector("#resultsTab"),
      reviews: document.querySelector("#reviewsTab"),
      report: document.querySelector("#reportTab")
    };

    function escapeHtml(value) {
      return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
      }[char]));
    }

    async function fileText() {
      if (!els.file.files.length) return sampleCsv;
      return await els.file.files[0].text();
    }

    async function analyze(csvText = null) {
      els.run.disabled = true;
      els.status.textContent = "Analyzing reviews...";
      try {
        const response = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ csv: csvText ?? await fileText(), mode: els.mode.value })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Analysis failed.");
        state = data;
        render();
        els.status.textContent = "Analysis complete.";
      } catch (error) {
        els.status.textContent = error.message;
      } finally {
        els.run.disabled = false;
      }
    }

    function filteredRecords() {
      if (!state) return [];
      const min = Number(els.score.value);
      return state.records.filter(row => Math.abs(Number(row.score || 0)) >= min);
    }

    function render() {
      if (!state) {
        els.results.innerHTML = `<div class="empty">Run an analysis to view results.</div>`;
        return;
      }

      const records = filteredRecords();
      const summary = state.summary;
      document.querySelector("#metricTotal").textContent = summary.total.toLocaleString();
      document.querySelector("#metricAverage").textContent = summary.average_score.toFixed(3);
      document.querySelector("#metricPositive").textContent = `${summary.positive_pct.toFixed(1)}%`;
      document.querySelector("#metricNegative").textContent = `${summary.negative_pct.toFixed(1)}%`;

      renderBars(records);
      renderProducts(records);
      renderResults(records);
      renderReviews(records);
      renderReport();
    }

    function renderBars(records) {
      const counts = { Positive: 0, Neutral: 0, Negative: 0 };
      records.forEach(row => counts[row.sentiment] = (counts[row.sentiment] || 0) + 1);
      const max = Math.max(1, ...Object.values(counts));
      els.bars.innerHTML = Object.entries(counts).map(([label, count]) => `
        <div class="bar-row">
          <strong>${label}</strong>
          <div class="track"><div class="fill" style="width:${count / max * 100}%;background:${colors[label]}"></div></div>
          <strong>${count}</strong>
        </div>
      `).join("");
    }

    function renderProducts(records) {
      if (!records.some(row => "product" in row)) {
        els.product.innerHTML = `<p>Add a product column to compare sentiment by product.</p>`;
        return;
      }
      const grouped = {};
      records.forEach(row => {
        const product = row.product || "Unknown product";
        grouped[product] ??= { Positive: 0, Neutral: 0, Negative: 0 };
        grouped[product][row.sentiment] += 1;
      });
      els.product.innerHTML = tableHtml(
        ["Product", "Positive", "Neutral", "Negative"],
        Object.entries(grouped).map(([product, counts]) => [
          product, counts.Positive, counts.Neutral, counts.Negative
        ])
      );
    }

    function renderResults(records) {
      const rows = records.slice(0, Number(els.rowCount.value));
      const columns = state.columns;
      const downloadBar = `
        <div class="downloads">
          <button class="button secondary" onclick="downloadText('analyzed_reviews.csv', state.csv, 'text/csv')">Download CSV</button>
          <button class="button secondary" onclick="downloadText('summary_report.txt', state.report, 'text/plain')">Download Report</button>
          <button class="button secondary" onclick="window.print()">Print Dashboard</button>
        </div>
      `;
      els.results.innerHTML = downloadBar + tableHtml(columns, rows.map(row => columns.map(col => {
        if (col === "sentiment") return badge(row[col]);
        return escapeHtml(row[col]);
      })), true);
    }

    function renderReviews(records) {
      const rows = [...records]
        .sort((a, b) => Number(a.score || 0) - Number(b.score || 0))
        .slice(0, Number(els.rowCount.value));
      els.reviews.innerHTML = rows.map(row => `
        <article class="review">
          <strong>#${escapeHtml(row.review_id || "Review")}</strong>
          &middot; ${escapeHtml(row.product || "Unknown product")}
          &middot; score ${Number(row.score || 0).toFixed(3)}
          ${badge(row.sentiment)}
          <div class="review-text">${escapeHtml(row.review_text)}</div>
        </article>
      `).join("") || `<div class="empty">No reviews match the current filter.</div>`;
    }

    function renderReport() {
      els.report.innerHTML = `<pre>${escapeHtml(state.report)}</pre>`;
    }

    function badge(label) {
      return `<span class="badge" style="background:${colors[label] || "#475467"}">${escapeHtml(label)}</span>`;
    }

    function tableHtml(columns, rows, trustedCells = false) {
      if (!rows.length) return `<div class="empty">No rows to display.</div>`;
      return `
        <table>
          <thead><tr>${columns.map(col => `<th>${escapeHtml(col)}</th>`).join("")}</tr></thead>
          <tbody>
            ${rows.map(row => `<tr>${row.map(cell => `<td>${trustedCells ? cell : escapeHtml(cell)}</td>`).join("")}</tr>`).join("")}
          </tbody>
        </table>
      `;
    }

    function downloadText(filename, text, type) {
      const blob = new Blob([text], { type });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
    }

    document.querySelectorAll(".tab").forEach(tab => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(item => item.classList.remove("active"));
        tab.classList.add("active");
        ["results", "reviews", "report"].forEach(name => {
          document.querySelector(`#${name}Tab`).hidden = tab.dataset.tab !== name;
        });
      });
    });

    els.score.addEventListener("input", () => {
      els.scoreValue.textContent = Number(els.score.value).toFixed(2);
      render();
    });
    els.rowCount.addEventListener("change", render);
    els.run.addEventListener("click", () => analyze());
    els.sample.addEventListener("click", () => analyze(sampleCsv));

    render();
  </script>
</body>
</html>
"""


def main():
    server = ThreadingHTTPServer((HOST, PORT), SentimentHandler)
    print(f"Dashboard running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
