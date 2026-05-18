from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from jinja2 import Environment, select_autoescape

from trajectri_local.models import ModelMetrics, project_root
from trajectri_local.runner import outputs_dir, train_and_evaluate


TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Trajectri Local Dashboard</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f8faf7;
      --panel: #ffffff;
      --text: #17201c;
      --muted: #63706b;
      --line: #dfe8e2;
      --green: #2f9b72;
      --blue: #406fd0;
      --amber: #c78b2c;
      --red: #d85858;
    }
    @media (prefers-color-scheme: dark) {
      :root { --bg: #101513; --panel: #18201d; --text: #eef6f1; --muted: #a4b3ad; --line: #2d3934; }
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    main { max-width: 1160px; margin: 0 auto; padding: 32px 20px 48px; }
    header { display: flex; justify-content: space-between; gap: 16px; align-items: end; margin-bottom: 26px; }
    h1 { margin: 0 0 8px; font-size: 32px; line-height: 1.08; letter-spacing: 0; }
    h2 { margin: 0 0 14px; font-size: 22px; letter-spacing: 0; }
    p { margin: 0; color: var(--muted); }
    .pill { border: 1px solid var(--line); border-radius: 999px; padding: 8px 12px; color: var(--muted); font-size: 13px; }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 18px; }
    .metric span { color: var(--muted); font-size: 13px; }
    .metric strong { display: block; margin-top: 8px; font-size: 28px; }
    .wide { grid-column: span 2; }
    .full { grid-column: 1 / -1; }
    .bar { display: grid; grid-template-columns: 108px 1fr 58px; gap: 12px; align-items: center; margin: 12px 0; }
    .track { height: 13px; border-radius: 999px; background: color-mix(in srgb, var(--line) 82%, transparent); overflow: hidden; }
    .fill { height: 100%; border-radius: 999px; background: var(--blue); }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }
    th, td { text-align: left; border-bottom: 1px solid var(--line); padding: 11px 8px; vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .ok { color: var(--green); font-weight: 700; }
    .bad { color: var(--red); font-weight: 700; }
    .curve { height: 140px; display: flex; align-items: end; gap: 6px; margin-top: 18px; }
    .curve div { flex: 1; min-width: 8px; background: var(--green); border-radius: 4px 4px 0 0; opacity: .84; }
    @media (max-width: 840px) {
      header { display: block; }
      .grid { grid-template-columns: 1fr; }
      .wide { grid-column: auto; }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>Trajectri Local Dashboard</h1>
      <p>Synthetic longitudinal response trajectories, calibration gates, and tool-call readiness.</p>
    </div>
    <div class="pill">Synthetic only</div>
  </header>
  <section class="grid">
    <div class="panel metric"><span>Cohort</span><strong>{{ metrics.cohort_size }}</strong></div>
    <div class="panel metric"><span>C-index</span><strong>{{ metrics.c_index }}</strong></div>
    <div class="panel metric"><span>Brier 24w</span><strong>{{ metrics.brier_score_24w }}</strong></div>
    <div class="panel metric"><span>p95 latency</span><strong>{{ metrics.p95_latency_ms }} ms</strong></div>
    <div class="panel wide">
      <h2>Model vs Baseline</h2>
      {% for label, value in bars %}
      <div class="bar">
        <span>{{ label }}</span>
        <div class="track"><div class="fill" style="width: {{ value * 100 }}%"></div></div>
        <strong>{{ "%.2f"|format(value) }}</strong>
      </div>
      {% endfor %}
    </div>
    <div class="panel wide">
      <h2>Risk Curve</h2>
      <p>Representative inadequate-response estimates across demo-like patients.</p>
      <div class="curve">
        {% for value in curve %}
        <div style="height: {{ value }}%"></div>
        {% endfor %}
      </div>
    </div>
    <div class="panel full">
      <h2>Verification Gates</h2>
      <table>
        <thead><tr><th>Gate</th><th>Status</th></tr></thead>
        <tbody>
          {% for gate, ok in gates.items() %}
          <tr><td>{{ gate }}</td><td class="{{ 'ok' if ok else 'bad' }}">{{ "PASS" if ok else "FAIL" }}</td></tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
    <div class="panel full">
      <h2>Prediction Sample</h2>
      <table>
        <thead><tr><th>Patient</th><th>Drug</th><th>Inadequate Risk</th><th>Recommendation</th><th>Nearest Switch Rate</th></tr></thead>
        <tbody>
          {% for item in sample %}
          <tr>
            <td>{{ item.patient_id }}</td>
            <td>{{ item.drug_class }}</td>
            <td>{{ "%.1f"|format(item.inadequate_response_probability * 100) }}%</td>
            <td>{{ item.switch_recommendation }}</td>
            <td>{{ "%.1f"|format(item.nearest_switch_rate * 100) }}%</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>
</main>
</body>
</html>
"""


def build_dashboard() -> Path:
    metrics_path = outputs_dir() / "model_metrics.json"
    predictions_path = outputs_dir() / "predictions.json"
    if not metrics_path.exists() or not predictions_path.exists():
        train_and_evaluate()
    metrics = ModelMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    counts = Counter(item["switch_recommendation"] for item in predictions)
    curve = [max(8, round(item["inadequate_response_probability"] * 100, 2)) for item in predictions[:60]]
    gates = {
        "C-index at least 0.72": metrics.c_index >= 0.72,
        "beats TJC/SJC baseline": metrics.c_index > metrics.baseline_c_index,
        "Brier score at 24w at most 0.18": metrics.brier_score_24w <= 0.18,
        "ICI at most 0.05": metrics.integrated_calibration_index <= 0.05,
        "p95 latency below 500 ms": metrics.p95_latency_ms < 500,
        "overall pass gates": metrics.pass_gates,
    }
    env = Environment(autoescape=select_autoescape(enabled_extensions=("html", "xml")), trim_blocks=True, lstrip_blocks=True)
    html = env.from_string(TEMPLATE).render(
        metrics=metrics,
        bars=[("Trajectri", metrics.c_index), ("TJC/SJC baseline", metrics.baseline_c_index)],
        curve=curve,
        gates=gates,
        sample=predictions[:12],
        counts=counts,
    )
    path = project_root() / "outputs" / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    return path
